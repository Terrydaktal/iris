use super::search_path_text;
use eframe::egui::{self, Pos2, Rect};
use std::collections::HashMap;
use std::io::{self, Read};
use std::os::fd::AsFd as _;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::time::{Duration, Instant};
use wayland_client::backend::ObjectId;
use wayland_client::protocol::wl_data_device_manager::DndAction;
use wayland_client::protocol::wl_data_offer::{self, WlDataOffer};
use wayland_client::{Proxy as _, WEnum};

pub(super) const URI_LIST_MIME: &str = "text/uri-list";
const IMAGE_MIMES: [(&str, &str); 4] = [
    ("image/png", "png"),
    ("image/jpeg", "jpg"),
    ("image/webp", "webp"),
    ("image/bmp", "bmp"),
];
const TRANSFER_TIMEOUT: Duration = Duration::from_secs(3);

#[derive(Clone, Copy, PartialEq)]
enum Format {
    Files,
    Image(&'static str, &'static str),
}

impl Format {
    fn mime(self) -> &'static str {
        match self {
            Self::Files => URI_LIST_MIME,
            Self::Image(mime, _) => mime,
        }
    }

    fn limit(self) -> usize {
        match self {
            Self::Files => 64 * 1024,
            Self::Image(..) => 32 * 1024 * 1024,
        }
    }
}

#[derive(Default)]
struct Formats {
    files: bool,
    image: Option<(usize, Format)>,
}

impl Formats {
    fn note(&mut self, mime: &str) {
        if mime == URI_LIST_MIME {
            self.files = true;
        } else if let Some((i, &(mime, ext))) = IMAGE_MIMES
            .iter()
            .enumerate()
            .find(|(_, pair)| pair.0 == mime)
            && self.image.is_none_or(|(current, _)| i < current)
        {
            self.image = Some((i, Format::Image(mime, ext)));
        }
    }

    fn choose(&self, images: bool) -> Option<Format> {
        if self.files {
            Some(Format::Files)
        } else {
            self.image.filter(|_| images).map(|(_, format)| format)
        }
    }
}

struct Hover {
    offer: WlDataOffer,
    serial: u32,
    position: Pos2,
    formats: Formats,
    copy: bool,
    accepted: Option<Format>,
}

struct Transfer {
    offer: WlDataOffer,
    result: Receiver<Option<PathBuf>>,
}

#[derive(Default)]
pub(super) struct IncomingFiles {
    ctx: egui::Context,
    target: Option<(Rect, bool)>,
    drawn: bool,
    formats: HashMap<ObjectId, Formats>,
    hover: Option<Hover>,
    transfer: Option<Transfer>,
    finished: Option<PathBuf>,
}

impl IncomingFiles {
    pub(super) fn new(ctx: egui::Context) -> Self {
        Self {
            ctx,
            target: None,
            drawn: false,
            formats: HashMap::new(),
            hover: None,
            transfer: None,
            finished: None,
        }
    }

    pub(super) fn begin_frame(&mut self) {
        self.drawn = false;
    }

    pub(super) fn end_frame(&mut self) {
        if !self.drawn {
            self.target = None;
            self.finished = None;
            if let Some(transfer) = self.transfer.take() {
                transfer.offer.destroy();
            }
            self.update_acceptance();
        }
    }

    pub(super) fn search_field(&mut self, rect: Rect, allow_image: bool) -> Option<PathBuf> {
        self.drawn = true;
        self.target = Some((rect, allow_image));
        self.update_acceptance();
        self.finished.take()
    }

    pub(super) fn offer_event(&mut self, offer: &WlDataOffer, event: wl_data_offer::Event) {
        match event {
            wl_data_offer::Event::Offer { mime_type } => {
                self.formats.entry(offer.id()).or_default().note(&mime_type);
            }
            wl_data_offer::Event::Action { dnd_action } => {
                if let Some(hover) = &mut self.hover
                    && &hover.offer == offer
                {
                    hover.copy = dnd_action == WEnum::Value(DndAction::Copy);
                }
            }
            _ => {}
        }
    }

    pub(super) fn ignore_offer(&mut self, offer: WlDataOffer) {
        self.formats.remove(&offer.id());
        offer.destroy();
    }

    pub(super) fn enter(&mut self, offer: WlDataOffer, serial: u32, x: f64, y: f64) {
        self.leave();
        let formats = self.formats.remove(&offer.id()).unwrap_or_default();
        if offer.version() >= 3 {
            offer.set_actions(DndAction::Copy, DndAction::Copy);
        }
        self.hover = Some(Hover {
            copy: offer.version() < 3,
            offer,
            serial,
            position: egui::pos2(x as f32, y as f32),
            formats,
            accepted: None,
        });
        self.update_acceptance();
    }

    pub(super) fn motion(&mut self, x: f64, y: f64) {
        if let Some(hover) = &mut self.hover {
            hover.position = egui::pos2(x as f32, y as f32);
            self.update_acceptance();
        }
    }

    fn update_acceptance(&mut self) {
        let Some(hover) = &mut self.hover else { return };
        let accept = self
            .target
            .filter(|(rect, _)| rect.contains(hover.position) && self.transfer.is_none())
            .and_then(|(_, allow_image)| hover.formats.choose(allow_image));
        if accept != hover.accepted {
            hover
                .offer
                .accept(hover.serial, accept.map(|format| format.mime().into()));
            hover.accepted = accept;
        }
    }

    pub(super) fn leave(&mut self) {
        if let Some(hover) = self.hover.take() {
            hover.offer.destroy();
        }
    }

    pub(super) fn drop_file(&mut self) {
        let Some(hover) = self.hover.take() else {
            return;
        };
        let Some(format) = hover
            .accepted
            .filter(|_| hover.copy && self.transfer.is_none())
        else {
            hover.offer.destroy();
            return;
        };
        let Ok((reader, writer)) = UnixStream::pair() else {
            hover.offer.destroy();
            return;
        };
        let (tx, result) = mpsc::channel();
        let ctx = self.ctx.clone();
        if std::thread::Builder::new()
            .name("iris-file-drop".into())
            .spawn(move || {
                let path = read_transfer(reader, format)
                    .ok()
                    .and_then(|bytes| match format {
                        Format::Files => path_from_uri_list(&bytes),
                        Format::Image(_, ext) => {
                            crate::app::clipboard::save_clipboard_bytes_to_temp(&bytes, ext)
                                .ok()
                                .flatten()
                        }
                    });
                let _ = tx.send(path);
                ctx.request_repaint();
            })
            .is_err()
        {
            hover.offer.destroy();
            return;
        }
        hover.offer.receive(format.mime().into(), writer.as_fd());
        self.transfer = Some(Transfer {
            offer: hover.offer,
            result,
        });
    }

    pub(super) fn poll_transfer(&mut self) {
        let Some(transfer) = self.transfer.take() else {
            return;
        };
        match transfer.result.try_recv() {
            Ok(path) => {
                if path.is_some() && transfer.offer.version() >= 3 {
                    transfer.offer.finish();
                }
                self.finished = path;
            }
            Err(TryRecvError::Empty) => {
                self.transfer = Some(transfer);
                return;
            }
            Err(TryRecvError::Disconnected) => {}
        }
        transfer.offer.destroy();
        self.update_acceptance();
    }
}

fn read_transfer(mut reader: UnixStream, format: Format) -> io::Result<Vec<u8>> {
    let deadline = Instant::now() + TRANSFER_TIMEOUT;
    let mut bytes = Vec::new();
    let mut chunk = [0; 8192];
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "file drop timed out",
            ));
        }
        reader.set_read_timeout(Some(remaining))?;
        let count = reader.read(&mut chunk)?;
        if count == 0 {
            return Ok(bytes);
        }
        if bytes.len() + count > format.limit() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "file drop exceeds size limit",
            ));
        }
        bytes.extend_from_slice(&chunk[..count]);
    }
}

fn path_from_uri_list(bytes: &[u8]) -> Option<PathBuf> {
    std::str::from_utf8(bytes).ok()?.lines().find_map(|line| {
        let local = line.strip_prefix("file://")?;
        let local = local
            .strip_prefix("localhost")
            .filter(|path| path.starts_with('/'))
            .unwrap_or(local);
        if !local.starts_with('/') {
            return None;
        }
        let path = PathBuf::from(crate::app::clipboard::percent_decode_file_uri_path(local));
        search_path_text(Path::new(&path))?;
        Some(path)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uri_drop_uses_the_first_local_path_and_decodes_spaces_and_unicode() {
        assert_eq!(
            path_from_uri_list(b"# files\r\nhttps://example.org/image.png\r\nfile://remote/private.jpg\r\nfile://localhost/tmp/two%20caf%C3%A9%23.jpg\r\nfile:///tmp/other.jpg"),
            Some(PathBuf::from("/tmp/two caf\u{e9}#.jpg"))
        );
        assert_eq!(path_from_uri_list(b"file:///tmp/injected%0Atext.jpg"), None);
    }

    #[test]
    fn files_take_precedence_over_image_fallback() {
        let mut formats = Formats::default();
        formats.note("application/x-td-forward");
        assert!(formats.choose(true).is_none());
        formats.note("image/jpeg");
        formats.note("image/png");
        assert_eq!(formats.choose(true).unwrap().mime(), "image/png");
        assert!(formats.choose(false).is_none());
        formats.note(URI_LIST_MIME);
        assert_eq!(formats.choose(true).unwrap().mime(), URI_LIST_MIME);
    }

    #[test]
    fn transfer_reads_to_eof_and_rejects_large_uri_lists() {
        use std::io::Write as _;

        let (reader, mut writer) = UnixStream::pair().unwrap();
        writer.write_all(b"file:///tmp/one.jpg").unwrap();
        drop(writer);
        assert_eq!(
            read_transfer(reader, Format::Files).unwrap(),
            b"file:///tmp/one.jpg"
        );

        let (reader, mut writer) = UnixStream::pair().unwrap();
        writer
            .write_all(&vec![b'x'; Format::Files.limit() + 1])
            .unwrap();
        assert_eq!(
            read_transfer(reader, Format::Files).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
    }
}

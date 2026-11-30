use image::{DynamicImage, ImageFormat, ImageReader};
use std::fs::File;
use std::io::{BufReader, Cursor, Read, Seek};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

const EMBEDDED_SCAN_BYTES: u64 = 128 * 1024;
const MAX_BUFFERED_FILE_BYTES: u64 = 32 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PreviewFailure {
    Io,
    Decode,
}

#[derive(Clone, Copy)]
pub(super) struct ThumbnailSize {
    pub width: u32,
    pub height: u32,
    pub fill: bool,
}

impl ThumbnailSize {
    fn enough_pixels(self, source: (u32, u32), candidate: (u32, u32)) -> bool {
        let enough_width = candidate.0 >= self.width.min(source.0);
        let enough_height = candidate.1 >= self.height.min(source.1);
        if self.fill {
            enough_width && enough_height
        } else {
            enough_width || enough_height
        }
    }
}

pub(super) enum ThumbnailInput {
    Encoded {
        bytes: Vec<u8>,
        extension_format: Option<ImageFormat>,
    },
    Decoded(DynamicImage),
    Stream(BufReader<File>, Option<ImageFormat>),
}

impl ThumbnailInput {
    pub(super) fn is_stream(&self) -> bool {
        matches!(self, Self::Stream(..))
    }
}

struct CancelledReader<'a, R>(R, &'a AtomicBool);

impl<R: std::io::BufRead> std::io::BufRead for CancelledReader<'_, R> {
    fn fill_buf(&mut self) -> std::io::Result<&[u8]> {
        if self.1.load(Ordering::Relaxed) {
            return Err(std::io::Error::other("thumbnail cancelled"));
        }
        self.0.fill_buf()
    }
    fn consume(&mut self, n: usize) {
        self.0.consume(n);
    }
}

impl<R: Read> Read for CancelledReader<'_, R> {
    fn read(&mut self, data: &mut [u8]) -> std::io::Result<usize> {
        if self.1.load(Ordering::Relaxed) {
            return Err(std::io::Error::other("thumbnail cancelled"));
        }
        self.0.read(data)
    }
}

impl<R: Seek> Seek for CancelledReader<'_, R> {
    fn seek(&mut self, pos: std::io::SeekFrom) -> std::io::Result<u64> {
        self.0.seek(pos)
    }
}

pub(super) fn read_thumbnail_input(
    path: &Path,
    size: ThumbnailSize,
    cancelled: &AtomicBool,
) -> Result<ThumbnailInput, PreviewFailure> {
    let io_err = |_| PreviewFailure::Io;
    let file = File::open(path).map_err(io_err)?;
    let file_size = file.metadata().map_err(io_err)?.len();
    let extension_format = ImageFormat::from_path(path).ok();
    let mut file = BufReader::new(file);
    let mut bytes = Vec::new();
    (&mut file)
        .take(EMBEDDED_SCAN_BYTES)
        .read_to_end(&mut bytes)
        .map_err(io_err)?;
    if cancelled.load(Ordering::Relaxed) {
        return Err(PreviewFailure::Io);
    }
    if let Some(image) = embedded_jpeg(&bytes, size) {
        return Ok(ThumbnailInput::Decoded(image));
    }

    // Hand off large files without buffering their compressed input on the preview I/O lane.
    if file_size > MAX_BUFFERED_FILE_BYTES {
        file.rewind().map_err(io_err)?;
        return Ok(ThumbnailInput::Stream(file, extension_format));
    }
    let mut chunk = vec![0; 256 * 1024];
    while !cancelled.load(Ordering::Relaxed) {
        let count = file.read(&mut chunk).map_err(io_err)?;
        if count == 0 {
            return Ok(ThumbnailInput::Encoded {
                bytes,
                extension_format,
            });
        }
        bytes.extend_from_slice(&chunk[..count]);
        if bytes.len() as u64 > MAX_BUFFERED_FILE_BYTES {
            file.rewind().map_err(io_err)?;
            return Ok(ThumbnailInput::Stream(file, extension_format));
        }
    }
    Err(PreviewFailure::Io)
}

#[cfg(target_os = "linux")]
pub(super) fn scaled_viewer_jpeg(path: &Path, pixels: u32) -> Option<(DynamicImage, [u32; 2])> {
    if ImageFormat::from_path(path).ok()? != ImageFormat::Jpeg {
        return None;
    }
    let mut bytes = Vec::new();
    File::open(path)
        .ok()?
        .take(MAX_BUFFERED_FILE_BYTES + 1)
        .read_to_end(&mut bytes)
        .ok()?;
    if bytes.len() as u64 > MAX_BUFFERED_FILE_BYTES {
        return None;
    }
    turbojpeg::decode_scaled_with_dimensions(
        &bytes,
        ThumbnailSize {
            width: pixels,
            height: pixels,
            fill: false,
        },
    )
    .or_else(|| {
        let image = image::load_from_memory_with_format(&bytes, ImageFormat::Jpeg).ok()?;
        let source = [image.width(), image.height()];
        Some((image, source))
    })
}

pub(super) fn decode_thumbnail_input(
    input: ThumbnailInput,
    size: ThumbnailSize,
    cancelled: &AtomicBool,
) -> Option<DynamicImage> {
    match input {
        ThumbnailInput::Decoded(image) => Some(image),
        ThumbnailInput::Stream(file, format) => {
            decode_reader(CancelledReader(file, cancelled), format)
        }
        ThumbnailInput::Encoded {
            bytes,
            extension_format,
        } => {
            #[cfg(target_os = "linux")]
            if bytes.starts_with(b"\xff\xd8")
                && let Some(image) = turbojpeg::decode_scaled(&bytes, size)
            {
                return Some(image);
            }
            let _ = size;
            decode_reader(Cursor::new(bytes), extension_format)
        }
    }
}

fn decode_reader<R: std::io::BufRead + Seek>(
    data: R,
    extension_format: Option<ImageFormat>,
) -> Option<DynamicImage> {
    let mut reader = ImageReader::new(data);
    if let Some(format) = extension_format {
        reader.set_format(format);
    }
    reader.with_guessed_format().ok()?.decode().ok()
}

fn embedded_jpeg(prefix: &[u8], size: ThumbnailSize) -> Option<DynamicImage> {
    if !prefix.starts_with(b"\xff\xd8") {
        return None;
    }
    let exif = exif::Reader::new()
        .read_from_container(&mut Cursor::new(prefix))
        .ok()?;
    let orientation = |ifd| {
        exif.get_field(exif::Tag::Orientation, ifd)
            .and_then(|field| field.value.get_uint(0))
    };
    if orientation(exif::In::PRIMARY).unwrap_or(1) != 1
        || orientation(exif::In::THUMBNAIL).unwrap_or(1) != 1
    {
        return None;
    }
    let read_tag = |tag| {
        exif.get_field(tag, exif::In::THUMBNAIL)?
            .value
            .get_uint(0)
            .map(|n| n as usize)
    };
    let start = read_tag(exif::Tag::JPEGInterchangeFormat)?;
    let len = read_tag(exif::Tag::JPEGInterchangeFormatLength)?;
    let bytes = exif.buf().get(start..start.checked_add(len)?)?;
    let jpeg_dimensions = |bytes| {
        ImageReader::with_format(Cursor::new(bytes), ImageFormat::Jpeg)
            .into_dimensions()
            .ok()
    };
    let source = jpeg_dimensions(prefix)?;
    let (w, h) = jpeg_dimensions(bytes)?;
    let source_aspect = f64::from(source.0) / f64::from(source.1);
    let aspect = f64::from(w) / f64::from(h);
    // Use previews at least as large as the default on-screen tile, with a matching crop.
    let display = ThumbnailSize {
        width: size.width.div_ceil(2),
        height: size.height.div_ceil(2),
        ..size
    };
    if w.max(h) > 1024
        || w.min(h) == 0
        || (aspect / source_aspect - 1.0).abs() > 0.03
        || !display.enough_pixels(source, (w, h))
    {
        return None;
    }
    image::load_from_memory_with_format(bytes, ImageFormat::Jpeg).ok()
}

#[cfg(target_os = "linux")]
mod turbojpeg {
    use super::{DynamicImage, ThumbnailSize};
    use image::RgbImage;
    use libloading::Library;
    use std::ffi::{c_int, c_ulong, c_void};
    use std::sync::OnceLock;

    type Handle = *mut c_void;
    type Init = unsafe extern "C" fn() -> Handle;
    type Destroy = unsafe extern "C" fn(Handle) -> c_int;
    type Header = unsafe extern "C" fn(
        Handle,
        *const u8,
        c_ulong,
        *mut c_int,
        *mut c_int,
        *mut c_int,
        *mut c_int,
    ) -> c_int;
    type Decompress = unsafe extern "C" fn(
        Handle,
        *const u8,
        c_ulong,
        *mut u8,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
    ) -> c_int;

    struct TurboJpeg {
        init: Init,
        destroy: Destroy,
        header: Header,
        decompress: Decompress,
        _library: Library,
    }

    impl TurboJpeg {
        fn load() -> Option<Self> {
            // The versioned soname exports the stable TurboJPEG C API. Hold it for all calls.
            unsafe {
                let library = Library::new("libturbojpeg.so.0").ok()?;
                Some(Self {
                    init: *library.get(b"tjInitDecompress\0").ok()?,
                    destroy: *library.get(b"tjDestroy\0").ok()?,
                    header: *library.get(b"tjDecompressHeader3\0").ok()?,
                    decompress: *library.get(b"tjDecompress2\0").ok()?,
                    _library: library,
                })
            }
        }
    }

    struct Decoder<'a>(&'a TurboJpeg, Handle);

    impl Drop for Decoder<'_> {
        fn drop(&mut self) {
            // This handle belongs exclusively to this decode and is non-null.
            unsafe { (self.0.destroy)(self.1) };
        }
    }

    pub(super) fn decode_scaled(bytes: &[u8], size: ThumbnailSize) -> Option<DynamicImage> {
        decode_scaled_with_dimensions(bytes, size).map(|(image, _)| image)
    }

    pub(super) fn decode_scaled_with_dimensions(
        bytes: &[u8],
        size: ThumbnailSize,
    ) -> Option<(DynamicImage, [u32; 2])> {
        const TJPF_RGB: c_int = 0;
        const TJFLAG_STOPONWARNING: c_int = 8192;
        static TURBO: OnceLock<Option<TurboJpeg>> = OnceLock::new();
        let api = TURBO.get_or_init(TurboJpeg::load).as_ref()?;
        let len = c_ulong::try_from(bytes.len()).ok()?;
        // The handle is private to this worker. Input and output buffers live through each call.
        let handle = unsafe { (api.init)() };
        if handle.is_null() {
            return None;
        }
        let _decoder = Decoder(api, handle);
        let (mut w, mut h, mut sampling, mut colorspace) = (0, 0, 0, 0);
        let status = unsafe {
            (api.header)(
                handle,
                bytes.as_ptr(),
                len,
                &mut w,
                &mut h,
                &mut sampling,
                &mut colorspace,
            )
        };
        // Let the existing decoder handle unusual JPEG variants and the unscaled case.
        if status != 0
            || !(1..=65535).contains(&w)
            || !(1..=65535).contains(&h)
            || !matches!(colorspace, 0..=2)
        {
            return None;
        }
        let source = (w as u32, h as u32);
        let (w, h) = [8, 4, 2]
            .into_iter()
            .map(|scale| (source.0.div_ceil(scale), source.1.div_ceil(scale)))
            .find(|&candidate| size.enough_pixels(source, candidate))?;
        let pitch = w as c_int * 3;
        let count = pitch as usize * h as usize;
        if count > 64 * 1024 * 1024 {
            return None;
        }
        let mut pixels = vec![0; count];
        // TurboJPEG chooses the largest supported scale fitting both dimensions. The buffer
        // provides exactly h rows with pitch bytes per row, each holding at most w RGB pixels.
        let status = unsafe {
            (api.decompress)(
                handle,
                bytes.as_ptr(),
                len,
                pixels.as_mut_ptr(),
                w as c_int,
                pitch,
                h as c_int,
                TJPF_RGB,
                TJFLAG_STOPONWARNING,
            )
        };
        if status != 0 {
            return None;
        }
        Some((
            DynamicImage::ImageRgb8(RgbImage::from_raw(w, h, pixels)?),
            [source.0, source.1],
        ))
    }

    #[cfg(test)]
    #[test]
    fn scaled_decode_keeps_enough_pixels_for_panorama_crop() {
        if TurboJpeg::load().is_none() {
            return;
        }
        let jpeg = super::tests::jpeg(2401, 721);
        let size = ThumbnailSize {
            width: 260,
            height: 320,
            fill: true,
        };
        let image = decode_scaled(&jpeg, size).expect("TurboJPEG failed on an ordinary JPEG");
        assert_eq!((image.width(), image.height()), (1201, 361));
        let image = decode_scaled(
            &jpeg,
            ThumbnailSize {
                fill: false,
                ..size
            },
        )
        .unwrap();
        assert_eq!((image.width(), image.height()), (301, 91));
        assert!(decode_scaled(b"\xff\xd8", size).is_none());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(super) fn jpeg(w: u32, h: u32) -> Vec<u8> {
        let image = image::RgbImage::from_pixel(w, h, image::Rgb([40, 100, 150]));
        let mut bytes = Vec::new();
        image::codecs::jpeg::JpegEncoder::new(&mut bytes)
            .encode_image(&image)
            .unwrap();
        bytes
    }

    fn with_preview(original: Vec<u8>, preview: &[u8], offset: u32) -> Vec<u8> {
        let mut app1 = b"Exif\0\0II\x2a\0\x08\0\0\0".to_vec();
        // Empty primary IFD; thumbnail IFD begins at offset 14.
        app1.extend_from_slice(&[0, 0, 14, 0, 0, 0, 2, 0]);
        for (tag, value) in [(0x0201_u16, offset), (0x0202, preview.len() as u32)] {
            app1.extend_from_slice(&tag.to_le_bytes());
            app1.extend_from_slice(&[4, 0, 1, 0, 0, 0]);
            app1.extend_from_slice(&value.to_le_bytes());
        }
        app1.extend_from_slice(&[0; 4]);
        assert_eq!(app1.len() - 6, 44);
        app1.extend_from_slice(preview);
        let mut file = b"\xff\xd8\xff\xe1".to_vec();
        file.extend_from_slice(&((app1.len() + 2) as u16).to_be_bytes());
        file.extend_from_slice(&app1);
        file.extend_from_slice(&original[2..]);
        file
    }

    #[test]
    fn exif_preview_must_be_large_enough_and_match_the_source_aspect() {
        let size = ThumbnailSize {
            width: 260,
            height: 320,
            fill: true,
        };
        let original = jpeg(900, 1200);
        let usable = jpeg(150, 200);
        let file = with_preview(original.clone(), &usable, 44);
        let image = embedded_jpeg(&file, size).unwrap();
        assert_eq!((image.width(), image.height()), (150, 200));
        for file in [
            with_preview(original.clone(), &usable, u32::MAX),
            with_preview(original.clone(), &jpeg(90, 120), 44),
            with_preview(original.clone(), &jpeg(250, 200), 44),
            original,
        ] {
            assert!(embedded_jpeg(&file, size).is_none());
        }
    }

    #[test]
    fn ordinary_small_jpeg_uses_the_regular_decoder_without_upscaling() {
        let size = ThumbnailSize {
            width: 260,
            height: 320,
            fill: true,
        };
        let image = decode_thumbnail_input(
            ThumbnailInput::Encoded {
                bytes: jpeg(90, 120),
                extension_format: Some(ImageFormat::Jpeg),
            },
            size,
            &AtomicBool::new(false),
        )
        .unwrap();
        assert_eq!((image.width(), image.height()), (90, 120));
    }

    #[test]
    fn oversized_input_is_handed_off_without_decoding_on_the_read_lane() {
        let path =
            std::env::temp_dir().join(format!("iris-large-preview-{}.png", std::process::id()));
        let file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .unwrap();
        file.set_len(MAX_BUFFERED_FILE_BYTES + 1).unwrap();
        let result = read_thumbnail_input(
            &path,
            ThumbnailSize {
                width: 130,
                height: 160,
                fill: true,
            },
            &AtomicBool::new(false),
        );
        std::fs::remove_file(path).unwrap();
        assert!(result.unwrap().is_stream());
    }
}

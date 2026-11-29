use super::thumbnail_image::{
    PreviewFailure, ThumbnailSize, decode_thumbnail_input, read_thumbnail_input,
};
use super::{
    DiagnosticState, get_db_dir, get_db_roots, is_video_path, load_video_thumbnail,
    resolve_media_path,
};
use eframe::egui;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock, mpsc};
use std::time::{Duration, Instant};

const IMAGE_WORKERS: usize = 4;
const VIDEO_WORKERS: usize = 1;
const SCROLL_SETTLE: Duration = Duration::from_millis(100);

fn to_thumbnail(image: image::DynamicImage, size: ThumbnailSize) -> egui::ColorImage {
    let ThumbnailSize {
        width,
        height,
        fill,
    } = size;
    let thumbnail = if fill {
        image.resize_to_fill(width, height, image::imageops::FilterType::Triangle)
    } else {
        image.thumbnail(width, height)
    };
    let size = [thumbnail.width() as usize, thumbnail.height() as usize];
    let pixels = thumbnail.to_rgba8().into_raw();
    egui::ColorImage::from_rgba_unmultiplied(size, &pixels)
}

pub(super) fn spawn_preview_io(job: impl FnOnce() + Send + 'static) {
    // Share a single read lane across thumbnail files, video extraction and metadata probes.
    static POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    spawn_on_pool(&POOL, 1, "iris-preview-io", job);
}

fn spawn_on_pool(
    pool: &'static OnceLock<Option<rayon::ThreadPool>>,
    threads: usize,
    name: &'static str,
    job: impl FnOnce() + Send + 'static,
) {
    if let Some(pool) = pool.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(move |index| format!("{name}-{index}"))
            .build()
            .ok()
    }) {
        pool.spawn_fifo(job);
    } else {
        rayon::spawn_fifo(job);
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) enum ThumbnailStyle {
    Gallery,
    Sidebar,
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct PreviewKey {
    path: PathBuf,
    moment_ms: u64,
    style: ThumbnailStyle,
}

struct PreviewRequest {
    key: PreviewKey,
    size: ThumbnailSize,
    indexed_video: Option<String>,
    bytes: Option<u64>,
}

struct ThumbnailJob {
    request: PreviewRequest,
    is_video: bool,
    cancelled: Arc<AtomicBool>,
}

struct LoadedTexture {
    texture: egui::TextureHandle,
    width: u32,
    last_seen: u64,
}

struct FailedPreview {
    attempts: u32,
    retry_at: Option<Instant>,
}

#[derive(Default)]
struct ThumbnailQueue {
    requests: Vec<PreviewRequest>,
    active: HashMap<PreviewKey, Arc<AtomicBool>>,
    image_jobs: usize,
    video_jobs: usize,
}

impl ThumbnailQueue {
    fn start_visible(
        &mut self,
        visible: &HashSet<PreviewKey>,
        moving_fast: bool,
        quick_start: &mut bool,
    ) -> Vec<ThumbnailJob> {
        for (key, cancelled) in &self.active {
            if !visible.contains(key) {
                cancelled.store(true, Ordering::Relaxed);
            }
        }
        let mut budget = if moving_fast {
            1_usize.saturating_sub(self.image_jobs + self.video_jobs)
        } else {
            IMAGE_WORKERS + VIDEO_WORKERS
        };
        if budget > 0 && *quick_start && self.image_jobs < IMAGE_WORKERS {
            if let Some((index, _)) = self
                .requests
                .iter()
                .enumerate()
                .filter(|(_, r)| {
                    r.key.style == ThumbnailStyle::Gallery
                        && r.bytes.is_some()
                        && visible.contains(&r.key)
                        && !self.active.contains_key(&r.key)
                        && !is_video_path(&r.key.path)
                })
                .min_by_key(|(_, r)| r.bytes)
            {
                self.requests[..=index].rotate_right(1);
            }
        }
        let mut jobs = Vec::new();
        for request in self.requests.drain(..) {
            let key = &request.key;
            if budget == 0 || !visible.contains(key) || self.active.contains_key(key) {
                continue;
            }
            let is_video = is_video_path(&key.path);
            let (running, limit) = if is_video {
                (&mut self.video_jobs, VIDEO_WORKERS)
            } else {
                (&mut self.image_jobs, IMAGE_WORKERS)
            };
            if *running >= limit {
                continue;
            }
            *running += 1;
            budget -= 1;
            let cancelled = Arc::new(AtomicBool::new(false));
            self.active.insert(key.clone(), Arc::clone(&cancelled));
            jobs.push(ThumbnailJob {
                request,
                is_video,
                cancelled,
            });
        }
        if !jobs.is_empty() {
            *quick_start = false;
        }
        jobs.sort_by_key(|job| job.is_video);
        jobs
    }

    fn finish(&mut self, job: &ThumbnailJob) -> bool {
        if job.is_video {
            self.video_jobs -= 1;
        } else {
            self.image_jobs -= 1;
        }
        let key = &job.request.key;
        if self
            .active
            .get(key)
            .is_some_and(|active| Arc::ptr_eq(active, &job.cancelled))
        {
            self.active.remove(key);
            !job.cancelled.load(Ordering::Relaxed)
        } else {
            false
        }
    }

    fn clear(&mut self) {
        for (_, cancelled) in self.active.drain() {
            cancelled.store(true, Ordering::Relaxed);
        }
        self.requests.clear();
    }
}

struct ThumbnailResult {
    job: ThumbnailJob,
    image: Result<egui::ColorImage, PreviewFailure>,
}

#[derive(Default)]
struct GalleryMotion {
    last_scroll: Option<(f32, f64)>,
    settle_at: f64,
}

impl GalleryMotion {
    fn observe(&mut self, offset: f32, extent: f32, time: f64) -> bool {
        let first = self.last_scroll.is_none();
        let (previous_offset, previous_time) = self
            .last_scroll
            .replace((offset, time))
            .unwrap_or((offset, time));
        let movement = (previous_offset - offset).abs();
        let elapsed = (time - previous_time).max(1.0 / 240.0);
        let fast = movement >= (extent * 0.12).clamp(24.0, 72.0)
            || (movement >= 16.0 && f64::from(movement) / elapsed >= 1_800.0);
        let quick_start = first || (fast && time >= self.settle_at);
        if fast || (movement > 0.5 && time < self.settle_at) {
            self.settle_at = time + SCROLL_SETTLE.as_secs_f64();
        }
        quick_start
    }

    fn settling_for(&self, time: f64) -> Option<Duration> {
        (time < self.settle_at).then(|| Duration::from_secs_f64(self.settle_at - time))
    }
}

pub(crate) enum PreviewTile {
    Ready(egui::TextureHandle),
    Loading,
    Failed,
}

pub(crate) struct ThumbnailLoader {
    queue: ThumbnailQueue,
    motion: GalleryMotion,
    quick_start: bool,
    visible: HashSet<PreviewKey>,
    frame: u64,
    textures: HashMap<PreviewKey, LoadedTexture>,
    pixels: usize,
    failures: HashMap<PreviewKey, FailedPreview>,
    stills: Arc<Mutex<HashMap<(String, u64), Option<PathBuf>>>>,
    pub(crate) disk_priority: Arc<super::media_scan::PreviewPriority>,
    tx: mpsc::Sender<ThumbnailResult>,
    rx: mpsc::Receiver<ThumbnailResult>,
}

const MAX_TEXTURES: usize = 512;
const MAX_PIXELS: usize = MAX_TEXTURES * 260 * 320;

impl Default for ThumbnailLoader {
    fn default() -> Self {
        let (tx, rx) = mpsc::channel();
        Self {
            queue: ThumbnailQueue::default(),
            motion: GalleryMotion::default(),
            quick_start: true,
            visible: HashSet::new(),
            frame: 0,
            textures: HashMap::new(),
            pixels: 0,
            failures: HashMap::new(),
            stills: Arc::default(),
            disk_priority: Arc::default(),
            tx,
            rx,
        }
    }
}

impl Drop for ThumbnailLoader {
    fn drop(&mut self) {
        self.queue.clear();
        self.disk_priority.set_paths(std::iter::empty());
    }
}

impl ThumbnailLoader {
    pub(crate) fn tile(
        &mut self,
        path: &Path,
        db_filename: Option<&str>,
        timestamp: f32,
        points: egui::Vec2,
        style: ThumbnailStyle,
        bytes: Option<u64>,
        ctx: &egui::Context,
    ) -> PreviewTile {
        let moment_ms = if is_video_path(path) {
            (f64::from(timestamp) * 1000.0).round() as u64
        } else {
            0
        };
        let key = PreviewKey {
            path: path.to_path_buf(),
            moment_ms,
            style,
        };
        self.visible.insert(key.clone());
        let size = thumbnail_size(points * ctx.pixels_per_point(), style);
        let old = self.textures.get_mut(&key).map(|loaded| {
            loaded.last_seen = self.frame;
            (loaded.texture.clone(), loaded.width)
        });
        if let Some((texture, _)) = old.as_ref().filter(|(_, width)| *width >= size.width) {
            return PreviewTile::Ready(texture.clone());
        }
        if let Some(failure) = self.failures.get(&key) {
            if let Some(retry) = failure.retry_at {
                let delay = retry.saturating_duration_since(Instant::now());
                if !delay.is_zero() {
                    ctx.request_repaint_after(delay);
                    return old.map_or(PreviewTile::Failed, |(texture, _)| {
                        PreviewTile::Ready(texture)
                    });
                }
            } else {
                return old.map_or(PreviewTile::Failed, |(texture, _)| {
                    PreviewTile::Ready(texture)
                });
            }
        }
        self.queue.requests.push(PreviewRequest {
            key,
            size,
            indexed_video: db_filename
                .filter(|_| is_video_path(path))
                .map(str::to_owned),
            bytes,
        });
        old.map_or(PreviewTile::Loading, |(texture, _)| {
            PreviewTile::Ready(texture)
        })
    }

    pub(crate) fn clear(&mut self) {
        self.queue.clear();
        self.reset_gallery_scroll();
        self.visible.clear();
        self.textures.clear();
        self.pixels = 0;
        self.failures.clear();
        self.refresh_index();
        self.disk_priority.set_paths(std::iter::empty());
    }

    pub(crate) fn refresh_index(&mut self) {
        // Replace, not clear, so an old worker cannot repopulate obsolete manifest lookups.
        self.stills = Arc::default();
        for (key, cancelled) in &self.queue.active {
            if is_video_path(&key.path) {
                cancelled.store(true, Ordering::Relaxed);
            }
        }
        self.failures.retain(|key, _| !is_video_path(&key.path));
        self.textures.retain(|key, loaded| {
            if is_video_path(&key.path) {
                self.pixels -= loaded.texture.size()[0] * loaded.texture.size()[1];
                false
            } else {
                true
            }
        });
    }

    pub(crate) fn observe_gallery_scroll(&mut self, offset: f32, extent: f32, time: f64) {
        self.quick_start |= self.motion.observe(offset, extent, time);
    }

    pub(crate) fn reset_gallery_scroll(&mut self) {
        self.motion = GalleryMotion::default();
        self.quick_start = true;
    }

    pub(crate) fn invalidate(&mut self, path: &Path) {
        self.queue.active.retain(|key, cancelled| {
            if key.path == path {
                cancelled.store(true, Ordering::Relaxed);
                false
            } else {
                true
            }
        });
        self.failures.retain(|key, _| key.path != path);
        self.textures.retain(|key, loaded| {
            if key.path == path {
                self.pixels -= loaded.texture.size()[0] * loaded.texture.size()[1];
                false
            } else {
                true
            }
        });
    }

    pub(crate) fn in_flight(&self) -> usize {
        self.queue.image_jobs + self.queue.video_jobs
    }

    pub(crate) fn begin_frame(&mut self, ctx: &egui::Context) {
        self.frame += 1;
        self.visible.clear();
        while let Ok(ThumbnailResult { job, image }) = self.rx.try_recv() {
            if !self.queue.finish(&job) {
                continue;
            }
            let key = job.request.key;
            match image {
                Ok(image) => {
                    self.failures.remove(&key);
                    self.pixels += image.size[0] * image.size[1];
                    let texture = ctx.load_texture(
                        key.path.to_string_lossy(),
                        image,
                        egui::TextureOptions::default(),
                    );
                    let entry = LoadedTexture {
                        texture,
                        width: job.request.size.width,
                        last_seen: self.frame,
                    };
                    if let Some(old) = self.textures.insert(key, entry) {
                        self.pixels -= old.texture.size()[0] * old.texture.size()[1];
                    }
                }
                Err(error) => {
                    let attempts = self.failures.get(&key).map_or(1, |old| old.attempts + 1);
                    let retry_at = (error == PreviewFailure::Io && attempts < 4)
                        .then(|| Instant::now() + Duration::from_secs(2_u64.pow(attempts)));
                    self.failures
                        .insert(key, FailedPreview { attempts, retry_at });
                }
            }
        }
    }

    fn trim_textures(&mut self) {
        if self.pixels <= MAX_PIXELS && self.textures.len() <= MAX_TEXTURES {
            return;
        }
        let mut old: Vec<_> = self
            .textures
            .iter()
            .filter(|(key, _)| !self.visible.contains(*key))
            .map(|(key, entry)| (entry.last_seen, key.clone()))
            .collect();
        old.sort_unstable_by_key(|(last_seen, _)| *last_seen);
        for (_, key) in old {
            if self.pixels <= MAX_PIXELS && self.textures.len() <= MAX_TEXTURES {
                break;
            }
            if let Some(entry) = self.textures.remove(&key) {
                self.pixels -= entry.texture.size()[0] * entry.texture.size()[1];
            }
        }
    }

    pub(crate) fn load_visible(
        &mut self,
        ctx: &egui::Context,
        diagnostics: &DiagnosticState,
    ) -> bool {
        self.trim_textures();
        let settling = self.motion.settling_for(ctx.input(|input| input.time));
        let missing = self
            .queue
            .requests
            .iter()
            .any(|r| self.visible.contains(&r.key));
        self.disk_priority.set_paths(
            self.queue
                .requests
                .iter()
                .filter(|r| self.visible.contains(&r.key))
                .map(|r| r.key.path.as_path()),
        );
        if let Some(delay) = settling {
            ctx.request_repaint_after(delay);
        }
        self.queue
            .requests
            .sort_by_key(|r| r.key.style != ThumbnailStyle::Gallery);
        for job in
            self.queue
                .start_visible(&self.visible, settling.is_some(), &mut self.quick_start)
        {
            let tx = self.tx.clone();
            let ctx = ctx.clone();
            let diagnostics = diagnostics.clone();
            let stills = Arc::clone(&self.stills);
            spawn_preview_io(move || {
                if job.cancelled.load(Ordering::Relaxed) {
                    send_result(&tx, &ctx, job, Err(PreviewFailure::Io));
                    return;
                }
                let size = job.request.size;
                let path = &job.request.key.path;
                let task = diagnostics.task_guard(if job.is_video {
                    "video_thumbnail_read"
                } else {
                    "image_thumbnail_read"
                });
                let input = if job.is_video {
                    let still = job.request.indexed_video.as_ref().and_then(|name| {
                        let key = (name.clone(), job.request.key.moment_ms);
                        let mut cache = stills.lock().ok()?;
                        if cache.len() >= 4096 && !cache.contains_key(&key) {
                            cache.clear();
                        }
                        cache
                            .entry(key)
                            .or_insert_with(|| {
                                resolve_media_path(
                                    &get_db_roots(),
                                    &get_db_dir(),
                                    name,
                                    job.request.key.moment_ms as f32 / 1000.0,
                                )
                                .ok()
                                .filter(|path| !is_video_path(path))
                            })
                            .clone()
                    });
                    still
                        .as_deref()
                        .and_then(|path| read_thumbnail_input(path, size, &job.cancelled).ok())
                        .map(Ok)
                        .unwrap_or_else(|| {
                            load_video_thumbnail(
                                path,
                                job.request.key.moment_ms as f64 / 1000.0,
                                size.width,
                                size.height,
                                size.fill,
                                Some(&job.cancelled),
                            )
                            .map(super::thumbnail_image::ThumbnailInput::Decoded)
                            .map_err(|_| PreviewFailure::Decode)
                        })
                } else {
                    read_thumbnail_input(path, size, &job.cancelled)
                };
                task.complete();
                let input = match input {
                    Ok(input) => input,
                    Err(error) => {
                        send_result(&tx, &ctx, job, Err(error));
                        return;
                    }
                };
                static DECODERS: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
                static LARGE_DECODER: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
                let (pool, threads) = if input.is_stream() {
                    (&LARGE_DECODER, 1)
                } else {
                    (&DECODERS, IMAGE_WORKERS)
                };
                spawn_on_pool(pool, threads, "iris-preview-decode", move || {
                    let task = diagnostics.task_guard("thumbnail_decode");
                    let image = if job.cancelled.load(Ordering::Relaxed) {
                        Err(PreviewFailure::Io)
                    } else {
                        decode_thumbnail_input(input, size, &job.cancelled)
                            .map(|image| to_thumbnail(image, size))
                            .ok_or(PreviewFailure::Decode)
                    };
                    task.complete();
                    send_result(&tx, &ctx, job, image);
                });
            });
        }
        missing || settling.is_some()
    }
}

fn thumbnail_size(pixels: egui::Vec2, style: ThumbnailStyle) -> ThumbnailSize {
    match style {
        ThumbnailStyle::Sidebar => {
            let side = if pixels.max_elem() <= 128.0 { 128 } else { 256 };
            ThumbnailSize {
                width: side,
                height: side,
                fill: false,
            }
        }
        ThumbnailStyle::Gallery => {
            let width = pixels.x.max(pixels.y * 130.0 / 160.0);
            let width = [65, 130, 195, 260, 390, 520, 780]
                .into_iter()
                .find(|w| *w as f32 >= width)
                .unwrap_or(780);
            ThumbnailSize {
                width,
                height: width * 160 / 130,
                fill: true,
            }
        }
    }
}

fn send_result(
    tx: &mpsc::Sender<ThumbnailResult>,
    ctx: &egui::Context,
    job: ThumbnailJob,
    image: Result<egui::ColorImage, PreviewFailure>,
) {
    if tx.send(ThumbnailResult { job, image }).is_ok() {
        ctx.request_repaint();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(path: impl Into<PathBuf>) -> PreviewKey {
        PreviewKey {
            path: path.into(),
            moment_ms: 0,
            style: ThumbnailStyle::Gallery,
        }
    }

    fn request(key: PreviewKey, bytes: Option<u64>) -> PreviewRequest {
        PreviewRequest {
            key,
            size: thumbnail_size(egui::vec2(130.0, 160.0), ThumbnailStyle::Gallery),
            indexed_video: None,
            bytes,
        }
    }

    #[test]
    fn jumping_back_cancels_old_work_and_never_runs_an_offscreen_request() {
        let mut queue = ThumbnailQueue::default();
        let bottom: HashSet<_> = (0..6).map(|i| key(format!("bottom-{i}.jpg"))).collect();
        queue.requests = bottom
            .iter()
            .cloned()
            .map(|key| request(key, None))
            .collect();
        let jobs = queue.start_visible(&bottom, false, &mut false);
        assert_eq!(jobs.len(), IMAGE_WORKERS);

        let top = key("top.jpg");
        let visible = HashSet::from([top.clone()]);
        queue.requests.push(request(top.clone(), None));
        assert!(queue.start_visible(&visible, true, &mut true).is_empty());
        assert!(jobs.iter().all(|job| job.cancelled.load(Ordering::Relaxed)));
        assert!(!queue.finish(&jobs[0]));
        queue.requests.push(request(top.clone(), None));
        let next = queue.start_visible(&visible, false, &mut true);
        assert_eq!(next.len(), 1);
        assert_eq!(next[0].request.key, top);
        assert!(queue.finish(&next[0]));
        assert!(queue.start_visible(&bottom, false, &mut false).is_empty());
    }

    #[test]
    fn first_tile_uses_known_bytes_once_and_keeps_normal_order_after_that() {
        let mut queue = ThumbnailQueue::default();
        let paths = [
            key("large.jpg"),
            key("unknown.jpg"),
            key("small.jpg"),
            key("mid.jpg"),
        ];
        let requests = || {
            paths
                .iter()
                .cloned()
                .zip([Some(300), None, Some(1), Some(20)])
                .map(|(key, bytes)| request(key, bytes))
                .collect()
        };
        let mut quick = true;
        let visible = paths.iter().cloned().collect();
        queue.requests = requests();
        let first = queue.start_visible(&visible, true, &mut quick);
        assert_eq!(first[0].request.key, paths[2]);
        assert!(!quick);
        queue.requests = requests();
        assert!(queue.start_visible(&visible, true, &mut quick).is_empty());
        queue.requests = requests();
        let rest = queue.start_visible(&visible, false, &mut quick);
        assert_eq!(
            rest.iter().map(|job| &job.request.key).collect::<Vec<_>>(),
            vec![&paths[0], &paths[1], &paths[3]]
        );
    }

    #[test]
    fn video_frames_have_distinct_keys_and_do_not_take_image_slots() {
        let video = key("video.mp4");
        let mut alternate = video.clone();
        alternate.moment_ms = 1200;
        let image = key("visible.jpg");
        let visible = HashSet::from([video.clone(), alternate.clone(), image.clone()]);
        let mut queue = ThumbnailQueue::default();
        queue.requests = vec![
            request(video.clone(), None),
            request(alternate, None),
            request(image.clone(), None),
        ];
        let jobs = queue.start_visible(&visible, false, &mut false);
        assert_eq!(jobs.len(), 2);
        assert_eq!(jobs[0].request.key, image);
        assert_eq!(jobs[1].request.key, video);
    }

    #[test]
    fn invalidated_jobs_cannot_overwrite_an_edit() {
        let mut loader = ThumbnailLoader::default();
        let image = key("edited.jpg");
        let visible = HashSet::from([image.clone()]);
        loader.queue.requests.push(request(image.clone(), None));
        let old = loader
            .queue
            .start_visible(&visible, false, &mut false)
            .pop()
            .unwrap();
        loader.invalidate(&image.path);
        loader.queue.requests.push(request(image, None));
        let new = loader
            .queue
            .start_visible(&visible, false, &mut false)
            .pop()
            .unwrap();
        assert!(!loader.queue.finish(&old));
        assert!(loader.queue.finish(&new));
    }

    #[test]
    fn fast_scroll_has_a_bounded_settle_time_and_sizes_follow_display_pixels() {
        let mut motion = GalleryMotion::default();
        assert!(motion.observe(0.0, 700.0, 1.0));
        assert!(!motion.observe(16.0, 700.0, 1.01));
        assert!(motion.settling_for(1.01).is_none());
        assert!(motion.observe(1_000.0, 700.0, 1.02));
        assert!(!motion.observe(1_030.0, 700.0, 1.10));
        assert!(motion.settling_for(1.15).is_some());
        assert!(motion.settling_for(1.21).is_none());
        let size = |w, h| thumbnail_size(egui::vec2(w, h), ThumbnailStyle::Gallery);
        assert_eq!(size(65.0, 80.0).width, 65);
        assert_eq!(size(131.0, 161.0).width, 195);
        assert_eq!(size(260.0, 320.0).width, 260);
    }

    #[test]
    fn texture_budget_keeps_visible_tiles_and_evicts_oldest_hidden_first() {
        let ctx = egui::Context::default();
        let mut loader = ThumbnailLoader::default();
        for index in 0..MAX_TEXTURES + 2 {
            let key = key(format!("tile-{index}"));
            let texture = ctx.load_texture(
                "tile",
                egui::ColorImage::filled([1, 1], egui::Color32::WHITE),
                egui::TextureOptions::default(),
            );
            loader.pixels += 1;
            loader.textures.insert(
                key,
                LoadedTexture {
                    texture,
                    width: 130,
                    last_seen: index as u64,
                },
            );
        }
        loader.visible = HashSet::from([key("tile-0")]);
        loader.trim_textures();
        assert_eq!(loader.textures.len(), MAX_TEXTURES);
        assert!(loader.textures.contains_key(&key("tile-0")));
        assert!(!loader.textures.contains_key(&key("tile-1")));
        assert!(!loader.textures.contains_key(&key("tile-2")));
        assert!(loader.textures.contains_key(&key("tile-3")));
    }
}

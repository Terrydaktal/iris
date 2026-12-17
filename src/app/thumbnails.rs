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

mod fast;

const IMAGE_WORKERS: usize = 4;
const VIDEO_WORKERS: usize = 1;
const INDEXED_VIDEO_WORKERS: usize = 1;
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

pub(super) fn spawn_preview_io(path: &Path, job: impl FnOnce() + Send + 'static) {
    // Keep reads serial on each physical disk, without blocking other devices.
    type Lane = Arc<rayon::ThreadPool>;
    static LANES: OnceLock<Mutex<HashMap<String, Lane>>> = OnceLock::new();
    if let Some(device) = super::media_scan::disk_for_path(path)
        && let Ok(mut lanes) = LANES.get_or_init(Default::default).lock()
    {
        let lane = lanes.get(&device).cloned().or_else(|| {
            let lane = Arc::new(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(1)
                    .thread_name(|_| "iris-device-io".into())
                    .build()
                    .ok()?,
            );
            lanes.insert(device, Arc::clone(&lane));
            Some(lane)
        });
        if let Some(lane) = lane {
            lane.spawn_fifo(job);
            return;
        }
    }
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
enum ThumbnailStyle {
    Gallery,
    Sidebar,
}

pub(crate) enum ThumbnailPlacement {
    Gallery { row: usize, bytes: Option<u64> },
    Sidebar,
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct PreviewKey {
    path: PathBuf,
    moment_ms: u64,
    style: ThumbnailStyle,
}

fn preview_key(path: &Path, timestamp: f32, style: ThumbnailStyle) -> PreviewKey {
    PreviewKey {
        path: path.to_owned(),
        style,
        moment_ms: if is_video_path(path) {
            (f64::from(timestamp) * 1000.).round() as u64
        } else {
            0
        },
    }
}

struct PreviewRequest {
    key: PreviewKey,
    size: ThumbnailSize,
    indexed_video: Option<String>,
    gallery_row: usize,
    bytes: Option<u64>,
}

struct ThumbnailJob {
    offline: bool,
    request: PreviewRequest,
    is_video: bool,
    cancelled: Arc<AtomicBool>,
}

struct LoadedTexture {
    stamp: Option<super::preview_store::Stamp>,
    offline: bool,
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
    indexed_video_jobs: usize,
}

impl ThumbnailQueue {
    fn start_visible(
        &mut self,
        visible: &HashSet<PreviewKey>,
        moving_fast: bool,
        quick_start: &mut bool,
        direction: GalleryDirection,
    ) -> Vec<ThumbnailJob> {
        for (key, cancelled) in &self.active {
            if !visible.contains(key) {
                cancelled.store(true, Ordering::Relaxed);
            }
        }
        let mut budget = if moving_fast {
            1_usize.saturating_sub(self.image_jobs + self.video_jobs + self.indexed_video_jobs)
        } else {
            IMAGE_WORKERS + VIDEO_WORKERS + INDEXED_VIDEO_WORKERS
        };
        // Reverse the rows, not the tiles within a row. Sidebar work stays behind the grid.
        self.requests.sort_by_key(|request| {
            (
                request.key.style != ThumbnailStyle::Gallery,
                match direction {
                    GalleryDirection::Up => usize::MAX - request.gallery_row,
                    GalleryDirection::Down | GalleryDirection::Initial => request.gallery_row,
                },
            )
        });
        if budget > 0
            && *quick_start
            && direction == GalleryDirection::Initial
            && self.image_jobs < IMAGE_WORKERS
        {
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
            let (running, limit) = if request.indexed_video.is_some() {
                (&mut self.indexed_video_jobs, INDEXED_VIDEO_WORKERS)
            } else if is_video {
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
                offline: false,
                request,
                is_video,
                cancelled,
            });
        }
        if !jobs.is_empty() {
            *quick_start = false;
        }
        if direction == GalleryDirection::Initial {
            jobs.sort_by_key(|job| job.is_video);
        }
        jobs
    }

    fn finish(&mut self, job: &ThumbnailJob) -> bool {
        if job.request.indexed_video.is_some() {
            self.indexed_video_jobs -= 1;
        } else if job.is_video {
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

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum GalleryDirection {
    #[default]
    Initial,
    Up,
    Down,
}

#[derive(Default)]
struct GalleryMotion {
    last_scroll: Option<(f32, f64)>,
    settle_at: f64,
    direction: GalleryDirection,
}

impl GalleryMotion {
    fn observe(&mut self, offset: f32, extent: f32, time: f64) {
        let (previous_offset, previous_time) = self
            .last_scroll
            .replace((offset, time))
            .unwrap_or((offset, time));
        let delta = offset - previous_offset;
        let movement = delta.abs();
        if movement > 0.01 {
            self.direction = if delta < 0.0 {
                GalleryDirection::Up
            } else {
                GalleryDirection::Down
            };
        }
        let elapsed = (time - previous_time).max(1.0 / 240.0);
        let fast = movement >= (extent * 0.12).clamp(24.0, 72.0)
            || (movement >= 16.0 && f64::from(movement) / elapsed >= 1_800.0);
        if fast || (movement > 0.5 && time < self.settle_at) {
            self.settle_at = time + SCROLL_SETTLE.as_secs_f64();
        }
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
    fast: fast::FastLane,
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

const MAX_TEXTURES: usize = 2048;
// Bound RGBA upload storage independently of tile count and display scale.
const MAX_PIXELS: usize = 96 * 1024 * 1024;

impl Default for ThumbnailLoader {
    fn default() -> Self {
        let (tx, rx) = mpsc::channel();
        Self {
            queue: ThumbnailQueue::default(),
            fast: fast::FastLane::default(),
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
        self.fast.invalidate(|_| true);
        self.queue.clear();
        self.disk_priority.set_paths(std::iter::empty());
    }
}

impl ThumbnailLoader {
    pub(crate) fn offline(&self, path: &Path, timestamp: f32) -> bool {
        self.textures
            .get(&preview_key(path, timestamp, ThumbnailStyle::Gallery))
            .is_some_and(|t| t.offline)
    }
    pub(crate) fn tile(
        &mut self,
        path: &Path,
        db_filename: Option<&str>,
        timestamp: f32,
        points: egui::Vec2,
        placement: ThumbnailPlacement,
        ctx: &egui::Context,
    ) -> PreviewTile {
        let (style, gallery_row, bytes) = match placement {
            ThumbnailPlacement::Gallery { row, bytes } => (ThumbnailStyle::Gallery, row, bytes),
            ThumbnailPlacement::Sidebar => (ThumbnailStyle::Sidebar, 0, None),
        };
        let key = preview_key(path, timestamp, style);
        self.visible.insert(key.clone());
        let size = thumbnail_size(points * ctx.pixels_per_point(), style);
        let old = self.textures.get_mut(&key).map(|loaded| {
            loaded.last_seen = self.frame;
            (
                loaded.texture.clone(),
                if loaded.offline || loaded.stamp.is_some() {
                    u32::MAX
                } else {
                    loaded.width
                },
            )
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
            gallery_row,
            bytes,
        });
        old.map_or(PreviewTile::Loading, |(texture, _)| {
            PreviewTile::Ready(texture)
        })
    }

    pub(crate) fn clear(&mut self) {
        self.fast.invalidate(|_| true);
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
        self.fast.invalidate(|key| is_video_path(&key.path));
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
        self.motion.observe(offset, extent, time);
    }

    pub(crate) fn reset_gallery_scroll(&mut self) {
        self.motion = GalleryMotion::default();
        self.quick_start = true;
    }

    pub(crate) fn invalidate(&mut self, path: &Path) {
        self.fast.invalidate(|key| key.path == path);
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
        self.queue.image_jobs
            + self.queue.video_jobs
            + self.queue.indexed_video_jobs
            + self.fast.in_flight()
    }

    pub(crate) fn begin_frame(&mut self, ctx: &egui::Context) {
        self.frame += 1;
        self.visible.clear();
        self.accept_cached(ctx);
        while let Ok(ThumbnailResult { job, image }) = self.rx.try_recv() {
            if !self.queue.finish(&job) {
                continue;
            }
            let key = job.request.key;
            match image {
                Ok(image) => {
                    self.install(ctx, key, job.request.size.width, image, job.offline, None);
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

    fn install(
        &mut self,
        ctx: &egui::Context,
        key: PreviewKey,
        width: u32,
        image: egui::ColorImage,
        offline: bool,
        stamp: Option<super::preview_store::Stamp>,
    ) {
        self.failures.remove(&key);
        self.pixels += image.size[0] * image.size[1];
        let texture = ctx.load_texture(
            key.path.to_string_lossy(),
            image,
            egui::TextureOptions::default(),
        );
        let entry = LoadedTexture {
            offline,
            texture,
            width,
            last_seen: self.frame,
            stamp,
        };
        if let Some(old) = self.textures.insert(key, entry) {
            self.pixels -= old.texture.size()[0] * old.texture.size()[1];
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
        self.dispatch_cached(ctx);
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
        for job in self.queue.start_visible(
            &self.visible,
            settling.is_some(),
            &mut self.quick_start,
            self.motion.direction,
        ) {
            let tx = self.tx.clone();
            let ctx = ctx.clone();
            let diagnostics = diagnostics.clone();
            let stills = Arc::clone(&self.stills);
            let upgrading = self.textures.contains_key(&job.request.key);
            rayon::spawn(move || {
                let mut job = job;
                if !upgrading
                    && !job.cancelled.load(Ordering::Relaxed)
                    && let Some((image, offline)) =
                        super::preview_store::get(&job.request.key.path, job.request.key.moment_ms)
                    && (offline || job.request.size.width <= 384)
                {
                    job.offline = offline;
                    let tile = to_thumbnail(image, job.request.size);
                    send_result(&tx, &ctx, job, Ok(tile));
                    return;
                }
                if let Some(name) = job.request.indexed_video.clone() {
                    let db_dir = get_db_dir();
                    spawn_preview_io(&db_dir.clone(), move || {
                        if job.cancelled.load(Ordering::Relaxed) {
                            send_result(&tx, &ctx, job, Err(PreviewFailure::Io));
                            return;
                        }
                        let key = (name.clone(), job.request.key.moment_ms);
                        let cached = stills
                            .lock()
                            .ok()
                            .and_then(|cache| cache.get(&key).cloned());
                        let still = cached.unwrap_or_else(|| {
                            let path = resolve_media_path(
                                &get_db_roots(),
                                &db_dir,
                                &name,
                                job.request.key.moment_ms as f32 / 1000.0,
                            )
                            .ok()
                            .filter(|path| !is_video_path(path));
                            if let Ok(mut cache) = stills.lock() {
                                if cache.len() >= 4096 {
                                    cache.clear();
                                }
                                cache.insert(key, path.clone());
                            }
                            path
                        });
                        if let Some(still) = still {
                            spawn_preview_io(&still.clone(), move || {
                                match read_thumbnail_input(&still, job.request.size, &job.cancelled)
                                {
                                    Ok(input) => {
                                        decode_thumbnail(job, Ok(input), tx, ctx, diagnostics)
                                    }
                                    Err(_) => read_source_thumbnail(job, tx, ctx, diagnostics),
                                }
                            });
                        } else {
                            read_source_thumbnail(job, tx, ctx, diagnostics);
                        }
                    });
                } else {
                    read_source_thumbnail(job, tx, ctx, diagnostics);
                }
            });
        }
        missing || settling.is_some()
    }
}

fn read_source_thumbnail(
    job: ThumbnailJob,
    tx: mpsc::Sender<ThumbnailResult>,
    ctx: egui::Context,
    diagnostics: DiagnosticState,
) {
    spawn_preview_io(&job.request.key.path.clone(), move || {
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
        } else {
            read_thumbnail_input(path, size, &job.cancelled)
        };
        task.complete();
        decode_thumbnail(job, input, tx, ctx, diagnostics);
    });
}

fn decode_thumbnail(
    job: ThumbnailJob,
    input: Result<super::thumbnail_image::ThumbnailInput, PreviewFailure>,
    tx: mpsc::Sender<ThumbnailResult>,
    ctx: egui::Context,
    diagnostics: DiagnosticState,
) {
    let size = job.request.size;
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
                .map(|image| {
                    if size.width <= 384 || job.request.key.moment_ms != 0 {
                        super::preview_store::put(
                            &job.request.key.path,
                            job.request.key.moment_ms,
                            &image,
                        );
                    }
                    to_thumbnail(image, size)
                })
                .ok_or(PreviewFailure::Decode)
        };
        task.complete();
        send_result(&tx, &ctx, job, image);
    });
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
            gallery_row: 0,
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
        let jobs = queue.start_visible(&bottom, false, &mut false, GalleryDirection::Initial);
        assert_eq!(jobs.len(), IMAGE_WORKERS);

        let top = key("top.jpg");
        let visible = HashSet::from([top.clone()]);
        queue.requests.push(request(top.clone(), None));
        assert!(
            queue
                .start_visible(&visible, true, &mut true, GalleryDirection::Initial)
                .is_empty()
        );
        assert!(jobs.iter().all(|job| job.cancelled.load(Ordering::Relaxed)));
        assert!(!queue.finish(&jobs[0]));
        queue.requests.push(request(top.clone(), None));
        let next = queue.start_visible(&visible, false, &mut true, GalleryDirection::Initial);
        assert_eq!(next.len(), 1);
        assert_eq!(next[0].request.key, top);
        assert!(queue.finish(&next[0]));
        assert!(
            queue
                .start_visible(&bottom, false, &mut false, GalleryDirection::Initial)
                .is_empty()
        );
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
        let first = queue.start_visible(&visible, true, &mut quick, GalleryDirection::Initial);
        assert_eq!(first[0].request.key, paths[2]);
        assert!(!quick);
        queue.requests = requests();
        assert!(
            queue
                .start_visible(&visible, true, &mut quick, GalleryDirection::Initial)
                .is_empty()
        );
        queue.requests = requests();
        let rest = queue.start_visible(&visible, false, &mut quick, GalleryDirection::Initial);
        assert_eq!(
            rest.iter().map(|job| &job.request.key).collect::<Vec<_>>(),
            vec![&paths[0], &paths[1], &paths[3]]
        );
    }

    #[test]
    fn directional_loading_keeps_rows_in_order_even_with_cached_holes() {
        let sidebar = PreviewKey {
            style: ThumbnailStyle::Sidebar,
            ..key("sidebar.jpg")
        };
        let top = key("top.jpg");
        let bottom_left = key("bottom-left.jpg");
        let bottom_right = key("bottom-right.jpg");
        let visible = HashSet::from([
            sidebar.clone(),
            top.clone(),
            bottom_left.clone(),
            bottom_right.clone(),
        ]);
        let requests = || {
            vec![
                request(sidebar.clone(), None),
                PreviewRequest {
                    gallery_row: 10,
                    ..request(top.clone(), Some(1))
                },
                PreviewRequest {
                    gallery_row: 13,
                    ..request(bottom_left.clone(), Some(100))
                },
                PreviewRequest {
                    gallery_row: 13,
                    ..request(bottom_right.clone(), Some(50))
                },
            ]
        };
        for (direction, expected) in [
            (
                GalleryDirection::Up,
                [&bottom_left, &bottom_right, &top, &sidebar],
            ),
            (
                GalleryDirection::Down,
                [&top, &bottom_left, &bottom_right, &sidebar],
            ),
        ] {
            let mut queue = ThumbnailQueue {
                requests: requests(),
                ..Default::default()
            };
            let first = queue.start_visible(&visible, true, &mut true, direction);
            assert_eq!(&first[0].request.key, expected[0]);
            queue.requests = requests();
            let rest = queue.start_visible(&visible, false, &mut false, direction);
            assert_eq!(
                rest.iter().map(|job| &job.request.key).collect::<Vec<_>>(),
                expected[1..]
            );
        }
    }

    #[test]
    fn scroll_direction_tracks_reversals_and_persists_when_stopped() {
        let mut motion = GalleryMotion::default();
        motion.observe(300.0, 700.0, 1.0);
        assert_eq!(motion.direction, GalleryDirection::Initial);
        motion.observe(400.0, 700.0, 1.01);
        assert_eq!(motion.direction, GalleryDirection::Down);
        motion.observe(399.75, 700.0, 1.02);
        assert_eq!(motion.direction, GalleryDirection::Up);
        motion.observe(399.75, 700.0, 2.0);
        assert_eq!(motion.direction, GalleryDirection::Up);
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
        let jobs = queue.start_visible(&visible, false, &mut false, GalleryDirection::Initial);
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
            .start_visible(&visible, false, &mut false, GalleryDirection::Initial)
            .pop()
            .unwrap();
        loader.invalidate(&image.path);
        loader.queue.requests.push(request(image, None));
        let new = loader
            .queue
            .start_visible(&visible, false, &mut false, GalleryDirection::Initial)
            .pop()
            .unwrap();
        assert!(!loader.queue.finish(&old));
        assert!(loader.queue.finish(&new));
    }

    #[test]
    fn fast_scroll_has_a_bounded_settle_time_and_sizes_follow_display_pixels() {
        let mut motion = GalleryMotion::default();
        motion.observe(0.0, 700.0, 1.0);
        motion.observe(16.0, 700.0, 1.01);
        assert!(motion.settling_for(1.01).is_none());
        motion.observe(1_000.0, 700.0, 1.02);
        motion.observe(1_030.0, 700.0, 1.10);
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
                    stamp: None,
                    offline: false,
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

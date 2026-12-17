//! The NVMe reader never queues original-file I/O. Only visible misses may
//! graduate to the per-device queue; prefetch never opens the archive disk.
use super::*;
use crate::app::preview_store::{self, Stamp};

const READERS: usize = 8;
const WINDOW: usize = 40;
const CHECKS: usize = 4;
type Ticket = Arc<AtomicBool>;

enum Event {
    Read(PreviewKey, Ticket, u32, Option<(egui::ColorImage, Stamp)>),
    Checked(PreviewKey, Ticket, egui::TextureId, Option<bool>),
}

pub(super) struct FastLane {
    reading: HashMap<PreviewKey, Ticket>,
    checking: HashMap<PreviewKey, Ticket>,
    misses: HashSet<PreviewKey>,
    ahead: HashSet<PreviewKey>,
    tx: mpsc::Sender<Event>,
    rx: mpsc::Receiver<Event>,
}

impl Default for FastLane {
    fn default() -> Self {
        let (tx, rx) = mpsc::channel();
        Self {
            reading: HashMap::new(),
            checking: HashMap::new(),
            misses: HashSet::new(),
            ahead: HashSet::new(),
            tx,
            rx,
        }
    }
}

impl FastLane {
    pub(super) fn in_flight(&self) -> usize {
        self.reading.len() + self.checking.len()
    }
    pub(super) fn invalidate(&mut self, matches: impl Fn(&PreviewKey) -> bool) {
        for (key, ticket) in self.reading.iter().chain(&self.checking) {
            if matches(key) {
                ticket.store(true, Ordering::Relaxed);
            }
        }
        self.misses.retain(|key| !matches(key));
        self.ahead.retain(|key| !matches(key));
    }

    fn read(&mut self, key: PreviewKey, size: ThumbnailSize, ctx: &egui::Context) {
        static POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
        let ticket = Arc::new(AtomicBool::new(false));
        self.reading.insert(key.clone(), ticket.clone());
        let tx = self.tx.clone();
        let ctx = ctx.clone();
        spawn_on_pool(&POOL, READERS, "iris-nvme", move || {
            let image = (!ticket.load(Ordering::Relaxed))
                .then(|| preview_store::cached(&key.path, key.moment_ms))
                .flatten()
                .filter(|_| !ticket.load(Ordering::Relaxed))
                .map(|(image, stamp)| (to_thumbnail(image, size), stamp));
            if tx.send(Event::Read(key, ticket, size.width, image)).is_ok() {
                ctx.request_repaint();
            }
        });
    }

    fn check(&mut self, key: PreviewKey, id: egui::TextureId, stamp: Stamp, ctx: &egui::Context) {
        static CHECK_POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
        let ticket = Arc::new(AtomicBool::new(false));
        self.checking.insert(key.clone(), ticket.clone());
        let tx = self.tx.clone();
        let ctx = ctx.clone();
        spawn_on_pool(&CHECK_POOL, 2, "iris-validate", move || {
            let offline = if ticket.load(Ordering::Relaxed) {
                None
            } else {
                stamp.offline(&key.path)
            };
            if tx.send(Event::Checked(key, ticket, id, offline)).is_ok() {
                ctx.request_repaint();
            }
        });
    }
}

impl ThumbnailLoader {
    pub(super) fn accept_cached(&mut self, ctx: &egui::Context) {
        self.fast.ahead.clear();
        while let Ok(event) = self.fast.rx.try_recv() {
            match event {
                Event::Read(key, ticket, width, image) => {
                    self.fast.reading.remove(&key);
                    if ticket.load(Ordering::Relaxed) {
                        continue;
                    }
                    if let Some((image, stamp)) = image {
                        self.install(ctx, key, width, image, false, Some(stamp));
                    } else {
                        self.fast.misses.insert(key);
                    }
                }
                Event::Checked(key, ticket, id, status) => {
                    self.fast.checking.remove(&key);
                    if ticket.load(Ordering::Relaxed) {
                        continue;
                    }
                    if let Some(texture) = self.textures.get_mut(&key)
                        && texture.texture.id() == id
                    {
                        if let Some(offline) = status {
                            texture.offline = offline;
                            texture.stamp = None;
                        } else {
                            let old = self.textures.remove(&key).unwrap();
                            self.pixels -= old.texture.size()[0] * old.texture.size()[1];
                            self.fast.misses.insert(key);
                        }
                    }
                }
            }
        }
    }
    pub(super) fn dispatch_cached(&mut self, ctx: &egui::Context) {
        let fast = &mut self.fast;
        let wanted = |key: &PreviewKey| self.visible.contains(key) || fast.ahead.contains(key);
        for (key, ticket) in &fast.reading {
            if !wanted(key) {
                ticket.store(true, Ordering::Relaxed);
            }
        }
        fast.misses.retain(|k| wanted(k));
        // Checking original stamps is intentionally lower priority than first paint.
        // Do not stat prefetched paths or let a slow mount build a validation backlog.
        for key in &self.visible {
            if fast.checking.len() >= CHECKS {
                break;
            }
            if let Some(t) = self.textures.get(key)
                && let Some(stamp) = t.stamp
                && !fast.checking.contains_key(key)
            {
                fast.check(key.clone(), t.texture.id(), stamp, ctx);
            }
        }
        // Visible requests are submitted by tile() before the lookahead rows.
        self.queue.requests.retain(|req| {
            let key = &req.key;
            let visible = self.visible.contains(key);
            if self.queue.active.contains_key(key)
                || self.textures.contains_key(key)
                || fast.misses.contains(key)
            {
                return visible;
            }
            if fast.reading.len() < WINDOW && !fast.reading.contains_key(key) {
                let size = if req.size.width > 384 {
                    thumbnail_size(egui::vec2(260., 320.), key.style)
                } else {
                    req.size
                };
                fast.read(key.clone(), size, ctx);
            }
            false
        });
    }

    pub(crate) fn moving_up(&self) -> bool {
        self.motion.direction == GalleryDirection::Up
    }

    pub(crate) fn prefetch(
        &mut self,
        path: &Path,
        timestamp: f32,
        points: egui::Vec2,
        ctx: &egui::Context,
    ) {
        let key = preview_key(path, timestamp, ThumbnailStyle::Gallery);
        if self.visible.contains(&key)
            || self.textures.contains_key(&key)
            || self.failures.contains_key(&key)
            || !self.fast.ahead.insert(key.clone())
        {
            return;
        }
        self.queue.requests.push(PreviewRequest {
            key,
            size: thumbnail_size(points * ctx.pixels_per_point(), ThumbnailStyle::Gallery),
            indexed_video: None,
            gallery_row: 0,
            bytes: None,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(loader: &mut ThumbnailLoader, ctx: &egui::Context, path: &Path) {
        loader.tile(
            path,
            None,
            0.,
            egui::vec2(130., 160.),
            ThumbnailPlacement::Gallery {
                row: 0,
                bytes: None,
            },
            ctx,
        );
    }

    fn wait_for(
        loader: &mut ThumbnailLoader,
        ctx: &egui::Context,
        done: impl Fn(&ThumbnailLoader) -> bool,
    ) {
        let start = Instant::now();
        loop {
            loader.begin_frame(ctx);
            if done(loader) {
                return;
            }
            assert!(
                start.elapsed() < Duration::from_secs(10),
                "preview worker stalled"
            );
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    #[test]
    #[ignore = "requires IRIS_THUMBNAIL_DB pointing at a populated preview store"]
    fn measure_cache_only_tiles() {
        let path = std::env::var_os("IRIS_THUMBNAIL_DB").unwrap();
        let db = rusqlite::Connection::open_with_flags(
            Path::new(&path),
            rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY,
        )
        .unwrap();
        let paths: Vec<PathBuf> = db
            .prepare(
                "SELECT f.path FROM files f JOIN previews v ON v.sha=f.sha
            WHERE NOT EXISTS (SELECT 1 FROM pairs p WHERE p.preview=f.path)
            ORDER BY random() LIMIT 300",
            )
            .unwrap()
            .query_map([], |r| r.get::<_, String>(0).map(PathBuf::from))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(paths.len(), 300);
        let ctx = egui::Context::default();
        let mut loader = ThumbnailLoader::default();
        let start = Instant::now();
        for batch in paths.chunks(WINDOW) {
            for path in batch {
                loader.prefetch(path, 0., egui::vec2(130., 160.), &ctx);
            }
            loader.dispatch_cached(&ctx);
            wait_for(&mut loader, &ctx, |l| l.fast.reading.is_empty());
        }
        println!(
            "NVMe reads, decodes and egui texture submissions: {} in {:?}",
            loader.textures.len(),
            start.elapsed()
        );
        assert_eq!(loader.textures.len(), paths.len());
        assert_eq!(loader.in_flight(), 0);
    }

    #[test]
    fn cached_gallery_and_disk_fallback() {
        // The workers keep thread-local SQLite connections. Isolate them from
        // both the user's database and parallel tests.
        let dir = std::env::temp_dir().join(format!("iris-fast-{}", std::process::id()));
        if std::env::var_os("IRIS_FAST_TEST_CHILD").is_none() {
            let child = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "app::thumbnails::fast::tests::cached_gallery_and_disk_fallback",
                    "--nocapture",
                ])
                .env("IRIS_FAST_TEST_CHILD", "1")
                .env("IRIS_THUMBNAIL_DB", dir.join("cache.db"))
                .env("IRIS_THUMBNAIL_ARCHIVE", dir.join("archive.db"))
                .output()
                .unwrap();
            assert!(
                child.status.success()
                    && String::from_utf8_lossy(&child.stdout).contains("1 passed"),
                "{}",
                String::from_utf8_lossy(&child.stderr)
            );
            return;
        }
        // Use a private fixture directory in the child, even for a missing cache.
        let db_path = PathBuf::from(std::env::var_os("IRIS_THUMBNAIL_DB").unwrap());
        let dir = db_path.parent().unwrap();
        std::fs::create_dir(dir).unwrap();
        let path = dir.join("photo.png");
        let img = image::DynamicImage::new_rgb8(200, 100);
        img.save(&path).unwrap();
        let ctx = egui::Context::default();
        let diag = DiagnosticState::default();
        let mut loader = ThumbnailLoader::default();
        let key = preview_key(&path, 0., ThumbnailStyle::Gallery);
        request(&mut loader, &ctx, &path);
        loader.load_visible(&ctx, &diag);
        wait_for(&mut loader, &ctx, |l| l.fast.misses.contains(&key));
        request(&mut loader, &ctx, &path);
        loader.load_visible(&ctx, &diag);
        wait_for(&mut loader, &ctx, |l| l.textures.contains_key(&key));
        assert!(loader.textures[&key].stamp.is_none());
        assert!(!loader.offline(&path, 0.));
        loader.clear();

        let db = rusqlite::Connection::open(&db_path).unwrap();
        db.execute_batch(
            "PRAGMA application_id=0x49525056;PRAGMA user_version=1;
            CREATE TABLE files(path TEXT PRIMARY KEY,sha,size,mtime,ctime);
            CREATE TABLE previews(sha TEXT PRIMARY KEY,blob,origin);
            CREATE TABLE blobs(hash TEXT PRIMARY KEY,data);
            CREATE TABLE failures(sha);",
        )
        .unwrap();
        let ns = |t: std::time::SystemTime| {
            t.duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos() as i64
        };
        let meta = path.metadata().unwrap();
        #[cfg(unix)]
        let change = {
            use std::os::unix::fs::MetadataExt;
            meta.ctime() * 1_000_000_000 + meta.ctime_nsec()
        };
        #[cfg(not(unix))]
        let change = 0;
        db.execute(
            "INSERT INTO files VALUES(?,'test',?,?,?)",
            rusqlite::params![
                path.to_str().unwrap(),
                meta.len(),
                ns(meta.modified().unwrap()),
                change
            ],
        )
        .unwrap();
        preview_store::put(&path, 0, &img);
        let points = egui::vec2(130., 160.);
        loader.prefetch(&path, 0., points, &ctx);
        loader.load_visible(&ctx, &diag);
        wait_for(&mut loader, &ctx, |l| l.textures.contains_key(&key));
        assert!(loader.textures[&key].stamp.is_some());
        assert_eq!(loader.queue.image_jobs, 0);

        image::DynamicImage::new_rgb8(412, 210).save(&path).unwrap();
        request(&mut loader, &ctx, &path);
        loader.load_visible(&ctx, &diag);
        wait_for(&mut loader, &ctx, |l| l.fast.misses.contains(&key));
        assert!(!loader.textures.contains_key(&key));
        request(&mut loader, &ctx, &path);
        loader.load_visible(&ctx, &diag);
        wait_for(&mut loader, &ctx, |l| l.textures.contains_key(&key));
        assert!(loader.textures[&key].stamp.is_none());

        loader.clear();
        loader.observe_gallery_scroll(0., 700., 0.);
        loader.observe_gallery_scroll(900., 700., 0.01);
        for i in 0..60 {
            request(&mut loader, &ctx, &dir.join(format!("tile-{i}.png")));
        }
        loader.load_visible(&ctx, &diag);
        assert_eq!(loader.fast.reading.len(), WINDOW);
        assert_eq!(loader.queue.image_jobs, 0);
        loader.clear();
        wait_for(&mut loader, &ctx, |l| l.fast.reading.is_empty());
        assert!(loader.textures.is_empty());
        drop(db);
        std::fs::remove_file(path).unwrap();
        std::fs::remove_file(&db_path).unwrap();
        std::fs::remove_dir(dir).unwrap();
    }
}

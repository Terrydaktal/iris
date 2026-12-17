use super::*;

impl ImageViewer {
    pub(crate) fn open_video_in_mpv(&mut self, path: &Path, start_seconds: Option<f32>) {
        if let Err(error) = self.desktop.open_video(path, start_seconds) {
            self.semantic_status = error;
        }
    }

    fn mapped_db_filename(&self, path: &Path) -> Option<String> {
        let roots = get_db_roots();
        let path_norm = path.to_string_lossy().replace('\\', "/");

        // Fast path 0: already a DB-style relative path such as:
        //   <collection_id>/...
        // This must resolve directly to collection roots.
        let trimmed = path_norm.trim_start_matches("./").trim_start_matches('/');
        if let Some((collection, rel)) = trimmed.split_once('/') {
            if !rel.is_empty() && roots.contains_key(collection) {
                return Some(format!("{}/{}", collection, rel.trim_start_matches('/')));
            }
        }

        // Match only an actual collection-root prefix. A shared leaf folder name is
        // not enough to identify a collection and can silently map the wrong file.
        for (col_id, root_path) in &roots {
            if let Ok(rel) = path.strip_prefix(root_path) {
                let rel_str = rel.to_string_lossy().replace('\\', "/");
                return Some(format!("{}/{}", col_id, rel_str.trim_start_matches('/')));
            }
        }

        // Handle equivalent textual prefixes with different separator styles.
        let path_str = path.to_string_lossy().replace('\\', "/");
        for (col_id, root_path) in &roots {
            let root_str = root_path.to_string_lossy().replace('\\', "/");
            if path_str == root_str || path_str.starts_with(&format!("{root_str}/")) {
                let rel = &path_str[root_str.len()..];
                return Some(format!("{}/{}", col_id, rel.trim_start_matches('/')));
            }
        }

        None
    }

    pub(crate) fn get_db_filename_from_path(&self, path: &Path) -> Option<String> {
        if let Some(name) = self.mapped_db_filename(path) {
            return Some(name);
        }
        // Tertiary: basename lookup in loaded index.
        // Only use this for non-existing/virtual paths (e.g. synthesized preview references).
        // For real existing full paths outside mapped roots, basename matching is too ambiguous.
        if !path.exists() {
            if let Some(indices) = &self.db_indices {
                if let Some(fname) = path.file_name() {
                    let base = fname.to_string_lossy().to_lowercase();
                    if let Some(resolved) = indices.basename_to_db_filename.get(&base) {
                        if resolved.len() == 1 {
                            return resolved.first().cloned();
                        }
                    }
                }
            }
        }
        None
    }

    pub(crate) fn gallery_db_filename(&self, path: &Path) -> Option<String> {
        self.db_filename_by_path
            .get(path)
            .cloned()
            .or_else(|| self.db_filename_cache.borrow().get(path).cloned())
            .or_else(|| {
                let name = self.mapped_db_filename(path)?;
                self.db_filename_cache
                    .borrow_mut()
                    .insert(path.to_path_buf(), name.clone());
                Some(name)
            })
    }

    /// Look up the database filename for a given filesystem path.
    /// Checks the cached `db_filename_by_path` map first (populated from AI search results),
    /// then falls back to the path-prefix heuristic in `get_db_filename_from_path`.
    pub(crate) fn resolve_db_filename(&self, path: &Path) -> Option<String> {
        // Fast path 1: exact match from AI search results (handles video stills, etc.)
        if let Some(name) = self.db_filename_by_path.get(path) {
            return Some(name.clone());
        }
        if let Some(name) = db_filename_from_video_still_path(path) {
            return Some(name);
        }
        // Fast path 2: Check the cache to avoid synchronous disk canonicalization and linear scans
        if let Some(cached) = self.db_filename_cache.borrow().get(path) {
            return Some(cached.clone());
        }
        // Fallback: derive from filesystem path vs collection roots
        let resolved = self.get_db_filename_from_path(path);
        // Do not cache misses: collection roots can be discovered asynchronously.
        if let Some(name) = &resolved {
            self.db_filename_cache
                .borrow_mut()
                .insert(path.to_path_buf(), name.clone());
        }
        resolved
    }

    pub(crate) fn resolve_actual_path(&self, path: &Path) -> PathBuf {
        if let Some(db_name) = self.resolve_db_filename(path) {
            let roots = get_db_roots();
            if let Ok(src_path) = resolve_source_path(&roots, &db_name) {
                return src_path;
            }
        }
        path.to_path_buf()
    }

    pub(crate) fn get_thumbnail_path(&self, path: &Path) -> PathBuf {
        if is_video_path(path) {
            // Check cache first to avoid synchronous disk I/O on UI thread
            if let Some(cached) = self.video_still_cache.borrow().get(path) {
                return cached.clone();
            }

            if self
                .missing_video_stills
                .borrow()
                .get(path)
                .is_some_and(|until| Instant::now() < *until)
            {
                return path.to_path_buf();
            }
            if let Some(file_name) = self.resolve_db_filename(path) {
                let db_dir_buf = get_db_dir();
                let db_dir = db_dir_buf.as_path();
                let db_roots = get_db_roots();
                if let Some((collection, rel)) = file_name.split_once('/') {
                    if let Some(root) = db_roots.get(collection) {
                        let rel_path = Path::new(rel);
                        if let Ok(Some(still)) = resolve_video_still(root, db_dir, rel_path, 0.0) {
                            self.video_still_cache
                                .borrow_mut()
                                .insert(path.to_path_buf(), still.clone());
                            return still;
                        }
                    }
                }
            }
            let mut misses = self.missing_video_stills.borrow_mut();
            if misses.len() >= 1024 {
                misses.retain(|_, until| Instant::now() < *until);
            }
            if misses.len() < 1024 {
                misses.insert(path.to_path_buf(), Instant::now() + Duration::from_secs(10));
            }
        }
        path.to_path_buf()
    }

    pub(crate) fn comparison_display_path(&self, path: &Path) -> PathBuf {
        self.comparison_aligned_paths
            .get(path)
            .filter(|aligned| aligned.is_file())
            .cloned()
            .unwrap_or_else(|| self.get_thumbnail_path(path))
    }

    pub(crate) fn video_source_path_for_tile(
        &self,
        path: &Path,
        db_filename: Option<&str>,
    ) -> PathBuf {
        if let Some(db_name) = db_filename {
            let roots = get_db_roots();
            if let Ok(source) = resolve_source_path(&roots, db_name) {
                return source;
            }
        }
        path.to_path_buf()
    }

    pub(crate) fn cached_video_metadata(&self, path: &Path) -> Option<VideoMetadata> {
        if let Some(metadata) = self.video_duration_cache.borrow().get(path) {
            return *metadata;
        }
        self.video_duration_requests
            .borrow_mut()
            .push(path.to_path_buf());
        None
    }

    pub(crate) fn load_visible_video_metadata(
        &mut self,
        ctx: &egui::Context,
        thumbnails_pending: bool,
    ) {
        use std::sync::atomic::{AtomicBool, Ordering};

        let requests = self.video_duration_requests.get_mut();
        if let Some((path, cancelled)) = &self.video_duration_loading {
            if thumbnails_pending || !requests.contains(path) {
                cancelled.store(true, Ordering::Relaxed);
            }
            requests.clear();
            return;
        }
        // Only once the visible tiles are ready; an unrelated ffprobe must not hold up a jump.
        let path = (!thumbnails_pending)
            .then(|| requests.first().cloned())
            .flatten();
        requests.clear();
        let Some(path) = path else { return };
        let cancelled = Arc::new(AtomicBool::new(false));
        self.video_duration_loading = Some((path.clone(), Arc::clone(&cancelled)));
        let tx = self.video_duration_tx.clone();
        let ctx = ctx.clone();
        let diagnostics = self.diagnostics.clone();
        crate::app::thumbnails::spawn_preview_io(&path.clone(), move || {
            let task = diagnostics.task_guard("video_metadata_probe");
            let metadata = if cancelled.load(Ordering::Relaxed) {
                None
            } else {
                load_video_metadata(&path, Some(&cancelled))
            };
            task.complete();
            if tx.send((path, metadata)).is_ok() {
                ctx.request_repaint();
            }
        });
    }

    pub(crate) fn get_duplicate_media_info(
        &self,
        path: &Path,
        file_name: &str,
        is_video: bool,
    ) -> String {
        let probed = self.resolution_size_cache.borrow();
        let info = if let Some(cached) = probed.get(path) {
            cached.clone()
        } else {
            let indexed = (!self.viewer_texture_revisions.contains_key(path))
                .then_some(())
                .and_then(|_| self.db_indices.as_ref())
                .and_then(|index| {
                    let info = index.media_info.get(file_name)?;
                    let mtime = index.source_mtime_by_file.get(file_name)?;
                    let updated =
                        chrono::DateTime::from_timestamp(*mtime, 0)?.with_timezone(&chrono::Local);
                    let text = super::super::formatting::format_size_and_modified(
                        Some(info.bytes),
                        Some(updated),
                    );
                    if is_video {
                        Some(text)
                    } else {
                        info.dimensions.map(|(w, h)| format!("{w}x{h} | {text}"))
                    }
                });
            indexed.unwrap_or_else(|| {
                self.sidebar_info_requests
                    .borrow_mut()
                    .push((path.to_path_buf(), is_video));
                "Loading file info...".to_string()
            })
        };

        if !is_video {
            return info;
        }
        let metadata = self.cached_video_metadata(path);
        let duration = metadata
            .and_then(|metadata| metadata.duration_sec)
            .map(format_video_duration)
            .unwrap_or_else(|| "n/a".to_string());
        let resolution = metadata
            .and_then(|metadata| metadata.width.zip(metadata.height))
            .map(|(w, h)| format!("{w}x{h}"))
            .unwrap_or_else(|| "n/a".to_string());
        format!("{duration} | {resolution} | {info}")
    }

    pub(crate) fn load_visible_sidebar_info(
        &mut self,
        ctx: &egui::Context,
        thumbnails_pending: bool,
    ) {
        if let Some(rx) = self.sidebar_info_rx.take() {
            match rx.try_recv() {
                Ok((path, text)) => {
                    self.resolution_size_cache.get_mut().insert(path, text);
                    ctx.request_repaint();
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => self.sidebar_info_rx = Some(rx),
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {}
            }
        }
        let requests = self.sidebar_info_requests.get_mut();
        let request = if thumbnails_pending || self.sidebar_info_rx.is_some() {
            None
        } else {
            let done = self.resolution_size_cache.get_mut();
            requests
                .iter()
                .find(|(path, _)| !done.contains_key(path))
                .cloned()
        };
        requests.clear();
        let Some((path, is_video)) = request else {
            return;
        };
        let (tx, rx) = std::sync::mpsc::channel();
        self.sidebar_info_rx = Some(rx);
        let ctx = ctx.clone();
        super::super::thumbnails::spawn_preview_io(&path.clone(), move || {
            let text = if is_video {
                file_size_and_modified(&path)
            } else {
                file_resolution_and_size(&path)
            };
            if tx.send((path, text)).is_ok() {
                ctx.request_repaint();
            }
        });
    }

    pub(crate) fn draw_thumbnail_async(
        &mut self,
        ui: &mut egui::Ui,
        path: &Path,
        file_name: Option<&str>,
        side_thumb: f32,
    ) {
        let points = egui::Vec2::splat(side_thumb);
        let (rect, _) = ui.allocate_exact_size(points, egui::Sense::hover());
        if !ui.is_rect_visible(rect) {
            return;
        }
        match self.thumbnail_loader.tile(
            path,
            file_name,
            0.0,
            points,
            ThumbnailPlacement::Sidebar,
            ui.ctx(),
        ) {
            PreviewTile::Ready(texture) => {
                let aspect = texture.size_vec2();
                let size = aspect * (side_thumb / aspect.max_elem());
                ui.painter().image(
                    texture.id(),
                    egui::Rect::from_center_size(rect.center(), size),
                    egui::Rect::from_min_max(egui::Pos2::ZERO, egui::pos2(1.0, 1.0)),
                    egui::Color32::WHITE,
                );
            }
            state => {
                ui.painter()
                    .rect_filled(rect, 4.0, egui::Color32::from_gray(40));
                let text = match state {
                    _ if side_thumb <= 24.0 => "...",
                    PreviewTile::Failed if is_video_path(path) => "Video",
                    PreviewTile::Failed => "Error",
                    _ => "Loading",
                };
                ui.painter().text(
                    rect.center(),
                    egui::Align2::CENTER_CENTER,
                    text,
                    egui::FontId::proportional(10.0),
                    egui::Color32::GRAY,
                );
            }
        }
    }

    pub(crate) fn grouped_master_for(&self, file_name: &str, is_video: bool) -> String {
        if is_video {
            return file_name.to_string();
        }
        if let Some(indices) = &self.db_indices {
            indices
                .sift_root_by_file
                .get(file_name)
                .cloned()
                .unwrap_or_else(|| file_name.to_string())
        } else {
            file_name.to_string()
        }
    }
}

use super::*;

fn db_filename_for_search(
    path: &Path,
    roots: &HashMap<String, PathBuf>,
    basename_map: &HashMap<String, Vec<String>>,
) -> Option<String> {
    let path_norm = path.to_string_lossy().replace('\\', "/");
    let trimmed = path_norm.trim_start_matches("./").trim_start_matches('/');
    if let Some((collection, rel)) = trimmed.split_once('/') {
        if !rel.is_empty() && roots.contains_key(collection) {
            return Some(format!("{collection}/{}", rel.trim_start_matches('/')));
        }
    }
    for (collection, root) in roots {
        if let Ok(rel) = path.strip_prefix(root) {
            return Some(format!(
                "{collection}/{}",
                rel.to_string_lossy()
                    .replace('\\', "/")
                    .trim_start_matches('/')
            ));
        }
        let root_norm = root.to_string_lossy().replace('\\', "/");
        if path_norm == root_norm || path_norm.starts_with(&format!("{root_norm}/")) {
            return Some(format!(
                "{collection}/{}",
                path_norm[root_norm.len()..].trim_start_matches('/')
            ));
        }
    }
    if !path.exists() {
        let basename = path.file_name()?.to_string_lossy().to_lowercase();
        let matches = basename_map.get(&basename)?;
        if matches.len() == 1 {
            return matches.first().cloned();
        }
    }
    None
}

pub(crate) fn prepare_search_rows(
    mut rows: Vec<SearchResult>,
    sift: Option<&HashMap<String, String>>,
    source: Option<&SearchResult>,
) -> Vec<SearchResult> {
    if let Some(source) = source {
        rows.retain(|row| row.file_name != source.file_name);
    }
    if let Some(sift) = sift {
        rows = crate::app::search::collapse_sift_grouped_results(rows, sift);
    }

    let roots = get_db_roots();
    for row in &mut rows {
        row.media_path = resolve_source_path(&roots, &row.file_name).ok();
    }
    let pairs = crate::app::preview_store::paired();
    rows.retain(|row| {
        !row.media_path.as_ref().is_some_and(|path| {
            pairs.get(path).is_some_and(|pair| pair.hides(path))
        })
    });
    if let Some(path) = source.and_then(|source| source.media_path.as_ref()) {
        rows.retain(|row| row.media_path.as_ref() != Some(path));
    }
    sort_semantic_results_by_order(&mut rows, SemanticResultOrder::BestMatch, None);
    rows
}

pub(super) fn encode_clip_text(
    encoder: &Mutex<Option<ClipTextEncoder>>,
    query: &str,
    cancelled: impl FnOnce() -> bool,
) -> Result<Vec<f32>> {
    let mut encoder = encoder
        .lock()
        .map_err(|_| anyhow!("CLIP encoder unavailable"))?;
    if cancelled() {
        bail!("Search superseded");
    }
    if encoder.is_none() {
        let models = resolve_media_indexer_dir().join("models/clip-text");
        *encoder = Some(ClipTextEncoder::new(
            &models.join("clip_text.onnx"),
            &models.join("tokenizer.json"),
            64,
        )?);
    }
    encoder.as_mut().unwrap().embed(query)
}

impl ImageViewer {
    pub(crate) fn replace_semantic_results(&mut self, rows: impl Into<Arc<Vec<SearchResult>>>) {
        self.semantic_results = rows.into();
        self.semantic_results_revision = self.semantic_results_revision.wrapping_add(1);
        self.semantic_gallery_cache_key = None;
    }

    pub(crate) fn clear_semantic_results(&mut self) {
        self.semantic_results = Arc::default();
        self.semantic_results_revision = self.semantic_results_revision.wrapping_add(1);
        self.semantic_gallery_cache_key = None;
    }

    pub(crate) fn take_semantic_results(&mut self) -> Arc<Vec<SearchResult>> {
        let rows = std::mem::take(&mut self.semantic_results);
        self.semantic_results_revision = self.semantic_results_revision.wrapping_add(1);
        self.semantic_gallery_cache_key = None;
        rows
    }

    pub(crate) fn cancel_semantic_date_sort(&mut self) {
        let generation = self.semantic_date_sort_generation.wrapping_add(1);
        self.semantic_date_sort_generation = generation;
        self.semantic_date_sort_token
            .store(generation, std::sync::atomic::Ordering::Release);
        self.semantic_date_sort_rx = None;
    }

    pub(crate) fn invalidate_background_searches(&mut self) {
        self.gallery_scroll_to_top = false;
        self.advanced_clip.cancel();
        self.semantic_search_generation = self.semantic_search_generation.wrapping_add(1);
        self.search_token.store(
            self.semantic_search_generation,
            std::sync::atomic::Ordering::Release,
        );
        self.semantic_search_rx = None;
        self.cancel_semantic_date_sort();
        self.filename_search_generation = self.filename_search_generation.wrapping_add(1);
        self.filename_search_token.store(
            self.filename_search_generation,
            std::sync::atomic::Ordering::Release,
        );
        self.filename_search_rx = None;
        self.pending_similarity_source = None;
        self.pending_similarity_label = None;
    }

    pub(crate) fn apply_semantic_result_order(
        &mut self,
        rows: Arc<Vec<SearchResult>>,
        mode: SearchMode,
        status: String,
        pinned: bool,
        ctx: &egui::Context,
    ) {
        self.cancel_semantic_date_sort();
        let Some(indices) = self.db_indices.as_ref() else {
            return;
        };
        let duplicate_date_index = indices.duplicate_date_index();
        let db_roots = get_db_roots();
        let order = self.semantic_result_order;
        let generation = self.semantic_date_sort_generation;
        let generation_token = Arc::clone(&self.semantic_date_sort_token);
        let (tx, rx) = std::sync::mpsc::channel();
        self.semantic_date_sort_rx = Some(rx);
        self.semantic_status = format!("{status} Reordering {} results...", rows.len());
        let ctx_clone = ctx.clone();
        let diagnostics = self.diagnostics.clone();
        std::thread::spawn(move || {
            let task = diagnostics.task_guard("semantic_result_order");
            let started = Instant::now();
            let dates = if order == SemanticResultOrder::BestMatch {
                None
            } else {
                let Some(dates) = oldest_duplicate_timestamps(
                    &rows,
                    &duplicate_date_index,
                    &db_roots,
                    &generation_token,
                    generation,
                ) else {
                    return;
                };
                Some(dates)
            };
            let mut permutation = (0..rows.len()).collect::<Vec<_>>();
            let start = usize::from(pinned && !permutation.is_empty());
            permutation[start..].sort_unstable_by(|&a, &b| {
                crate::app::search::compare_semantic_rows(&rows[a], &rows[b], order, dates.as_ref())
            });
            if generation_token.load(std::sync::atomic::Ordering::Acquire) != generation {
                return;
            }
            let rows = permutation
                .into_iter()
                .enumerate()
                .map(|(i, position)| {
                    let mut row = rows[position].clone();
                    row.rank = i + 1;
                    row
                })
                .collect();
            let _ = tx.send(SemanticDateSortWorkerResult {
                generation,
                order,
                mode,
                rows,
                status,
                took_ms: started.elapsed().as_millis(),
            });
            ctx_clone.request_repaint();
            task.complete();
        });
    }

    pub(crate) fn run_semantic_search_mode(&mut self, mode: SearchMode, ctx: &egui::Context) {
        if mode == SearchMode::Clip && self.run_pending_advanced_clip(ctx) {
            return;
        }
        match mode {
            SearchMode::Filename => {}
            SearchMode::Clip => self.search_clip_now(ctx),
            SearchMode::Ocr | SearchMode::SemanticOcr => self.search_ocr_now(mode, ctx),
        }
    }

    pub(crate) fn current_search_snapshot(&self) -> SearchSnapshot {
        SearchSnapshot {
            advanced_clip: self.advanced_clip.inputs.clone(),
            gallery_scan_generation: self.gallery_scan_generation,
            semantic_query: self.semantic_query.clone(),
            applied_filename_query: self.applied_filename_query.clone(),
            filename_search_results: self.filename_search_results.clone(),
            semantic_folder: self.semantic_folder.clone(),
            semantic_match_threshold: self.semantic_match_threshold,
            semantic_video_only: self.semantic_video_only,
            semantic_result_order: self.semantic_result_order,
            semantic_mode: self.semantic_mode,
            semantic_results: self.semantic_results.clone(),
            semantic_results_mode: self.semantic_results_mode,
            semantic_status: self.semantic_status.clone(),
        }
    }

    pub(crate) fn same_search_snapshot(left: &SearchSnapshot, right: &SearchSnapshot) -> bool {
        left.semantic_query == right.semantic_query
            && left.advanced_clip == right.advanced_clip
            && left.gallery_scan_generation == right.gallery_scan_generation
            && left.applied_filename_query == right.applied_filename_query
            && left.filename_search_results == right.filename_search_results
            && left.semantic_folder == right.semantic_folder
            && left.semantic_match_threshold.to_bits() == right.semantic_match_threshold.to_bits()
            && left.semantic_video_only == right.semantic_video_only
            && left.semantic_result_order == right.semantic_result_order
            && left.semantic_mode == right.semantic_mode
            && left.semantic_results_mode == right.semantic_results_mode
            && (Arc::ptr_eq(&left.semantic_results, &right.semantic_results)
                || left.semantic_results.len() == right.semantic_results.len()
                    && left
                        .semantic_results
                        .iter()
                        .zip(right.semantic_results.iter())
                        .all(|(left, right)| {
                            left.file_name == right.file_name
                                && left.is_video == right.is_video
                                && left.timestamp_sec.to_bits() == right.timestamp_sec.to_bits()
                                && left.media_path == right.media_path
                        }))
    }

    pub(crate) fn push_search_history(&mut self) {
        let snapshot = self.current_search_snapshot();
        self.search_forward_history.clear();
        // A new search starts a new navigation branch, so an image from the old
        // gallery branch must not be restored by a later forward click.
        self.gallery_image_forward = None;
        if self
            .search_history
            .last()
            .is_some_and(|last| Self::same_search_snapshot(last, &snapshot))
        {
            return;
        }

        self.search_history.push(snapshot);
        const MAX_SEARCH_HISTORY: usize = 20;
        if self.search_history.len() > MAX_SEARCH_HISTORY {
            self.search_history.remove(0);
        }
    }

    pub(crate) fn remember_gallery_image(&mut self) {
        if self.images.is_empty() || self.current_index >= self.images.len() {
            self.gallery_image_forward = None;
            return;
        }

        self.gallery_image_forward = Some(GalleryImageSnapshot {
            images: self.images.clone(),
            current_index: self.current_index,
            navigation_indices: self.gallery_navigation_indices.clone(),
            navigation_paths: self.gallery_navigation_paths.clone(),
            navigation_semantic: self.gallery_navigation_semantic.clone(),
            navigation_position: self.gallery_navigation_position,
        });
    }

    pub(crate) fn restore_gallery_image(&mut self, ctx: &egui::Context) -> bool {
        let Some(snapshot) = self.gallery_image_forward.clone() else {
            return false;
        };

        self.images = snapshot.images;
        self.current_index = snapshot
            .current_index
            .min(self.images.len().saturating_sub(1));
        self.gallery_navigation_indices = snapshot.navigation_indices;
        self.gallery_navigation_paths = snapshot.navigation_paths;
        self.gallery_navigation_semantic = snapshot.navigation_semantic;
        self.gallery_navigation_position = snapshot.navigation_position;
        self.show_grid = false;
        self.back_target_is_gallery = true;
        self.zoom = 1.0;
        self.offset = egui::Vec2::ZERO;
        self.update_current_file_info();
        self.update_side_panel_metadata_if_needed();
        ctx.request_repaint();
        true
    }

    pub(crate) fn apply_search_snapshot(&mut self, snapshot: SearchSnapshot, ctx: &egui::Context) {
        self.invalidate_background_searches();
        self.advanced_clip.inputs = snapshot.advanced_clip;
        let stale_filenames = snapshot.gallery_scan_generation != self.gallery_scan_generation;
        self.semantic_query = snapshot.semantic_query;
        self.applied_filename_query = snapshot.applied_filename_query;
        self.filename_search_results = if stale_filenames {
            None
        } else {
            snapshot.filename_search_results
        };
        self.semantic_folder = snapshot.semantic_folder;
        self.semantic_match_threshold = snapshot.semantic_match_threshold;
        self.semantic_video_only = snapshot.semantic_video_only;
        self.semantic_result_order = snapshot.semantic_result_order;
        self.semantic_mode = snapshot.semantic_mode;
        self.replace_semantic_results(snapshot.semantic_results);
        self.semantic_results_mode = snapshot.semantic_results_mode;
        self.semantic_status = snapshot.semantic_status;
        self.pending_search_request = None;
        self.pending_semantic_search_mode = None;
        self.on_demand_embed_rx = None;
        self.selected_grid_items.clear();
        self.show_grid = true;
        self.back_target_is_gallery = false;
        if stale_filenames && self.semantic_mode == SearchMode::Filename {
            self.restart_filename_search();
        }
        ctx.request_repaint();
    }

    pub(crate) fn restore_previous_search(&mut self, ctx: &egui::Context) -> bool {
        let Some(snapshot) = self.search_history.pop() else {
            return false;
        };

        let current = self.current_search_snapshot();
        if !Self::same_search_snapshot(&current, &snapshot) {
            self.search_forward_history.push(current);
        }
        self.apply_search_snapshot(snapshot, ctx);
        true
    }

    pub(crate) fn restore_next_search(&mut self, ctx: &egui::Context) -> bool {
        let Some(snapshot) = self.search_forward_history.pop() else {
            return false;
        };

        let current = self.current_search_snapshot();
        if !Self::same_search_snapshot(&current, &snapshot) {
            self.search_history.push(current);
        }
        self.apply_search_snapshot(snapshot, ctx);
        true
    }

    pub(crate) fn apply_filename_search(&mut self) {
        self.applied_filename_query = self.semantic_query.trim().to_string();
        self.restart_filename_search();
    }

    pub(crate) fn restart_filename_search(&mut self) {
        if self.applied_filename_query.is_empty() {
            self.filename_search_generation = self.filename_search_generation.wrapping_add(1);
            self.filename_search_token.store(
                self.filename_search_generation,
                std::sync::atomic::Ordering::Release,
            );
            self.filename_search_rx = None;
            self.filename_search_results = None;
            self.semantic_status = "Filename filter cleared.".to_string();
            return;
        }

        let roots = get_db_roots();
        let basename_map = self
            .db_indices
            .as_ref()
            .map(|indices| Arc::clone(&indices.basename_to_db_filename))
            .unwrap_or_else(|| Arc::new(HashMap::new()));
        let paths = Arc::clone(&self.recursive_images);
        let query = self
            .applied_filename_query
            .to_lowercase()
            .replace('\\', "/");
        let query_for_status = self.applied_filename_query.clone();
        let generation = self.filename_search_generation.wrapping_add(1);
        let gallery_generation = self.gallery_scan_generation;
        self.filename_search_generation = generation;
        self.filename_search_token
            .store(generation, std::sync::atomic::Ordering::Release);
        let token = Arc::clone(&self.filename_search_token);
        self.filename_search_results = None;
        let (tx, rx) = std::sync::mpsc::channel();
        self.filename_search_rx = Some(rx);
        self.semantic_status = format!("Searching filenames for {query_for_status}...");
        let diagnostics = self.diagnostics.clone();
        std::thread::spawn(move || {
            let task = diagnostics.task_guard("filename_search");
            let query_is_path = query.contains('/');
            let query_basename = query.rsplit('/').next().filter(|name| name.contains('.'));
            let mut matches = Vec::new();
            for (index, path) in paths.iter().enumerate() {
                if index % 1024 == 0
                    && token.load(std::sync::atomic::Ordering::Acquire) != generation
                {
                    return;
                }
                let matched = if query_is_path {
                    if query_basename.is_some_and(|query_name| {
                        !path
                            .file_name()
                            .and_then(|name| name.to_str())
                            .is_some_and(|name| name.eq_ignore_ascii_case(query_name))
                    }) {
                        false
                    } else {
                        let physical_path =
                            path.to_string_lossy().replace('\\', "/").to_lowercase();
                        if partial_path_matches(&query, &physical_path) {
                            true
                        } else if let Some(db_name) =
                            db_filename_for_search(path, &roots, &basename_map)
                        {
                            let db_name = db_name.to_lowercase();
                            let relative_name = db_name
                                .split_once('/')
                                .map(|(_, rel)| rel)
                                .unwrap_or(&db_name);
                            partial_path_matches(&query, &db_name)
                                || partial_path_matches(&query, relative_name)
                                || db_name.split_once('/').is_some_and(|(collection, rel)| {
                                    roots.get(collection).is_some_and(|root| {
                                        let full_path = root
                                            .join(rel)
                                            .to_string_lossy()
                                            .replace('\\', "/")
                                            .to_lowercase();
                                        partial_path_matches(&query, &full_path)
                                    })
                                })
                        } else {
                            false
                        }
                    }
                } else {
                    path.file_name()
                        .and_then(|name| name.to_str())
                        .is_some_and(|name| name.to_lowercase().contains(&query))
                };
                if matched {
                    matches.push(index);
                }
            }
            matches.reverse();
            let _ = tx.send(FilenameSearchWorkerResult {
                generation,
                gallery_generation,
                matches,
            });
            task.complete();
        });
    }

    pub(crate) fn submit_semantic_search(&mut self, ctx: &egui::Context) {
        if self.semantic_mode == SearchMode::Clip && self.advanced_clip.inputs.has_clip_filters() {
            self.submit_advanced_clip(ctx);
            return;
        }
        if self.semantic_mode.is_ocr()
            && let Err(error) = self.advanced_clip.inputs.date_range()
        {
            self.semantic_status = error.to_string();
            return;
        }
        self.push_search_history();
        if self.advanced_clip.busy() {
            self.invalidate_background_searches();
        }
        self.cancel_semantic_date_sort();
        if self.semantic_mode == SearchMode::Filename {
            self.apply_filename_search();
            return;
        }

        self.pending_semantic_search_mode = Some(self.semantic_mode);
        self.clear_semantic_results();
        self.semantic_results_mode = None;
        let mode_label = self.semantic_mode.label();
        self.semantic_status = format!(
            "Starting {mode_label} search for \"{}\"...",
            self.semantic_query.trim()
        );
        ctx.request_repaint();

        if self.semantic_mode.is_ocr()
            && self.db_loaded
            && !self.db_supplemental_loaded
            && !self.db_supplemental_loading
        {
            self.pending_semantic_search_mode = None;
            self.semantic_status =
                "OCR search is unavailable because supplemental database loading failed."
                    .to_string();
            return;
        }
        if !self.db_loaded || (self.semantic_mode.is_ocr() && !self.db_supplemental_loaded) {
            self.semantic_status = format!(
                "Loading AI DB for {mode_label} search of \"{}\"...",
                self.semantic_query.trim()
            );
            if self.db_failed {
                self.db_failed = false;
            }
            if !self.db_loading && !self.db_loaded {
                self.start_lazy_db_load(ctx);
            }
            return;
        }

        let mode = self
            .pending_semantic_search_mode
            .take()
            .unwrap_or(self.semantic_mode);
        self.run_semantic_search_mode(mode, ctx);
    }

    pub(crate) fn default_semantic_folder(&self) -> PathBuf {
        if self.open_target_is_dir {
            self.open_target.clone()
        } else {
            self.open_target
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .to_path_buf()
        }
    }

    pub(crate) fn effective_semantic_folder(&self) -> String {
        let trimmed = self.semantic_folder.trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
        String::new()
    }

    pub(crate) fn folder_has_db_mappings(&self, folder: &str) -> bool {
        let roots = get_db_roots();
        if roots.is_empty() {
            return false;
        }
        let trimmed = folder.trim();
        if trimmed.is_empty() {
            return roots
                .values()
                .any(|col_path| path_matches_db_root(&self.default_semantic_folder(), col_path));
        }
        let normalized = trimmed.replace('\\', "/");
        if let Some((collection_id, rel)) = normalized.split_once('/') {
            if roots.contains_key(collection_id) && !rel.trim_matches('/').is_empty() {
                return true;
            }
        }
        let folder_path = Path::new(trimmed);
        if !normalized.contains('/') && !normalized.contains('\\') && !folder_path.is_absolute() {
            return true;
        }
        let folder_path = Path::new(trimmed);
        roots.values().any(|col_path| {
            path_matches_db_root(folder_path, col_path)
                || path_matches_db_root(col_path, folder_path)
        })
    }

    pub(crate) fn clip_query_to_pending_request(
        &self,
        query: &str,
    ) -> Option<PendingSearchRequest> {
        let mut raw = query.trim();
        if let Some(rest) = raw.strip_prefix("Current:") {
            raw = rest.trim();
        } else if let Some(rest) = raw.strip_prefix("current:") {
            raw = rest.trim();
        }
        if raw.is_empty() {
            return None;
        }

        let query_path = PathBuf::from(raw);
        let db_roots = get_db_roots();

        let request_from_db_name = |db_name: String| {
            let media_path =
                resolve_source_path(&db_roots, &db_name).unwrap_or_else(|_| query_path.clone());
            let is_video = is_video_path(&media_path) || is_video_path(Path::new(&db_name));
            PendingSearchRequest::Similar {
                db_file_name: Some(db_name),
                media_path,
                is_video,
                timestamp_sec: 0.0,
            }
        };

        if let Some(db_name) = self.resolve_db_filename(&query_path) {
            let resolved_exists = resolve_source_path(&db_roots, &db_name)
                .map(|path| path.exists())
                .unwrap_or(false);
            if resolved_exists {
                return Some(request_from_db_name(db_name));
            }
        }

        let normalized = raw
            .replace('\\', "/")
            .trim_start_matches("./")
            .trim_start_matches('/')
            .to_string();
        if let Some((collection, rel)) = normalized.split_once('/') {
            if !rel.is_empty()
                && db_roots.contains_key(collection)
                && is_supported_media_path(Path::new(rel))
            {
                let db_name = format!("{}/{}", collection, rel.trim_start_matches('/'));
                let resolved_exists = resolve_source_path(&db_roots, &db_name)
                    .map(|path| path.exists())
                    .unwrap_or(false);
                if resolved_exists {
                    return Some(request_from_db_name(db_name));
                }
            }
        }

        if query_path.exists() && is_supported_media_path(&query_path) {
            let is_video = is_video_path(&query_path);
            return Some(PendingSearchRequest::Similar {
                db_file_name: None,
                media_path: query_path,
                is_video,
                timestamp_sec: 0.0,
            });
        }

        if let Some(indices) = &self.db_indices {
            if let Some(base) = query_path.file_name() {
                let base = base.to_string_lossy().to_lowercase();
                if let Some(db_names) = indices.basename_to_db_filename.get(&base) {
                    if db_names.len() == 1 {
                        return Some(request_from_db_name(db_names[0].clone()));
                    }
                }
            }
        }

        None
    }

    pub(crate) fn search_clip_now(&mut self, ctx: &egui::Context) {
        self.cancel_semantic_date_sort();
        self.semantic_search_generation = self.semantic_search_generation.wrapping_add(1);
        self.pending_similarity_source = None;
        self.pending_similarity_label = None;
        let q = self.semantic_query.trim().to_string();
        let folder_scope = self.effective_semantic_folder();
        if q.is_empty() {
            self.semantic_status = "Please enter a search phrase first.".to_string();
            self.clear_semantic_results();
            self.semantic_results_mode = None;
            return;
        }

        if let Some(request) = self.clip_query_to_pending_request(&q) {
            self.advanced_clip.inputs.use_similarity_image(&request, &q);
            self.clear_semantic_results();
            self.run_search_request_now(request, ctx);
            return;
        }

        let Some(indices) = &mut self.db_indices else {
            self.semantic_status = "AI Database index is not loaded yet.".to_string();
            return;
        };

        let encoder = Arc::clone(&self.clip_encoder);
        let match_threshold = self.semantic_match_threshold;
        let video_only = self.semantic_video_only;
        let indexed_items = indices.clip_index.entries.len();
        let sift = Arc::clone(&indices.sift_root_by_file);
        let clip_index = Arc::clone(&indices.clip_index);
        let folder_scope = folder_scope.to_string();
        let generation = self.semantic_search_generation.wrapping_add(1);
        self.semantic_search_generation = generation;
        self.search_token
            .store(generation, std::sync::atomic::Ordering::Release);
        let (tx, rx) = std::sync::mpsc::channel();
        self.semantic_search_rx = Some(rx);
        self.clear_semantic_results();
        self.semantic_results_mode = None;
        self.pending_similarity_source = None;
        self.pending_similarity_label = None;
        self.semantic_status = "Searching CLIP index...".to_string();
        let ctx_clone = ctx.clone();
        let token = Arc::clone(&self.search_token);
        let diagnostics = self.diagnostics.clone();
        std::thread::spawn(move || {
            let task = diagnostics.task_guard("clip_search");
            let vector = (|| -> Result<Vec<f32>> {
                let vector = encode_clip_text(&encoder, &q, || {
                    token.load(std::sync::atomic::Ordering::Acquire) != generation
                })?;
                if vector.len() != clip_index.dim {
                    bail!(
                        "Query dim {} does not match index dim {}",
                        vector.len(),
                        clip_index.dim
                    );
                }
                Ok(vector)
            })();
            let query_vector = match vector {
                Ok(vector) => vector,
                Err(error) => {
                    let _ = tx.send(Err(error.to_string()));
                    ctx_clone.request_repaint();
                    return;
                }
            };
            let started = Instant::now();
            let cancelled = || token.load(std::sync::atomic::Ordering::Acquire) != generation;
            let rows = crate::app::search::search_index_in_roots(
                &clip_index.entries,
                &query_vector,
                match_threshold,
                video_only,
                &folder_scope,
                &get_db_roots(),
                &cancelled,
            );
            if cancelled() {
                return;
            }
            let _ = tx.send(Ok(SemanticSearchWorkerResult {
                generation,
                mode: SearchMode::Clip,
                rows: prepare_search_rows(rows, (!video_only).then_some(sift.as_ref()), None),
                match_threshold,
                took_ms: started.elapsed().as_millis(),
                indexed_items,
                folder_scope,
                display_label: "CLIP".to_string(),
                details: None,
            }));
            ctx_clone.request_repaint();
            task.complete();
        });
    }

    pub(crate) fn search_clip_from_clipboard_image(
        &mut self,
        ctx: &egui::Context,
        pasted_text: Option<&str>,
        report_no_image: bool,
    ) {
        let path = match save_clipboard_image_to_temp(pasted_text) {
            Ok(Some(path)) => path,
            Ok(None) => {
                if report_no_image {
                    self.semantic_status =
                        "Clipboard does not contain an image or image file path.".to_string();
                }
                return;
            }
            Err(err) => {
                self.semantic_status = format!("Clipboard image paste failed: {err}");
                return;
            }
        };

        if self.advanced_clip.inputs.enabled {
            self.semantic_query = path.to_string_lossy().into_owned();
            // Keep the text editor from inserting the same clipboard URI again.
            if pasted_text.is_some() {
                ctx.input_mut(|input| {
                    input
                        .events
                        .retain(|event| !matches!(event, egui::Event::Paste(_)));
                });
            }
            ctx.request_repaint();
            return;
        }
        let request = PendingSearchRequest::Similar {
            db_file_name: None,
            media_path: path.clone(),
            is_video: false,
            timestamp_sec: 0.0,
        };
        self.request_search_action(request, ctx);
    }

    fn search_ocr_now(&mut self, mode: SearchMode, ctx: &egui::Context) {
        let dates = match self.advanced_clip.inputs.date_range() {
            Ok(dates) => dates,
            Err(error) => {
                self.semantic_status = error.to_string();
                return;
            }
        };
        self.invalidate_background_searches();
        let q = self.semantic_query.trim().to_string();
        let folder_scope = self.effective_semantic_folder();
        if q.is_empty() {
            self.semantic_status = "Please enter an OCR word or phrase first.".to_string();
            self.clear_semantic_results();
            self.semantic_results_mode = None;
            return;
        }
        let Some(indices) = &self.db_indices else {
            self.semantic_status = "AI Database index is not loaded yet.".to_string();
            return;
        };

        let match_threshold = self.semantic_match_threshold;
        let video_only = self.semantic_video_only;
        let sift = Arc::clone(&indices.sift_root_by_file);
        let ocr_index = Arc::clone(&indices.ocr_index);
        let folder_scope = folder_scope.to_string();
        let generation = self.semantic_search_generation;
        let (tx, rx) = std::sync::mpsc::channel();
        self.semantic_search_rx = Some(rx);
        self.clear_semantic_results();
        self.semantic_results_mode = None;
        let date_status = if dates.is_active() {
            " and filtering by date"
        } else {
            ""
        };
        self.semantic_status = format!("Searching {} index{date_status}...", mode.label());
        let ctx_clone = ctx.clone();
        let token = Arc::clone(&self.search_token);
        let diagnostics = self.diagnostics.clone();
        std::thread::spawn(move || {
            let task = diagnostics.task_guard("ocr_search");
            let started = Instant::now();
            let cancelled = || token.load(std::sync::atomic::Ordering::Acquire) != generation;
            let (mut rows, indexed_items) = if mode == SearchMode::SemanticOcr {
                match ocr_index.search_by_meaning(
                    &q,
                    match_threshold,
                    video_only,
                    &folder_scope,
                    &cancelled,
                ) {
                    Ok(result) => result,
                    Err(error) => {
                        if !cancelled() {
                            let _ = tx.send(Err(format!("Semantic OCR: {error:#}")));
                            ctx_clone.request_repaint();
                        }
                        return;
                    }
                }
            } else {
                let rows = search_ocr_index(
                    &ocr_index,
                    &q,
                    match_threshold,
                    video_only,
                    &folder_scope,
                    &cancelled,
                );
                (rows, ocr_index.entries.len())
            };
            let before_dates = rows.len();
            if dates.is_active() && !cancelled() {
                let roots = get_db_roots();
                rows.retain(|row| {
                    !cancelled()
                        && resolve_source_path(&roots, &row.file_name)
                            .is_ok_and(|path| dates.matches(&path, row.is_video))
                });
            }
            if cancelled() {
                return;
            }
            let details = dates
                .is_active()
                .then(|| format!("Date range: {}/{before_dates} passed.", rows.len()));
            let _ = tx.send(Ok(SemanticSearchWorkerResult {
                generation,
                mode,
                rows: prepare_search_rows(rows, (!video_only).then_some(sift.as_ref()), None),
                match_threshold,
                took_ms: started.elapsed().as_millis(),
                indexed_items,
                folder_scope,
                display_label: mode.label().to_string(),
                details,
            }));
            ctx_clone.request_repaint();
            task.complete();
        });
    }
}

impl ImageViewer {
    pub(crate) fn clip_vector_for_result(&self, row: &SearchResult) -> Option<Vec<f32>> {
        let Some(indices) = &self.db_indices else {
            return None;
        };
        let mut best: Option<(&VectorEntry, f32)> = None;
        for &index in indices.clip_index.by_file.get(row.file_name.as_str())? {
            let entry = &indices.clip_index.entries[index];
            let dt = (entry.timestamp_sec - row.timestamp_sec).abs();
            match best {
                Some((_current, best_dt)) if dt >= best_dt => {}
                _ => best = Some((entry, dt)),
            }
        }
        best.map(|(entry, _)| entry.vector.clone())
    }

    pub(crate) fn show_most_similar_from_vector(
        &mut self,
        query_vector: Vec<f32>,
        source: Option<SearchResult>,
        label: &str,
    ) {
        self.cancel_semantic_date_sort();
        let Some(indices) = &self.db_indices else {
            return;
        };
        if query_vector.len() != indices.clip_index.dim {
            self.semantic_status = format!(
                "source vector dim {} does not match index dim {}",
                query_vector.len(),
                indices.clip_index.dim
            );
            return;
        }
        let match_threshold = self.semantic_match_threshold;
        let clip_index = Arc::clone(&indices.clip_index);
        let indexed_items = clip_index.entries.len();
        let sift = Arc::clone(&indices.sift_root_by_file);
        let source_for_worker = source.clone();
        let label = label.to_string();
        let generation = self.semantic_search_generation.wrapping_add(1);
        self.semantic_search_generation = generation;
        self.search_token
            .store(generation, std::sync::atomic::Ordering::Release);
        let (tx, rx) = std::sync::mpsc::channel();
        self.semantic_search_rx = Some(rx);
        self.pending_similarity_source = source;
        self.pending_similarity_label = Some(label.clone());
        self.clear_semantic_results();
        self.semantic_results_mode = None;
        self.semantic_status = format!("Searching CLIP similars for {label}...");
        let ctx = self
            .ctx_shared
            .lock()
            .ok()
            .and_then(|lock| lock.as_ref().cloned());
        let token = Arc::clone(&self.search_token);
        let diagnostics = self.diagnostics.clone();
        std::thread::spawn(move || {
            let task = diagnostics.task_guard("clip_similarity_search");
            let started = Instant::now();
            let cancelled = || token.load(std::sync::atomic::Ordering::Acquire) != generation;
            let rows = crate::app::search::search_index_in_roots(
                &clip_index.entries,
                &query_vector,
                match_threshold,
                false,
                "",
                &get_db_roots(),
                &cancelled,
            );
            if cancelled() {
                return;
            }
            let _ = tx.send(Ok(SemanticSearchWorkerResult {
                generation,
                mode: SearchMode::Clip,
                rows: prepare_search_rows(rows, Some(&sift), source_for_worker.as_ref()),
                match_threshold,
                took_ms: started.elapsed().as_millis(),
                indexed_items,
                folder_scope: label.to_string(),
                display_label: "CLIP-similar".to_string(),
                details: None,
            }));
            if let Some(ctx) = ctx {
                ctx.request_repaint();
            }
            task.complete();
        });
    }

    pub(crate) fn show_most_similar_clip(&mut self, row: &SearchResult) {
        let Some(query_vector) = self.clip_vector_for_result(row) else {
            self.semantic_status = format!("no CLIP vector found for {}", row.file_name);
            return;
        };
        self.show_most_similar_from_vector(query_vector, Some(row.clone()), &row.file_name);
    }

    pub(crate) fn face_vectors_for_file(
        indices: &DatabaseIndices,
        file_name: &str,
    ) -> Vec<Vec<f32>> {
        indices
            .face_index
            .by_file
            .get(file_name)
            .into_iter()
            .flatten()
            .map(|&i| &indices.face_index.entries[i])
            .map(|entry| entry.vector.clone())
            .collect()
    }

    pub(crate) fn related_files_for_face_seed(
        indices: &DatabaseIndices,
        file_name: &str,
    ) -> Vec<String> {
        let mut related = Vec::new();
        let mut seen = HashSet::new();
        if seen.insert(file_name.to_string()) {
            related.push(file_name.to_string());
        }

        let root = if let Some(canonical) = indices.sift_root_by_file.get(file_name) {
            canonical.clone()
        } else {
            file_name.to_string()
        };

        if let Some(members) = indices.sift_members_by_root.get(root.as_str()) {
            for member in members {
                if seen.insert(member.clone()) {
                    related.push(member.clone());
                }
                if let Some(children) = indices.similar_by_master.get(member.as_str()) {
                    for child in children {
                        if !child.is_video && seen.insert(child.file_name.clone()) {
                            related.push(child.file_name.clone());
                        }
                    }
                }
            }
        } else if let Some(children) = indices.similar_by_master.get(file_name) {
            for child in children {
                if !child.is_video && seen.insert(child.file_name.clone()) {
                    related.push(child.file_name.clone());
                }
            }
        }

        related
    }

    pub(crate) fn query_face_vectors_for_seed(&self, file_name: &str) -> Vec<Vec<f32>> {
        let Some(indices) = &self.db_indices else {
            return Vec::new();
        };
        let related_files = Self::related_files_for_face_seed(indices, file_name);
        let mut query_faces = Vec::new();
        for related in &related_files {
            query_faces.extend(Self::face_vectors_for_file(indices, related));
        }
        query_faces
    }

    pub(crate) fn show_more_of_this_person_with_vectors(
        &mut self,
        query_faces: Vec<Vec<f32>>,
        label: &str,
    ) {
        self.cancel_semantic_date_sort();
        let Some(indices) = &self.db_indices else {
            return;
        };
        if query_faces.is_empty() {
            self.semantic_status = format!("No face embeddings available for {label}");
            self.replace_semantic_results(Vec::new());
            self.semantic_results_mode = Some(SearchMode::Clip);
            return;
        }
        let face_index = Arc::clone(&indices.face_index);
        let indexed_items = face_index.entries.len();
        let sift = Arc::clone(&indices.sift_root_by_file);
        let query_count = query_faces.len();
        let label = label.to_string();
        let generation = self.semantic_search_generation.wrapping_add(1);
        self.semantic_search_generation = generation;
        self.search_token
            .store(generation, std::sync::atomic::Ordering::Release);
        let (tx, rx) = std::sync::mpsc::channel();
        self.semantic_search_rx = Some(rx);
        self.clear_semantic_results();
        self.semantic_results_mode = None;
        self.pending_similarity_source = None;
        self.pending_similarity_label = None;
        self.semantic_status =
            format!("Searching face index using {query_count} query face vector(s) for {label}...");
        let ctx = self
            .ctx_shared
            .lock()
            .ok()
            .and_then(|lock| lock.as_ref().cloned());
        let token = Arc::clone(&self.search_token);
        let diagnostics = self.diagnostics.clone();
        std::thread::spawn(move || {
            let task = diagnostics.task_guard("face_similarity_search");
            let started = Instant::now();
            let cancelled = || token.load(std::sync::atomic::Ordering::Acquire) != generation;
            let rows =
                search_face_index(&face_index, &query_faces, FACE_MATCH_MIN_SCORE, &cancelled);
            if cancelled() {
                return;
            }
            let _ = tx.send(Ok(SemanticSearchWorkerResult {
                generation,
                mode: SearchMode::Clip,
                rows: prepare_search_rows(rows, Some(&sift), None),
                match_threshold: FACE_MATCH_MIN_SCORE,
                took_ms: started.elapsed().as_millis(),
                indexed_items,
                folder_scope: label.clone(),
                display_label: format!("person ({label})"),
                details: None,
            }));
            if let Some(ctx) = ctx {
                ctx.request_repaint();
            }
            task.complete();
        });
    }

    pub(crate) fn label_for_request(request: &PendingSearchRequest) -> String {
        match request {
            PendingSearchRequest::Similar {
                db_file_name,
                media_path,
                ..
            }
            | PendingSearchRequest::Person {
                db_file_name,
                media_path,
                ..
            } => db_file_name.clone().unwrap_or_else(|| {
                if is_clipboard_image_path(media_path) {
                    "clipboard image".to_string()
                } else {
                    media_path.to_string_lossy().to_string()
                }
            }),
        }
    }

    pub(crate) fn inspect_path_for_request(&self, request: &PendingSearchRequest) -> PathBuf {
        match request {
            PendingSearchRequest::Similar {
                media_path,
                is_video,
                ..
            }
            | PendingSearchRequest::Person {
                media_path,
                is_video,
                ..
            } => {
                if *is_video && !is_video_path(media_path) {
                    return media_path.clone();
                }
                let resolved = self.resolve_actual_path(media_path);
                if *is_video {
                    self.get_thumbnail_path(&resolved)
                } else {
                    resolved
                }
            }
        }
    }

    pub(crate) fn start_on_demand_embedding_request(
        &mut self,
        request: PendingSearchRequest,
        need_clip: bool,
        need_faces: bool,
        ctx: &egui::Context,
    ) {
        if self.on_demand_embed_rx.is_some() {
            return;
        }
        let image_path = self.inspect_path_for_request(&request);
        let (tx, rx) = std::sync::mpsc::channel::<Result<OnDemandEmbedResult, String>>();
        self.on_demand_embed_rx = Some(rx);
        let request_clone = request.clone();
        let ctx_clone = ctx.clone();
        let diagnostics = self.diagnostics.clone();
        std::thread::spawn(move || {
            let task = diagnostics.task_guard("on_demand_embedding");
            let result = compute_on_demand_embeddings(&image_path, need_clip, need_faces)
                .map(|(clip_vector, face_vectors)| OnDemandEmbedResult {
                    request: request_clone,
                    clip_vector,
                    face_vectors,
                })
                .map_err(|e| e.to_string());
            let _ = tx.send(result);
            ctx_clone.request_repaint();
            task.complete();
        });
    }

    pub(crate) fn run_search_request_now(
        &mut self,
        request: PendingSearchRequest,
        ctx: &egui::Context,
    ) {
        match &request {
            PendingSearchRequest::Similar {
                db_file_name,
                media_path,
                is_video,
                timestamp_sec,
            } => {
                if let Some(db_name) = db_file_name {
                    let row = SearchResult {
                        rank: 0,
                        score: 1.0,
                        file_name: db_name.clone(),
                        is_video: *is_video,
                        timestamp_sec: *timestamp_sec,
                        media_path: Some(media_path.clone()),
                        ocr_term_hits: 0,
                        ocr_query_terms: 0,
                        ocr_phrase_query: false,
                    };
                    if self.clip_vector_for_result(&row).is_some() {
                        self.show_most_similar_clip(&row);
                        return;
                    }
                }
                self.semantic_status = format!(
                    "Computing CLIP embedding on the fly for {}...",
                    Self::label_for_request(&request)
                );
                self.start_on_demand_embedding_request(request, true, false, ctx);
            }
            PendingSearchRequest::Person { db_file_name, .. } => {
                if !self.faces_loaded {
                    self.pending_search_request = Some(request);
                    self.start_face_index_load(ctx);
                    return;
                }
                if let Some(db_name) = db_file_name {
                    let query_faces = self.query_face_vectors_for_seed(db_name);
                    if !query_faces.is_empty() {
                        self.show_more_of_this_person_with_vectors(query_faces, db_name);
                        return;
                    }
                }
                self.semantic_status = format!(
                    "Computing face embeddings on the fly for {}...",
                    Self::label_for_request(&request)
                );
                self.start_on_demand_embedding_request(request, false, true, ctx);
            }
        }
    }

    pub(crate) fn request_search_action(
        &mut self,
        request: PendingSearchRequest,
        ctx: &egui::Context,
    ) {
        self.push_search_history();
        if self.advanced_clip.busy() {
            self.invalidate_background_searches();
            self.pending_semantic_search_mode = None;
        }
        self.advanced_clip.inputs.enabled = false;
        let label = Self::label_for_request(&request);
        self.advanced_clip
            .inputs
            .use_similarity_image(&request, &label);
        // Related-image searches are gallery searches. Leave the current image
        // viewer immediately so the pending and completed results are visible.
        self.show_grid = true;
        self.back_target_is_gallery = false;
        self.semantic_mode = SearchMode::Clip;
        self.semantic_query = label.clone();
        self.clear_semantic_results();
        self.semantic_results_mode = None;
        self.pending_search_request = Some(request.clone());

        let needs_supplemental = matches!(&request, PendingSearchRequest::Person { .. });
        if needs_supplemental
            && self.db_loaded
            && !self.db_supplemental_loaded
            && !self.db_supplemental_loading
        {
            self.pending_search_request = None;
            self.semantic_status =
                "Person search is unavailable because supplemental database loading failed."
                    .to_string();
            return;
        }
        if !self.db_loaded || (needs_supplemental && !self.db_supplemental_loaded) {
            self.semantic_status =
                format!("Loading AI DB to search for matches related to {label}...");
            if !self.db_failed && !self.db_loading {
                self.start_lazy_db_load(ctx);
            }
            return;
        }

        self.pending_search_request = None;
        self.run_search_request_now(request, ctx);
    }
}

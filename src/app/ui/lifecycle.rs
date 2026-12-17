use super::*;
use crate::app::model::{BasenameIndex, LoadedClip};

fn extend_basenames<'a>(map: &mut BasenameIndex, keys: impl Iterator<Item = &'a str>) {
    for key in keys {
        if let Some(name) = Path::new(key).file_name() {
            let entries = map
                .entry(name.to_string_lossy().to_lowercase())
                .or_default();
            if !entries.iter().any(|entry| entry == key) {
                entries.push(key.to_owned());
            }
        }
    }
}
use std::sync::atomic::AtomicU64;

impl ImageViewer {
    pub(crate) fn new(
        path: PathBuf,
        rx: Receiver<OpenRequest>,
        ctx_shared: Arc<Mutex<Option<egui::Context>>>,
        start_on_home_page: bool,
        comparison_paths: Option<Vec<PathBuf>>,
        diagnostics: DiagnosticState,
        shutdown_cleanup: ShutdownCleanup,
        desktop: DesktopIntegration,
    ) -> Self {
        let path = path.canonicalize().unwrap_or(path);
        let open_target = path.clone();
        let comparison_paths = comparison_paths.map(|paths| {
            paths
                .into_iter()
                .map(|path| path.canonicalize().unwrap_or(path))
                .take(6)
                .collect::<Vec<_>>()
        });
        let comparison_mode = comparison_paths
            .as_ref()
            .is_some_and(|paths| paths.len() >= 2);
        let initial_images = if comparison_mode {
            comparison_paths.clone().unwrap_or_default()
        } else {
            Vec::new()
        };
        let open_target_is_dir = if comparison_mode {
            false
        } else {
            start_on_home_page || path.is_dir() || crate::app::preview_store::offline_folder(&path)
        };
        let pending_initial_window_size =
            (!start_on_home_page && path.is_file() && !is_video_path(&path)).then(|| {
                let [width, height] = initial_window_size(&path, false);
                egui::vec2(width, height)
            });

        let mut images = initial_images;
        let flat_loading = !start_on_home_page && !comparison_mode && !open_target_is_dir;
        let flat_images_shared: Arc<Mutex<Option<FlatRefreshResult>>> = Arc::new(Mutex::new(None));

        if flat_loading {
            if !path.is_dir() {
                images.push(path.clone());
            }
            let shared = flat_images_shared.clone();
            let parent = if path.is_dir() {
                path.clone()
            } else {
                path.parent().unwrap_or(Path::new(".")).to_path_buf()
            };
            let diagnostics_for_scan = diagnostics.clone();
            std::thread::spawn(move || {
                let task = diagnostics_for_scan.task_guard("initial_gallery_scan");
                let parent_absolute = parent.canonicalize().unwrap_or(parent);
                let collected = collect_flat_images(&parent_absolute);
                if let Ok(mut lock) = shared.lock() {
                    if lock
                        .as_ref()
                        .is_none_or(|existing| existing.generation <= 1)
                    {
                        *lock = Some(FlatRefreshResult {
                            generation: 1,
                            directory: parent_absolute,
                            images: collected,
                        });
                    }
                }
                task.complete();
            });
        }

        let (viewer_texture_tx, viewer_texture_rx) =
            std::sync::mpsc::channel::<(PathBuf, u64, Result<ViewerPreview, String>)>();
        let (video_duration_tx, video_duration_rx) =
            std::sync::mpsc::channel::<(PathBuf, Option<VideoMetadata>)>();
        let (metadata_tx, metadata_rx) = std::sync::mpsc::channel::<MetadataLoadResult>();
        let metadata_worker_queue = Arc::new(MetadataJobQueue::default());
        let worker_queue = Arc::clone(&metadata_worker_queue);
        let worker_ctx_shared = Arc::clone(&ctx_shared);
        let worker_diagnostics = diagnostics.clone();
        std::thread::spawn(move || {
            run_metadata_worker(
                worker_queue,
                metadata_tx,
                worker_ctx_shared,
                worker_diagnostics,
            )
        });

        let mut viewer = Self {
            diagnostics,
            shutdown_cleanup,
            desktop,
            images,
            current_index: 0,
            comparison_paths,
            comparison_view_states: HashMap::new(),
            comparison_sync_view: false,
            comparison_aligned_paths: HashMap::new(),
            comparison_alignment_temp_dir: None,
            comparison_alignment_status: String::new(),
            comparison_path_dialog_open: false,
            comparison_path_input: String::new(),
            zoom: 1.0,
            offset: egui::Vec2::ZERO,
            exif_data: String::new(),
            side_panel_metadata_path: None,
            side_panel_layout_path: None,
            show_exif: false,
            side_panel_resize: None,
            side_panel_transition: None,
            chunks: Vec::new(),
            viewport_bg: None,
            pending_initial_window_size,
            rx,
            show_grid: false,
            recursive_images: Arc::new(Vec::new()),
            recursive_video_indices: Vec::new(),
            gallery_thumbnail_scale: 1.0,
            gallery_scroll_to_top: false,
            grid_loading: false,
            recursive_rx: None,
            recursive_scan_token: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            recursive_scan_generation: 0,
            back_target_is_gallery: false,
            navigation_buttons: Default::default(),
            side_panel_mode: SidePanelMode::Layout,
            exif_search: String::new(),
            open_target,
            open_target_is_dir,
            flat_loading,
            flat_refresh_in_flight: false,
            flat_refresh_generation: 1,
            flat_last_refresh_check: Instant::now(),
            flat_directory_mtime: None,
            flat_images_shared,
            current_dimensions: String::new(),
            current_file_size: String::new(),
            ctx_shared,
            thumbnail_loader: ThumbnailLoader::default(),
            viewer_textures: HashMap::new(),
            viewer_source_sizes: HashMap::new(),
            viewer_detail: ViewerDetail::default(),
            viewer_sampling: ViewerSampling::default(),
            viewer_texture_loading: HashSet::new(),
            viewer_texture_failed: HashSet::new(),
            viewer_texture_retry_at: HashMap::new(),
            viewer_texture_revisions: HashMap::new(),
            viewer_texture_rx,
            viewer_texture_tx,
            video_duration_cache: std::cell::RefCell::new(HashMap::new()),
            video_duration_requests: std::cell::RefCell::new(Vec::new()),
            video_duration_loading: None,
            video_duration_rx,
            video_duration_tx,

            // AI Explorer defaults
            clip_encoder: Arc::default(),
            filename_search_token: Arc::default(),
            search_token: Arc::default(),
            faces_loaded: false,
            face_index_rx: None,
            db_loaded: false,
            db_loading: false,
            db_supplemental_loaded: false,
            db_supplemental_loading: false,
            db_failed: false,
            db_rx: None,
            db_indices: None,
            semantic_query: String::new(),
            search_history: Vec::new(),
            search_forward_history: Vec::new(),
            gallery_image_forward: None,
            gallery_scan_generation: 0,
            gallery_filter_cache_key: None,
            gallery_filtered_indices: Arc::from([]),
            gallery_navigation_indices: None,
            gallery_navigation_paths: None,
            gallery_navigation_semantic: None,
            gallery_navigation_position: 0,
            applied_filename_query: String::new(),
            filename_search_results: None,
            semantic_folder: String::new(),
            semantic_match_threshold: DEFAULT_MATCH_THRESHOLD,
            semantic_video_only: false,
            semantic_result_order: SemanticResultOrder::BestMatch,
            semantic_mode: SearchMode::Filename,
            semantic_results: Arc::default(),
            semantic_results_revision: 0,
            semantic_gallery_cache_key: None,
            semantic_gallery_indices: Arc::from([]),
            semantic_results_mode: None,
            semantic_status: "Ready. Enter a phrase and press Search.".to_string(),
            pending_search_request: None,
            pending_semantic_search_mode: None,
            advanced_clip: Default::default(),
            on_demand_embed_rx: None,

            // SIFT defaults
            compare_target: None,
            sift_pair_overlay: None,
            duplicate_panel: Default::default(),
            exif_layout: None,
            expanded_duplicate_rows: HashSet::new(),
            sift_running: false,
            sift_rx: None,
            sift_align_all_running: false,
            sift_align_all_rx: None,
            selected_grid_items: Vec::new(),
            sift_repair_running: false,
            sift_repair_rx: None,
            face_compare_running: false,
            face_compare_rx: None,
            face_overlay_boxes: HashMap::new(),
            image_editor: None,
            editor_loading: None,

            db_filename_by_path: HashMap::new(),
            missing_video_stills: Default::default(),
            video_still_cache: std::cell::RefCell::new(HashMap::new()),
            resolution_size_cache: std::cell::RefCell::new(HashMap::new()),
            sidebar_info_requests: std::cell::RefCell::default(),
            sidebar_info_rx: None,
            db_filename_cache: std::cell::RefCell::new(HashMap::new()),
            metadata_rx,
            metadata_worker_queue,
            metadata_loading: false,
            metadata_loading_path: None,
            metadata_loading_exif: false,
            metadata_loading_layout: false,
            metadata_generation: 0,
            semantic_search_rx: None,
            semantic_search_generation: 0,
            semantic_date_sort_rx: None,
            semantic_date_sort_generation: 0,
            semantic_date_sort_token: Arc::new(AtomicU64::new(0)),
            filename_search_rx: None,
            filename_search_generation: 0,
            pending_similarity_source: None,
            pending_similarity_label: None,
            show_home_page: start_on_home_page,
            home_listing: Default::default(),
            home_current_dir: None,
            home_selected_dir: None,
            viewer_rotation_degrees: 0.0,
            viewer_rotation_path: None,
        };

        if viewer.is_comparison_mode() {
            for path in &viewer.images {
                viewer.comparison_view_states.insert(
                    path.clone(),
                    ImageViewState {
                        zoom: 1.0,
                        offset: egui::Vec2::ZERO,
                    },
                );
            }
        }

        if !start_on_home_page {
            viewer.update_current_file_info();
        }
        viewer
            .diagnostics
            .record_event("application", 0, "started", "viewer_initialized");
        viewer
    }

    pub(crate) fn start_lazy_db_load(&mut self, ctx: &egui::Context) {
        if self.db_loaded || self.db_loading || self.db_failed {
            return;
        }
        self.db_loading = true;
        self.db_supplemental_loaded = false;
        self.db_supplemental_loading = false;
        self.semantic_status = "Loading CLIP index...".to_string();
        let (tx, rx) = std::sync::mpsc::channel();
        self.db_rx = Some(rx);
        let ctx_clone = ctx.clone();
        let diagnostics = self.diagnostics.clone();

        std::thread::spawn(move || {
            let task = diagnostics.task_guard("database_lazy_load");
            let rt = match tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
            {
                Ok(rt) => rt,
                Err(e) => {
                    let _ = tx.send(DatabaseLoadMessage::ClipReady(Err(format!(
                        "Failed to create tokio runtime: {e}"
                    ))));
                    ctx_clone.request_repaint();
                    return;
                }
            };

            let db_dir = get_db_dir();
            let clip = match rt.block_on(load_clip_database_index(&db_dir, MEDIA_INDEX_TABLE)) {
                Ok(index) => index,
                Err(error) => {
                    let _ = tx.send(DatabaseLoadMessage::ClipReady(Err(error.to_string())));
                    ctx_clone.request_repaint();
                    return;
                }
            };
            let embedded_files = clip.by_file.keys().map(|name| name.to_string()).collect();
            let mut basenames = BasenameIndex::new();
            extend_basenames(&mut basenames, clip.by_file.keys().map(|key| key.as_ref()));
            let basenames = Arc::new(basenames);
            if tx
                .send(DatabaseLoadMessage::ClipReady(Ok(LoadedClip {
                    index: clip,
                    embedded_files,
                    basenames: Arc::clone(&basenames),
                })))
                .is_err()
            {
                return;
            }
            ctx_clone.request_repaint();
            let supplemental_result = rt
                .block_on(load_supplemental_database_indices(
                    &db_dir,
                    MEDIA_INDEX_TABLE,
                ))
                .map(|data| {
                    let mut basenames = (*basenames).clone();
                    extend_basenames(
                        &mut basenames,
                        data.phash_master_by_file
                            .keys()
                            .chain(data.similar_by_master.keys())
                            .chain(data.sift_info_by_file.keys())
                            .map(String::as_str),
                    );
                    (data, basenames)
                })
                .map_err(|e| e.to_string());
            let _ = tx.send(DatabaseLoadMessage::SupplementalReady(supplemental_result));
            ctx_clone.request_repaint();
            task.complete();
        });
    }

    pub(crate) fn poll_db_load(&mut self) {
        let Some(rx) = self.db_rx.take() else {
            return;
        };
        match rx.try_recv() {
            Ok(DatabaseLoadMessage::ClipReady(Ok(loaded))) => {
                self.db_indices = Some(DatabaseIndices {
                    clip_index: Arc::new(loaded.index),
                    face_index: Arc::default(),
                    ocr_index: Arc::default(),
                    clip_embedded_files: Arc::new(loaded.embedded_files),
                    ocr_embedded_files: Arc::new(HashSet::new()),
                    similar_by_master: HashMap::new(),
                    source_mtime_by_file: Arc::new(HashMap::new()),
                    media_info: Arc::new(HashMap::new()),
                    phash_master_by_file: Arc::new(HashMap::new()),
                    phash_members_by_master: Arc::new(HashMap::new()),
                    phash_by_file: HashMap::new(),
                    video_frame_phashes_by_file: HashMap::new(),
                    sift_info_by_file: HashMap::new(),
                    sift_root_by_file: Arc::new(HashMap::new()),
                    sift_members_by_root: Arc::new(HashMap::new()),
                    skipped_processing_files: Arc::new(HashSet::new()),
                    basename_to_db_filename: loaded.basenames,
                });
                self.db_loaded = true;
                self.db_loading = false;
                self.db_supplemental_loaded = false;
                self.db_supplemental_loading = true;
                self.semantic_status =
                    "CLIP ready. Loading OCR, duplicate, and SIFT indexes in the background."
                        .to_string();
                self.run_pending_db_request(false);
                self.db_rx = Some(rx);
            }
            Ok(DatabaseLoadMessage::ClipReady(Err(err))) => {
                self.fail_db_load(err);
            }
            Ok(DatabaseLoadMessage::SupplementalReady(Ok((data, basenames)))) => {
                if let Some(indices) = self.db_indices.as_mut() {
                    indices.ocr_index = Arc::new(data.ocr_index);
                    indices.ocr_embedded_files = Arc::new(data.ocr_embedded_files);
                    indices.similar_by_master = data.similar_by_master;
                    indices.source_mtime_by_file = Arc::new(data.source_mtime_by_file);
                    indices.media_info = Arc::new(data.media_info);
                    indices.phash_master_by_file = Arc::new(data.phash_master_by_file);
                    indices.phash_members_by_master = Arc::new(data.phash_members_by_master);
                    indices.phash_by_file = data.phash_by_file;
                    indices.video_frame_phashes_by_file = data.video_frame_phashes_by_file;
                    indices.sift_info_by_file = data.sift_info_by_file;
                    indices.sift_root_by_file = Arc::new(data.sift_root_by_file);
                    indices.sift_members_by_root = Arc::new(data.sift_members_by_root);
                    indices.skipped_processing_files = Arc::new(data.skipped_processing_files);
                    indices.basename_to_db_filename = Arc::new(basenames);
                }
                self.duplicate_panel.clear();
                self.db_supplemental_loaded = true;
                self.missing_video_stills.get_mut().clear();
                self.video_still_cache.get_mut().clear();
                self.thumbnail_loader.refresh_index();
                self.db_supplemental_loading = false;
                if self.semantic_status.starts_with("CLIP ready.") {
                    self.semantic_status =
                        "CLIP, OCR, duplicate, and SIFT indexes ready.".to_string();
                }
                if self.semantic_result_order != SemanticResultOrder::BestMatch
                    && !self.advanced_clip.busy()
                    && !self.semantic_results.is_empty()
                    && self.pending_search_request.is_none()
                    && self.pending_semantic_search_mode.is_none()
                {
                    let ctx = self
                        .ctx_shared
                        .lock()
                        .ok()
                        .and_then(|ctx| ctx.as_ref().cloned());
                    if let Some(ctx) = ctx {
                        let rows = self.take_semantic_results();
                        let mode = self.semantic_results_mode.unwrap_or(self.semantic_mode);
                        let status =
                            "Supplemental duplicate indexes loaded; refreshing date order."
                                .to_string();
                        self.apply_semantic_result_order(rows, mode, status, false, &ctx);
                    }
                }
                self.run_pending_db_request(true);
            }
            Ok(DatabaseLoadMessage::SupplementalReady(Err(err))) => {
                self.db_supplemental_loading = false;
                if self
                    .pending_semantic_search_mode
                    .is_some_and(SearchMode::is_ocr)
                {
                    self.pending_semantic_search_mode = None;
                }
                self.semantic_status = format!(
                    "CLIP is ready, but supplemental database indexes failed to load: {err}"
                );
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => {
                self.db_rx = Some(rx);
            }
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                if !self.db_loaded {
                    self.fail_db_load("AI DB loader thread disconnected unexpectedly.".to_string());
                } else {
                    self.db_supplemental_loading = false;
                }
            }
        }
    }

    pub(crate) fn fail_db_load(&mut self, err: String) {
        self.advanced_clip.cancel();
        self.db_loading = false;
        self.db_supplemental_loaded = false;
        self.db_supplemental_loading = false;
        self.db_failed = true;
        self.pending_search_request = None;
        self.pending_semantic_search_mode = None;
        self.semantic_status = format!("AI DB initialization failed: {err}");
    }

    pub(crate) fn start_face_index_load(&mut self, ctx: &egui::Context) {
        if self.faces_loaded || self.face_index_rx.is_some() {
            return;
        }
        let (tx, rx) = std::sync::mpsc::channel();
        self.face_index_rx = Some(rx);
        self.semantic_status = "Loading face embeddings...".into();
        let ctx = ctx.clone();
        let diagnostics = self.diagnostics.clone();
        std::thread::spawn(move || {
            let task = diagnostics.task_guard("face_index_load");
            let result = (|| -> Result<FaceIndex> {
                let rt = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()?;
                rt.block_on(crate::app::search::load_face_index(
                    &get_db_dir(),
                    MEDIA_INDEX_TABLE,
                ))
            })();
            let _ = tx.send(result.map_err(|error| error.to_string()));
            ctx.request_repaint();
            task.complete();
        });
    }

    pub(crate) fn poll_face_index_load(&mut self) {
        let Some(rx) = self.face_index_rx.take() else {
            return;
        };
        match rx.try_recv() {
            Ok(Ok(index)) => {
                if let Some(indices) = &mut self.db_indices {
                    indices.face_index = Arc::new(index);
                    self.faces_loaded = true;
                    self.semantic_status = "Face embeddings ready.".into();
                    if self.db_supplemental_loaded {
                        self.run_pending_db_request(true);
                    }
                }
            }
            Ok(Err(error)) => {
                if matches!(
                    self.pending_search_request,
                    Some(PendingSearchRequest::Person { .. })
                ) {
                    self.pending_search_request = None;
                }
                self.semantic_status = format!("Face embeddings could not be loaded: {error}");
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => self.face_index_rx = Some(rx),
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                if matches!(
                    self.pending_search_request,
                    Some(PendingSearchRequest::Person { .. })
                ) {
                    self.pending_search_request = None;
                }
                self.semantic_status = "Face index loader disconnected.".into();
            }
        }
    }

    pub(crate) fn run_pending_db_request(&mut self, supplemental_ready: bool) {
        let maybe_ctx = self
            .ctx_shared
            .lock()
            .ok()
            .and_then(|lock| lock.as_ref().cloned());
        let Some(ctx) = maybe_ctx else {
            return;
        };
        if let Some(request) = self.pending_search_request.take() {
            if supplemental_ready || matches!(&request, PendingSearchRequest::Similar { .. }) {
                self.run_search_request_now(request, &ctx);
                return;
            }
            self.pending_search_request = Some(request);
        }
        if let Some(mode) = self.pending_semantic_search_mode.take() {
            if supplemental_ready || mode == SearchMode::Clip {
                self.run_semantic_search_mode(mode, &ctx);
            } else {
                self.pending_semantic_search_mode = Some(mode);
            }
        }
    }

    pub(crate) fn poll_on_demand_embeddings(&mut self, ctx: &egui::Context) {
        let Some(rx) = self.on_demand_embed_rx.take() else {
            return;
        };
        match rx.try_recv() {
            Ok(Ok(payload)) => {
                let label = Self::label_for_request(&payload.request);
                match payload.request {
                    PendingSearchRequest::Similar {
                        db_file_name,
                        media_path,
                        is_video,
                        timestamp_sec,
                    } => {
                        if let Some(query_vector) = payload.clip_vector {
                            let source = SearchResult {
                                rank: 0,
                                score: 1.0,
                                file_name: db_file_name
                                    .clone()
                                    .unwrap_or_else(|| media_path.to_string_lossy().to_string()),
                                is_video,
                                timestamp_sec,
                                media_path: Some(media_path),
                                ocr_term_hits: 0,
                                ocr_query_terms: 0,
                                ocr_phrase_query: false,
                            };
                            self.show_most_similar_from_vector(query_vector, Some(source), &label);
                        } else {
                            self.semantic_status =
                                format!("No CLIP embedding produced for {label}");
                        }
                    }
                    PendingSearchRequest::Person { .. } => {
                        self.show_more_of_this_person_with_vectors(payload.face_vectors, &label);
                    }
                }
                ctx.request_repaint();
            }
            Ok(Err(err)) => {
                self.semantic_status = format!("On-demand embedding failed: {err}");
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => {
                self.on_demand_embed_rx = Some(rx);
            }
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                self.semantic_status =
                    "On-demand embedding worker disconnected unexpectedly.".to_string();
            }
        }
    }
}

impl Drop for ImageViewer {
    fn drop(&mut self) {
        if let Ok(mut state) = self.metadata_worker_queue.state.lock() {
            state.pending = None;
            state.shutdown = true;
            self.metadata_worker_queue.wake.notify_one();
        }
        let database = (self.db_indices.take(), self.db_rx.take());
        if (database.0.is_some() || database.1.is_some())
            && let Err(error) = self.shutdown_cleanup.defer(database)
        {
            eprintln!("Iris: could not defer database shutdown cleanup: {error}");
        }
    }
}

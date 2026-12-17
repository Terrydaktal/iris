use super::{
    DesktopIntegration, DiagnosticState, ThumbnailLoader, ViewerDetail, ViewerPreview,
    ViewerSampling, ViewerTexture, binary::FileChunk, metadata::VideoMetadata,
};
use anyhow::Result;
use eframe::egui;
use ort::session::Session;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::AtomicU64;
use std::sync::mpsc::Receiver;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Instant, SystemTime};
use tokenizers::Tokenizer;

#[derive(PartialEq, Clone, Copy)]
pub(crate) enum SidePanelMode {
    Layout,
    Exif,
    Duplicates,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum SearchMode {
    Filename,
    Clip,
    Ocr,
    SemanticOcr,
}

impl SearchMode {
    pub(crate) fn is_ocr(self) -> bool {
        matches!(self, Self::Ocr | Self::SemanticOcr)
    }

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Filename => "Filename",
            Self::Clip => "CLIP",
            Self::Ocr => "OCR",
            Self::SemanticOcr => "Semantic OCR",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum SemanticResultOrder {
    BestMatch,
    DateDescending,
    DateAscending,
}

// The former search UI had no minimum-match filter, so 0% preserves its
// default behavior while allowing users to raise the threshold explicitly.
pub(crate) const DEFAULT_MATCH_THRESHOLD: f32 = 0.0;

pub(crate) enum OpenRequest {
    Single(PathBuf),
    Comparison(Vec<PathBuf>),
}

#[derive(Clone)]
pub(crate) struct SearchSnapshot {
    pub(crate) advanced_clip: super::ui::advanced_search::AdvancedClipInputs,
    pub(crate) gallery_scan_generation: u64,
    pub(crate) semantic_query: String,
    pub(crate) applied_filename_query: String,
    pub(crate) filename_search_results: Option<Vec<usize>>,
    pub(crate) semantic_folder: String,
    pub(crate) semantic_match_threshold: f32,
    pub(crate) semantic_video_only: bool,
    pub(crate) semantic_result_order: SemanticResultOrder,
    pub(crate) semantic_mode: SearchMode,
    pub(crate) semantic_results: Arc<Vec<SearchResult>>,
    pub(crate) semantic_results_mode: Option<SearchMode>,
    pub(crate) semantic_status: String,
}

#[derive(Clone)]
pub(crate) struct GalleryImageSnapshot {
    pub(crate) images: Vec<PathBuf>,
    pub(crate) current_index: usize,
    pub(crate) navigation_indices: Option<GalleryIndices>,
    pub(crate) navigation_paths: Option<Arc<Vec<PathBuf>>>,
    pub(crate) navigation_semantic: Option<Arc<Vec<SearchResult>>>,
    pub(crate) navigation_position: usize,
}

#[derive(Clone)]
pub(crate) enum GalleryIndices {
    All(usize),
    Filtered(Arc<[usize]>),
}

impl GalleryIndices {
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::All(len) => *len,
            Self::Filtered(indices) => indices.len(),
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub(crate) fn at(&self, position: usize) -> usize {
        match self {
            Self::All(_) => position,
            Self::Filtered(indices) => indices[position],
        }
    }
}

#[derive(Clone, PartialEq, Eq)]
pub(crate) struct GalleryFilterKey {
    pub(crate) scan_generation: u64,
    pub(crate) grid_loading: bool,
    pub(crate) image_count: usize,
    pub(crate) applied_filename_query: String,
    pub(crate) has_filename_results: bool,
    pub(crate) semantic_mode: SearchMode,
    pub(crate) semantic_results_mode: Option<SearchMode>,
    pub(crate) video_only: bool,
}

pub(crate) struct FlatRefreshResult {
    pub(crate) generation: u64,
    pub(crate) directory: PathBuf,
    pub(crate) images: Vec<PathBuf>,
}

#[derive(Clone, Copy)]
pub(crate) struct ImageViewState {
    pub(crate) zoom: f32,
    pub(crate) offset: egui::Vec2,
}

pub(crate) struct ClipIndex {
    pub(crate) by_file: HashMap<Arc<str>, Vec<usize>>,
    pub(crate) entries: Vec<VectorEntry>,
    pub(crate) dim: usize,
    pub(crate) file_count: usize,
}

#[derive(Default)]
pub(crate) struct FaceIndex {
    pub(crate) by_file: HashMap<Arc<str>, Vec<usize>>,
    pub(crate) entries: Vec<FaceEntry>,
    pub(crate) file_count: usize,
}

#[derive(Default)]
pub(crate) struct OcrIndex {
    pub(crate) entries: Vec<OcrEntry>,
    pub(crate) file_count: usize,
    pub(crate) vectors: Mutex<Option<Arc<Vec<VectorEntry>>>>,
}

#[derive(Clone)]
pub(crate) struct VectorEntry {
    pub(crate) file_name: Arc<str>,
    pub(crate) is_video: bool,
    pub(crate) timestamp_sec: f32,
    pub(crate) vector: Vec<f32>,
}

#[derive(Clone)]
pub(crate) struct FaceEntry {
    pub(crate) file_name: Arc<str>,
    pub(crate) is_video: bool,
    pub(crate) timestamp_sec: f32,
    pub(crate) vector: Vec<f32>,
}

#[derive(Clone)]
pub(crate) struct GallerySelection {
    pub(crate) path: PathBuf,
    pub(crate) db_filename: Option<String>,
    pub(crate) is_video: bool,
}

impl GallerySelection {
    pub(crate) fn matches(&self, path: &std::path::Path, db_filename: Option<&str>) -> bool {
        match (self.db_filename.as_deref(), db_filename) {
            (Some(selected), Some(candidate)) => selected == candidate,
            _ => self.path == path,
        }
    }
}

#[derive(Clone)]
pub(crate) struct FaceDetail {
    pub(crate) vector: Vec<f32>,
    pub(crate) bbox: [f32; 4],
}

pub(crate) struct FaceComparisonResult {
    pub(crate) paths: Vec<PathBuf>,
    pub(crate) active_index: usize,
    pub(crate) overlay_boxes: Vec<(PathBuf, [f32; 4])>,
    pub(crate) summary: String,
}

pub(crate) struct MetadataLoadResult {
    pub(crate) generation: u64,
    pub(crate) path: PathBuf,
    pub(crate) exif_data: String,
    pub(crate) chunks: Vec<FileChunk>,
    pub(crate) load_exif: bool,
    pub(crate) load_layout: bool,
}

pub(crate) struct MetadataLoadRequest {
    pub(crate) logical_path: PathBuf,
    pub(crate) inspect_path: PathBuf,
    pub(crate) generation: u64,
    pub(crate) load_exif: bool,
    pub(crate) load_layout: bool,
}

pub(crate) struct MetadataJobQueueState {
    pub(crate) pending: Option<MetadataLoadRequest>,
    pub(crate) shutdown: bool,
}

pub(crate) struct MetadataJobQueue {
    pub(crate) state: Mutex<MetadataJobQueueState>,
    pub(crate) wake: Condvar,
}

impl Default for MetadataJobQueue {
    fn default() -> Self {
        Self {
            state: Mutex::new(MetadataJobQueueState {
                pending: None,
                shutdown: false,
            }),
            wake: Condvar::new(),
        }
    }
}

#[derive(Clone, Default)]
pub(crate) struct ShutdownCleanup {
    workers: Arc<Mutex<Vec<std::thread::JoinHandle<()>>>>,
}

impl ShutdownCleanup {
    // Only move CPU-owned resources here, never window or graphics objects.
    pub(crate) fn defer<T: Send + 'static>(&self, resource: T) -> std::io::Result<()> {
        let worker = std::thread::Builder::new()
            .name("iris-shutdown-cleanup".to_string())
            .spawn(move || drop(resource))?;
        self.workers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(worker);
        Ok(())
    }

    // Called after eframe has destroyed the window, before native libraries exit.
    pub(crate) fn finish(&self) {
        let workers = std::mem::take(
            &mut *self
                .workers
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
        for worker in workers {
            if worker.join().is_err() {
                eprintln!("Iris: background shutdown cleanup panicked.");
            }
        }
    }
}

pub(crate) struct SemanticSearchWorkerResult {
    pub(crate) generation: u64,
    pub(crate) mode: SearchMode,
    pub(crate) rows: Vec<SearchResult>,
    pub(crate) match_threshold: f32,
    pub(crate) took_ms: u128,
    pub(crate) indexed_items: usize,
    pub(crate) folder_scope: String,
    pub(crate) display_label: String,
    pub(crate) details: Option<String>,
}

pub(crate) struct SemanticDateSortWorkerResult {
    pub(crate) generation: u64,
    pub(crate) order: SemanticResultOrder,
    pub(crate) mode: SearchMode,
    pub(crate) rows: Vec<SearchResult>,
    pub(crate) status: String,
    pub(crate) took_ms: u128,
}

pub(crate) struct FilenameSearchWorkerResult {
    pub(crate) generation: u64,
    pub(crate) gallery_generation: u64,
    pub(crate) matches: Vec<usize>,
}

#[derive(Clone)]
pub(crate) struct OcrEntry {
    pub(crate) file_name: Arc<str>,
    pub(crate) is_video: bool,
    pub(crate) timestamp_sec: f32,
    pub(crate) text_lower: String,
}

#[derive(Clone)]
pub(crate) struct SearchResult {
    pub(crate) rank: usize,
    pub(crate) score: f32,
    pub(crate) file_name: String,
    pub(crate) is_video: bool,
    pub(crate) timestamp_sec: f32,
    pub(crate) media_path: Option<PathBuf>,
    pub(crate) ocr_term_hits: usize,
    pub(crate) ocr_query_terms: usize,
    pub(crate) ocr_phrase_query: bool,
}

#[derive(Clone)]
pub(crate) enum PendingSearchRequest {
    Similar {
        db_file_name: Option<String>,
        media_path: PathBuf,
        is_video: bool,
        timestamp_sec: f32,
    },
    Person {
        db_file_name: Option<String>,
        media_path: PathBuf,
        is_video: bool,
    },
}

pub(crate) struct OnDemandEmbedResult {
    pub(crate) request: PendingSearchRequest,
    pub(crate) clip_vector: Option<Vec<f32>>,
    pub(crate) face_vectors: Vec<Vec<f32>>,
}

pub(crate) struct SiftRepairResult {
    pub(crate) summary: String,
    pub(crate) files: usize,
}

pub(crate) struct SiftAlignAllResult {
    pub(crate) reference: PathBuf,
    pub(crate) aligned_paths: HashMap<PathBuf, PathBuf>,
    pub(crate) summary: String,
    pub(crate) details: Vec<String>,
    pub(crate) output_dir: PathBuf,
}

#[derive(Clone)]
pub(crate) struct SimilarFile {
    pub(crate) file_name: String,
    pub(crate) is_video: bool,
    pub(crate) similarity_pct: Option<f32>,
}

#[derive(Clone)]
pub(crate) struct VideoFramePhash {
    pub(crate) timestamp_sec: f32,
    pub(crate) phash: u64,
}

#[derive(Clone, Default)]
pub(crate) struct SiftInfo {
    pub(crate) match_file: Option<String>,
    pub(crate) score: Option<f32>,
    pub(crate) inliers: Option<i32>,
    pub(crate) good_matches: Option<i32>,
    pub(crate) inlier_ratio: Option<f32>,
    pub(crate) checked: Option<bool>,
}

pub(crate) fn valid_sift_link(info: &SiftInfo) -> bool {
    info.checked == Some(true)
        && info.match_file.is_some()
        && info.inliers.unwrap_or(0) >= 10
        && info.inlier_ratio.unwrap_or(0.0) >= 0.40
        && info.score.unwrap_or(0.0) >= 0.0
}

pub(crate) struct ClipTextEncoder {
    pub(crate) tokenizer: Tokenizer,
    pub(crate) session: Session,
    pub(crate) context_len: usize,
}

#[derive(Clone, Default)]
pub(crate) struct DuplicateDateIndex {
    pub(crate) source_mtime_by_file: Arc<HashMap<String, i64>>,
    pub(crate) phash_master_by_file: Arc<HashMap<String, String>>,
    pub(crate) phash_members_by_master: Arc<HashMap<String, Vec<String>>>,
    pub(crate) sift_root_by_file: Arc<HashMap<String, String>>,
    pub(crate) sift_members_by_root: Arc<HashMap<String, Vec<String>>>,
}

#[derive(Clone, Copy)]
pub(crate) struct IndexedMediaInfo {
    pub(crate) bytes: u64,
    pub(crate) dimensions: Option<(u32, u32)>,
}

pub(crate) struct DatabaseIndices {
    pub(crate) clip_index: Arc<ClipIndex>,
    pub(crate) face_index: Arc<FaceIndex>,
    pub(crate) ocr_index: Arc<OcrIndex>,
    pub(crate) clip_embedded_files: Arc<HashSet<String>>,
    pub(crate) ocr_embedded_files: Arc<HashSet<String>>,
    pub(crate) similar_by_master: HashMap<String, Vec<SimilarFile>>,
    pub(crate) source_mtime_by_file: Arc<HashMap<String, i64>>,
    pub(crate) media_info: Arc<HashMap<String, IndexedMediaInfo>>,
    pub(crate) phash_master_by_file: Arc<HashMap<String, String>>,
    pub(crate) phash_members_by_master: Arc<HashMap<String, Vec<String>>>,
    pub(crate) phash_by_file: HashMap<String, u64>,
    pub(crate) video_frame_phashes_by_file: HashMap<String, Vec<VideoFramePhash>>,
    pub(crate) sift_info_by_file: HashMap<String, SiftInfo>,
    pub(crate) sift_root_by_file: Arc<HashMap<String, String>>,
    pub(crate) sift_members_by_root: Arc<HashMap<String, Vec<String>>>,
    pub(crate) skipped_processing_files: Arc<HashSet<String>>,
    pub(crate) basename_to_db_filename: Arc<HashMap<String, Vec<String>>>,
}

impl DatabaseIndices {
    pub(crate) fn duplicate_date_index(&self) -> DuplicateDateIndex {
        DuplicateDateIndex {
            source_mtime_by_file: Arc::clone(&self.source_mtime_by_file),
            phash_master_by_file: Arc::clone(&self.phash_master_by_file),
            phash_members_by_master: Arc::clone(&self.phash_members_by_master),
            sift_root_by_file: Arc::clone(&self.sift_root_by_file),
            sift_members_by_root: Arc::clone(&self.sift_members_by_root),
        }
    }
}

pub(crate) struct SupplementalDbData {
    pub(crate) ocr_index: OcrIndex,
    pub(crate) ocr_embedded_files: HashSet<String>,
    pub(crate) similar_by_master: HashMap<String, Vec<SimilarFile>>,
    pub(crate) source_mtime_by_file: HashMap<String, i64>,
    pub(crate) media_info: HashMap<String, IndexedMediaInfo>,
    pub(crate) phash_master_by_file: HashMap<String, String>,
    pub(crate) phash_members_by_master: HashMap<String, Vec<String>>,
    pub(crate) phash_by_file: HashMap<String, u64>,
    pub(crate) video_frame_phashes_by_file: HashMap<String, Vec<VideoFramePhash>>,
    pub(crate) sift_info_by_file: HashMap<String, SiftInfo>,
    pub(crate) sift_root_by_file: HashMap<String, String>,
    pub(crate) sift_members_by_root: HashMap<String, Vec<String>>,
    pub(crate) skipped_processing_files: HashSet<String>,
}

pub(crate) type BasenameIndex = HashMap<String, Vec<String>>;
pub(crate) struct LoadedClip {
    pub(crate) index: ClipIndex,
    pub(crate) embedded_files: HashSet<String>,
    pub(crate) basenames: Arc<BasenameIndex>,
}
pub(crate) enum DatabaseLoadMessage {
    ClipReady(Result<LoadedClip, String>),
    SupplementalReady(Result<(SupplementalDbData, BasenameIndex), String>),
}

#[derive(Clone, Copy)]
pub(crate) enum CropDragMode {
    New,
    Move,
    Left,
    Right,
    Top,
    Bottom,
    TopLeft,
    TopRight,
    BottomLeft,
    BottomRight,
}

pub(crate) struct ImageEditor {
    pub(crate) source_path: PathBuf,
    pub(crate) image: image::DynamicImage,
    pub(crate) texture: egui::TextureHandle,
    pub(crate) ink: super::editor_ink::EditorInk,
    pub(crate) rotation_degrees: f32,
    pub(crate) view: ImageViewState,
    pub(crate) use_viewer_viewport: bool,
    pub(crate) crop_min: egui::Pos2,
    pub(crate) crop_max: egui::Pos2,
    pub(crate) crop_drag_mode: Option<CropDragMode>,
    pub(crate) crop_drag_origin: egui::Pos2,
    pub(crate) crop_drag_initial_min: egui::Pos2,
    pub(crate) crop_drag_initial_max: egui::Pos2,
    pub(crate) status: String,
}

pub(crate) struct EditorSource {
    pub(crate) path: PathBuf,
    pub(crate) source: PathBuf,
    pub(crate) rotation: f32,
    pub(crate) image: image::DynamicImage,
    pub(crate) preview: egui::ColorImage,
}

pub(crate) struct SidePanelResize {
    pub(crate) original_width: f32,
    pub(crate) target_width: f32,
    pub(crate) added_width: f32,
}

#[derive(Clone, Copy)]
pub(crate) struct SidePanelTransition {
    pub(crate) opening: bool,
    pub(crate) target_width: f32,
    pub(crate) deadline: Instant,
}

pub(crate) struct ImageViewer {
    pub(crate) advanced_clip: super::ui::advanced_search::AdvancedClipState,
    pub(crate) diagnostics: DiagnosticState,
    pub(crate) shutdown_cleanup: ShutdownCleanup,
    pub(crate) desktop: DesktopIntegration,
    pub(crate) images: Vec<PathBuf>,
    pub(crate) current_index: usize,
    pub(crate) comparison_paths: Option<Vec<PathBuf>>,
    pub(crate) comparison_view_states: HashMap<PathBuf, ImageViewState>,
    pub(crate) comparison_sync_view: bool,
    pub(crate) comparison_aligned_paths: HashMap<PathBuf, PathBuf>,
    pub(crate) comparison_alignment_temp_dir: Option<PathBuf>,
    pub(crate) comparison_alignment_status: String,
    pub(crate) comparison_path_dialog_open: bool,
    pub(crate) comparison_path_input: String,
    pub(crate) zoom: f32,
    pub(crate) offset: egui::Vec2,
    pub(crate) exif_data: String,
    pub(crate) side_panel_metadata_path: Option<PathBuf>,
    pub(crate) side_panel_layout_path: Option<PathBuf>,
    pub(crate) show_exif: bool,
    pub(crate) side_panel_resize: Option<SidePanelResize>,
    pub(crate) side_panel_transition: Option<SidePanelTransition>,
    pub(crate) chunks: Vec<FileChunk>,
    pub(crate) viewport_bg: Option<egui::Color32>,
    pub(crate) pending_initial_window_size: Option<egui::Vec2>,
    pub(crate) rx: Receiver<OpenRequest>,
    pub(crate) show_grid: bool,
    pub(crate) recursive_images: Arc<Vec<PathBuf>>,
    pub(crate) recursive_video_indices: Vec<usize>,
    pub(crate) gallery_thumbnail_scale: f32,
    pub(crate) gallery_scroll_to_top: bool,
    pub(crate) grid_loading: bool,
    pub(crate) recursive_rx: Option<Receiver<super::media_scan::ScanUpdate>>,
    pub(crate) recursive_scan_token: Arc<AtomicU64>,
    pub(crate) recursive_scan_generation: u64,
    pub(crate) back_target_is_gallery: bool,
    pub(crate) navigation_buttons: super::runtime::NavigationButtons,
    pub(crate) side_panel_mode: SidePanelMode,
    pub(crate) exif_search: String,
    pub(crate) open_target: PathBuf,
    pub(crate) open_target_is_dir: bool,
    pub(crate) flat_loading: bool,
    pub(crate) flat_refresh_in_flight: bool,
    pub(crate) flat_refresh_generation: u64,
    pub(crate) flat_last_refresh_check: Instant,
    pub(crate) flat_directory_mtime: Option<SystemTime>,
    pub(crate) flat_images_shared: Arc<Mutex<Option<FlatRefreshResult>>>,
    pub(crate) current_dimensions: String,
    pub(crate) current_file_size: String,
    pub(crate) ctx_shared: Arc<Mutex<Option<egui::Context>>>,
    pub(crate) thumbnail_loader: ThumbnailLoader,
    pub(crate) viewer_textures: HashMap<PathBuf, ViewerTexture>,
    pub(crate) viewer_source_sizes: HashMap<PathBuf, [u32; 2]>,
    pub(crate) viewer_detail: ViewerDetail,
    pub(crate) viewer_sampling: ViewerSampling,
    pub(crate) viewer_texture_loading: HashSet<PathBuf>,
    pub(crate) viewer_texture_failed: HashSet<PathBuf>,
    pub(crate) viewer_texture_retry_at: HashMap<PathBuf, Instant>,
    pub(crate) viewer_texture_revisions: HashMap<PathBuf, u64>,
    pub(crate) viewer_texture_rx:
        std::sync::mpsc::Receiver<(PathBuf, u64, Result<ViewerPreview, String>)>,
    pub(crate) viewer_texture_tx:
        std::sync::mpsc::Sender<(PathBuf, u64, Result<ViewerPreview, String>)>,
    pub(crate) video_duration_cache: std::cell::RefCell<HashMap<PathBuf, Option<VideoMetadata>>>,
    pub(crate) video_duration_requests: std::cell::RefCell<Vec<PathBuf>>,
    pub(crate) video_duration_loading: Option<(PathBuf, Arc<std::sync::atomic::AtomicBool>)>,
    pub(crate) video_duration_rx: std::sync::mpsc::Receiver<(PathBuf, Option<VideoMetadata>)>,
    pub(crate) video_duration_tx: std::sync::mpsc::Sender<(PathBuf, Option<VideoMetadata>)>,
    pub(crate) clip_encoder: Arc<Mutex<Option<ClipTextEncoder>>>,
    pub(crate) filename_search_token: Arc<AtomicU64>,
    pub(crate) search_token: Arc<AtomicU64>,
    pub(crate) faces_loaded: bool,
    pub(crate) face_index_rx: Option<Receiver<Result<FaceIndex, String>>>,
    pub(crate) db_loaded: bool,
    pub(crate) db_loading: bool,
    pub(crate) db_supplemental_loaded: bool,
    pub(crate) db_supplemental_loading: bool,
    pub(crate) db_failed: bool,
    pub(crate) db_rx: Option<Receiver<DatabaseLoadMessage>>,
    pub(crate) db_indices: Option<DatabaseIndices>,
    pub(crate) semantic_query: String,
    pub(crate) search_history: Vec<SearchSnapshot>,
    pub(crate) search_forward_history: Vec<SearchSnapshot>,
    pub(crate) gallery_image_forward: Option<GalleryImageSnapshot>,
    pub(crate) gallery_scan_generation: u64,
    pub(crate) gallery_filter_cache_key: Option<GalleryFilterKey>,
    pub(crate) gallery_filtered_indices: Arc<[usize]>,
    pub(crate) gallery_navigation_indices: Option<GalleryIndices>,
    pub(crate) gallery_navigation_paths: Option<Arc<Vec<PathBuf>>>,
    pub(crate) gallery_navigation_semantic: Option<Arc<Vec<SearchResult>>>,
    pub(crate) gallery_navigation_position: usize,
    pub(crate) applied_filename_query: String,
    pub(crate) filename_search_results: Option<Vec<usize>>,
    pub(crate) semantic_folder: String,
    pub(crate) semantic_match_threshold: f32,
    pub(crate) semantic_video_only: bool,
    pub(crate) semantic_result_order: SemanticResultOrder,
    pub(crate) semantic_mode: SearchMode,
    pub(crate) semantic_results: Arc<Vec<SearchResult>>,
    pub(crate) semantic_results_revision: u64,
    pub(crate) semantic_gallery_cache_key: Option<(u64, bool)>,
    pub(crate) semantic_gallery_indices: Arc<[usize]>,
    pub(crate) semantic_results_mode: Option<SearchMode>,
    pub(crate) semantic_status: String,
    pub(crate) pending_search_request: Option<PendingSearchRequest>,
    pub(crate) pending_semantic_search_mode: Option<SearchMode>,
    pub(crate) on_demand_embed_rx: Option<Receiver<Result<OnDemandEmbedResult, String>>>,
    pub(crate) compare_target: Option<PathBuf>,
    pub(crate) sift_pair_overlay: Option<String>,
    pub(crate) duplicate_panel: super::runtime::DuplicatePanel,
    pub(crate) exif_layout: Option<(String, egui::Color32, Arc<egui::Galley>)>,
    pub(crate) expanded_duplicate_rows: HashSet<String>,
    pub(crate) sift_running: bool,
    pub(crate) sift_rx: Option<Receiver<Result<String, String>>>,
    pub(crate) sift_align_all_running: bool,
    pub(crate) sift_align_all_rx: Option<Receiver<Result<SiftAlignAllResult, String>>>,
    pub(crate) selected_grid_items: Vec<GallerySelection>,
    pub(crate) sift_repair_running: bool,
    pub(crate) sift_repair_rx: Option<Receiver<Result<SiftRepairResult, String>>>,
    pub(crate) face_compare_running: bool,
    pub(crate) face_compare_rx: Option<Receiver<Result<FaceComparisonResult, String>>>,
    pub(crate) face_overlay_boxes: HashMap<PathBuf, Vec<[f32; 4]>>,
    pub(crate) image_editor: Option<ImageEditor>,
    pub(crate) editor_loading: Option<Receiver<Result<EditorSource, String>>>,
    pub(crate) db_filename_by_path: HashMap<PathBuf, String>,
    pub(crate) missing_video_stills: std::cell::RefCell<HashMap<PathBuf, Instant>>,
    pub(crate) video_still_cache: std::cell::RefCell<HashMap<PathBuf, PathBuf>>,
    pub(crate) resolution_size_cache: std::cell::RefCell<HashMap<PathBuf, String>>,
    pub(crate) sidebar_info_requests: std::cell::RefCell<Vec<(PathBuf, bool)>>,
    pub(crate) sidebar_info_rx: Option<std::sync::mpsc::Receiver<(PathBuf, String)>>,
    pub(crate) db_filename_cache: std::cell::RefCell<HashMap<PathBuf, String>>,
    pub(crate) metadata_rx: std::sync::mpsc::Receiver<MetadataLoadResult>,
    pub(crate) metadata_worker_queue: Arc<MetadataJobQueue>,
    pub(crate) metadata_loading: bool,
    pub(crate) metadata_loading_path: Option<PathBuf>,
    pub(crate) metadata_loading_exif: bool,
    pub(crate) metadata_loading_layout: bool,
    pub(crate) metadata_generation: u64,
    pub(crate) semantic_search_rx: Option<Receiver<Result<SemanticSearchWorkerResult, String>>>,
    pub(crate) semantic_search_generation: u64,
    pub(crate) semantic_date_sort_rx: Option<Receiver<SemanticDateSortWorkerResult>>,
    pub(crate) semantic_date_sort_generation: u64,
    pub(crate) semantic_date_sort_token: Arc<AtomicU64>,
    pub(crate) filename_search_rx: Option<Receiver<FilenameSearchWorkerResult>>,
    pub(crate) filename_search_generation: u64,
    pub(crate) pending_similarity_source: Option<SearchResult>,
    pub(crate) pending_similarity_label: Option<String>,
    pub(crate) show_home_page: bool,
    pub(crate) home_listing: super::ui::home::HomeListing,
    pub(crate) home_current_dir: Option<PathBuf>,
    pub(crate) home_selected_dir: Option<PathBuf>,
    pub(crate) viewer_rotation_degrees: f32,
    pub(crate) viewer_rotation_path: Option<PathBuf>,
}

#[cfg(test)]
mod shutdown_tests {
    use super::*;
    use std::sync::mpsc;
    use std::time::Duration;

    struct BlockingDrop {
        started: mpsc::Sender<std::thread::ThreadId>,
        release: mpsc::Receiver<()>,
        completed: mpsc::Sender<()>,
    }

    impl Drop for BlockingDrop {
        fn drop(&mut self) {
            self.started.send(std::thread::current().id()).unwrap();
            self.release.recv_timeout(Duration::from_secs(5)).unwrap();
            self.completed.send(()).unwrap();
        }
    }

    #[test]
    fn shutdown_defers_slow_destructors_off_the_window_thread_and_waits_for_completion() {
        let cleanup = ShutdownCleanup::default();
        let (started_tx, started_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let (completed_tx, completed_rx) = mpsc::channel();
        cleanup
            .defer(BlockingDrop {
                started: started_tx,
                release: release_rx,
                completed: completed_tx,
            })
            .unwrap();
        let worker_thread = started_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_ne!(worker_thread, std::thread::current().id());
        assert!(matches!(
            completed_rx.try_recv(),
            Err(mpsc::TryRecvError::Empty)
        ));

        let (finished_tx, finished_rx) = mpsc::channel();
        let owner = cleanup.clone();
        let finisher = std::thread::spawn(move || {
            owner.finish();
            finished_tx.send(()).unwrap();
        });
        assert!(matches!(
            finished_rx.recv_timeout(Duration::from_millis(30)),
            Err(mpsc::RecvTimeoutError::Timeout)
        ));
        release_tx.send(()).unwrap();
        finished_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        completed_rx.try_recv().unwrap();
        finisher.join().unwrap();
        cleanup.finish();
    }

    #[test]
    fn shutdown_owner_collects_cleanup_from_cloned_handles() {
        struct DropNotice(mpsc::Sender<()>);
        impl Drop for DropNotice {
            fn drop(&mut self) {
                self.0.send(()).unwrap();
            }
        }

        let cleanup = ShutdownCleanup::default();
        let viewer = cleanup.clone();
        let (tx, rx) = mpsc::channel();
        cleanup.defer(DropNotice(tx.clone())).unwrap();
        viewer.defer(DropNotice(tx)).unwrap();
        drop(viewer);
        cleanup.finish();
        assert_eq!(rx.try_iter().count(), 2);
        cleanup.finish();
    }
}

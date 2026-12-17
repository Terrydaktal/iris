use super::*;
use crate::app::search::MediaDateRange;
use chrono::{Local, NaiveDate};
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError};

const REGION_BATCH: usize = 8;

#[derive(Clone, PartialEq)]
pub(crate) struct AdvancedClipInputs {
    pub(crate) enabled: bool,
    query: Option<(String, PathBuf)>,
    crop: Option<PathBuf>,
    from_date: String,
    through_date: String,
    region_percent: u8,
    top_only: bool,
}

impl Default for AdvancedClipInputs {
    fn default() -> Self {
        Self {
            enabled: false,
            query: None,
            crop: None,
            from_date: String::new(),
            through_date: String::new(),
            region_percent: 80,
            top_only: false,
        }
    }
}

impl AdvancedClipInputs {
    pub(crate) fn use_similarity_image(&mut self, request: &PendingSearchRequest, label: &str) {
        if let PendingSearchRequest::Similar {
            media_path,
            is_video: false,
            ..
        } = request
        {
            self.query = Some((label.to_owned(), media_path.clone()));
        }
    }

    pub(crate) fn date_range(&self) -> Result<MediaDateRange> {
        if self.enabled {
            MediaDateRange::parse(&self.from_date, &self.through_date)
        } else {
            Ok(MediaDateRange::default())
        }
    }

    pub(crate) fn has_clip_filters(&self) -> bool {
        self.enabled && self.filter_count(SearchMode::Clip) != 0
    }

    pub(super) fn filter_count(&self, mode: SearchMode) -> usize {
        usize::from(self.has_date_filter())
            + usize::from(mode == SearchMode::Clip && self.crop.is_some())
    }

    fn has_date_filter(&self) -> bool {
        !self.from_date.trim().is_empty() || !self.through_date.trim().is_empty()
    }
}

enum AdvancedClipQuery {
    Text(String),
    Media {
        path: PathBuf,
        key: Option<String>,
        is_video: bool,
    },
}

struct AdvancedClipRequest {
    query: AdvancedClipQuery,
    crop: Option<PathBuf>,
    dates: MediaDateRange,
    region_percent: u8,
    top_only: bool,
    folder: String,
    clip_threshold: f32,
    video_only: bool,
}

#[derive(Default)]
pub(crate) struct AdvancedClipState {
    pub(crate) inputs: AdvancedClipInputs,
    pending: Option<AdvancedClipRequest>,
    running: Option<Arc<RegionWork>>,
    submitted_threshold: Option<f32>,
}

#[derive(Default)]
pub(crate) struct RegionUpdates {
    pub(crate) progress: Option<String>,
    pub(crate) matches: Vec<SearchResult>,
}

#[derive(Default)]
struct RegionWork {
    cancelled: AtomicBool,
    updates: Mutex<RegionUpdates>,
}

impl RegionWork {
    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed)
    }

    fn report(&self, ctx: &egui::Context, status: String) {
        if let Ok(mut updates) = self.updates.lock() {
            updates.progress = Some(status);
        }
        ctx.request_repaint();
    }

    fn publish_match(&self, ctx: &egui::Context, row: &SearchResult) {
        if let Ok(mut updates) = self.updates.lock() {
            updates.matches.push(row.clone());
        }
        ctx.request_repaint();
    }

    fn check(&self) -> Result<()> {
        if self.is_cancelled() {
            bail!("Region search cancelled");
        }
        Ok(())
    }
}

impl AdvancedClipState {
    pub(crate) fn busy(&self) -> bool {
        self.pending.is_some() || self.running.is_some()
    }

    pub(crate) fn cancel(&mut self) {
        self.pending = None;
        self.submitted_threshold = None;
        if let Some(work) = self.running.take() {
            work.cancelled.store(true, Ordering::Relaxed);
        }
    }

    pub(crate) fn finish(&mut self) {
        self.running = None;
        self.submitted_threshold = None;
    }

    pub(crate) fn take_updates(&self) -> Option<RegionUpdates> {
        Some(std::mem::take(
            &mut *self.running.as_ref()?.updates.lock().ok()?,
        ))
    }

    pub(crate) fn cutoff_needs_apply(&self, threshold: f32) -> bool {
        self.submitted_threshold.is_some_and(|old| old != threshold)
    }
}

impl Drop for AdvancedClipState {
    fn drop(&mut self) {
        self.cancel();
    }
}

impl ImageViewer {
    pub(crate) fn draw_advanced_search_inputs(&mut self, ui: &mut egui::Ui) -> bool {
        ui.horizontal_wrapped(|ui| {
            let submit = draw_date_filter(ui, &mut self.advanced_clip.inputs);
            if self.semantic_mode == SearchMode::Clip {
                self.draw_crop_filter(ui);
            }
            submit
        })
        .inner
    }

    fn draw_crop_filter(&mut self, ui: &mut egui::Ui) {
        enum CropAction {
            Choose,
            Paste,
            Remove,
        }

        let crop = self.advanced_clip.inputs.crop.clone();
        let button = if crop.is_some() {
            "Required crop"
        } else {
            "Add crop"
        };
        let mut action = None;
        ui.menu_button(button, |ui| {
            for (label, option) in [
                ("Choose image...", CropAction::Choose),
                ("Paste image", CropAction::Paste),
            ] {
                if ui.button(label).clicked() {
                    action = Some(option);
                    ui.close();
                }
            }
        })
        .response
        .on_hover_text("Only keep results that contain this image crop.");
        if let Some(path) = crop.as_deref() {
            ui.horizontal(|ui| {
                self.draw_thumbnail_async(ui, path, None, 22.0);
                if ui
                    .small_button("×")
                    .on_hover_text("Remove required crop")
                    .clicked()
                {
                    action = Some(CropAction::Remove);
                }
            })
            .response
            .on_hover_text(if is_clipboard_image_path(path) {
                "Clipboard image".into()
            } else {
                path.to_string_lossy()
            });
            let inputs = &mut self.advanced_clip.inputs;
            ui.add(
                egui::Slider::new(&mut inputs.region_percent, 50..=100)
                    .text("Min region match")
                    .suffix("%"),
            )
            .on_hover_text(
                "Minimum visual correlation to the crop. Separate from the CLIP threshold.",
            );
            ui.checkbox(&mut inputs.top_only, "Top third only");
        }
        match action {
            Some(CropAction::Choose) => {
                if let Some(path) = choose_search_image("Required crop") {
                    self.advanced_clip.inputs.crop = Some(path);
                }
            }
            Some(CropAction::Paste) => match save_clipboard_image_to_temp(None) {
                Ok(Some(path)) => self.advanced_clip.inputs.crop = Some(path),
                Ok(None) => self.semantic_status = "There is no image in the clipboard.".into(),
                Err(error) => self.semantic_status = format!("Could not paste image: {error}"),
            },
            Some(CropAction::Remove) => self.advanced_clip.inputs.crop = None,
            None => {}
        }
    }

    pub(crate) fn submit_advanced_clip(&mut self, ctx: &egui::Context) {
        self.start_advanced_clip(ctx, true);
    }

    pub(crate) fn reapply_advanced_cutoff(&mut self, ctx: &egui::Context) {
        if self
            .advanced_clip
            .cutoff_needs_apply(self.semantic_match_threshold)
        {
            self.start_advanced_clip(ctx, false);
        }
    }

    fn start_advanced_clip(&mut self, ctx: &egui::Context, remember: bool) {
        let inputs = &self.advanced_clip.inputs;
        let dates = match inputs.date_range() {
            Ok(dates) => dates,
            Err(error) => {
                self.semantic_status = error.to_string();
                return;
            }
        };
        let text = self.semantic_query.trim();
        if text.is_empty() {
            self.semantic_status = "Enter a search phrase or choose a CLIP image first.".into();
            return;
        }
        let query =
            if let Some((_, path)) = inputs.query.as_ref().filter(|(label, _)| label == text) {
                AdvancedClipQuery::Media {
                    path: path.clone(),
                    key: self.gallery_db_filename(path),
                    is_video: false,
                }
            } else if let Some(PendingSearchRequest::Similar {
                media_path,
                db_file_name,
                is_video,
                ..
            }) = self.clip_query_to_pending_request(text)
            {
                AdvancedClipQuery::Media {
                    path: media_path,
                    key: db_file_name,
                    is_video,
                }
            } else {
                AdvancedClipQuery::Text(text.to_owned())
            };
        let request = AdvancedClipRequest {
            query,
            crop: inputs.crop.clone(),
            dates,
            region_percent: inputs.region_percent,
            top_only: inputs.top_only,
            folder: self.effective_semantic_folder(),
            clip_threshold: self.semantic_match_threshold,
            video_only: self.semantic_video_only,
        };
        if remember {
            self.push_search_history();
        }
        self.invalidate_background_searches();
        self.on_demand_embed_rx = None;
        self.pending_search_request = None;
        self.clear_semantic_results();
        self.semantic_results_mode = Some(SearchMode::Clip);
        self.pending_semantic_search_mode = None;
        self.advanced_clip.submitted_threshold = Some(request.clip_threshold);
        self.advanced_clip.pending = Some(request);
        if self.db_loaded {
            self.run_pending_advanced_clip(ctx);
        } else {
            self.pending_semantic_search_mode = Some(SearchMode::Clip);
            self.semantic_status = "Loading AI DB for advanced CLIP search...".into();
            self.db_failed = false;
            if !self.db_loading {
                self.start_lazy_db_load(ctx);
            }
        }
        ctx.request_repaint();
    }

    pub(crate) fn run_pending_advanced_clip(&mut self, ctx: &egui::Context) -> bool {
        let Some(request) = self.advanced_clip.pending.take() else {
            return false;
        };
        let Some(indices) = &self.db_indices else {
            self.semantic_status = "AI database index is not loaded.".into();
            return true;
        };
        let index = Arc::clone(&indices.clip_index);
        let generation = self.semantic_search_generation;
        let ctx = ctx.clone();
        let sift = Arc::clone(&indices.sift_root_by_file);
        let encoder = Arc::clone(&self.clip_encoder);
        let diagnostics = self.diagnostics.clone();
        let work = Arc::new(RegionWork::default());
        self.advanced_clip.running = Some(Arc::clone(&work));
        let (tx, rx) = std::sync::mpsc::channel();
        self.semantic_search_rx = Some(rx);
        self.semantic_status = "Preparing advanced CLIP search...".into();
        std::thread::spawn(move || {
            let task = diagnostics.task_guard("advanced_clip_region_search");
            let result = run_advanced_clip(
                request,
                &index,
                generation,
                &work,
                &ctx,
                &get_db_roots(),
                &get_db_dir(),
                &sift,
                |query| super::search::encode_clip_text(&encoder, query, || work.is_cancelled()),
            );
            if !work.cancelled.load(Ordering::Relaxed) {
                let _ = tx.send(result.map_err(|err| format!("{err:#}")));
                ctx.request_repaint();
            }
            task.complete();
        });
        true
    }
}

fn choose_search_image(label: &str) -> Option<PathBuf> {
    rfd::FileDialog::new()
        .set_title(label)
        .add_filter(
            "Images",
            &[
                "jpg", "jpeg", "png", "webp", "bmp", "gif", "tif", "tiff", "avif",
            ],
        )
        .pick_file()
}

fn draw_date_filter(ui: &mut egui::Ui, inputs: &mut AdvancedClipInputs) -> bool {
    let from = inputs.from_date.trim();
    let through = inputs.through_date.trim();
    let label = if !inputs.has_date_filter() {
        "Any date".to_owned()
    } else if MediaDateRange::parse(from, through).is_err() {
        // Don't echo arbitrary text from the edit fields in the toolbar.
        "Custom dates".to_owned()
    } else {
        match (from.is_empty(), through.is_empty()) {
            (false, false) => format!("{from} to {through}"),
            (false, true) => format!("From {from}"),
            (true, false) => format!("Through {through}"),
            (true, true) => unreachable!(),
        }
    };
    let toggle = ui.button(format!("Date range: {label}")).on_hover_text(
        "Both dates are inclusive. Uses the earliest EXIF, filesystem, or filename date.",
    );
    let id = toggle.id.with("date-range-open");
    let mut open = ui.data(|data| data.get_temp::<bool>(id).unwrap_or(false));
    open ^= toggle.clicked();
    // The calendar opens its own floating area, outside this popover's bounds.
    let submit = egui::Popup::from_response(&toggle)
        .open_bool(&mut open)
        .close_behavior(egui::PopupCloseBehavior::IgnoreClicks)
        .show(|ui| {
            let from = ui
                .horizontal(|ui| edit_date_bound(ui, "From", &mut inputs.from_date))
                .inner;
            let through = ui
                .horizontal(|ui| edit_date_bound(ui, "Through", &mut inputs.through_date))
                .inner;
            ui.horizontal(|ui| {
                if ui
                    .add_enabled(inputs.has_date_filter(), egui::Button::new("Clear dates"))
                    .clicked()
                {
                    inputs.from_date.clear();
                    inputs.through_date.clear();
                }
                if ui.button("Done").clicked() || from || through {
                    ui.close();
                }
            });
            from || through
        })
        .is_some_and(|popup| popup.inner);
    ui.data_mut(|data| data.insert_temp(id, open));
    submit
}

fn edit_date_bound(ui: &mut egui::Ui, label: &'static str, text: &mut String) -> bool {
    ui.push_id(label, |ui| {
        ui.add_sized(
            [52.0, ui.spacing().interact_size.y],
            egui::Label::new(label),
        );
        let response = ui.add(
            egui::TextEdit::singleline(text)
                .hint_text("YYYY-MM-DD")
                .desired_width(85.0),
        );
        let mut date = NaiveDate::parse_from_str(text.trim(), "%Y-%m-%d")
            .unwrap_or_else(|_| Local::now().date_naive());
        if ui
            .add(
                egui_extras::DatePickerButton::new(&mut date)
                    .format("Calendar")
                    .show_icon(false),
            )
            .changed()
        {
            *text = date.to_string();
        }
        text_edit_enter_pressed(&response)
    })
    .inner
}

fn run_advanced_clip(
    request: AdvancedClipRequest,
    index: &ClipIndex,
    generation: u64,
    work: &RegionWork,
    ctx: &egui::Context,
    roots: &HashMap<String, PathBuf>,
    db_dir: &Path,
    sift: &HashMap<String, String>,
    encode_text: impl FnOnce(&str) -> Result<Vec<f32>>,
) -> Result<SemanticSearchWorkerResult> {
    let started = Instant::now();
    let mut matcher = request
        .crop
        .as_ref()
        .map(|crop| RegionProcess::start(crop, request.region_percent, request.top_only, work))
        .transpose()?;
    work.check()?;
    let vector = match &request.query {
        AdvancedClipQuery::Text(text) => encode_text(text)?,
        AdvancedClipQuery::Media {
            path,
            key,
            is_video,
        } => {
            let stored = key.as_deref().and_then(|key| {
                index
                    .by_file
                    .get(key)?
                    .iter()
                    .map(|&i| &index.entries[i])
                    .filter(|entry| entry.is_video == *is_video)
                    .min_by(|a, b| a.timestamp_sec.total_cmp(&b.timestamp_sec))
            });
            if let Some(entry) = stored {
                entry.vector.clone()
            } else {
                if *is_video {
                    bail!("No indexed CLIP still was found for the query video");
                }
                work.report(
                    ctx,
                    "Computing the CLIP embedding for the query image...".into(),
                );
                compute_on_demand_embeddings(path, true, false)?
                    .0
                    .ok_or_else(|| anyhow!("No CLIP embedding was produced for the query image"))?
            }
        }
    };
    if vector.len() != index.dim {
        bail!(
            "Query embedding has {} dimensions, but the index expects {}",
            vector.len(),
            index.dim
        );
    }
    work.check()?;
    work.report(
        ctx,
        "Finding CLIP candidates in the selected folder...".into(),
    );
    // Use the exact scoped index search so region filtering is not limited by an ANN shortlist.
    let rows = crate::app::search::search_index_in_roots(
        &index.entries,
        &vector,
        request.clip_threshold,
        request.video_only,
        &request.folder,
        roots,
        &|| work.is_cancelled(),
    );
    work.check()?;
    let total = rows.len();
    let mut matches = Vec::new();
    let mut seen_paths = HashSet::new();
    let mut seen_groups = HashSet::new();
    let mut kept = 0;
    let mut unreadable = 0;
    let mut done = 0;
    let mut eligible = 0;
    let clip_percent = request.clip_threshold * 100.0;
    let stage = match (request.dates.is_active(), matcher.is_some()) {
        (true, true) => "Checking dates and crop",
        (true, false) => "Checking dates",
        _ => "Checking crop",
    };
    work.report(
        ctx,
        format!("{stage}: 0/{total} candidates at or above {clip_percent:.0}% CLIP"),
    );
    let mut last_report = Instant::now();
    let prepare = |batch: &[SearchResult], matcher: Option<&mut RegionProcess>| -> Result<_> {
        work.check()?;
        let selected = batch
            .iter()
            .enumerate()
            .filter_map(|(i, row)| {
                let source = resolve_source_path(roots, &row.file_name).ok();
                if request.dates.is_active()
                    && !source
                        .as_deref()
                        .is_some_and(|path| request.dates.matches(path, row.is_video))
                {
                    return None;
                }
                Some((i, source))
            })
            .collect::<Vec<_>>();
        work.check()?;
        if let Some(matcher) = matcher
            && !selected.is_empty()
        {
            let stills = selected
                .iter()
                .map(|(i, _)| {
                    let row = &batch[*i];
                    row.is_video
                        .then(|| {
                            resolve_media_path(roots, db_dir, &row.file_name, row.timestamp_sec)
                                .ok()
                                .filter(|path| !is_video_path(path))
                        })
                        .flatten()
                })
                .collect::<Vec<_>>();
            matcher.send_paths(selected.iter().zip(&stills).map(|((i, source), still)| {
                if batch[*i].is_video {
                    still.as_deref()
                } else {
                    source.as_deref()
                }
            }))?;
        }
        Ok(selected)
    };
    // Preserve CLIP order in the input and in the streamed replies, even when the helper
    // checks a few candidates in parallel.
    let mut batches = rows.chunks(REGION_BATCH);
    let paired = crate::app::preview_store::paired();
    let mut selected = batches
        .next()
        .map(|batch| prepare(batch, matcher.as_mut()))
        .transpose()?;
    for batch in rows.chunks(REGION_BATCH) {
        let current = selected.take().unwrap_or_default();
        selected = batches
            .next()
            .map(|batch| prepare(batch, matcher.as_mut()))
            .transpose()?;
        eligible += current.len();
        for (idx, source_path) in current {
            let candidate = &batch[idx];
            let matched = match &mut matcher {
                Some(matcher) => matcher.read_score(work)?,
                None => Some(true),
            };
            match matched {
                Some(true) => {
                    kept += 1;
                    let Some(path) = source_path else {
                        continue;
                    };
                    let group = (!candidate.is_video)
                        .then(|| sift.get(&candidate.file_name))
                        .flatten();
                    if !paired.get(&path).is_some_and(|pair| pair.hides(&path))
                        && !seen_paths.contains(&path)
                        && group.is_none_or(|group| !seen_groups.contains(group))
                    {
                        seen_paths.insert(path.clone());
                        if let Some(group) = group {
                            seen_groups.insert(group.clone());
                        }
                        let mut row = candidate.clone();
                        row.media_path = Some(path);
                        row.rank = matches.len() + 1;
                        work.publish_match(ctx, &row);
                        matches.push(row);
                    }
                }
                Some(false) => {}
                None => unreadable += 1,
            }
        }
        done += batch.len();
        if last_report.elapsed() >= Duration::from_millis(150) {
            work.report(
                ctx,
                format!("{stage}: {done}/{total} candidates at or above {clip_percent:.0}% CLIP, {} shown", matches.len()),
            );
            last_report = Instant::now();
        }
    }
    work.check()?;
    Ok(SemanticSearchWorkerResult {
        generation,
        mode: SearchMode::Clip,
        rows: matches,
        match_threshold: request.clip_threshold,
        took_ms: started.elapsed().as_millis(),
        indexed_items: index.entries.len(),
        folder_scope: if request.folder.is_empty() {
            "all indexed folders".into()
        } else {
            request.folder
        },
        display_label: if matcher.is_some() { "CLIP + region" } else { "CLIP" }.into(),
        details: Some([
            request.dates.is_active().then(|| format!("Date range: {eligible}/{total} passed.")),
            matcher.is_some().then(|| format!(
                "Crop: {kept}/{eligible} passed at {}% ({} unreadable or without a video still).",
                request.region_percent, unreadable
            )),
        ].into_iter().flatten().collect::<Vec<_>>().join(" ")),
    })
}

struct RegionProcess {
    child: Child,
    stdin: ChildStdin,
    replies: Receiver<std::io::Result<String>>,
}

fn region_python() -> PathBuf {
    let project = resolve_media_indexer_dir();
    let environment = std::env::var_os("UV_PROJECT_ENVIRONMENT")
        .map_or_else(|| project.join(".venv"), |env| project.join(env));
    environment.join(if cfg!(windows) {
        "Scripts/python.exe"
    } else {
        "bin/python"
    })
}

impl RegionProcess {
    fn start(crop: &Path, percent: u8, top_only: bool, work: &RegionWork) -> Result<Self> {
        work.check()?;
        let python = region_python();
        if !python.is_file() {
            bail!("Set up the media indexer environment with uv sync before using region search.");
        }
        let mut child = Command::new(python)
            .args(["-u", "-c", include_str!("../../../tools/region_match.py")])
            .arg(crop)
            .arg((f64::from(percent) / 100.0).to_string())
            .args(top_only.then_some("--top"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .context("Could not start the media indexer's region matcher")?;
        let stdin = child.stdin.take().expect("piped stdin");
        let stdout = BufReader::new(child.stdout.take().expect("piped stdout"));
        let (tx, replies) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            for reply in stdout.lines() {
                if tx.send(reply).is_err() {
                    break;
                }
            }
        });
        let process = Self {
            child,
            stdin,
            replies,
        };
        let hello = process.read_reply(work)?;
        if let Some(error) = hello.get("error").and_then(Value::as_str) {
            bail!("Could not use the required crop: {error}");
        }
        if hello.get("ready").and_then(Value::as_bool) != Some(true) {
            bail!("The region matcher did not start correctly");
        }
        Ok(process)
    }

    fn read_reply(&self, work: &RegionWork) -> Result<Value> {
        let deadline = Instant::now() + Duration::from_secs(60);
        loop {
            work.check()?;
            match self.replies.recv_timeout(Duration::from_millis(50)) {
                Ok(line) => {
                    return serde_json::from_str(&line?)
                        .context("Invalid response from the region matcher");
                }
                Err(RecvTimeoutError::Timeout) if Instant::now() < deadline => {}
                Err(RecvTimeoutError::Timeout) => {
                    bail!("The region matcher timed out reading a batch of files.")
                }
                Err(RecvTimeoutError::Disconnected) => bail!(
                    "The region matcher stopped unexpectedly. Check the media indexer Python environment (OpenCV and Pillow)."
                ),
            }
        }
    }

    fn send_paths<'a>(&mut self, paths: impl IntoIterator<Item = Option<&'a Path>>) -> Result<()> {
        let paths: Vec<_> = paths
            .into_iter()
            .map(|path| path.and_then(Path::to_str))
            .collect();
        serde_json::to_writer(&mut self.stdin, &paths)?;
        self.stdin.write_all(b"\n")?;
        self.stdin.flush()?;
        Ok(())
    }

    fn read_score(&self, work: &RegionWork) -> Result<Option<bool>> {
        serde_json::from_value(self.read_reply(work)?).context("Invalid region match result")
    }
}

impl Drop for RegionProcess {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn similarity_search_prefills_the_query_without_replacing_the_crop() {
        let mut inputs = AdvancedClipInputs {
            query: Some(("old.jpg".into(), "old.jpg".into())),
            crop: Some("crop.png".into()),
            ..Default::default()
        };
        let image = PathBuf::from("current.jpg");
        inputs.use_similarity_image(
            &PendingSearchRequest::Similar {
                db_file_name: None,
                media_path: image.clone(),
                is_video: false,
                timestamp_sec: 0.0,
            },
            "current.jpg",
        );

        let expected = Some(("current.jpg".into(), image));
        assert_eq!(inputs.query, expected);
        assert_eq!(inputs.crop.as_deref(), Some(Path::new("crop.png")));
        assert!(!inputs.enabled);

        inputs.use_similarity_image(
            &PendingSearchRequest::Similar {
                db_file_name: None,
                media_path: "video.mp4".into(),
                is_video: true,
                timestamp_sec: 0.0,
            },
            "video.mp4",
        );
        assert_eq!(inputs.query, expected);
    }

    #[test]
    fn advanced_clip_text_can_filter_dates_without_a_crop() -> Result<()> {
        let entries = [
            ("fixture/2016-02-10.png", 0.98),
            ("fixture/2021-02-10.png", 0.9),
            ("fixture/2022-02-10.png", 0.85),
        ]
        .into_iter()
        .map(|(key, score)| VectorEntry {
            file_name: Arc::from(key),
            is_video: false,
            timestamp_sec: 0.0,
            vector: vec![score, 0.0],
        })
        .collect::<Vec<_>>();
        let index = ClipIndex {
            by_file: HashMap::new(),
            file_count: entries.len(),
            dim: 2,
            entries,
        };
        let work = RegionWork::default();
        let result = run_advanced_clip(
            AdvancedClipRequest {
                query: AdvancedClipQuery::Text("search description".into()),
                crop: None,
                dates: MediaDateRange::parse("2020-01-01", "2022-02-10")?,
                region_percent: 80,
                top_only: false,
                folder: String::new(),
                clip_threshold: 0.8,
                video_only: false,
            },
            &index,
            1,
            &work,
            &egui::Context::default(),
            &HashMap::from([(
                "fixture".into(),
                PathBuf::from("/nonexistent-iris-date-fixture"),
            )]),
            Path::new(""),
            &HashMap::new(),
            |query| {
                assert_eq!(query, "search description");
                Ok(vec![1.0, 0.0])
            },
        )?;
        assert_eq!(
            result
                .rows
                .iter()
                .map(|row| row.file_name.as_str())
                .collect::<Vec<_>>(),
            ["fixture/2021-02-10.png", "fixture/2022-02-10.png"],
        );
        assert_eq!(work.updates.lock().unwrap().matches.len(), 2);
        assert_eq!(result.details.as_deref(), Some("Date range: 2/3 passed."));
        Ok(())
    }

    #[test]
    fn advanced_clip_filters_by_folder_score_date_and_required_crop() -> Result<()> {
        if !region_python().is_file() {
            return Ok(());
        }
        let root =
            std::env::temp_dir().join(format!("iris-region-search-test-{}", std::process::id()));
        std::fs::create_dir(&root)?;
        struct Cleanup(PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let _cleanup = Cleanup(root.clone());
        std::fs::create_dir(root.join("selected"))?;
        std::fs::create_dir(root.join("other"))?;
        let crop = image::GrayImage::from_fn(64, 40, |x, y| {
            if (8..17).contains(&x) && (5..21).contains(&y) {
                image::Luma([215])
            } else if x.abs_diff(42) + y.abs_diff(25) < 11 {
                image::Luma([170])
            } else {
                image::Luma([25])
            }
        });
        let crop_path = root.join("crop.png");
        crop.save(&crop_path)?;
        let mut target = image::GrayImage::from_pixel(170, 146, image::Luma([25]));
        image::imageops::replace(&mut target, &crop, 37, 65);
        for path in [
            "selected/z-best.png",
            "selected/second.png",
            "selected/sift-copy.png",
            "selected/weak.png",
            "selected/old_20160101.png",
            "other/match.png",
        ] {
            target.save(root.join(path))?;
        }
        image::GrayImage::from_pixel(170, 146, image::Luma([25]))
            .save(root.join("selected/unrelated.png"))?;
        let entries = [
            ("fixture/query.png", 1.0),
            ("fixture/selected/unrelated.png", 0.98),
            ("fixture/selected/old_20160101.png", 0.99),
            ("fixture/selected/second.png", 0.8),
            ("fixture/selected/z-best.png", 0.9),
            ("fixture/selected/sift-copy.png", 0.88),
            ("fixture/selected/weak.png", 0.4),
            ("fixture/selected/nonfinite.png", f32::NAN),
            ("fixture/other/match.png", 1.0),
            ("fixture/selected/unreadable.png", 0.85),
        ]
        .into_iter()
        .map(|(key, score)| VectorEntry {
            file_name: Arc::from(key),
            is_video: false,
            timestamp_sec: 0.0,
            vector: vec![score, 0.0],
        })
        .collect::<Vec<_>>();
        let index = ClipIndex {
            by_file: HashMap::from([(Arc::clone(&entries[0].file_name), vec![0])]),
            file_count: entries.len(),
            dim: 2,
            entries,
        };
        let work = Arc::new(RegionWork::default());
        let result = run_advanced_clip(
            AdvancedClipRequest {
                query: AdvancedClipQuery::Media {
                    path: root.join("query.png"),
                    key: Some("fixture/query.png".into()),
                    is_video: false,
                },
                crop: Some(crop_path),
                dates: MediaDateRange::parse("2020-01-01", "")?,
                region_percent: 80,
                top_only: false,
                folder: root.join("selected").to_string_lossy().into_owned(),
                clip_threshold: 0.8,
                video_only: false,
            },
            &index,
            3,
            &work,
            &egui::Context::default(),
            &HashMap::from([("fixture".into(), root.clone())]),
            &root,
            &HashMap::from([
                ("fixture/selected/z-best.png".into(), "group".into()),
                ("fixture/selected/sift-copy.png".into(), "group".into()),
            ]),
            |_| panic!("the stored image query should not use the text encoder"),
        )?;
        assert_eq!(result.generation, 3);
        let state = AdvancedClipState {
            inputs: AdvancedClipInputs::default(),
            pending: None,
            running: Some(work),
            submitted_threshold: Some(0.8),
        };
        let shown = state.take_updates().unwrap().matches;
        for rows in [&shown, &result.rows] {
            assert_eq!(
                rows.iter()
                    .map(|row| row.file_name.as_str())
                    .collect::<Vec<_>>(),
                ["fixture/selected/z-best.png", "fixture/selected/second.png"]
            );
        }
        assert!(state.take_updates().unwrap().matches.is_empty());
        assert!(!state.cutoff_needs_apply(0.8));
        assert!(state.cutoff_needs_apply(0.9));
        let details = result.details.unwrap();
        assert!(details.contains("Date range: 4/6 passed"));
        assert!(details.contains("Crop: 3/4 passed"));
        Ok(())
    }
}

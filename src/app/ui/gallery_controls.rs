use super::*;

const SEARCH_MODES: [SearchMode; 4] = [
    SearchMode::Filename,
    SearchMode::Clip,
    SearchMode::Ocr,
    SearchMode::SemanticOcr,
];
const RESULT_ORDERS: [(SemanticResultOrder, &str); 3] = [
    (SemanticResultOrder::BestMatch, "Best match"),
    (SemanticResultOrder::DateDescending, "Date: newest first"),
    (SemanticResultOrder::DateAscending, "Date: oldest first"),
];

fn button_width(ui: &egui::Ui, label: &str) -> f32 {
    ui.painter()
        .layout_no_wrap(
            label.to_owned(),
            egui::TextStyle::Button.resolve(ui.style()),
            egui::Color32::WHITE,
        )
        .size()
        .x
        + 2.0 * ui.spacing().button_padding.x
        + ui.spacing().item_spacing.x
}

impl ImageViewer {
    pub(super) fn draw_gallery_search_status(
        &self,
        ui: &mut egui::Ui,
        search_pending: bool,
        visible_count: usize,
    ) {
        let status = self.semantic_status.as_str();
        let selection_work = self.sift_repair_running
            || self.face_compare_running
            || status.starts_with("SIFT repair")
            || status.starts_with("Running SIFT")
            || status.starts_with("Loading database index before SIFT")
            || status.starts_with("Select at least")
            || status.contains("selected")
            || status.starts_with("Only indexed")
            || status.starts_with("Face comparison")
            || status.starts_with("Video face matching")
            || status.starts_with("Loading indexed video face timestamps");
        let semantic = self.semantic_mode != SearchMode::Filename;
        let idle = matches!(
            status,
            "" | "Ready. Enter a phrase and press Search."
                | "CLIP, OCR, duplicate, and SIFT indexes ready."
                | "Face embeddings ready."
        ) || (self.semantic_mode == SearchMode::Clip
            && status.starts_with("CLIP ready."));
        let message = if selection_work || (semantic && !idle) {
            Some((
                self.sift_repair_running
                    || self.face_compare_running
                    || search_pending
                    || self.db_loading,
                std::borrow::Cow::Borrowed(status),
            ))
        } else if !semantic && self.grid_loading {
            Some((
                true,
                format!(
                    "Scanning subdirectories... {} files found",
                    self.recursive_images.len()
                )
                .into(),
            ))
        } else if !semantic && !self.semantic_query.trim().is_empty() {
            let label = match (self.semantic_video_only, visible_count == 1) {
                (true, true) => "video",
                (true, false) => "videos",
                (false, true) => "item",
                (false, false) => "items",
            };
            Some((false, format!("{visible_count} {label} found").into()))
        } else {
            None
        };
        if let Some((pending, message)) = message {
            ui.horizontal_wrapped(|ui| {
                if pending {
                    ui.add(egui::Spinner::new().size(14.0));
                }
                ui.weak(message);
            });
        }
    }

    pub(super) fn draw_gallery_search_controls(
        &mut self,
        ui: &mut egui::Ui,
        width: f32,
        search_id: egui::Id,
        folder_id: egui::Id,
    ) -> bool {
        let ctx = ui.ctx().clone();
        let old_mode = self.semantic_mode;
        let old_advanced = self.advanced_clip.inputs.enabled;
        let old_order = self.semantic_result_order;

        let mode_width: f32 = SEARCH_MODES
            .iter()
            .map(|mode| button_width(ui, mode.label()))
            .sum();
        let inline_modes =
            width > mode_width + button_width(ui, "Paste") + button_width(ui, "Search") + 160.0;
        if !inline_modes {
            ui.horizontal_wrapped(|ui| self.draw_search_modes(ui));
        }
        let mut submit = ui
            .horizontal(|ui| {
                if inline_modes {
                    self.draw_search_modes(ui);
                    ui.separator();
                }
                self.draw_gallery_query(ui, search_id)
            })
            .inner;

        let semantic = self.semantic_mode != SearchMode::Filename;
        if semantic && !self.db_loaded && !self.db_loading {
            self.start_lazy_db_load(&ctx);
        }

        let mut apply_cutoff = false;
        ui.horizontal_wrapped(|ui| {
            if semantic {
                ui.label("Folder");
                let folder_width = (width * 0.32).clamp(124.0, 340.0).min(width);
                let scope = ui.add(
                    egui::TextEdit::singleline(&mut self.semantic_folder)
                        .id(folder_id)
                        .hint_text("All indexed folders")
                        .desired_width(folder_width),
                );
                submit |= text_edit_enter_pressed(&scope);
                scope.on_hover_text("Search all indexed folders, or enter an absolute path, collection-relative path, or partial folder path.");
                if ui.button("Use current").clicked() {
                    self.semantic_folder = self.default_semantic_folder().to_string_lossy().into_owned();
                }
                if !self.semantic_folder.is_empty()
                    && ui.button("Clear").on_hover_text("Search all indexed folders").clicked()
                {
                    self.semantic_folder.clear();
                }
            }
            ui.checkbox(&mut self.semantic_video_only, "Videos only");
            if semantic {
                self.draw_result_order(ui);
                apply_cutoff = self.draw_minimum_match(ui);
                let count = self.advanced_clip.inputs.filter_count(self.semantic_mode);
                let label = if self.advanced_clip.inputs.enabled && count != 0 {
                    format!("Advanced ({count})")
                } else {
                    "Advanced".to_owned()
                };
                ui.toggle_value(&mut self.advanced_clip.inputs.enabled, label)
                    .on_hover_text(if self.semantic_mode == SearchMode::Clip {
                        "Filter by date or require an image crop in the results"
                    } else {
                        "Filter results by date"
                    });
            }
            if self.advanced_clip.busy() && ui.button("Cancel").clicked() {
                self.cancel_gallery_advanced_search();
            }
            ui.menu_button("View", |ui| {
                ui.weak(format!("Thumbnails {:.0}%", self.gallery_thumbnail_scale * 100.0))
                    .on_hover_text("Hold Ctrl and scroll over the gallery to resize thumbnails.");
                if ui.button("Refresh folder").clicked() {
                    ui.close();
                    self.start_recursive_scan();
                }
            });
        });

        if self.semantic_mode != old_mode {
            if old_mode.is_ocr() || self.semantic_mode.is_ocr() {
                self.invalidate_background_searches();
            }
            self.semantic_results_mode = None;
            self.pending_semantic_search_mode = None;
        }
        if (self.semantic_mode != old_mode || self.advanced_clip.inputs.enabled != old_advanced)
            && self.advanced_clip.busy()
        {
            self.cancel_gallery_advanced_search();
        }
        let advanced = semantic && self.advanced_clip.inputs.enabled;
        if semantic && self.db_loaded {
            let scope = self.semantic_folder.trim();
            if Path::new(scope).is_absolute() && !self.folder_has_db_mappings(scope) {
                ui.weak("This folder is outside the indexed collections.");
            }
        }
        if advanced {
            submit |= self.draw_advanced_search_inputs(ui);
        }
        self.draw_gallery_selection_actions(ui);

        if submit {
            self.submit_semantic_search(&ctx);
        } else if apply_cutoff {
            self.reapply_advanced_cutoff(&ctx);
        } else if self.semantic_result_order != old_order && !self.advanced_clip.busy() {
            let rows = if advanced {
                Arc::clone(&self.semantic_results)
            } else {
                self.take_semantic_results()
            };
            if rows.is_empty() {
                self.cancel_semantic_date_sort();
            } else {
                let mode = self.semantic_results_mode.unwrap_or(self.semantic_mode);
                let status = format!("Reordering {} existing result(s).", rows.len());
                self.apply_semantic_result_order(rows, mode, status, false, &ctx);
            }
        }
        advanced
    }

    fn draw_search_modes(&mut self, ui: &mut egui::Ui) {
        for mode in SEARCH_MODES {
            let button = ui.selectable_value(&mut self.semantic_mode, mode, mode.label());
            if mode == SearchMode::SemanticOcr {
                button.on_hover_text("Match the meaning of extracted text with MiniLM. Use OCR for literal words or phrases.");
            }
        }
    }

    fn draw_gallery_query(&mut self, ui: &mut egui::Ui, search_id: egui::Id) -> bool {
        let clip = self.semantic_mode == SearchMode::Clip;
        if clip {
            let (pressed, pasted) = clipboard_paste_signal(ui);
            match pasted.as_deref() {
                Some(text) => {
                    let allow_image = pressed && image_path_from_pasted_text(text).is_none();
                    self.search_clip_from_clipboard_image(ui.ctx(), Some(text), allow_image);
                }
                None if pressed => self.search_clip_from_clipboard_image(ui.ctx(), None, true),
                None => {}
            }
        }

        let hint = match self.semantic_mode {
            SearchMode::Filename => "Enter a filename or path",
            SearchMode::Clip => "Describe a photo or drop an image",
            SearchMode::Ocr => "Enter text found in an image",
            SearchMode::SemanticOcr => "Describe the meaning of the text",
        };
        let actions_width =
            button_width(ui, "Search") + if clip { button_width(ui, "Paste") } else { 0.0 };
        let margin = egui::Margin::symmetric(6, 2);
        let response = ui.add(
            egui::TextEdit::singleline(&mut self.semantic_query)
                .id(search_id)
                .hint_text(hint)
                .margin(margin)
                .desired_width((ui.available_width() - actions_width - margin.sum().x).max(1.0)),
        );
        if !self.semantic_mode.is_ocr()
            && let Some(path) = self.desktop.search_drop_path(&response, clip)
        {
            self.semantic_query = path;
            response.request_focus();
            ui.ctx().request_repaint();
        }
        if clip
            && ui
                .button("Paste")
                .on_hover_text("Search using a clipboard image (Ctrl+V)")
                .clicked()
        {
            self.search_clip_from_clipboard_image(ui.ctx(), None, true);
        }
        let search = egui::Button::new(
            egui::RichText::new("Search").color(ui.visuals().selection.stroke.color),
        )
        .fill(ui.visuals().selection.bg_fill);
        ui.add(search).clicked() || text_edit_enter_pressed(&response)
    }

    fn draw_result_order(&mut self, ui: &mut egui::Ui) {
        let label = RESULT_ORDERS
            .iter()
            .find(|(order, _)| *order == self.semantic_result_order)
            .map_or("Best match", |(_, label)| *label);
        egui::ComboBox::from_id_salt("semantic-result-order")
            .width(button_width(ui, label))
            .selected_text(label)
            .show_ui(ui, |ui| {
                for (order, label) in RESULT_ORDERS {
                    ui.selectable_value(&mut self.semantic_result_order, order, label);
                }
            });
    }

    fn draw_minimum_match(&mut self, ui: &mut egui::Ui) -> bool {
        let live = self.semantic_mode == SearchMode::Clip && self.advanced_clip.inputs.enabled;
        let mut percent = self.semantic_match_threshold * 100.0;
        let toggle = ui.button(format!("Min match: {percent:.0}%"));
        egui::Popup::from_toggle_button_response(&toggle)
            .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
            .show(|ui| {
                ui.label(match self.semantic_mode {
                    SearchMode::SemanticOcr => "Minimum OCR cosine similarity",
                    SearchMode::Ocr => "Minimum OCR word match",
                    _ => "Minimum CLIP match",
                });
                let slider = ui.add(
                    egui::Slider::new(&mut percent, 0.0..=100.0)
                        .suffix("%")
                        .update_while_editing(!live)
                        .step_by(1.0),
                );
                if slider.changed() {
                    self.semantic_match_threshold = (percent / 100.0).clamp(0.0, 1.0);
                }
                let apply = live && (slider.drag_stopped()
                    || (slider.changed() && !slider.is_pointer_button_down_on()));
                slider.on_hover_text(if live {
                    "Only candidates at or above this CLIP score are checked. Changing it restarts a running advanced search."
                } else {
                    "Applied when you submit a search."
                });
                apply
            })
            .is_some_and(|popup| popup.inner)
    }

    fn cancel_gallery_advanced_search(&mut self) {
        self.invalidate_background_searches();
        self.pending_semantic_search_mode = None;
        self.semantic_status = "Advanced CLIP search cancelled.".into();
    }

    fn draw_gallery_selection_actions(&mut self, ui: &mut egui::Ui) {
        let count = self.selected_grid_items.len();
        if count == 0 {
            return;
        }
        let can_sift = count >= 2
            && !self.sift_repair_running
            && self.current_folder_has_db_mappings()
            && self.selected_sift_file_names().len() >= 2;
        ui.horizontal_wrapped(|ui| {
            ui.weak(format!("{count} selected"))
                .on_hover_text("Ctrl-click thumbnails to toggle selection.");
            if ui.add_enabled(can_sift, egui::Button::new("Repair SIFT")).clicked() {
                self.start_selected_sift_repair(ui.ctx());
            }
            if ui.add_enabled(can_sift, egui::Button::new("Compare SIFT")).clicked() {
                self.start_selected_sift_compare(ui.ctx());
            }
            if ui.add_enabled(!self.face_compare_running && count == 2, egui::Button::new("Compare faces"))
                .on_hover_text("Compare two photos, or find the video frame whose face best matches a selected photo.")
                .clicked()
            {
                self.start_selected_face_compare(ui.ctx());
            }
            if ui.add_enabled(!self.sift_repair_running, egui::Button::new("Clear selection")).clicked() {
                self.selected_grid_items.clear();
            }
        });
    }
}

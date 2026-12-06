use super::*;

#[derive(Clone, Copy)]
enum ToolbarAction {
    Filesystem,
    OpenFile,
    ComparePaths,
    Gallery,
    Layout,
    SyncView(bool),
    Align,
    ExitCompare,
}

struct ComparisonControls<'a> {
    sync: bool,
    can_align: bool,
    align_label: &'static str,
    status: &'a str,
}

struct ToolbarInfo<'a> {
    details: &'a str,
    position: &'a str,
    gallery: bool,
    layout: bool,
    comparison: Option<ComparisonControls<'a>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ComparisonPlacement {
    Inline,
    More,
    File,
}

struct ToolbarLayout {
    gallery: bool,
    layout: bool,
    comparison: ComparisonPlacement,
}

fn text_width(ui: &egui::Ui, text: &str, style: egui::TextStyle) -> f32 {
    ui.painter()
        .layout_no_wrap(
            text.to_string(),
            style.resolve(ui.style()),
            ui.visuals().text_color(),
        )
        .size()
        .x
        .ceil()
}

fn button_width(ui: &egui::Ui, text: &str) -> f32 {
    (text_width(ui, text, egui::TextStyle::Button) + 2.0 * ui.spacing().button_padding.x + 2.0)
        .max(ui.spacing().interact_size.x)
}

impl ToolbarLayout {
    fn for_ui(ui: &egui::Ui, info: &ToolbarInfo<'_>) -> Self {
        let gap = ui.spacing().item_spacing.x;
        let position_width = if info.position.is_empty() {
            0.0
        } else {
            text_width(ui, info.position, egui::TextStyle::Body) + 8.0
        };
        let mut remaining =
            (ui.available_width() - button_width(ui, "File") - gap - position_width).max(0.0);
        let mut fits = |width: f32| {
            if remaining >= width + gap {
                remaining -= width + gap;
                true
            } else {
                false
            }
        };
        let gallery = fits(button_width(ui, "Gallery"));
        let layout = fits(button_width(ui, "Layout"));
        let comparison = if let Some(comparison) = &info.comparison {
            let inline_width = button_width(ui, "Sync View")
                + button_width(ui, comparison.align_label)
                + button_width(ui, "Exit Compare")
                + 2.0 * gap;
            if fits(inline_width) {
                ComparisonPlacement::Inline
            } else if fits(button_width(ui, "More")) {
                ComparisonPlacement::More
            } else {
                ComparisonPlacement::File
            }
        } else {
            ComparisonPlacement::File
        };
        Self {
            gallery,
            layout,
            comparison,
        }
    }
}

fn toggle_label(label: &'static str, active: bool) -> egui::RichText {
    let label = egui::RichText::new(label);
    if active { label.underline() } else { label }
}

fn comparison_controls(
    ui: &mut egui::Ui,
    comparison: &ComparisonControls<'_>,
    action: &mut Option<ToolbarAction>,
) {
    if ui
        .button(toggle_label("Sync View", comparison.sync))
        .on_hover_text("Share the current zoom and pan position across comparison images.")
        .clicked()
    {
        *action = Some(ToolbarAction::SyncView(!comparison.sync));
    }
    if ui
        .add_enabled(
            comparison.can_align,
            egui::Button::new(comparison.align_label),
        )
        .on_hover_text("Align every comparison image to the first image using SIFT.")
        .clicked()
    {
        *action = Some(ToolbarAction::Align);
    }
    if ui
        .button("Exit Compare")
        .on_hover_text("Return to normal viewing of the current image.")
        .clicked()
    {
        *action = Some(ToolbarAction::ExitCompare);
    }
}

fn gallery_control(ui: &mut egui::Ui, active: bool, action: &mut Option<ToolbarAction>) {
    if ui
        .button(toggle_label("Gallery", active))
        .on_hover_text("Show or hide the gallery (G)")
        .clicked()
    {
        *action = Some(ToolbarAction::Gallery);
    }
}

fn layout_control(ui: &mut egui::Ui, active: bool, action: &mut Option<ToolbarAction>) {
    if ui
        .button(toggle_label("Layout", active))
        .on_hover_text("Show or hide the layout sidebar (E)")
        .clicked()
    {
        *action = Some(ToolbarAction::Layout);
    }
}

fn file_menu(
    ui: &mut egui::Ui,
    info: &ToolbarInfo<'_>,
    layout: &ToolbarLayout,
    action: &mut Option<ToolbarAction>,
) {
    for (label, shortcut, next) in [
        ("Filesystem", "", ToolbarAction::Filesystem),
        ("Open File", "Ctrl+O", ToolbarAction::OpenFile),
        ("Compare Paths", "Ctrl+Shift+O", ToolbarAction::ComparePaths),
    ] {
        if ui
            .add(egui::Button::new(label).shortcut_text(shortcut))
            .clicked()
        {
            *action = Some(next);
            ui.close();
        }
    }
    if !layout.gallery || !layout.layout {
        ui.separator();
        if !layout.gallery {
            gallery_control(ui, info.gallery, action);
        }
        if !layout.layout {
            layout_control(ui, info.layout, action);
        }
    }
    if layout.comparison == ComparisonPlacement::File
        && let Some(comparison) = &info.comparison
    {
        ui.separator();
        ui.weak("Comparison");
        comparison_controls(ui, comparison, action);
        if !comparison.status.is_empty() {
            ui.separator();
            ui.add(egui::Label::new(comparison.status).wrap());
        }
    }
}

fn position_label(ui: &mut egui::Ui, info: &ToolbarInfo<'_>) {
    let width = text_width(ui, info.position, egui::TextStyle::Body);
    if width == 0.0 || ui.available_width() < width {
        return;
    }
    let (rect, _) = ui.allocate_exact_size(
        egui::vec2(ui.available_width(), ui.spacing().interact_size.y),
        egui::Sense::hover(),
    );
    ui.put(
        egui::Rect::from_min_max(egui::pos2(rect.right() - width, rect.top()), rect.max),
        egui::Label::new(info.position).truncate(),
    )
    .on_hover_text(info.details);
}

fn toolbar_panel(ctx: &egui::Context) -> egui::TopBottomPanel {
    let style = ctx.style();
    let mut frame = egui::Frame::side_top_panel(&style).inner_margin(egui::Margin::symmetric(4, 0));
    if style.visuals.dark_mode {
        frame = frame.fill(egui::Color32::from_rgb(39, 42, 46));
    }
    egui::TopBottomPanel::top("top_bar")
        .exact_height(IMAGE_VIEWER_TOP_BAR_HEIGHT)
        .show_separator_line(false)
        .frame(frame)
}

fn toolbar_style(style: &mut egui::Style) {
    style.wrap_mode = Some(egui::TextWrapMode::Truncate);
    style.spacing.button_padding = egui::vec2(8.0, 0.0);
    style.spacing.interact_size.y = IMAGE_VIEWER_TOP_BAR_HEIGHT;
    style.spacing.item_spacing.x = 2.0;

    let highlight = if style.visuals.dark_mode {
        egui::Color32::from_rgb(30, 101, 146)
    } else {
        egui::Color32::from_rgb(183, 219, 242)
    };
    let widgets = &mut style.visuals.widgets;
    widgets.inactive.weak_bg_fill = egui::Color32::TRANSPARENT;
    for visuals in [&mut widgets.hovered, &mut widgets.active, &mut widgets.open] {
        visuals.weak_bg_fill = highlight;
    }
    for visuals in [
        &mut widgets.noninteractive,
        &mut widgets.inactive,
        &mut widgets.hovered,
        &mut widgets.active,
        &mut widgets.open,
    ] {
        visuals.bg_stroke = egui::Stroke::NONE;
        visuals.corner_radius = egui::CornerRadius::ZERO;
        visuals.expansion = 0.0;
    }
}

fn toolbar_menu(
    ui: &mut egui::Ui,
    label: &'static str,
    contents: impl FnOnce(&mut egui::Ui),
) -> egui::Response {
    let id = ui.make_persistent_id(label);
    let mut button = egui::Button::new(label);
    if egui::Popup::is_id_open(ui.ctx(), id) {
        button = button.fill(ui.visuals().widgets.open.weak_bg_fill);
    }
    let response = ui.add(button);
    egui::Popup::menu(&response).id(id).show(contents);
    response
}

fn toolbar_contents(ui: &mut egui::Ui, info: &ToolbarInfo<'_>) -> Option<ToolbarAction> {
    let mut action = None;
    toolbar_style(ui.style_mut());
    ui.horizontal(|ui| {
        let layout = ToolbarLayout::for_ui(ui, info);
        toolbar_menu(ui, "File", |ui| file_menu(ui, info, &layout, &mut action));
        if layout.gallery {
            gallery_control(ui, info.gallery, &mut action);
        }
        if layout.layout {
            layout_control(ui, info.layout, &mut action);
        }
        if let Some(comparison) = &info.comparison {
            match layout.comparison {
                ComparisonPlacement::Inline => comparison_controls(ui, comparison, &mut action),
                ComparisonPlacement::More => {
                    toolbar_menu(ui, "More", |ui| {
                        comparison_controls(ui, comparison, &mut action);
                        if !comparison.status.is_empty() {
                            ui.separator();
                            ui.add(egui::Label::new(comparison.status).wrap());
                        }
                    })
                    .on_hover_text(if comparison.status.is_empty() {
                        "Comparison actions"
                    } else {
                        comparison.status
                    });
                }
                ComparisonPlacement::File => {}
            }
        }
        position_label(ui, info);
    });
    action
}

impl ImageViewer {
    pub(crate) fn set_media_window_title(ctx: &egui::Context, filename: &str) {
        let changed = ctx.data_mut(|data| {
            let previous =
                data.get_temp_mut_or_default::<String>(egui::Id::new("window_media_title"));
            if previous.as_str() == filename {
                return false;
            }
            filename.clone_into(previous);
            true
        });
        if changed {
            let title = if filename.is_empty() {
                "Iris".to_owned()
            } else {
                format!("{filename} - Iris")
            };
            ctx.send_viewport_cmd(egui::ViewportCommand::Title(title));
        }
    }

    pub(crate) fn show_top_bar(&mut self, ctx: &egui::Context) {
        let (filename, mut details) = if let Some(path) = self.images.get(self.current_index) {
            let db_name = self.resolve_db_filename(path);
            let display_path = db_name.as_deref().map(Path::new).unwrap_or(path);
            (
                display_path
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned(),
                format!(
                    "{}\n{} | {}",
                    display_path.display(),
                    self.current_dimensions,
                    self.current_file_size
                ),
            )
        } else {
            (String::new(), String::new())
        };
        Self::set_media_window_title(ctx, &filename);
        let position = if self.images.get(self.current_index).is_some() {
            let (index, count) = if let Some(indices) = &self.gallery_navigation_indices {
                (self.gallery_navigation_position + 1, indices.len())
            } else {
                (self.current_index + 1, self.images.len())
            };
            if self.is_comparison_mode() {
                format!("Compare {index}/{count}")
            } else {
                format!("({index}/{count})")
            }
        } else {
            String::new()
        };
        if !position.is_empty() {
            details.push('\n');
            details.push_str(&position);
        }
        let comparison = self.is_comparison_mode().then(|| ComparisonControls {
            sync: self.comparison_sync_view,
            can_align: !self.sift_align_all_running
                && self.images.iter().all(|path| !is_video_path(path)),
            align_label: if self.sift_align_all_running {
                "SIFT Aligning"
            } else if !self.comparison_aligned_paths.is_empty() {
                "SIFT Re-align"
            } else {
                "SIFT Align"
            },
            status: &self.comparison_alignment_status,
        });
        if let Some(comparison) = &comparison {
            details.push_str("\nComparison: use Left/Right to switch images.");
            if !comparison.status.is_empty() {
                details.push('\n');
                details.push_str(comparison.status);
            }
        }
        let info = ToolbarInfo {
            details: &details,
            position: &position,
            gallery: self.show_grid,
            layout: (self.show_exif || self.side_panel_open_pending)
                && self.side_panel_mode == SidePanelMode::Layout,
            comparison,
        };
        let action = toolbar_panel(ctx)
            .show(ctx, |ui| toolbar_contents(ui, &info))
            .inner;
        match action {
            Some(ToolbarAction::Filesystem) => {
                self.clear_comparison_mode();
                self.show_home_page = true;
            }
            Some(ToolbarAction::OpenFile) => self.open_file_dialog(ctx),
            Some(ToolbarAction::ComparePaths) => self.open_comparison_path_dialog(),
            Some(ToolbarAction::Gallery) => {
                if !self.show_grid {
                    self.clear_comparison_mode();
                }
                self.show_grid = !self.show_grid;
                if self.show_grid && self.recursive_images.is_empty() && !self.grid_loading {
                    self.start_recursive_scan();
                }
            }
            Some(ToolbarAction::Layout) => self.toggle_layout_side_panel(ctx),
            Some(ToolbarAction::SyncView(sync)) => {
                self.comparison_sync_view = sync;
                if sync {
                    self.apply_comparison_view_state_to_all();
                }
            }
            Some(ToolbarAction::Align) => self.start_sift_align_all(ctx),
            Some(ToolbarAction::ExitCompare) => {
                if let Some(path) = self.images.get(self.current_index).cloned() {
                    self.open_image_path(path);
                }
            }
            None => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(comparison: bool) -> ToolbarInfo<'static> {
        ToolbarInfo {
            details: "/media/library/screenshots/example.png\n1280x10235 | 744 KiB",
            position: if comparison { "Compare 2/6" } else { "(1/500000)" },
            gallery: false,
            layout: true,
            comparison: comparison.then_some(ComparisonControls {
                sync: false,
                can_align: true,
                align_label: "SIFT Re-align",
            status: "Alignment complete. This deliberately long status belongs in the tooltip or menu, not in the toolbar where it would displace other controls.",
            }),
        }
    }

    fn frame(
        ctx: &egui::Context,
        width: f32,
        info: &ToolbarInfo<'_>,
        events: Vec<egui::Event>,
    ) -> (egui::FullOutput, Option<ToolbarAction>) {
        let mut action = None;
        let output = ctx.run(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(width, 600.0),
                )),
                events,
                ..Default::default()
            },
            |ctx| {
                let response = toolbar_panel(ctx).show(ctx, |ui| toolbar_contents(ui, info));
                assert_eq!(response.response.rect.height(), IMAGE_VIEWER_TOP_BAR_HEIGHT);
                if response.inner.is_some() {
                    action = response.inner;
                }
            },
        );
        (output, action)
    }

    fn text_shapes(output: &egui::FullOutput) -> Vec<&egui::epaint::TextShape> {
        fn collect<'a>(shape: &'a egui::Shape, texts: &mut Vec<&'a egui::epaint::TextShape>) {
            match shape {
                egui::Shape::Text(text) => texts.push(text),
                egui::Shape::Vec(shapes) => {
                    for shape in shapes {
                        collect(shape, texts);
                    }
                }
                _ => {}
            }
        }
        let mut texts = Vec::new();
        for shape in &output.shapes {
            collect(&shape.shape, &mut texts);
        }
        texts
    }

    fn click_text(
        ctx: &egui::Context,
        width: f32,
        info: &ToolbarInfo<'_>,
        output: &egui::FullOutput,
        label: &str,
    ) -> (egui::FullOutput, Option<ToolbarAction>) {
        let texts = text_shapes(output);
        let target = texts
            .iter()
            .find(|text| text.galley.job.text == label)
            .unwrap_or_else(|| {
                panic!(
                    "Missing {label}; visible labels: {:?}",
                    texts
                        .iter()
                        .map(|text| text.galley.job.text.as_str())
                        .collect::<Vec<_>>()
                )
            });
        let pos = target.visual_bounding_rect().center();
        let _ = frame(
            ctx,
            width,
            info,
            vec![
                egui::Event::PointerMoved(pos),
                egui::Event::PointerButton {
                    pos,
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
        );
        frame(
            ctx,
            width,
            info,
            vec![egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed: false,
                modifiers: egui::Modifiers::NONE,
            }],
        )
    }

    #[test]
    fn native_title_updates_only_when_the_displayed_file_changes() {
        let ctx = egui::Context::default();
        for (filename, expected) in [
            ("first.png", Some("first.png - Iris")),
            ("first.png", None),
            ("second.jpg", Some("second.jpg - Iris")),
            ("", Some("Iris")),
        ] {
            let output = ctx.run(egui::RawInput::default(), |ctx| {
                ImageViewer::set_media_window_title(ctx, filename);
            });
            let titles: Vec<_> = output.viewport_output[&egui::ViewportId::ROOT]
                .commands
                .iter()
                .filter_map(|command| match command {
                    egui::ViewportCommand::Title(title) => Some(title.as_str()),
                    _ => None,
                })
                .collect();
            assert_eq!(titles, expected.into_iter().collect::<Vec<_>>());
        }
    }

    #[test]
    fn toolbar_keeps_one_row_and_never_overlaps_text_at_narrow_widths() {
        for width in [80.0, 150.0, 220.0, 320.0, 480.0, 600.0, 900.0, 1400.0] {
            for comparison in [false, true] {
                for gallery in [false, true] {
                    let ctx = egui::Context::default();
                    let mut info = fixture(comparison);
                    info.gallery = gallery;
                    let (output, action) = frame(&ctx, width, &info, Vec::new());
                    assert!(action.is_none());
                    let texts = text_shapes(&output);
                    assert!(texts.iter().any(|text| text.galley.job.text == "File"));
                    let bounds = egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(width, IMAGE_VIEWER_TOP_BAR_HEIGHT),
                    );
                    for (index, text) in texts.iter().enumerate() {
                        let rect = text.visual_bounding_rect();
                        assert!(
                            bounds.expand(1.0).contains_rect(rect),
                            "Text outside toolbar at width {width}: {} {rect:?}",
                            text.galley.job.text
                        );
                        for other in texts.iter().skip(index + 1) {
                            assert!(
                                !rect.intersect(other.visual_bounding_rect()).is_positive(),
                                "Overlapping text at width {width}: {} and {}",
                                text.galley.job.text,
                                other.galley.job.text
                            );
                        }
                    }
                    if width >= 150.0 {
                        assert!(
                            texts
                                .iter()
                                .any(|text| text.galley.job.text == info.position
                                    && !text.galley.elided),
                            "Missing position at width {width}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn file_menu_preserves_actions_and_contains_controls_that_do_not_fit() {
        for label in [
            "Filesystem",
            "Open File",
            "Compare Paths",
            "Gallery",
            "Layout",
        ] {
            let ctx = egui::Context::default();
            let info = fixture(false);
            let (output, _) = frame(&ctx, 120.0, &info, Vec::new());
            let _ = click_text(&ctx, 120.0, &info, &output, "File");
            let (output, _) = frame(&ctx, 120.0, &info, Vec::new());
            let (_, action) = click_text(&ctx, 120.0, &info, &output, label);
            assert!(
                matches!(
                    (label, action),
                    ("Filesystem", Some(ToolbarAction::Filesystem))
                        | ("Open File", Some(ToolbarAction::OpenFile))
                        | ("Compare Paths", Some(ToolbarAction::ComparePaths))
                        | ("Gallery", Some(ToolbarAction::Gallery))
                        | ("Layout", Some(ToolbarAction::Layout))
                ),
                "Wrong action for {label}"
            );
        }
    }

    #[test]
    fn smoothing_controls_are_not_in_the_toolbar_or_file_menu() {
        for width in [180.0, 900.0] {
            let ctx = egui::Context::default();
            let info = fixture(false);
            let (toolbar, _) = frame(&ctx, width, &info, Vec::new());
            let _ = click_text(&ctx, width, &info, &toolbar, "File");
            let (file_menu, _) = frame(&ctx, width, &info, Vec::new());
            for output in [&toolbar, &file_menu] {
                assert!(text_shapes(output).into_iter().all(|text| {
                    !matches!(
                        text.galley.job.text.as_str(),
                        "Smooth" | "Pixel Sharp" | "Image Smoothing"
                    )
                }));
            }
        }
    }

    #[test]
    fn comparison_actions_remain_available_inline_and_in_overflow_menus() {
        for width in [120.0, 320.0, 1400.0] {
            let ctx = egui::Context::default();
            let info = fixture(true);
            let (mut output, _) = frame(&ctx, width, &info, Vec::new());
            if width == 120.0 {
                let _ = click_text(&ctx, width, &info, &output, "File");
                (output, _) = frame(&ctx, width, &info, Vec::new());
            } else if width == 320.0 {
                let _ = click_text(&ctx, width, &info, &output, "More");
                (output, _) = frame(&ctx, width, &info, Vec::new());
            }
            let (_, action) = click_text(&ctx, width, &info, &output, "Sync View");
            assert!(matches!(action, Some(ToolbarAction::SyncView(true))));
        }
    }
}

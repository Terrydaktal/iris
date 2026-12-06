use eframe::egui;
use image::{GenericImageView as _, Pixel as _, Rgba, RgbaImage};

pub(crate) struct EditorInk {
    draw_mode: bool,
    color: egui::Color32,
    width: f32,
    drawing: bool,
    strokes: Vec<Stroke>,
    preview: Option<InkPreview>,
}

struct Stroke {
    color: [u8; 3],
    radius: f32,
    points: Vec<egui::Pos2>,
}

struct InkPreview {
    pixels: RgbaImage,
    texture: egui::TextureHandle,
    scale: egui::Vec2,
}

impl Default for EditorInk {
    fn default() -> Self {
        Self {
            draw_mode: false,
            color: egui::Color32::from_rgb(238, 57, 64),
            width: 6.0,
            drawing: false,
            strokes: Vec::new(),
            preview: None,
        }
    }
}

impl EditorInk {
    pub(crate) fn controls(&mut self, ui: &mut egui::Ui) {
        if ui
            .selectable_value(&mut self.draw_mode, false, "Crop")
            .clicked()
        {
            self.drawing = false;
        }
        ui.selectable_value(&mut self.draw_mode, true, "Draw")
            .on_hover_text("Draw freehand on the image with the left mouse button.");
        if self.draw_mode {
            egui::widgets::color_picker::color_edit_button_srgba(
                ui,
                &mut self.color,
                egui::widgets::color_picker::Alpha::Opaque,
            )
            .on_hover_text("Brush colour");
            ui.label("Width");
            ui.add(egui::DragValue::new(&mut self.width).range(1.0..=64.0));
            let undo = ui.add_enabled(!self.strokes.is_empty(), egui::Button::new("Undo stroke"));
            if undo.clicked()
                || ui.input_mut(|input| input.consume_key(egui::Modifiers::COMMAND, egui::Key::Z))
            {
                self.undo();
            }
        }
    }

    pub(crate) fn draw_mode(&self) -> bool {
        self.draw_mode
    }

    pub(crate) fn texture(&self) -> Option<egui::TextureId> {
        self.preview.as_ref().map(|preview| preview.texture.id())
    }

    pub(crate) fn interact(
        &mut self,
        response: &egui::Response,
        source_size: egui::Vec2,
        fit_scale: f32,
        to_image: impl Fn(egui::Pos2) -> egui::Pos2,
    ) {
        let primary = egui::PointerButton::Primary;
        let ctx = &response.ctx;
        let bounds = egui::Rect::from_min_size(egui::Pos2::ZERO, source_size);
        if response
            .hover_pos()
            .is_some_and(|pos| bounds.contains(to_image(pos)))
        {
            ctx.set_cursor_icon(egui::CursorIcon::Crosshair);
        }
        let pointer = response.interact_pointer_pos();
        let clicked = response.clicked_by(primary);
        if response.drag_started_by(primary) || clicked {
            let origin = if clicked {
                pointer
            } else {
                ctx.input(|input| input.pointer.press_origin()).or(pointer)
            };
            if let Some(point) = origin
                .map(&to_image)
                .filter(|point| bounds.contains(*point))
            {
                self.strokes.push(Stroke {
                    color: [self.color.r(), self.color.g(), self.color.b()],
                    radius: self.width / (2.0 * fit_scale),
                    points: Vec::new(),
                });
                self.drawing = true;
                self.preview
                    .get_or_insert_with(|| InkPreview::new(ctx, source_size));
                self.extend(point);
            }
        }
        if self.drawing
            && (response.dragged_by(primary) || response.drag_stopped_by(primary))
            && let Some(pos) = pointer
        {
            self.extend(to_image(pos).clamp(bounds.min, bounds.max));
        }
        if !ctx.input(|input| input.pointer.button_down(primary)) {
            self.drawing = false;
        }
    }

    fn extend(&mut self, point: egui::Pos2) {
        let stroke = self.strokes.last_mut().expect("active stroke");
        let previous = stroke.points.last().copied();
        if previous == Some(point) {
            return;
        }
        stroke.points.push(point);
        let preview = self.preview.as_mut().expect("active brush preview");
        let to_preview = |point: egui::Pos2| (point.to_vec2() * preview.scale).to_pos2();
        if let Some([x, y, width, height]) = raster_segment(
            &mut preview.pixels,
            to_preview(previous.unwrap_or(point)),
            to_preview(point),
            stroke.radius * preview.scale.x.min(preview.scale.y),
            stroke.color,
        ) {
            let patch = preview.pixels.view(x, y, width, height).to_image();
            preview.texture.set_partial(
                [x as usize, y as usize],
                color_image(&patch),
                egui::TextureOptions::LINEAR,
            );
        }
    }

    fn undo(&mut self) {
        self.drawing = false;
        self.strokes.pop();
        if self.strokes.is_empty() {
            self.preview = None;
        } else if let Some(preview) = self.preview.as_mut() {
            preview.pixels.fill(0);
            raster_strokes(
                &mut preview.pixels,
                &self.strokes,
                preview.scale,
                egui::Vec2::ZERO,
            );
            preview
                .texture
                .set(color_image(&preview.pixels), egui::TextureOptions::LINEAR);
        }
    }

    pub(crate) fn composite(
        &self,
        cropped: image::DynamicImage,
        left: u32,
        top: u32,
    ) -> image::DynamicImage {
        if self.strokes.is_empty() {
            return cropped;
        }
        let mut pixels = cropped.into_rgba8();
        raster_strokes(
            &mut pixels,
            &self.strokes,
            egui::Vec2::splat(1.0),
            egui::vec2(-(left as f32), -(top as f32)),
        );
        image::DynamicImage::ImageRgba8(pixels)
    }
}

impl InkPreview {
    fn new(ctx: &egui::Context, source_size: egui::Vec2) -> Self {
        let size = ctx.input(|input| input.max_texture_side.min(2048)) as f32;
        let scale = (size / source_size.x.max(source_size.y)).min(1.0);
        let width = (source_size.x * scale).round().max(1.0);
        let height = (source_size.y * scale).round().max(1.0);
        let pixels = RgbaImage::new(width as u32, height as u32);
        let texture = ctx.load_texture(
            "editor_ink",
            color_image(&pixels),
            egui::TextureOptions::LINEAR,
        );
        Self {
            pixels,
            texture,
            scale: egui::vec2(width, height) / source_size,
        }
    }
}

fn color_image(pixels: &RgbaImage) -> egui::ColorImage {
    egui::ColorImage::from_rgba_unmultiplied(
        [pixels.width() as usize, pixels.height() as usize],
        pixels.as_raw(),
    )
}

fn raster_strokes(
    canvas: &mut RgbaImage,
    strokes: &[Stroke],
    scale: egui::Vec2,
    offset: egui::Vec2,
) {
    let map = |point: egui::Pos2| (point.to_vec2() * scale + offset).to_pos2();
    for stroke in strokes {
        let mut previous = stroke.points[0];
        for &point in &stroke.points {
            raster_segment(
                canvas,
                map(previous),
                map(point),
                stroke.radius * scale.x.min(scale.y),
                stroke.color,
            );
            previous = point;
        }
    }
}

fn raster_segment(
    canvas: &mut RgbaImage,
    from: egui::Pos2,
    to: egui::Pos2,
    radius: f32,
    color: [u8; 3],
) -> Option<[u32; 4]> {
    let pad = radius + 0.5;
    let start = from.min(to) - egui::Vec2::splat(pad);
    let end = from.max(to) + egui::Vec2::splat(pad);
    let left = (start.x.floor() as u32).min(canvas.width());
    let top = (start.y.floor() as u32).min(canvas.height());
    let right = (end.x.ceil() as u32).min(canvas.width());
    let bottom = (end.y.ceil() as u32).min(canvas.height());
    if left >= right || top >= bottom {
        return None;
    }
    let segment = to - from;
    let length_squared = segment.length_sq();
    for y in top..bottom {
        let cy = y as f32 + 0.5;
        // Restrict work to the part of the stroke that can touch this scanline.
        let (row_left, row_right) = if segment.y.abs() > f32::EPSILON {
            let t0 = ((cy - pad - from.y) / segment.y).clamp(0.0, 1.0);
            let t1 = ((cy + pad - from.y) / segment.y).clamp(0.0, 1.0);
            let x0 = from.x + t0.min(t1) * segment.x;
            let x1 = from.x + t0.max(t1) * segment.x;
            (
                left.max((x0.min(x1) - pad).floor() as u32),
                right.min((x0.max(x1) + pad).ceil() as u32),
            )
        } else {
            (left, right)
        };
        for x in row_left..row_right {
            let delta = egui::pos2(x as f32 + 0.5, cy) - from;
            let t = if length_squared > 0.0 {
                (delta.dot(segment) / length_squared).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let coverage = pad - (delta - segment * t).length();
            if coverage >= 1.0 {
                canvas.put_pixel(x, y, Rgba([color[0], color[1], color[2], 255]));
            } else if coverage > 0.0 {
                let alpha = (coverage * 255.0).round() as u8;
                canvas
                    .get_pixel_mut(x, y)
                    .blend(&Rgba([color[0], color[1], color[2], alpha]));
            }
        }
    }
    Some([left, top, right - left, bottom - top])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn composite_clips_ink_to_crop_and_uses_the_crop_origin() {
        let ink = EditorInk {
            strokes: vec![
                Stroke {
                    color: [255, 0, 0],
                    radius: 1.0,
                    points: vec![egui::pos2(10.5, 8.5), egui::pos2(24.5, 8.5)],
                },
                Stroke {
                    color: [0, 255, 0],
                    radius: 1.0,
                    points: vec![egui::pos2(3.5, 3.5)],
                },
            ],
            ..EditorInk::default()
        };
        let crop =
            image::DynamicImage::ImageRgba8(RgbaImage::from_pixel(8, 6, Rgba([0, 0, 0, 255])));
        let edited = ink.composite(crop, 12, 6).into_rgba8();
        for x in 0..8 {
            assert_eq!(*edited.get_pixel(x, 2), Rgba([255, 0, 0, 255]));
            assert_eq!(*edited.get_pixel(x, 5), Rgba([0, 0, 0, 255]));
        }
    }

    #[test]
    fn brush_drag_connects_points_and_undo_keeps_the_previous_click() {
        let ctx = egui::Context::default();
        let size = egui::Vec2::splat(100.0);
        let mut ink = EditorInk {
            draw_mode: true,
            ..EditorInk::default()
        };
        let button = |pos, pressed| egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::NONE,
        };
        let dot = egui::pos2(20.5, 20.5);
        let from = egui::pos2(25.5, 50.5);
        let to = egui::pos2(70.5, 50.5);
        for events in [
            vec![],
            vec![button(dot, true), button(dot, false)],
            vec![button(from, true)],
            vec![egui::Event::PointerMoved(to)],
            vec![button(to, false)],
        ] {
            let _ = ctx.run(
                egui::RawInput {
                    events,
                    screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, size)),
                    ..Default::default()
                },
                |ctx| {
                    egui::CentralPanel::default().show(ctx, |ui| {
                        let (_, response) = ui
                            .allocate_at_least(ui.available_size(), egui::Sense::click_and_drag());
                        ink.interact(&response, size, 1.0, |point| point);
                    });
                },
            );
        }
        let pixels = &ink.preview.as_ref().unwrap().pixels;
        assert_eq!(ink.strokes.len(), 2);
        assert_eq!(pixels.get_pixel(20, 20).0[3], 255);
        assert_eq!(pixels.get_pixel(43, 50).0[3], 255);
        ink.undo();
        let pixels = &ink.preview.as_ref().unwrap().pixels;
        assert_eq!(pixels.get_pixel(20, 20).0[3], 255);
        assert_eq!(pixels.get_pixel(43, 50).0[3], 0);
        ink.undo();
        assert!(ink.preview.is_none());
    }
}

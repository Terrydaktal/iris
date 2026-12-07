use super::*;
use crate::app::model::{SidePanelResize, SidePanelTransition};
use std::time::{Duration, Instant};

impl SidePanelResize {
    fn measure_growth(&mut self, width: f32) {
        self.added_width =
            (width - self.original_width).clamp(0.0, self.target_width - self.original_width);
    }

    fn close_width(&self, width: f32, opening: bool) -> Option<f32> {
        if opening {
            Some(self.original_width)
        } else if self.added_width > 0.0 {
            Some((width - self.added_width).max(1.0))
        } else {
            None
        }
    }
}

impl SidePanelTransition {
    const TIMEOUT: Duration = Duration::from_millis(250);

    fn new(opening: bool, target_width: f32, now: Instant) -> Self {
        Self {
            opening,
            target_width,
            deadline: now + Self::TIMEOUT,
        }
    }

    fn ready(self, viewport_width: f32, now: Instant) -> bool {
        if now >= self.deadline {
            return true;
        }
        if self.opening {
            viewport_width + 6.0 >= self.target_width
        } else {
            viewport_width <= self.target_width + 1.0
        }
    }
}

impl ImageViewer {
    pub(crate) const SIDE_PANEL_WIDTH: f32 = 400.0;
    pub(crate) const MIN_WINDOW_WIDTH: f32 = 640.0;

    pub(crate) fn viewport_inner_size(ctx: &egui::Context) -> egui::Vec2 {
        ctx.input(|input| {
            input
                .viewport()
                .inner_rect
                .map(|rect| rect.size())
                .unwrap_or_else(|| input.viewport_rect().size())
        })
    }

    fn window_can_resize(ctx: &egui::Context) -> bool {
        ctx.input(|input| {
            let viewport = input.viewport();
            !viewport.maximized.unwrap_or(false) && !viewport.fullscreen.unwrap_or(false)
        })
    }

    fn set_window_width(&self, ctx: &egui::Context, width: f32, height: f32) {
        if !Self::window_can_resize(ctx) {
            return;
        }
        self.desktop.anchor_window_resize();
        ctx.send_viewport_cmd(egui::ViewportCommand::InnerSize(egui::vec2(width, height)));
    }

    pub(crate) fn side_panel_opening(&self) -> bool {
        self.side_panel_transition
            .is_some_and(|resize| resize.opening)
    }

    pub(crate) fn open_side_panel(&mut self, ctx: &egui::Context, mode: SidePanelMode) {
        if self
            .side_panel_transition
            .is_some_and(|resize| !resize.opening)
        {
            return;
        }
        self.side_panel_mode = mode;
        if self.show_exif || self.side_panel_opening() {
            return;
        }
        if !Self::window_can_resize(ctx) {
            self.show_exif = true;
            ctx.request_repaint();
            return;
        }

        let current_size = Self::viewport_inner_size(ctx);
        let target_width = (current_size.x + Self::SIDE_PANEL_WIDTH).max(Self::MIN_WINDOW_WIDTH);
        self.set_window_width(ctx, target_width, current_size.y);
        self.side_panel_resize = Some(SidePanelResize {
            original_width: current_size.x,
            target_width,
            added_width: 0.0,
        });
        self.side_panel_transition =
            Some(SidePanelTransition::new(true, target_width, Instant::now()));
        ctx.request_repaint();
    }

    pub(crate) fn close_side_panel(&mut self, ctx: &egui::Context) {
        if self
            .side_panel_transition
            .is_some_and(|resize| !resize.opening)
        {
            return;
        }
        let was_pending = self.side_panel_transition.take().is_some();
        if let Some(resize) = self.side_panel_resize.take()
            && Self::window_can_resize(ctx)
        {
            let current_size = Self::viewport_inner_size(ctx);
            if let Some(width) = resize.close_width(current_size.x, was_pending) {
                self.set_window_width(ctx, width, current_size.y);
                let now = Instant::now();
                let transition = SidePanelTransition::new(false, width, now);
                if self.show_exif && !transition.ready(current_size.x, now) {
                    self.side_panel_transition = Some(transition);
                    ctx.request_repaint();
                    return;
                }
            }
        }
        self.show_exif = false;
        ctx.request_repaint();
    }

    pub(crate) fn toggle_layout_side_panel(&mut self, ctx: &egui::Context) {
        let layout_active = (self.show_exif || self.side_panel_opening())
            && self.side_panel_mode == SidePanelMode::Layout;
        if layout_active {
            self.close_side_panel(ctx);
        } else {
            self.open_side_panel(ctx, SidePanelMode::Layout);
        }
    }

    pub(crate) fn apply_pending_side_panel_resize(&mut self, ctx: &egui::Context) {
        let Some(transition) = self.side_panel_transition else {
            return;
        };
        let now = Instant::now();
        let width = ctx.input(|input| input.viewport_rect().width());
        if !transition.ready(width, now) {
            ctx.request_repaint_after(transition.deadline.saturating_duration_since(now));
            return;
        }
        self.side_panel_transition = None;
        self.show_exif = transition.opening;
        if transition.opening
            && let Some(resize) = &mut self.side_panel_resize
        {
            resize.measure_growth(width);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Duration, Instant, SidePanelResize, SidePanelTransition};

    #[test]
    fn closing_sidebar_subtracts_only_the_space_that_was_added() {
        let mut resize = SidePanelResize {
            original_width: 457.0,
            target_width: 857.0,
            added_width: 0.0,
        };
        assert_eq!(resize.close_width(457.0, true), Some(457.0));
        assert_eq!(resize.close_width(457.0, false), None);

        resize.measure_growth(657.0);
        assert_eq!(resize.close_width(657.0, false), Some(457.0));
        resize.measure_growth(857.0);
        assert_eq!(resize.close_width(857.0, false), Some(457.0));
        assert_eq!(resize.close_width(957.0, false), Some(557.0));
    }

    #[test]
    fn sidebar_stays_reserved_until_the_viewport_shrinks() {
        let now = Instant::now();
        let transition = SidePanelTransition::new(false, 457.0, now);
        let next_frame = now + Duration::from_millis(5);

        assert!(!transition.ready(857.0, next_frame));
        assert!(!transition.ready(470.0, next_frame));
        assert!(transition.ready(457.0, next_frame));
        assert!(transition.ready(857.0, transition.deadline));
    }

    #[test]
    fn opening_waits_for_growth_before_taking_viewer_space() {
        let now = Instant::now();
        let transition = SidePanelTransition::new(true, 857.0, now);
        let next_frame = now + Duration::from_millis(5);

        assert!(!transition.ready(457.0, next_frame));
        assert!(transition.ready(857.0, next_frame));
        assert!(transition.ready(457.0, transition.deadline));
    }
}

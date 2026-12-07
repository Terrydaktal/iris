use std::path::Path;
use std::process::Command;

#[cfg(target_os = "linux")]
mod native_loop;
#[cfg(target_os = "linux")]
mod wayland_drop;

fn search_path_text(path: &Path) -> Option<&str> {
    let text = path.to_str()?;
    (path.is_absolute() && !text.contains(['\r', '\n', '\0'])).then_some(text)
}

fn take_window_search_drop(ctx: &eframe::egui::Context) -> Option<String> {
    ctx.input_mut(|input| {
        std::mem::take(&mut input.raw.dropped_files)
            .into_iter()
            .find_map(|drop| search_path_text(drop.path.as_deref()?).map(str::to_owned))
    })
}

fn mpv_command(path: &Path, start_seconds: Option<f32>) -> Command {
    let mut command = Command::new("mpv");
    command
        .arg("--force-window=immediate")
        .env_remove("XDG_ACTIVATION_TOKEN")
        .env_remove("DESKTOP_STARTUP_ID");
    if let Some(seconds) = start_seconds {
        command.arg(format!("--start={:.3}", seconds.max(0.0)));
    }
    command.arg("--").arg(path);
    command
}

fn spawn_mpv(command: &mut Command, activation_token: Option<&str>) -> Result<(), String> {
    if let Some(token) = activation_token {
        command.env("XDG_ACTIVATION_TOKEN", token);
    }
    command
        .spawn()
        .map(|_| ())
        .map_err(|error| format!("Unable to open video in mpv: {error}"))
}

#[cfg(test)]
mod playback_tests {
    use super::*;
    use std::ffi::OsStr;

    #[test]
    fn mpv_launch_requests_focus_and_preserves_the_video_path_and_frame_offset() {
        let command = mpv_command(Path::new("/media/library/video one.mp4"), Some(12.345));
        let args: Vec<_> = command.get_args().collect();
        assert_eq!(command.get_program(), OsStr::new("mpv"));
        assert_eq!(
            args,
            [
                "--force-window=immediate",
                "--start=12.345",
                "--",
                "/media/library/video one.mp4",
            ]
        );
    }

    #[test]
    fn mpv_launch_discards_stale_tokens_and_only_adds_requested_seek_offsets() {
        let command = mpv_command(Path::new("video.mp4"), None);
        let env: std::collections::HashMap<_, _> = command.get_envs().collect();
        assert_eq!(env.get(OsStr::new("XDG_ACTIVATION_TOKEN")), Some(&None));
        assert_eq!(env.get(OsStr::new("DESKTOP_STARTUP_ID")), Some(&None));
        assert!(
            !command
                .get_args()
                .any(|arg| arg.to_string_lossy().starts_with("--start="))
        );
        let command = mpv_command(Path::new("video.mp4"), Some(-4.0));
        assert!(command.get_args().any(|arg| arg == "--start=0.000"));
    }
}

#[cfg(test)]
mod search_drop_tests {
    use super::*;
    use eframe::egui;

    #[test]
    fn file_drop_fills_a_local_search_path_once() {
        let ctx = egui::Context::default();
        let path = std::env::temp_dir().join("photo with spaces.jpg");
        let _ = ctx.run(
            egui::RawInput {
                dropped_files: vec![
                    egui::DroppedFile::default(),
                    egui::DroppedFile {
                        path: Some("relative.jpg".into()),
                        ..Default::default()
                    },
                    egui::DroppedFile {
                        path: Some(path.clone()),
                        ..Default::default()
                    },
                ],
                ..Default::default()
            },
            |ctx| {
                assert_eq!(take_window_search_drop(ctx).as_deref(), path.to_str());
                assert_eq!(take_window_search_drop(ctx), None);
            },
        );
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum ViewerDrag {
    Pan,
    Export { left_window: bool },
}

fn viewer_drag(response: &eframe::egui::Response, exporting: bool) -> Option<ViewerDrag> {
    use eframe::egui::{Event, PointerButton};

    if exporting || !response.dragged_by(PointerButton::Primary) {
        return None;
    }

    let (outside_window, shift_down) = response.ctx.input(|input| {
        let outside_window = input.pointer.latest_pos().map_or_else(
            || {
                input
                    .events
                    .iter()
                    .any(|event| matches!(event, Event::PointerGone))
            },
            |position| !input.viewport_rect().contains(position),
        );
        (outside_window, input.modifiers.shift)
    });
    if outside_window || (shift_down && response.drag_started()) {
        // The compositor can consume the release. Retire the local pan at handoff.
        response.ctx.stop_dragging();
        Some(ViewerDrag::Export {
            left_window: outside_window,
        })
    } else if !shift_down {
        Some(ViewerDrag::Pan)
    } else {
        None
    }
}

#[cfg(test)]
mod viewer_gesture_tests {
    use super::*;
    use eframe::egui;

    fn frame(
        ctx: &egui::Context,
        events: Vec<egui::Event>,
        modifiers: egui::Modifiers,
    ) -> Option<ViewerDrag> {
        let mut action = None;
        let _ = ctx.run(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(640.0, 480.0),
                )),
                events,
                modifiers,
                ..Default::default()
            },
            |ctx| {
                egui::TopBottomPanel::top("toolbar").show(ctx, |ui| {
                    ui.label("Toolbar");
                });
                egui::SidePanel::right("duplicates")
                    .exact_width(180.0)
                    .show(ctx, |ui| {
                        ui.label("Duplicates");
                    });
                egui::CentralPanel::default().show(ctx, |ui| {
                    let (_, response) =
                        ui.allocate_at_least(ui.available_size(), egui::Sense::click_and_drag());
                    action = viewer_drag(&response, false).or(action.take());
                });
            },
        );
        action
    }

    fn button(pressed: bool, button: egui::PointerButton) -> egui::Event {
        egui::Event::PointerButton {
            pos: egui::pos2(100.0, 100.0),
            button,
            pressed,
            modifiers: egui::Modifiers::NONE,
        }
    }

    #[test]
    fn main_viewer_does_not_resume_panning_after_export_without_a_new_press() {
        let ctx = egui::Context::default();
        let modifiers = egui::Modifiers::NONE;
        frame(&ctx, Vec::new(), modifiers);
        for _ in 0..2 {
            frame(
                &ctx,
                vec![button(true, egui::PointerButton::Primary)],
                modifiers,
            );
            for position in [
                egui::pos2(200.0, 130.0),
                egui::pos2(520.0, 130.0), // Sidebar is still inside the app.
                egui::pos2(200.0, 10.0),  // Toolbar is still inside the app.
            ] {
                assert_eq!(
                    frame(&ctx, vec![egui::Event::PointerMoved(position)], modifiers,),
                    Some(ViewerDrag::Pan),
                );
            }
            assert_eq!(
                frame(
                    &ctx,
                    vec![egui::Event::PointerMoved(egui::pos2(650.0, 130.0))],
                    modifiers,
                ),
                Some(ViewerDrag::Export { left_window: true }),
            );
            // Wayland can return control to the viewer without forwarding a release.
            for x in [670.0, 300.0, 280.0, 650.0] {
                assert_eq!(
                    frame(
                        &ctx,
                        vec![egui::Event::PointerMoved(egui::pos2(x, 130.0))],
                        modifiers
                    ),
                    None,
                );
            }
        }
    }

    #[test]
    fn window_exit_without_pointer_coordinates_still_exports_a_held_viewer_drag() {
        let ctx = egui::Context::default();
        let modifiers = egui::Modifiers::NONE;
        frame(&ctx, Vec::new(), modifiers);
        assert_eq!(frame(&ctx, vec![egui::Event::PointerGone], modifiers), None);
        frame(
            &ctx,
            vec![button(true, egui::PointerButton::Primary)],
            modifiers,
        );
        frame(
            &ctx,
            vec![egui::Event::PointerMoved(egui::pos2(220.0, 140.0))],
            modifiers,
        );
        assert_eq!(
            frame(&ctx, vec![egui::Event::PointerGone], modifiers),
            Some(ViewerDrag::Export { left_window: true }),
        );
        assert_eq!(frame(&ctx, Vec::new(), modifiers), None);
    }

    #[test]
    fn shift_starts_export_inside_window_but_other_mouse_buttons_do_not() {
        for button_kind in [
            egui::PointerButton::Primary,
            egui::PointerButton::Middle,
            egui::PointerButton::Extra1,
            egui::PointerButton::Extra2,
        ] {
            let ctx = egui::Context::default();
            let modifiers = egui::Modifiers::SHIFT;
            frame(&ctx, Vec::new(), modifiers);
            assert_eq!(
                frame(&ctx, vec![button(true, button_kind)], modifiers),
                None,
            );
            let requested = frame(
                &ctx,
                vec![egui::Event::PointerMoved(egui::pos2(220.0, 140.0))],
                modifiers,
            );
            assert_eq!(
                requested,
                (button_kind == egui::PointerButton::Primary)
                    .then_some(ViewerDrag::Export { left_window: false })
            );
        }
    }
}

pub(crate) struct DesktopIntegration {
    ctx: eframe::egui::Context,
    #[cfg(target_os = "linux")]
    wayland: Option<native_loop::WaylandHandle>,
}

pub(crate) fn run_native(
    options: eframe::NativeOptions,
    create: impl FnOnce(&eframe::CreationContext<'_>, DesktopIntegration) -> Box<dyn eframe::App>,
) -> eframe::Result {
    #[cfg(target_os = "linux")]
    return native_loop::run(options, create);
    #[cfg(not(target_os = "linux"))]
    eframe::run_native(
        "iris",
        options,
        Box::new(move |cc| Ok(create(cc, DesktopIntegration::new(cc)))),
    )
}

impl DesktopIntegration {
    fn new(creation_context: &eframe::CreationContext<'_>) -> Self {
        Self {
            ctx: creation_context.egui_ctx.clone(),
            #[cfg(target_os = "linux")]
            wayland: None,
        }
    }

    pub(crate) fn poll(&mut self) -> Result<(), String> {
        #[cfg(target_os = "linux")]
        if let Some(wayland) = self.wayland.as_mut() {
            return wayland.borrow_mut().poll();
        }

        Ok(())
    }

    pub(crate) fn anchor_window_resize(&self) {
        #[cfg(target_os = "linux")]
        if let Some(wayland) = &self.wayland {
            wayland.borrow_mut().anchor_window_resize();
        }
    }

    pub(crate) fn begin_search_drop_frame(&mut self) {
        #[cfg(target_os = "linux")]
        if let Some(wayland) = &mut self.wayland {
            wayland.borrow_mut().begin_search_drop_frame();
        }
    }

    pub(crate) fn end_search_drop_frame(&mut self) {
        #[cfg(target_os = "linux")]
        if let Some(wayland) = &mut self.wayland {
            wayland.borrow_mut().end_search_drop_frame();
        }
    }

    pub(crate) fn search_drop_path(
        &mut self,
        response: &eframe::egui::Response,
        allow_image: bool,
    ) -> Option<String> {
        #[cfg(target_os = "linux")]
        if let Some(wayland) = &mut self.wayland {
            let ctx = &response.ctx;
            let scale = ctx.pixels_per_point()
                / ctx
                    .native_pixels_per_point()
                    .unwrap_or_else(|| ctx.pixels_per_point());
            let rect = eframe::egui::Rect::from_min_max(
                eframe::egui::Pos2::ZERO + response.rect.min.to_vec2() * scale,
                eframe::egui::Pos2::ZERO + response.rect.max.to_vec2() * scale,
            );
            return wayland
                .borrow_mut()
                .search_drop_path(rect, allow_image)
                .as_deref()
                .and_then(search_path_text)
                .map(str::to_owned);
        }
        let _ = allow_image;
        take_window_search_drop(&response.ctx)
    }

    pub(crate) fn start_file_drag(&mut self, path: &Path) -> Result<(), String> {
        #[cfg(target_os = "linux")]
        if let Some(wayland) = self.wayland.as_mut() {
            return wayland.borrow_mut().start(path);
        }

        let _ = path;
        Err("outbound file dragging is unavailable on this display backend".to_string())
    }

    pub(crate) fn open_video(
        &mut self,
        path: &Path,
        start_seconds: Option<f32>,
    ) -> Result<(), String> {
        let mut command = mpv_command(path, start_seconds);
        #[cfg(target_os = "linux")]
        if let Some(wayland) = self.wayland.as_mut() {
            let result = wayland.borrow_mut().launch_mpv(command);
            self.ctx.request_repaint();
            return result;
        }
        spawn_mpv(&mut command, None)
    }

    pub(crate) fn needs_poll(&self) -> bool {
        #[cfg(target_os = "linux")]
        if let Some(wayland) = self.wayland.as_ref() {
            let wayland = wayland.borrow();
            return wayland.is_active() || wayland.has_pending_launches();
        }
        false
    }

    pub(crate) fn viewer_drag(&self, response: &eframe::egui::Response) -> Option<ViewerDrag> {
        viewer_drag(response, self.is_active())
    }

    pub(crate) fn is_active(&self) -> bool {
        #[cfg(target_os = "linux")]
        if let Some(wayland) = self.wayland.as_ref() {
            return wayland.borrow().is_active();
        }

        false
    }
}

#[cfg(target_os = "linux")]
mod wayland {
    use super::spawn_mpv;
    use super::wayland_drop::{IncomingFiles, URI_LIST_MIME};
    use raw_window_handle::{
        HasDisplayHandle, HasWindowHandle as _, RawDisplayHandle, RawWindowHandle,
    };
    use std::fs::File;
    use std::io::Write as _;
    use std::os::fd::OwnedFd;
    use std::os::unix::ffi::OsStrExt as _;
    use std::path::Path;
    use std::process::Command;
    use std::time::{Duration, Instant};
    use wayland_client::backend::{Backend, ObjectId};
    use wayland_client::protocol::wl_data_device::{self, WlDataDevice};
    use wayland_client::protocol::wl_data_device_manager::{self, DndAction, WlDataDeviceManager};
    use wayland_client::protocol::wl_data_offer::{self, WlDataOffer};
    use wayland_client::protocol::wl_data_source::{self, WlDataSource};
    use wayland_client::protocol::wl_pointer::{self, WlPointer};
    use wayland_client::protocol::wl_registry::{self, WlRegistry};
    use wayland_client::protocol::wl_seat::{self, WlSeat};
    use wayland_client::protocol::wl_surface::WlSurface;
    use wayland_client::{Connection, Dispatch, EventQueue, Proxy as _, QueueHandle, WEnum};
    use wayland_protocols::xdg::activation::v1::client::xdg_activation_token_v1::{
        self, XdgActivationTokenV1,
    };
    use wayland_protocols::xdg::activation::v1::client::xdg_activation_v1::{
        self, XdgActivationV1,
    };

    mod plasma_resize;

    const BTN_LEFT: u32 = 0x110;

    pub(super) struct WaylandDesktop {
        connection: Connection,
        queue: EventQueue<DragState>,
        state: DragState,
        dispatch_error: Option<String>,
    }

    #[derive(Default)]
    struct DragState {
        activation: Option<XdgActivationV1>,
        activation_surface: Option<WlSurface>,
        activation_serial: Option<u32>,
        pending_launches: Vec<PendingLaunch>,
        launch_error: Option<String>,
        manager: Option<WlDataDeviceManager>,
        manager_version: u32,
        seat: Option<WlSeat>,
        pointer: Option<WlPointer>,
        data_device: Option<WlDataDevice>,
        window_surface: usize,
        resize_anchor: plasma_resize::WindowAnchor,
        incoming: IncomingFiles,
        pointer_surface: Option<WlSurface>,
        press_surface: Option<WlSurface>,
        press_serial: Option<u32>,
        outbound: Option<OutboundFileDrag>,
    }

    struct OutboundFileDrag {
        source: WlDataSource,
        payload: Vec<u8>,
        target: DragReturn,
    }

    #[derive(Default)]
    struct DragReturn {
        left_origin: bool,
    }

    impl DragReturn {
        fn enter(&mut self, own_window: bool) -> bool {
            if own_window {
                self.left_origin
            } else {
                self.leave();
                false
            }
        }

        fn leave(&mut self) {
            self.left_origin = true;
        }
    }

    struct PendingLaunch {
        token: XdgActivationTokenV1,
        command: Command,
        deadline: Instant,
    }

    impl WaylandDesktop {
        pub(super) fn register(event_loop: &impl HasDisplayHandle) -> Result<Self, String> {
            let display_handle = event_loop
                .display_handle()
                .map_err(|error| format!("failed to access display handle: {error}"))?;
            let RawDisplayHandle::Wayland(display) = display_handle.as_raw() else {
                return Err("Iris is not running on native Wayland".to_string());
            };
            // Winit owns the display. This guest backend has its own event queue and
            // neither disconnects the display nor independently reads its socket.
            let backend = unsafe { Backend::from_foreign_display(display.display.as_ptr().cast()) };
            let connection = Connection::from_backend(backend);
            let mut queue = connection.new_event_queue();
            let qh = queue.handle();
            let mut state = DragState::default();
            let _registry = connection.display().get_registry(&qh, ());

            // First enumerate globals, then receive the initial seat capabilities.
            queue
                .roundtrip(&mut state)
                .map_err(|error| format!("failed to enumerate Wayland globals: {error}"))?;
            queue.roundtrip(&mut state).map_err(|error| {
                format!("failed to initialize Wayland desktop integration: {error}")
            })?;

            Ok(Self {
                connection,
                queue,
                state,
                dispatch_error: None,
            })
        }

        pub(super) fn attach(
            mut self,
            creation_context: &eframe::CreationContext<'_>,
        ) -> Result<Self, String> {
            let window_handle = creation_context
                .window_handle()
                .map_err(|error| format!("failed to access window handle: {error}"))?;
            let RawWindowHandle::Wayland(window) = window_handle.as_raw() else {
                return Err("Iris has no native Wayland window".to_string());
            };
            self.state.window_surface = window.surface.as_ptr() as usize;
            // The window handle borrows Winit's live surface on our shared display.
            if let Ok(id) = unsafe {
                ObjectId::from_ptr(WlSurface::interface(), window.surface.as_ptr().cast())
            } && let Ok(surface) = WlSurface::from_id(&self.connection, id)
            {
                self.state.resize_anchor.set_surface(surface);
            }
            let ctx = &creation_context.egui_ctx;
            self.state.incoming = IncomingFiles::new(ctx.clone());
            Ok(self)
        }

        pub(super) fn dispatch_events(&mut self) {
            if self.dispatch_error.is_none()
                && let Err(error) = self.queue.dispatch_pending(&mut self.state)
            {
                self.dispatch_error = Some(format!("Wayland desktop dispatch failed: {error}"));
            }
            let _ = self.connection.flush();
        }

        pub(super) fn anchor_window_resize(&mut self) {
            self.dispatch_events();
            self.state.resize_anchor.anchor(&self.queue.handle());
            let _ = self.connection.flush();
        }

        pub(super) fn poll(&mut self) -> Result<(), String> {
            self.dispatch_events();
            if let Some(error) = self.dispatch_error.take() {
                return Err(error);
            }
            self.state.incoming.poll_transfer();
            let _ = self.connection.flush();
            // An unresponsive activation service must not prevent video playback.
            let now = Instant::now();
            for index in (0..self.state.pending_launches.len()).rev() {
                if self.state.pending_launches[index].deadline <= now {
                    let mut launch = self.state.pending_launches.swap_remove(index);
                    launch.token.destroy();
                    spawn_mpv(&mut launch.command, None)?;
                }
            }
            if let Some(error) = self.state.launch_error.take() {
                return Err(error);
            }
            Ok(())
        }

        pub(super) fn begin_search_drop_frame(&mut self) {
            self.state.incoming.begin_frame();
        }

        pub(super) fn end_search_drop_frame(&mut self) {
            self.state.incoming.end_frame();
            let _ = self.connection.flush();
        }

        pub(super) fn search_drop_path(
            &mut self,
            rect: eframe::egui::Rect,
            allow_image: bool,
        ) -> Option<std::path::PathBuf> {
            self.state.incoming.search_field(rect, allow_image)
        }

        pub(super) fn launch_mpv(&mut self, mut command: Command) -> Result<(), String> {
            self.poll()?;
            let Some(activation) = &self.state.activation else {
                return spawn_mpv(&mut command, None);
            };
            let token = activation.get_activation_token(&self.queue.handle(), ());
            if let (Some(serial), Some(seat)) = (self.state.activation_serial, &self.state.seat) {
                token.set_serial(serial, seat);
            }
            if let Some(surface) = &self.state.activation_surface {
                token.set_surface(surface);
            }
            token.set_app_id("mpv".to_string());
            token.commit();
            self.state.pending_launches.push(PendingLaunch {
                token,
                command,
                deadline: Instant::now() + Duration::from_secs(1),
            });
            if self.connection.flush().is_err() {
                let mut launch = self.state.pending_launches.pop().unwrap();
                launch.token.destroy();
                return spawn_mpv(&mut launch.command, None);
            }
            Ok(())
        }

        pub(super) fn has_pending_launches(&self) -> bool {
            !self.state.pending_launches.is_empty()
        }

        pub(super) fn start(&mut self, path: &Path) -> Result<(), String> {
            self.poll()?;
            if self.is_active() {
                return Ok(());
            }

            let path = std::fs::canonicalize(path)
                .map_err(|error| format!("cannot drag {}: {error}", path.display()))?;
            let manager = self
                .state
                .manager
                .clone()
                .ok_or_else(|| "Wayland data-device manager is unavailable".to_string())?;
            let data_device = self
                .state
                .data_device
                .clone()
                .ok_or_else(|| "Wayland data device is unavailable".to_string())?;
            let origin = self
                .state
                .press_surface
                .clone()
                .ok_or_else(|| "the initiating pointer press was not available".to_string())?;
            let serial = self
                .state
                .press_serial
                .ok_or_else(|| "the initiating pointer serial was not available".to_string())?;

            let qh = self.queue.handle();
            let source = manager.create_data_source(&qh, ());
            source.offer(URI_LIST_MIME.to_string());
            if self.state.manager_version >= 3 {
                source.set_actions(DndAction::Copy);
            }

            self.state.outbound = Some(OutboundFileDrag {
                source: source.clone(),
                payload: path_to_uri_list(&path).into_bytes(),
                target: DragReturn::default(),
            });
            self.state.press_surface = None;
            self.state.press_serial = None;
            data_device.start_drag(Some(&source), &origin, None, serial);
            if let Err(error) = self.connection.flush() {
                self.state.finish_drag();
                return Err(format!("failed to start Wayland file drag: {error}"));
            }
            Ok(())
        }

        pub(super) fn is_active(&self) -> bool {
            self.state.outbound.is_some()
        }
    }

    impl DragState {
        fn ensure_drag_devices(&mut self, qh: &QueueHandle<Self>) {
            if self.data_device.is_none()
                && let (Some(manager), Some(seat)) = (self.manager.as_ref(), self.seat.as_ref())
            {
                self.data_device = Some(manager.get_data_device(seat, qh, ()));
            }
        }

        fn finish_drag(&mut self) {
            if let Some(drag) = self.outbound.take() {
                drag.source.destroy();
            }
        }
    }

    impl Dispatch<WlRegistry, ()> for DragState {
        fn event(
            state: &mut Self,
            registry: &WlRegistry,
            event: wl_registry::Event,
            _data: &(),
            _connection: &Connection,
            qh: &QueueHandle<Self>,
        ) {
            let wl_registry::Event::Global {
                name,
                interface,
                version,
            } = event
            else {
                return;
            };

            if interface == XdgActivationV1::interface().name && state.activation.is_none() {
                state.activation = Some(registry.bind(name, 1, qh, ()));
            } else if interface == WlDataDeviceManager::interface().name && state.manager.is_none()
            {
                let version = version.min(3);
                state.manager = Some(registry.bind(name, version, qh, ()));
                state.manager_version = version;
                state.ensure_drag_devices(qh);
            } else if interface == WlSeat::interface().name && state.seat.is_none() {
                state.seat = Some(registry.bind(name, version.min(7), qh, ()));
                state.ensure_drag_devices(qh);
            } else {
                state
                    .resize_anchor
                    .bind_global(registry, name, &interface, version, qh);
            }
        }
    }

    impl Dispatch<WlSeat, ()> for DragState {
        fn event(
            state: &mut Self,
            seat: &WlSeat,
            event: wl_seat::Event,
            _data: &(),
            _connection: &Connection,
            qh: &QueueHandle<Self>,
        ) {
            if let wl_seat::Event::Capabilities { capabilities } = event
                && let WEnum::Value(capabilities) = capabilities
                && capabilities.contains(wl_seat::Capability::Pointer)
                && state.pointer.is_none()
            {
                state.pointer = Some(seat.get_pointer(qh, ()));
            }
        }
    }

    impl Dispatch<WlPointer, ()> for DragState {
        fn event(
            state: &mut Self,
            _pointer: &WlPointer,
            event: wl_pointer::Event,
            _data: &(),
            _connection: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            match event {
                wl_pointer::Event::Enter {
                    surface, serial, ..
                } => {
                    state.activation_surface = Some(surface.clone());
                    state.activation_serial = Some(serial);
                    state.pointer_surface = Some(surface);
                }
                wl_pointer::Event::Leave { surface, .. } => {
                    if state
                        .pointer_surface
                        .as_ref()
                        .is_some_and(|current| current == &surface)
                    {
                        state.pointer_surface = None;
                    }
                }
                wl_pointer::Event::Button {
                    serial,
                    button,
                    state: button_state,
                    ..
                } => {
                    state.activation_serial = Some(serial);
                    if let Some(surface) = &state.pointer_surface {
                        state.activation_surface = Some(surface.clone());
                    }
                    if button != BTN_LEFT {
                        return;
                    }
                    match button_state {
                        WEnum::Value(wl_pointer::ButtonState::Pressed) => {
                            state.press_serial = Some(serial);
                            state.press_surface = state.pointer_surface.clone();
                        }
                        WEnum::Value(wl_pointer::ButtonState::Released) => {
                            state.press_serial = None;
                            state.press_surface = None;
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
        }
    }

    impl Dispatch<WlDataDeviceManager, ()> for DragState {
        fn event(
            _state: &mut Self,
            _manager: &WlDataDeviceManager,
            _event: wl_data_device_manager::Event,
            _data: &(),
            _connection: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
        }
    }

    impl Dispatch<XdgActivationV1, ()> for DragState {
        fn event(
            _state: &mut Self,
            _activation: &XdgActivationV1,
            _event: xdg_activation_v1::Event,
            _data: &(),
            _connection: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
        }
    }

    impl Dispatch<XdgActivationTokenV1, ()> for DragState {
        fn event(
            state: &mut Self,
            token: &XdgActivationTokenV1,
            event: xdg_activation_token_v1::Event,
            _data: &(),
            _connection: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            if let xdg_activation_token_v1::Event::Done {
                token: activation_token,
            } = event
                && let Some(index) = state
                    .pending_launches
                    .iter()
                    .position(|launch| &launch.token == token)
            {
                let mut launch = state.pending_launches.swap_remove(index);
                launch.token.destroy();
                if let Err(error) = spawn_mpv(&mut launch.command, Some(&activation_token)) {
                    state.launch_error = Some(error);
                }
            }
        }
    }

    impl Dispatch<WlDataDevice, ()> for DragState {
        wayland_client::event_created_child!(DragState, WlDataDevice, [
            0 => (WlDataOffer, ())
        ]);

        fn event(
            state: &mut Self,
            _device: &WlDataDevice,
            event: wl_data_device::Event,
            _data: &(),
            _connection: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            match event {
                wl_data_device::Event::Enter {
                    serial,
                    surface,
                    x,
                    y,
                    id: Some(offer),
                } => {
                    let own_window = surface.id().as_ptr() as usize == state.window_surface;
                    if let Some(drag) = &mut state.outbound {
                        state.incoming.ignore_offer(offer);
                        if drag.target.enter(own_window) {
                            state.finish_drag();
                        }
                    } else if own_window {
                        state.incoming.enter(offer, serial, x, y);
                    } else {
                        state.incoming.ignore_offer(offer);
                    }
                }
                wl_data_device::Event::Motion { x, y, .. } => state.incoming.motion(x, y),
                wl_data_device::Event::Leave => {
                    // The compositor can enter the origin at startup. Wait until it
                    // reports departure before cancelling on return.
                    if let Some(drag) = &mut state.outbound {
                        drag.target.leave();
                    }
                    state.incoming.leave();
                }
                wl_data_device::Event::Drop => state.incoming.drop_file(),
                wl_data_device::Event::Selection { id: Some(offer) } => {
                    state.incoming.ignore_offer(offer);
                }
                _ => {}
            }
        }
    }

    impl Dispatch<WlDataOffer, ()> for DragState {
        fn event(
            state: &mut Self,
            offer: &WlDataOffer,
            event: wl_data_offer::Event,
            _data: &(),
            _connection: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            state.incoming.offer_event(offer, event);
        }
    }

    impl Dispatch<WlDataSource, ()> for DragState {
        fn event(
            state: &mut Self,
            source: &WlDataSource,
            event: wl_data_source::Event,
            _data: &(),
            _connection: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            let Some(drag) = state
                .outbound
                .as_ref()
                .filter(|drag| &drag.source == source)
            else {
                return;
            };
            match event {
                wl_data_source::Event::Send { mime_type, fd } if mime_type == URI_LIST_MIME => {
                    write_payload(fd, &drag.payload);
                }
                wl_data_source::Event::Cancelled | wl_data_source::Event::DndFinished => {
                    state.finish_drag();
                }
                _ => {}
            }
        }
    }

    fn write_payload(fd: OwnedFd, payload: &[u8]) {
        let mut file = File::from(fd);
        let _ = file.write_all(payload);
        let _ = file.flush();
    }

    fn path_to_uri_list(path: &Path) -> String {
        let mut uri = String::from("file://");
        for byte in path.as_os_str().as_bytes() {
            if byte.is_ascii_alphanumeric() || matches!(byte, b'/' | b'-' | b'.' | b'_' | b'~') {
                uri.push(*byte as char);
            } else {
                use std::fmt::Write as _;
                let _ = write!(uri, "%{byte:02X}");
            }
        }
        uri.push_str("\r\n");
        uri
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::path::PathBuf;

        #[test]
        fn startup_enter_keeps_file_drag_live_until_it_leaves_and_returns() {
            let mut target = DragReturn::default();
            assert!(!target.enter(true));
            target.leave();
            assert!(target.enter(true));
        }

        #[test]
        fn entering_another_surface_does_not_cancel_the_drag() {
            let mut target = DragReturn::default();
            assert!(!target.enter(false));
            assert!(target.enter(true));
        }

        #[test]
        fn file_drag_uri_list_escapes_reserved_path_bytes() {
            assert_eq!(
                path_to_uri_list(&PathBuf::from("/tmp/photo one#2.jpg")),
                "file:///tmp/photo%20one%232.jpg\r\n"
            );
        }
    }
}

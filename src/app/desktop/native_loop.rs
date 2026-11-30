use super::{DesktopIntegration, wayland::WaylandDesktop};
use std::cell::{Cell, RefCell};
use std::rc::{Rc, Weak};
use winit::application::ApplicationHandler;
use winit::event::{DeviceEvent, DeviceId, StartCause, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::platform::{
    run_on_demand::EventLoopExtRunOnDemand as _, x11::EventLoopBuilderExtX11 as _,
};
use winit::window::WindowId;

pub(super) type WaylandHandle = Rc<RefCell<WaylandDesktop>>;

pub(super) fn run(
    options: eframe::NativeOptions,
    create: impl FnOnce(&eframe::CreationContext<'_>, DesktopIntegration) -> Box<dyn eframe::App>,
) -> eframe::Result {
    let mut builder = EventLoop::with_user_event();
    if std::env::var_os("WINIT_UNIX_BACKEND").as_deref() == Some("x11".as_ref()) {
        builder.with_x11();
    }
    let mut event_loop = builder.build()?;
    // KWin sends drops to the first data device. Register before egui's clipboard.
    let wayland = WaylandDesktop::register(&event_loop).ok();
    let active_wayland = RefCell::new(Weak::new());
    let started = Cell::new(false);
    let eframe = eframe::create_native(
        "iris",
        options,
        Box::new({
            let (started, active_wayland) = (&started, &active_wayland);
            move |cc| {
                let mut desktop = DesktopIntegration::new(cc);
                if let Some(wayland) = wayland.and_then(|w| w.attach(cc).ok()) {
                    let wayland = Rc::new(RefCell::new(wayland));
                    active_wayland.replace(Rc::downgrade(&wayland));
                    desktop.wayland = Some(wayland);
                }
                let app = create(cc, desktop);
                started.set(true);
                Ok(app)
            }
        }),
        &event_loop,
    );
    event_loop.run_app_on_demand(&mut NativeApp {
        eframe,
        wayland: &active_wayland,
    })?;
    if !started.get() {
        return Err(eframe::Error::AppCreation(
            "Iris could not initialize the native window".into(),
        ));
    }
    Ok(())
}

struct NativeApp<'a> {
    eframe: eframe::EframeWinitApplication<'a>,
    wayland: &'a RefCell<Weak<RefCell<WaylandDesktop>>>,
}

impl ApplicationHandler<eframe::UserEvent> for NativeApp<'_> {
    fn about_to_wait(&mut self, loop_: &ActiveEventLoop) {
        // Winit reads the shared display but does not dispatch our queue.
        if let Some(wayland) = self.wayland.borrow().upgrade() {
            wayland.borrow_mut().dispatch_events();
        }
        self.eframe.about_to_wait(loop_);
    }

    fn new_events(&mut self, loop_: &ActiveEventLoop, cause: StartCause) {
        self.eframe.new_events(loop_, cause);
    }

    fn resumed(&mut self, loop_: &ActiveEventLoop) {
        self.eframe.resumed(loop_);
    }

    fn window_event(&mut self, loop_: &ActiveEventLoop, id: WindowId, event: WindowEvent) {
        self.eframe.window_event(loop_, id, event);
    }

    fn user_event(&mut self, loop_: &ActiveEventLoop, event: eframe::UserEvent) {
        self.eframe.user_event(loop_, event);
    }

    fn device_event(&mut self, loop_: &ActiveEventLoop, id: DeviceId, event: DeviceEvent) {
        self.eframe.device_event(loop_, id, event);
    }

    fn suspended(&mut self, loop_: &ActiveEventLoop) {
        self.eframe.suspended(loop_);
    }

    fn exiting(&mut self, loop_: &ActiveEventLoop) {
        self.eframe.exiting(loop_);
    }

    fn memory_warning(&mut self, loop_: &ActiveEventLoop) {
        self.eframe.memory_warning(loop_);
    }
}

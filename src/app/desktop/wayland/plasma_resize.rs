use super::DragState;
use std::collections::HashMap;
use wayland_client::{
    Connection, Dispatch, Proxy as _, QueueHandle,
    backend::ObjectId,
    protocol::{wl_registry::WlRegistry, wl_surface::WlSurface},
};
use wayland_protocols_plasma::plasma_shell::client::{
    org_kde_plasma_shell::OrgKdePlasmaShell, org_kde_plasma_surface::OrgKdePlasmaSurface,
};
use wayland_protocols_plasma::plasma_window_management::client::{
    org_kde_plasma_window::{self, OrgKdePlasmaWindow},
    org_kde_plasma_window_management::{self, OrgKdePlasmaWindowManagement},
};

#[derive(Default)]
pub(super) struct WindowAnchor {
    shell: Option<OrgKdePlasmaShell>,
    surface: Option<WlSurface>,
    shell_surface: Option<OrgKdePlasmaSurface>,
    candidates: HashMap<ObjectId, WindowInfo>,
    window: Option<OrgKdePlasmaWindow>,
    position: Option<(i32, i32)>,
}

#[derive(Default)]
struct WindowInfo {
    our_process: bool,
    iris: bool,
    position: Option<(i32, i32)>,
}

impl WindowAnchor {
    pub(super) fn bind_global(
        &mut self,
        registry: &WlRegistry,
        name: u32,
        interface: &str,
        version: u32,
        queue: &QueueHandle<DragState>,
    ) {
        if interface == OrgKdePlasmaShell::interface().name {
            self.shell = Some(registry.bind(name, 1, queue, ()));
        } else if interface == OrgKdePlasmaWindowManagement::interface().name && version >= 13 {
            let _: OrgKdePlasmaWindowManagement = registry.bind(name, 13, queue, ());
        }
    }

    pub(super) fn set_surface(&mut self, surface: WlSurface) {
        self.surface = Some(surface);
    }

    pub(super) fn anchor(&mut self, queue: &QueueHandle<DragState>) {
        let (Some(shell), Some(surface), Some((x, y))) =
            (&self.shell, &self.surface, self.position)
        else {
            return;
        };
        // Setting the current position makes KWin keep this corner on a client resize.
        self.shell_surface
            .get_or_insert_with(|| shell.get_surface(surface, queue, ()))
            .set_position(x, y);
    }
}

impl Dispatch<OrgKdePlasmaWindowManagement, ()> for DragState {
    fn event(
        state: &mut Self,
        manager: &OrgKdePlasmaWindowManagement,
        event: org_kde_plasma_window_management::Event,
        _: &(),
        _: &Connection,
        queue: &QueueHandle<Self>,
    ) {
        let anchor = &mut state.resize_anchor;
        if let org_kde_plasma_window_management::Event::WindowWithUuid { uuid, .. } = event
            && anchor.surface.is_some()
            && anchor.shell.is_some()
            && anchor.window.is_none()
        {
            let window = manager.get_window_by_uuid(uuid, queue, ());
            anchor.candidates.insert(window.id(), WindowInfo::default());
        }
    }
}

impl Dispatch<OrgKdePlasmaWindow, ()> for DragState {
    fn event(
        state: &mut Self,
        window: &OrgKdePlasmaWindow,
        event: org_kde_plasma_window::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        use org_kde_plasma_window::Event;

        let anchor = &mut state.resize_anchor;
        if anchor.window.as_ref() == Some(window) {
            match event {
                Event::Geometry { x, y, .. } => anchor.position = Some((x, y)),
                Event::Unmapped => {
                    anchor.window = None;
                    anchor.position = None;
                    window.destroy();
                }
                _ => {}
            }
            return;
        }

        let id = window.id();
        let Some(info) = anchor.candidates.get_mut(&id) else {
            return;
        };
        match event {
            Event::AppIdChanged { app_id } => info.iris = app_id == "iris",
            Event::PidChanged { pid } => info.our_process = pid == std::process::id(),
            Event::Geometry { x, y, .. } => info.position = Some((x, y)),
            Event::InitialState => {
                let info = anchor.candidates.remove(&id).expect("known Plasma window");
                if info.our_process && info.iris && anchor.window.is_none() {
                    anchor.position = info.position;
                    anchor.window = Some(window.clone());
                } else {
                    window.destroy();
                }
            }
            Event::Unmapped => {
                anchor.candidates.remove(&id);
                window.destroy();
            }
            _ => {}
        }
    }
}

wayland_client::delegate_noop!(DragState: ignore OrgKdePlasmaShell);
wayland_client::delegate_noop!(DragState: ignore OrgKdePlasmaSurface);

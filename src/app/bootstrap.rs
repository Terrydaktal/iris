use super::*;

fn get_socket_path() -> PathBuf {
    let username = std::env::var("USER")
        .unwrap_or_else(|_| std::env::var("USERNAME").unwrap_or_else(|_| "default".to_string()));
    std::env::temp_dir().join(format!("iris_{}.sock", username))
}

pub(crate) fn initial_window_size(path: &Path, start_on_home_page: bool) -> [f32; 2] {
    if !start_on_home_page && path.is_file() && !is_video_path(path) {
        if let Ok((width, height)) = viewer_assets::image_dimensions(path) {
            if width > 0 && height > 0 {
                let scale = INITIAL_IMAGE_DISPLAY_HEIGHT / height as f32;
                return [
                    width as f32 * scale,
                    INITIAL_IMAGE_DISPLAY_HEIGHT + IMAGE_VIEWER_TOP_BAR_HEIGHT,
                ];
            }
        }
    }
    [1200.0, 800.0]
}

pub(crate) fn run() -> eframe::Result {
    let args: Vec<String> = std::env::args().collect();
    if let Some(result) = handle_cli(&args) {
        return result
            .map_err(|error| eframe::Error::AppCreation(Box::new(std::io::Error::other(error))));
    }
    let mut reuse_window = false;
    let mut no_daemon = false;
    let mut image_args = Vec::new();

    for arg in args.iter().skip(1) {
        if arg == "--same-window" || arg == "-s" || arg == "--reuse-window" || arg == "-r" {
            reuse_window = true;
        } else if arg == "--new-window" || arg == "-n" {
            // New window is now the default behavior, so this flag is a no-op
        } else if arg == "--no-daemon" {
            no_daemon = true;
        } else {
            image_args.push(arg.clone());
        }
    }

    if image_args.len() > 6 {
        eprintln!("Iris comparison mode accepts at most six paths.");
        return Ok(());
    }
    let requested_paths: Vec<PathBuf> = image_args
        .into_iter()
        .map(|path| {
            let path = PathBuf::from(path);
            path.canonicalize().unwrap_or(path)
        })
        .collect();
    let start_on_home_page = requested_paths.is_empty();
    let comparison_paths = (requested_paths.len() >= 2).then(|| requested_paths.clone());
    let image_path = requested_paths
        .first()
        .cloned()
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));

    let request_payload = || {
        comparison_paths
            .as_ref()
            .map(|paths| {
                serde_json::to_string(
                    &paths
                        .iter()
                        .map(|path| path.to_string_lossy().to_string())
                        .collect::<Vec<_>>(),
                )
                .expect("comparison paths should be serializable")
            })
            .unwrap_or_else(|| image_path.to_string_lossy().to_string())
    };

    let socket_path = get_socket_path();
    let mut socket_active = false;

    // Check if another instance is already actively listening on the socket
    if let Ok(mut stream) = std::os::unix::net::UnixStream::connect(&socket_path) {
        socket_active = true;
        if reuse_window {
            use std::io::Write;
            let payload = request_payload();
            if let Err(e) = stream.write_all(payload.as_bytes()) {
                eprintln!("Error sending path to existing instance: {}", e);
            } else {
                println!("Opened requested path(s) in the existing window.");
                std::process::exit(0);
            }
        }
    }

    // Since we need to spawn the GUI, daemonize if we are not already the background daemon child
    let is_daemon_child = std::env::var("IRIS_DAEMON").is_ok();
    if !is_daemon_child && !no_daemon {
        let mut cmd = Command::new(std::env::current_exe().unwrap());
        for arg in args.iter().skip(1) {
            cmd.arg(arg);
        }
        cmd.env("IRIS_DAEMON", "1");
        cmd.stdin(std::process::Stdio::null());
        cmd.stdout(std::process::Stdio::null());
        cmd.stderr(std::process::Stdio::null());
        match cmd.spawn() {
            Ok(_) => {
                std::process::exit(0);
            }
            Err(e) => {
                eprintln!("Failed to spawn background instance: {}", e);
            }
        }
    }

    let ctx_shared: Arc<Mutex<Option<egui::Context>>> = Arc::new(Mutex::new(None));
    let (tx, rx) = std::sync::mpsc::channel::<OpenRequest>();
    let bind_socket = !socket_active;

    if bind_socket {
        if socket_path.exists() {
            let _ = std::fs::remove_file(&socket_path);
        }

        let tx_clone = tx.clone();
        let socket_path_clone = socket_path.clone();
        let ctx_shared_clone = ctx_shared.clone();
        std::thread::spawn(move || {
            if let Ok(listener) = std::os::unix::net::UnixListener::bind(&socket_path_clone) {
                for stream in listener.incoming() {
                    if let Ok(mut stream) = stream {
                        use std::io::Read;
                        let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(2)));
                        let mut buf = Vec::with_capacity(4096);
                        let _ = stream.by_ref().take(64 * 1024 + 1).read_to_end(&mut buf);
                        if buf.len() <= 64 * 1024 {
                            if !buf.is_empty() {
                                if let Ok(path_str) = String::from_utf8(buf) {
                                    let request = serde_json::from_str::<Vec<String>>(&path_str)
                                        .map(|paths| {
                                            OpenRequest::Comparison(
                                                paths.into_iter().map(PathBuf::from).collect(),
                                            )
                                        })
                                        .unwrap_or_else(|_| {
                                            OpenRequest::Single(PathBuf::from(path_str))
                                        });
                                    let _ = tx_clone.send(request);
                                    if let Ok(lock) = ctx_shared_clone.lock() {
                                        if let Some(ctx) = lock.as_ref() {
                                            ctx.request_repaint();
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        });
    }

    let diagnostics = DiagnosticState::new();
    diagnostics.install_global();
    let shutdown_cleanup = ShutdownCleanup::default();
    let window_size = initial_window_size(&image_path, start_on_home_page);
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_app_id("iris")
            .with_inner_size(window_size)
            .with_title("Iris"),
        ..Default::default()
    };

    let diagnostics_clone = diagnostics.clone();
    let shutdown_cleanup_clone = shutdown_cleanup.clone();

    let result = super::desktop::run_native(options, move |cc, desktop| {
        egui_extras::install_image_loaders(&cc.egui_ctx);
        Box::new(ImageViewer::new(
            image_path,
            rx,
            ctx_shared,
            start_on_home_page,
            comparison_paths,
            diagnostics_clone,
            shutdown_cleanup_clone,
            desktop,
        ))
    });

    if bind_socket {
        let _ = std::fs::remove_file(&socket_path);
    }
    diagnostics.shutdown();
    shutdown_cleanup.finish();

    #[cfg(target_os = "linux")]
    if let Err(error) = &result
        && std::env::var_os("WINIT_UNIX_BACKEND").as_deref() != Some("x11".as_ref())
        && ["WAYLAND_DISPLAY", "WAYLAND_SOCKET"]
            .into_iter()
            .any(|name| std::env::var_os(name).is_some_and(|value| !value.is_empty()))
        && std::env::var_os("DISPLAY").is_some_and(|value| !value.is_empty())
    {
        use std::os::unix::process::CommandExt as _;
        // Winit cannot create a second event loop in the same process. Retry with
        // a clean X11 event loop after releasing this instance's resources.
        eprintln!("Iris: native window failed ({error}); retrying with X11");
        let exec_error = std::process::Command::new(
            std::env::current_exe().map_err(|e| eframe::Error::AppCreation(Box::new(e)))?,
        )
        .args(std::env::args_os().skip(1))
        .env("WINIT_UNIX_BACKEND", "x11")
        .exec();
        eprintln!("Iris: could not restart with X11: {exec_error}");
    }

    result
}

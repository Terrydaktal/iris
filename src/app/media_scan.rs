use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(test)]
use std::sync::mpsc::{Receiver, TryRecvError};

#[cfg(test)]
pub(crate) fn drain_scan_batch(rx: &Receiver<PathBuf>, limit: usize) -> (Vec<PathBuf>, bool) {
    let mut paths = Vec::new();
    while paths.len() < limit {
        match rx.try_recv() {
            Ok(path) => paths.push(path),
            Err(TryRecvError::Empty) => break,
            Err(TryRecvError::Disconnected) => return (paths, true),
        }
    }
    (paths, false)
}

pub(crate) fn apply_scan_batch(
    paths: &mut Arc<Vec<PathBuf>>,
    video_indices: &mut Vec<usize>,
    batch: Vec<PathBuf>,
    complete: bool,
) {
    // A filename search or viewer may retain an immutable snapshot. Otherwise
    // append in place instead of cloning the growing path list every repaint.
    let paths = Arc::make_mut(paths);
    let first_index = paths.len();
    video_indices.extend(batch.iter().enumerate().filter_map(|(index, path)| {
        super::paths::is_video_path(path).then_some(first_index + index)
    }));
    paths.extend(batch);
    if complete {
        paths.sort_by(|a, b| b.cmp(a));
        *video_indices = paths
            .iter()
            .enumerate()
            .filter_map(|(index, path)| super::paths::is_video_path(path).then_some(index))
            .collect();
    }
}

pub(crate) enum ScanUpdate {
    Paths(Vec<PathBuf>),
    Complete(Vec<PathBuf>, Vec<usize>),
}

pub(crate) fn scan_gallery(
    root: &Path,
    tx: &std::sync::mpsc::SyncSender<ScanUpdate>,
    token: &AtomicU64,
    generation: u64,
    priority: &PreviewPriority,
    wake: impl Fn(),
) {
    let mut paths = Vec::new();
    let mut batch = Vec::new();
    let mut last_publish = std::time::Instant::now();
    let links = super::preview_store::paired();
    let offline = !root.is_dir();
    let mut emit = |path: PathBuf| {
        if links.get(&path).is_some_and(|pair| pair.hides(&path)) {
            return true;
        }
        batch.push(path.clone());
        paths.push(path);
        if paths.len() == 1 || batch.len() >= 1024 || last_publish.elapsed().as_millis() >= 16 {
            if tx
                .send(ScanUpdate::Paths(std::mem::take(&mut batch)))
                .is_err()
            {
                return false;
            }
            last_publish = std::time::Instant::now();
            wake();
        }
        true
    };
    if offline {
        for path in super::preview_store::offline_paths(root, -1) {
            if token.load(Ordering::Relaxed) != generation || !emit(path) {
                break;
            }
        }
    } else {
        collect_images_recursive_cancelable(
            root,
            &mut emit,
            &mut HashSet::new(),
            token,
            generation,
            priority,
        );
    }
    if token.load(Ordering::Relaxed) == generation {
        paths.sort_unstable_by(|a, b| b.cmp(a));
        let videos = paths
            .iter()
            .enumerate()
            .filter_map(|(i, path)| super::paths::is_video_path(path).then_some(i))
            .collect();
        let _ = tx.send(ScanUpdate::Complete(paths, videos));
        wake();
    }
}

pub(crate) fn is_supported_media_path(path: &Path) -> bool {
    matches!(
        path.extension()
            .and_then(|x| x.to_str())
            .map(|x| x.to_ascii_lowercase())
            .as_deref(),
        Some(
            "jpg"
                | "jpeg"
                | "png"
                | "bmp"
                | "gif"
                | "webp"
                | "tiff"
                | "avif"
                | "heif"
                | "heic"
                | "ico"
                | "icns"
                | "svg"
                | "mp4"
                | "mov"
                | "avi"
                | "mkv"
                | "webm"
                | "m4v"
                | "wmv"
                | "mpg"
                | "mpeg"
        )
    )
}

pub(crate) fn collect_images_recursive_cancelable(
    dir: &Path,
    on_file: &mut impl FnMut(PathBuf) -> bool,
    visited: &mut HashSet<PathBuf>,
    token: &AtomicU64,
    generation: u64,
    priority: &PreviewPriority,
) {
    let disk = disk_for_path(dir);
    if !priority.wait(disk.as_deref(), token, generation) {
        return;
    }
    let canon_dir = match dir.canonicalize() {
        Ok(c) => c,
        Err(_) => dir.to_path_buf(),
    };
    if !visited.insert(canon_dir.clone()) {
        return;
    }
    if let Ok(entries) = std::fs::read_dir(&canon_dir) {
        for entry in entries.filter_map(|e| e.ok()) {
            if !priority.wait(disk.as_deref(), token, generation) {
                return;
            }
            let Ok(file_type) = entry.file_type() else {
                continue;
            };
            if file_type.is_symlink() {
                continue;
            }
            let path = entry.path();
            if file_type.is_dir() {
                collect_images_recursive_cancelable(
                    &path, on_file, visited, token, generation, priority,
                );
            } else if file_type.is_file() {
                // The directory is already canonical and symlinks are skipped.
                // Do not perform a separate filesystem lookup for every file.
                if is_supported_media_path(&path) && !on_file(path) {
                    return;
                }
            }
        }
    }
}

pub(crate) fn collect_flat_images(dir: &Path) -> Vec<PathBuf> {
    let mut collected = Vec::new();
    let links = super::preview_store::paired();
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.filter_map(|entry| entry.ok()) {
            let Ok(file_type) = entry.file_type() else {
                continue;
            };
            let path = entry.path();
            if file_type.is_file()
                && is_supported_media_path(&path)
                && !links.get(&path).is_some_and(|pair| pair.hides(&path))
            {
                collected.push(path);
            }
        }
    }
    collected.sort();
    collected
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    #[test]
    fn discovery_is_published_before_the_scan_finishes() {
        let (tx, rx) = mpsc::channel();
        tx.send(PathBuf::from("first.jpg")).unwrap();
        tx.send(PathBuf::from("second.mp4")).unwrap();
        let (batch, complete) = drain_scan_batch(&rx, 4096);
        assert!(!complete);

        let mut paths = Arc::new(Vec::new());
        let mut videos = Vec::new();
        apply_scan_batch(&mut paths, &mut videos, batch, complete);
        assert_eq!(paths.len(), 2);
        assert_eq!(paths[0], PathBuf::from("first.jpg"));
        assert_eq!(videos, vec![1]);

        drop(tx);
        let (batch, complete) = drain_scan_batch(&rx, 4096);
        assert!(complete);
        apply_scan_batch(&mut paths, &mut videos, batch, complete);
        assert_eq!(paths[0], PathBuf::from("second.mp4"));
        assert_eq!(videos, vec![0]);
    }

    #[test]
    fn discovery_batches_bound_work_without_losing_paths() {
        let (tx, rx) = mpsc::channel();
        for name in ["a.jpg", "b.jpg", "c.jpg"] {
            tx.send(PathBuf::from(name)).unwrap();
        }
        drop(tx);
        let (first, complete) = drain_scan_batch(&rx, 2);
        assert_eq!(first, vec![PathBuf::from("a.jpg"), PathBuf::from("b.jpg")]);
        assert!(!complete);
        let (second, complete) = drain_scan_batch(&rx, 2);
        assert_eq!(second, vec![PathBuf::from("c.jpg")]);
        assert!(complete);
    }

    #[test]
    fn discovery_appends_in_place_and_keeps_search_and_navigation_snapshots_stable() {
        let mut paths = Arc::new(vec![PathBuf::from("a.jpg"), PathBuf::from("z.mp4")]);
        let mut videos = vec![1];
        let original = Arc::as_ptr(&paths);
        apply_scan_batch(&mut paths, &mut videos, vec![PathBuf::from("m.png")], false);
        assert_eq!(original, Arc::as_ptr(&paths));

        let snapshot = Arc::clone(&paths);
        apply_scan_batch(&mut paths, &mut videos, vec![PathBuf::from("b.mov")], true);
        assert_eq!(snapshot.len(), 3);
        assert_eq!(snapshot[1], PathBuf::from("z.mp4"));
        assert_eq!(
            paths.as_ref(),
            &vec![
                PathBuf::from("z.mp4"),
                PathBuf::from("m.png"),
                PathBuf::from("b.mov"),
                PathBuf::from("a.jpg"),
            ]
        );
        assert_eq!(videos, vec![0, 2]);
    }

    #[test]
    fn recursive_discovery_only_reads_names_and_skips_symlinks() {
        struct TestDirectory(PathBuf);
        impl Drop for TestDirectory {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let root = std::env::temp_dir().join(format!(
            "iris-scan-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir(&root).unwrap();
        let _cleanup = TestDirectory(root.clone());
        std::fs::create_dir(root.join("nested")).unwrap();
        // Empty files cannot be decoded: discovery must not inspect media data.
        std::fs::write(root.join("still.jpg"), []).unwrap();
        std::fs::write(root.join("nested/video.mp4"), []).unwrap();
        std::fs::write(root.join("ignored.txt"), []).unwrap();
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(root.join("still.jpg"), root.join("linked.jpg")).unwrap();
            std::os::unix::fs::symlink(&root, root.join("loop")).unwrap();
        }
        let (tx, rx) = mpsc::channel();
        let token = AtomicU64::new(1);
        collect_images_recursive_cancelable(
            &root,
            &mut |path| tx.send(path).is_ok(),
            &mut HashSet::new(),
            &token,
            1,
            &PreviewPriority::default(),
        );
        drop(tx);
        let mut found: Vec<_> = rx.try_iter().collect();
        found.sort();
        let root = root.canonicalize().unwrap();
        assert_eq!(
            found,
            vec![root.join("nested/video.mp4"), root.join("still.jpg")]
        );
    }

    #[test]
    fn cancelled_discovery_publishes_no_files() {
        let (tx, rx) = mpsc::channel();
        collect_images_recursive_cancelable(
            Path::new("."),
            &mut |path| tx.send(path).is_ok(),
            &mut HashSet::new(),
            &AtomicU64::new(2),
            1,
            &PreviewPriority::default(),
        );
        assert_eq!(rx.try_iter().count(), 0);
    }
}

#[derive(Default)]
pub(crate) struct PreviewPriority {
    active: std::sync::Mutex<HashSet<String>>,
    changed: std::sync::Condvar,
}

impl PreviewPriority {
    pub(crate) fn set_paths<'a>(&self, paths: impl Iterator<Item = &'a Path>) {
        let mut next = paths.filter_map(disk_for_path).collect::<HashSet<_>>();
        let mut active = self.active.lock().unwrap();
        if *active != next {
            std::mem::swap(&mut *active, &mut next);
            self.changed.notify_all();
        }
    }

    fn wait(&self, disk: Option<&str>, token: &AtomicU64, generation: u64) -> bool {
        if let Some(disk) = disk {
            let mut active = self.active.lock().unwrap();
            while active.contains(disk) && token.load(Ordering::Relaxed) == generation {
                active = self
                    .changed
                    .wait_timeout(active, std::time::Duration::from_millis(30))
                    .unwrap()
                    .0;
            }
        }
        token.load(Ordering::Relaxed) == generation
    }
}

#[cfg(target_os = "linux")]
pub(super) fn disk_for_path(path: &Path) -> Option<String> {
    use std::os::unix::ffi::OsStringExt;
    static MOUNTS: std::sync::OnceLock<Vec<(PathBuf, String)>> = std::sync::OnceLock::new();
    let mounts = MOUNTS.get_or_init(|| {
        let mut mounts = Vec::new();
        for line in std::fs::read_to_string("/proc/self/mountinfo")
            .unwrap_or_default()
            .lines()
        {
            let mut fields = line.split_whitespace();
            let Some(device) = fields.nth(2) else {
                continue;
            };
            let Some(mountpoint) = fields.nth(1) else {
                continue;
            };
            let raw = mountpoint.as_bytes();
            let mut decoded = Vec::new();
            let mut i = 0;
            while i < raw.len() {
                if raw[i] == b'\\'
                    && i + 3 < raw.len()
                    && let Ok(value) = u8::from_str_radix(&mountpoint[i + 1..i + 4], 8)
                {
                    decoded.push(value);
                    i += 4;
                } else {
                    decoded.push(raw[i]);
                    i += 1;
                }
            }
            let disk = physical_block_device(PathBuf::from("/sys/dev/block").join(device), 0)
                .unwrap_or_else(|| device.to_string());
            mounts.push((PathBuf::from(std::ffi::OsString::from_vec(decoded)), disk));
        }
        mounts.sort_by_key(|(path, _)| std::cmp::Reverse(path.as_os_str().len()));
        mounts
    });
    mounts
        .iter()
        .find(|(mount, _)| path.starts_with(mount))
        .map(|(_, disk)| disk.clone())
}

#[cfg(target_os = "linux")]
fn physical_block_device(path: PathBuf, depth: usize) -> Option<String> {
    if depth >= 8 {
        return None;
    }
    let path = path.canonicalize().ok()?;
    if let Ok(slaves) = std::fs::read_dir(path.join("slaves"))
        && let Some(device) = slaves.filter_map(Result::ok).next()
    {
        return physical_block_device(device.path(), depth + 1);
    }
    let disk = if path.join("partition").is_file() {
        path.parent()?
    } else {
        &path
    };
    Some(disk.to_string_lossy().into_owned())
}

#[cfg(not(target_os = "linux"))]
pub(super) fn disk_for_path(_: &Path) -> Option<String> {
    None
}

#[cfg(test)]
#[test]
fn scan_yields_only_for_the_matching_disk_and_can_be_cancelled() {
    let priority = Arc::new(PreviewPriority::default());
    priority.active.lock().unwrap().insert("hdd".into());
    let token = Arc::new(AtomicU64::new(1));
    assert!(priority.wait(Some("other"), &token, 1));
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::scope(|scope| {
        let thread = scope.spawn(|| tx.send(priority.wait(Some("hdd"), &token, 1)).unwrap());
        assert_eq!(
            rx.recv_timeout(std::time::Duration::from_millis(35)),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout)
        );
        priority.set_paths(std::iter::empty());
        assert!(rx.recv_timeout(std::time::Duration::from_secs(1)).unwrap());
        thread.join().unwrap();
    });
    token.store(2, Ordering::Relaxed);
    assert!(!priority.wait(Some("hdd"), &token, 1));
}

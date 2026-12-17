//! Optional shared preview sidecar. All reads and writes run off the UI thread.
use rusqlite::{Connection, OpenFlags};
use sha2::{Digest, Sha256};

pub(super) struct Pair {
    original: PathBuf,
    small: [i64; 3],
    full: [i64; 3],
}

impl Pair {
    pub(super) fn hides(&self, preview: &Path) -> bool {
        let current = |path: &Path, [size, mt, ct]: [i64; 3]| {
            path.symlink_metadata()
                .is_ok_and(|m| matches(&m, size, mt, ct))
        };
        current(preview, self.small) && current(&self.original, self.full)
    }
}

// Loaded on scan/search workers; never query the archive on the render thread.
pub(super) fn paired() -> std::sync::Arc<std::collections::HashMap<PathBuf, Pair>> {
    type Map = std::collections::HashMap<PathBuf, Pair>;
    type Snapshot = (std::time::Instant, std::sync::Arc<Map>);
    static LINKS: std::sync::Mutex<Option<Snapshot>> = std::sync::Mutex::new(None);
    let mut guard = LINKS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((time, links)) = guard.as_ref()
        && time.elapsed().as_secs() < 60
    {
        return links.clone();
    }
    let entries = with_db(|db| {
        let mut q = db
            .prepare(
                "SELECT p.preview,p.original,a.size,a.mtime,a.ctime,b.size,b.mtime,b.ctime FROM pairs p
            JOIN files a ON a.path=p.preview AND a.sha=p.preview_sha
            JOIN files b ON b.path=p.original AND b.sha=p.original_sha",
            )
            .ok()?;
        q.query_map([], |r| {
            Ok((
                PathBuf::from(r.get::<_, String>(0)?),
                Pair {
                    original: PathBuf::from(r.get::<_, String>(1)?),
                    small: [r.get(2)?,r.get(3)?,r.get(4)?],
                    full: [r.get(5)?,r.get(6)?,r.get(7)?],
                },
            ))
        })
        .ok()?
        .collect::<Result<Map, _>>()
        .ok()
    })
    .unwrap_or_default();
    let entries = std::sync::Arc::new(entries);
    *guard = Some((std::time::Instant::now(), entries.clone()));
    entries
}

pub(super) fn offline_folder(root: &Path) -> bool {
    !root.exists() && offline_paths(root, 1).len() == 1
}

pub(super) fn offline_paths(root: &Path, limit: i64) -> Vec<PathBuf> {
    with_db(|db| {
        let prefix = format!("{}/", root.to_str()?.trim_end_matches('/'));
        if prefix == "/" {
            return None;
        }
        let mut q = db
            .prepare(
                "SELECT f.path FROM files f JOIN previews v ON v.sha=f.sha
           WHERE f.path>=?1 AND f.path<?2 AND NOT EXISTS
           (SELECT 1 FROM pairs p WHERE p.preview=f.path AND p.preview_sha=f.sha)
           LIMIT ?3",
            )
            .ok()?;
        let end = format!("{}0", prefix.trim_end_matches('/'));
        q.query_map(rusqlite::params![prefix, end, limit], |r| {
            Ok(PathBuf::from(r.get::<_, String>(0)?))
        })
        .ok()?
        .collect::<Result<Vec<_>, _>>()
        .ok()
    })
    .unwrap_or_default()
}
use std::{
    cell::RefCell,
    path::{Path, PathBuf},
};

pub(super) fn location() -> Option<PathBuf> {
    let env = |name| {
        std::env::var_os(name)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
    };
    env("IRIS_THUMBNAIL_DB").or_else(|| {
        Some(
            env("XDG_CACHE_HOME")
                .or_else(|| env("HOME").map(|p| p.join(".cache")))?
                .join("iris/thumbnails.sqlite3"),
        )
    })
}

thread_local! {
    static CACHE: RefCell<Option<Connection>> = const { RefCell::new(None) };
}

fn archive_location() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("IRIS_THUMBNAIL_ARCHIVE").filter(|p| !p.is_empty()) {
        return Some(path.into());
    }
    let config = std::env::var_os("XDG_CONFIG_HOME")
        .filter(|p| !p.is_empty())
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|v| PathBuf::from(v).join(".config")))?;
    let path = std::fs::read_to_string(config.join("iris/thumbnail-archive")).ok()?;
    let path = PathBuf::from(path.trim());
    path.is_absolute().then_some(path)
}

fn read_archive<T>(f: impl FnOnce(&Connection) -> Option<T>) -> Option<T> {
    let c =
        Connection::open_with_flags(archive_location()?, OpenFlags::SQLITE_OPEN_READ_ONLY).ok()?;
    c.busy_timeout(std::time::Duration::from_millis(50)).ok()?;
    if c.query_row("PRAGMA application_id", [], |r| r.get::<_, i64>(0))
        .ok()?
        != 0x49525056
        || c.query_row("PRAGMA user_version", [], |r| r.get::<_, i64>(0))
            .ok()?
            != 1
    {
        return None;
    }
    f(&c)
}

fn with_db<T>(f: impl FnOnce(&Connection) -> Option<T>) -> Option<T> {
    let mut f = Some(f);
    let result = with_local(|c| f.take()?(c));
    match f {
        None => result,
        Some(f) => read_archive(f),
    }
}

fn with_local<T>(f: impl FnOnce(&Connection) -> Option<T>) -> Option<T> {
    CACHE.with(|slot| {
        let mut conn = slot.borrow_mut();
        if conn.is_none() {
            let path = location()?;
            let c = Connection::open_with_flags(&path, OpenFlags::SQLITE_OPEN_READ_WRITE)
                .or_else(|_| Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY))
                .ok()?;
            c.busy_timeout(std::time::Duration::from_millis(25)).ok()?;
            if c.query_row("PRAGMA application_id", [], |r| r.get::<_, i64>(0))
                .ok()?
                != 0x49525056
                || c.query_row("PRAGMA user_version", [], |r| r.get::<_, i64>(0))
                    .ok()?
                    != 1
            {
                return None;
            }
            *conn = Some(c);
        }
        f(conn.as_ref()?)
    })
}

#[cfg(unix)]
fn matches(meta: &std::fs::Metadata, size: i64, mt: i64, ct: i64) -> bool {
    use std::os::unix::fs::MetadataExt;
    meta.is_file()
        && meta.len() == size as u64
        && meta.mtime() as i128 * 1_000_000_000 + meta.mtime_nsec() as i128 == mt as i128
        && meta.ctime() as i128 * 1_000_000_000 + meta.ctime_nsec() as i128 == ct as i128
}

#[cfg(not(unix))]
fn matches(meta: &std::fs::Metadata, size: i64, mt: i64, _ct: i64) -> bool {
    meta.is_file()
        && meta.len() == size as u64
        && meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .is_some_and(|d| d.as_nanos() == mt as u128)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Stamp(i64, i64, i64);

impl Stamp {
    // Some(true) means the preview is the only available copy.
    pub(super) fn offline(self, path: &Path) -> Option<bool> {
        match path.symlink_metadata() {
            Ok(m) if matches(&m, self.0, self.1, self.2) => Some(false),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Some(true),
            _ => None,
        }
    }
}

fn identity(c: &Connection, path: &Path) -> Option<(String, Stamp)> {
    let (sha, size, mt, ct): (String, i64, i64, i64) = c
        .prepare_cached("SELECT sha,size,mtime,ctime FROM files WHERE path=?")
        .ok()?
        .query_row([path.to_str()?], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?))
        })
        .ok()?;
    Some((sha, Stamp(size, mt, ct)))
}

fn lookup(c: &Connection, path: &Path) -> Option<(String, bool)> {
    let (sha, stamp) = identity(c, path)?;
    Some((sha, stamp.offline(path)?))
}

// Frame previews are derived, never a replacement for the default poster.
// Reuse the replicated preview/blob tables without modifying archive identities.
fn preview_id(sha: String, moment_ms: u64) -> String {
    if moment_ms == 0 {
        sha
    } else {
        format!("iris-frame-v1:{sha}:{moment_ms}")
    }
}

/// NVMe only. Do not stat the original or open the archive disk in this lane.
pub(super) fn cached(path: &Path, moment_ms: u64) -> Option<(image::DynamicImage, Stamp)> {
    with_local(|db| {
        let (sha, stamp) = identity(db, path)?;
        Some((decode(db, preview_id(sha, moment_ms))?, stamp))
    })
}

pub(super) fn get(path: &Path, moment_ms: u64) -> Option<(image::DynamicImage, bool)> {
    let mut known = false;
    let result = with_local(|c| {
        known = true;
        read_image(c, path, moment_ms)
    });
    // An unseen frame won't be on the replica either. Go straight to the
    // indexed still / source video rather than seeking on the archive twice.
    if result.is_some() || (known && (moment_ms != 0 || with_local(|c| lookup(c, path)).is_none()))
    {
        return result;
    }
    read_archive(|c| read_image(c, path, moment_ms))
}

fn read_image(c: &Connection, path: &Path, moment_ms: u64) -> Option<(image::DynamicImage, bool)> {
    let (sha, missing) = lookup(c, path).or_else(|| {
        if path.symlink_metadata().err()?.kind() != std::io::ErrorKind::NotFound {
            return None;
        }
        let sha: String = c
            .query_row(
                "SELECT s.sha FROM survivors s JOIN files f
                ON s.preview=f.path AND s.sha=f.sha WHERE s.original=?",
                [path.to_str()?],
                |r| r.get(0),
            )
            .ok()?;
        Some((sha, true))
    })?;
    Some((decode(c, preview_id(sha, moment_ms))?, missing))
}

fn decode(c: &Connection, sha: String) -> Option<image::DynamicImage> {
    let (hash, bytes): (String, Vec<u8>) = c
        .prepare_cached(
            "SELECT b.hash,b.data FROM previews p JOIN blobs b ON b.hash=p.blob
             WHERE p.sha=? AND length(b.data)<=4194304",
        )
        .ok()?
        .query_row([sha], |r| Ok((r.get(0)?, r.get(1)?)))
        .ok()?;
    if format!("{:x}", Sha256::digest(&bytes)) != hash {
        return None;
    }
    let format = image::guess_format(&bytes).ok()?;
    if !matches!(
        format,
        image::ImageFormat::Jpeg | image::ImageFormat::Png | image::ImageFormat::WebP
    ) {
        return None;
    }
    let mut reader = image::ImageReader::with_format(std::io::Cursor::new(bytes), format);
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(4096);
    limits.max_image_height = Some(4096);
    reader.limits(limits);
    let img = reader.decode().ok()?;
    Some(img)
}

// Only write for catalogued originals: never cache unrelated local files.
pub(super) fn put(path: &Path, moment_ms: u64, image: &image::DynamicImage) {
    with_local(|c| {
        let (sha, missing) = lookup(c, path)?;
        if missing {
            return None;
        }
        let sha = preview_id(sha, moment_ms);
        let small = image.thumbnail(384, 384).into_rgba8();
        let mut data = Vec::new();
        image::codecs::webp::WebPEncoder::new_lossless(&mut data)
            .encode(
                &small,
                small.width(),
                small.height(),
                image::ColorType::Rgba8.into(),
            )
            .ok()?;
        let hash = format!("{:x}", Sha256::digest(&data));
        let tx = c.unchecked_transaction().ok()?;
        tx.execute(
            "INSERT OR IGNORE INTO blobs VALUES (?,?)",
            rusqlite::params![hash, data],
        )
        .ok()?;
        let inserted = tx
            .execute(
                "INSERT OR IGNORE INTO previews VALUES(?,?,?)",
                rusqlite::params![
                    sha,
                    hash,
                    if moment_ms == 0 {
                        "viewer"
                    } else {
                        "video-frame"
                    }
                ],
            )
            .ok()?;
        if inserted == 0 {
            // Another writer supplied this preview first. Roll back our blob.
            return None;
        }
        tx.execute("DELETE FROM failures WHERE sha=?", [sha]).ok()?;
        tx.commit().ok()
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[cfg(unix)]
    fn cache_roundtrip_refuses_stale_files() {
        use std::os::unix::fs::MetadataExt;
        let dir = std::env::temp_dir().join(format!("iris-preview-test-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("fixture.png");
        let img = image::DynamicImage::new_rgb8(512, 256);
        img.save(&path).unwrap();
        let m = path.metadata().unwrap();
        let c = Connection::open_in_memory().unwrap();
        c.execute_batch(
            "CREATE TABLE files(path TEXT,sha TEXT,size INTEGER,mtime INTEGER,ctime INTEGER);
            CREATE TABLE blobs(hash TEXT PRIMARY KEY,data BLOB);
            CREATE TABLE previews(sha TEXT PRIMARY KEY,blob TEXT,origin TEXT);
            CREATE TABLE failures(sha TEXT);",
        )
        .unwrap();
        c.execute(
            "INSERT INTO files VALUES(?,'digest',?,?,?)",
            rusqlite::params![
                path.to_str().unwrap(),
                m.len(),
                m.mtime() * 1_000_000_000 + m.mtime_nsec(),
                m.ctime() * 1_000_000_000 + m.ctime_nsec()
            ],
        )
        .unwrap();
        CACHE.with(|s| *s.borrow_mut() = Some(c));
        put(&path, 0, &img);
        assert_eq!(get(&path, 0).unwrap().0.width(), 384);
        let mut jpeg = std::io::Cursor::new(Vec::new());
        image::DynamicImage::new_rgb8(320, 160)
            .write_to(&mut jpeg, image::ImageFormat::Jpeg)
            .unwrap();
        let data = jpeg.into_inner();
        let hash = format!("{:x}", Sha256::digest(&data));
        CACHE.with(|s| {
            let conn = s.borrow();
            let c = conn.as_ref().unwrap();
            c.execute(
                "INSERT INTO blobs VALUES(?,?)",
                rusqlite::params![hash, data],
            )
            .unwrap();
            c.execute("UPDATE previews SET blob=?", [hash]).unwrap();
        });
        assert_eq!(get(&path, 0).unwrap().0.width(), 320);
        put(&path, 1200, &img);
        assert_eq!(cached(&path, 1200).unwrap().0.width(), 384);
        assert!(cached(&path, 1201).is_none());
        let (preview, stamp) = cached(&path, 0).unwrap();
        assert_eq!(preview.width(), 320);
        std::fs::write(&path, b"replaced").unwrap();
        assert!(get(&path, 0).is_none());
        assert!(cached(&path, 0).is_some());
        assert_eq!(stamp.offline(&path), None);
        std::fs::remove_file(&path).unwrap();
        assert!(get(&path, 0).unwrap().1);
        assert_eq!(stamp.offline(&path), Some(true));
        CACHE.with(|s| *s.borrow_mut() = None);
        std::fs::remove_dir(dir).unwrap();
    }
}

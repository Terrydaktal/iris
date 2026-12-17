"""Read-only media transport. The storage host accepts only inventory ordinals."""

import json
import os
import sqlite3
import stat
import tempfile
import threading
from contextlib import closing
from pathlib import Path
from typing import NamedTuple

IMAGE_EXTS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
    ".heic",
    ".heif",
}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".wmv", ".mpg", ".mpeg"}


class Stamp(NamedTuple):
    st_size: int
    st_mtime_ns: int
    st_ctime_ns: int
    st_dev: int
    st_ino: int


def stamp(info):
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("Not a regular file")
    return Stamp(
        info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_dev, info.st_ino
    )


def inventory(root):
    def fail(exc):
        raise exc

    for folder, _, names, fd in os.fwalk(root, onerror=fail, follow_symlinks=False):
        prefix = Path(folder).relative_to(root)
        for name in names:
            if os.path.splitext(name)[1].lower() not in IMAGE_EXTS | VIDEO_EXTS:
                continue
            info = os.stat(name, dir_fd=fd, follow_symlinks=False)
            if stat.S_ISREG(info.st_mode):
                yield str(prefix / name), stamp(info)


def stream_file(root, name, expected, output):
    # Re-open relative to directory descriptors, rejecting symlink substitutions.
    parts = Path(name).parts
    if not parts or os.path.isabs(name) or ".." in parts:
        raise ValueError("Invalid media path")
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY
    fd = os.open(root, flags)
    try:
        for part in parts[:-1]:
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        file_fd = os.open(
            parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd
        )
    finally:
        os.close(fd)
    with os.fdopen(file_fd, "rb") as source:
        remaining = expected.st_size
        if stamp(os.fstat(file_fd)) != expected:
            raise RuntimeError("Media changed before read")
        while remaining:
            data = source.read(min(remaining, 1024 * 1024))
            if not data:
                raise EOFError("Short media read")
            output.write(data)
            remaining -= len(data)
        if stamp(os.fstat(file_fd)) != expected:
            raise RuntimeError("Media changed during read")
    output.write(b"OK\n")
    output.flush()


def paired_previews(root, files):
    """Only exclude verified attachments; re-index when either stamp changes."""
    cache = Path(
        os.environ.get("IRIS_THUMBNAIL_DB")
        or Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache")
        / "iris/thumbnails.sqlite3"
    )
    if not cache.is_file():
        config = Path(os.getenv("XDG_CONFIG_HOME") or Path.home() / ".config")
        try:
            archive = os.getenv("IRIS_THUMBNAIL_ARCHIVE") or (
                config / "iris/thumbnail-archive"
            ).read_text().strip()
            cache = Path(archive)
            if not cache.is_absolute() or not cache.is_file():
                return set()
        except (OSError, ValueError):
            return set()
    try:
        with closing(
            sqlite3.connect(
                cache.absolute().as_uri() + "?mode=ro", uri=True, timeout=0.2
            )
        ) as db:
            if (
                db.execute("PRAGMA application_id").fetchone()[0] != 0x49525056
                or db.execute("PRAGMA user_version").fetchone()[0] != 1
            ):
                return set()
            excluded = set()
            for name, orig, size, mt, ct, osize, omt, octime in db.execute(
                """
                SELECT a.path,b.path,a.size,a.mtime,a.ctime,b.size,b.mtime,b.ctime
                FROM pairs p JOIN files a ON a.path=p.preview AND a.sha=p.preview_sha
                JOIN files b ON b.path=p.original AND b.sha=p.original_sha
                WHERE p.preview>=? AND p.preview<? AND a.sha!=b.sha AND a.path!=b.path""",
                (str(root).rstrip("/") + "/", str(root).rstrip("/") + "0"),
            ):
                path, original = Path(name), Path(orig)
                if (
                    path not in files
                    or original not in files
                    or not path.is_relative_to(root)
                ):
                    continue
                a, b = files[path], files[original]
                if (a.st_size, a.st_mtime_ns, a.st_ctime_ns) == (size, mt, ct) and (
                    b.st_size,
                    b.st_mtime_ns,
                    b.st_ctime_ns,
                ) == (osize, omt, octime):
                    excluded.add(path)
            return excluded
    except sqlite3.Error:
        return set()


def serve(root, requests, output):
    if requests.readline(32) != b"SCAN\n":
        raise RuntimeError("No worker handshake")
    rows = list(inventory(root))
    if not rows:
        raise RuntimeError("No media found; check mount")
    print(f"Serving {len(rows):,} read-only media entries", flush=True)
    paired = paired_previews(root, {root / name: info for name, info in rows})
    for row in rows:
        if root / row[0] in paired:
            row = (*row, True)
        output.write(json.dumps(row).encode() + b"\n")
    output.write(b"END\n")
    output.flush()
    while True:
        command = requests.readline(32)
        if command == b"DONE\n":
            return rows
        if not command.endswith(b"\n") or not command[:-1].isdigit():
            raise RuntimeError("Worker disconnected or invalid request")
        stream_file(root, *rows[int(command)], output)


class RemotePath(type(Path())):
    """Keep the archive path and its real identity separate from decoder scratch."""

    __slots__ = ("index", "info", "transport")

    def stat(self, *, follow_symlinks=True):
        return self.info

    def resolve(self, strict=False):
        return self

    def materialize(self):
        return self.transport.fetch(self)


def local_media(path):
    return path.materialize() if isinstance(path, RemotePath) else path


class RemoteMedia:
    def __init__(self, requests, data, scratch):
        self.requests = requests
        self.data = data
        self.scratch = scratch
        self.cache = threading.local()
        self.lock = threading.Lock()
        self.transfers = 0
        self.failed = False
        self.previews = set()

    def send(self, value):
        self.requests.write(str(value).encode() + b"\n")
        self.requests.flush()

    def scan(self, root):
        self.send("SCAN")
        files = {}
        while (line := self.data.readline()) != b"END\n":
            name, values, *extra = json.loads(line)
            path = RemotePath(root, name)
            if extra == [True]:
                self.previews.add(path)
            if ".." in path.parts or not path.is_relative_to(root) or path in files:
                raise ValueError("Invalid inventory")
            path.transport = self
            path.index = len(files)
            path.info = files[path] = Stamp(*values)
        if not files:
            raise RuntimeError("Empty inventory")
        self.count = len(files)
        return files

    def fetch(self, path):
        # One seekable file per decoder thread. Scene detection and extraction
        # can share it. The next request closes and unlinks the old file.
        cached = getattr(self.cache, "file", None)
        if cached is not None:
            if self.cache.index == path.index:
                return Path(cached.name)
            cached.close()
            self.cache.file = None
        with self.lock:
            if self.failed:
                raise ConnectionError("Media transport failed")
            self.failed = True
            # The cache owns this until the next fetch on this thread.
            target = tempfile.NamedTemporaryFile(dir=self.scratch, suffix=path.suffix)  # noqa: SIM115
            try:
                self.send(path.index)
                remaining = path.info.st_size
                while remaining:
                    data = self.data.read(min(remaining, 1024 * 1024))
                    if not data:
                        raise EOFError("Interrupted media transfer")
                    target.write(data)
                    remaining -= len(data)
                if self.data.readline(4) != b"OK\n":
                    raise EOFError("Incomplete media transfer")
                target.flush()
            except BaseException:
                target.close()
                raise
            self.cache.index = path.index
            self.cache.file = target
            self.failed = False
            self.transfers += 1
            if self.transfers == 1 or self.transfers % 500 == 0:
                print(f"[remote] {self.transfers:,} media reads", flush=True)
            return Path(target.name)

    def close(self):
        if getattr(self.cache, "file", None):
            self.cache.file.close()
            self.cache.file = None

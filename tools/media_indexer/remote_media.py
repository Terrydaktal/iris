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

"""Private content identities, durable per-frame progress and incremental selection."""

import hashlib
import json
import os
import re
import sqlite3
import stat
import struct
import sys
from collections import Counter
from contextlib import closing
from contextvars import ContextVar
from pathlib import Path
from time import monotonic

from coherence_client import REVISION
from remote_media import RemotePath

defer_index = ContextVar("defer_index", default=False)


def manifest_scan(cfg, extensions):
    result, expected = {}, {}
    for manifest in cfg.media_manifest:
        with manifest.open(encoding="utf-8") as src:
            if json.loads(next(src, "{}")).get("schema") != "iris-media-v1":
                raise ValueError("Unknown Iris manifest")
            for line in src:
                row = json.loads(line)
                path = Path(row["path"])
                if path.suffix.lower() not in extensions:
                    continue
                if (
                    not path.is_absolute()
                    or path.resolve() != path
                    or not path.is_relative_to(cfg.input_dir)
                ):
                    raise ValueError(
                        "Manifest path outside input root or through a symlink"
                    )
                info = path.stat()
                if not stat.S_ISREG(info.st_mode) or not re.fullmatch(
                    "[0-9a-f]{64}", row["sha256"]
                ):
                    raise ValueError("Invalid manifest media or digest")
                result[path] = info
                expected[path] = row["sha256"]
    return result, expected


def signature(st):
    return (st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_dev, st.st_ino)


def _rotational(path, device):
    """Look up the backing block queue once per filesystem, including Btrfs."""
    if sys.platform != "linux":
        return False
    try:
        if not os.major(device):
            # A Btrfs subvolume has an anonymous st_dev. Resolve its deepest
            # mount to the actual block device (including /dev/mapper links).
            source = None
            depth = -1
            with open(
                "/proc/self/mountinfo", encoding="utf-8", errors="surrogateescape"
            ) as mounts:
                for line in mounts:
                    left, right = line.split(" - ", 1)
                    mount = Path(_unescape_mount(left.split()[4]))
                    if path.is_relative_to(mount) and len(mount.parts) > depth:
                        depth = len(mount.parts)
                        source = _unescape_mount(right.split()[1])
            if not source or not source.startswith("/dev/"):
                return False
            info = os.stat(source)
            if not stat.S_ISBLK(info.st_mode):
                return False
            device = info.st_rdev
        block = Path(f"/sys/dev/block/{os.major(device)}:{os.minor(device)}").resolve(
            strict=True
        )
        if (block / "partition").exists():
            block = block.parent
        return (block / "queue/rotational").read_text().strip() == "1"
    except (OSError, ValueError, IndexError):
        return False


def _unescape_mount(value):
    return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), value)


# Linux uapi/linux/fiemap.h: one extent, no FIEMAP_FLAG_SYNC or raw device reads.
_FIEMAP = struct.Struct("=QQIIII")
_EXTENT = struct.Struct("=QQQ16xI12x")
_FS_IOC_FIEMAP = 0xC020660B
_UNUSABLE = (
    0x2 | 0x4 | 0x200 | 0x400 | 0x800
)  # unknown, delayed, inline, tail, unwritten


def _first_extent(path):
    """Best-effort seek hint only. Never use this to decide content equality."""
    import fcntl

    buf = bytearray(_FIEMAP.size + _EXTENT.size)
    _FIEMAP.pack_into(buf, 0, 0, 2**64 - 1, 0, 0, 1, 0)
    try:
        fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NONBLOCK | os.O_NOFOLLOW)
        try:
            fcntl.ioctl(fd, _FS_IOC_FIEMAP, buf, True)
        finally:
            os.close(fd)
    except OSError:
        return None
    if _FIEMAP.unpack_from(buf)[3] != 1:
        return None
    _, offset, length, flags = _EXTENT.unpack_from(buf, _FIEMAP.size)
    if not offset or not length or flags & _UNUSABLE:
        return None
    return offset


def _order_reads(api, jobs):
    if len(jobs) < 2:
        return
    offsets = {}
    for path, _, _ in api.progress(jobs, desc="Locate SHA-256 reads", unit="file"):
        offset = _first_extent(path)
        if offset is not None:
            offsets[path] = offset
    # Stable sort groups shared extents and leaves unmapped files in scan order.
    jobs.sort(key=lambda job: offsets.get(job[0], 2**64))
    print(
        f"[hash] first-extent order: {len(offsets):,} mapped; {len(jobs) - len(offsets):,} fallback",
        flush=True,
    )


def digest_file(path, expected):
    if isinstance(path, RemotePath):
        if signature(path.stat()) != expected:
            raise RuntimeError("Remote source changed during scan")
        with path.materialize().open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    with path.open("rb") as f:
        if signature(os.fstat(f.fileno())) != expected:
            raise RuntimeError("Source changed during scan")
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if signature(path.stat()) != expected:
        raise RuntimeError("Source changed during hashing")
    return digest


def migration_hashes(cfg, scan, previous=None):
    """Import only direct destination proofs, never a manifest sibling's hash."""
    ledger = getattr(cfg, "migration_ledger", None)
    if ledger is None or cfg.verify_content:
        return {}
    trusted = {}
    with closing(
        sqlite3.connect(ledger.resolve(strict=True).as_uri() + "?mode=ro", uri=True)
    ) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        identity = db.execute("SELECT v FROM settings WHERE k='identities'").fetchone()
        if not identity or json.loads(identity[0])[1] != str(cfg.input_dir):
            raise ValueError(
                "Migration ledger destination does not match the scan root"
            )
        rows = db.execute("""
            SELECT path,n,sig,sha FROM files
            WHERE side='new' AND state='regular' AND sha IS NOT NULL
              AND proof IN ('fresh-destination-witness','fresh-destination-extra',
                            'fresh-active-supplement','fresh-iris-recovery')
        """)
        for relative, size, raw, digest in rows:
            if (
                not isinstance(relative, str)
                or not isinstance(digest, str)
                or not re.fullmatch("[0-9a-f]{64}", digest)
            ):
                continue
            path = cfg.input_dir / relative
            info = scan.get(path)
            if (
                info is None
                or not stat.S_ISREG(info.st_mode)
                or relative != path.relative_to(cfg.input_dir).as_posix()
            ):
                continue
            try:
                stamp = json.loads(raw)
            except (ValueError, TypeError):
                continue
            if size == info.st_size and stamp == [
                info.st_dev,
                info.st_ino,
                size,
                info.st_mtime_ns,
                info.st_ctime_ns,
            ]:
                trusted[path] = digest
            elif previous is not None:
                # Never trust a stale proof as the current digest. Compare it
                # with the fresh hash before reusing an untracked legacy row.
                previous[path] = digest
    print(
        f"[hash] {len(trusted):,} matching destination proofs from migration ledger",
        flush=True,
    )
    return trusted


def scope_key(table_name, collection_id):
    return hashlib.sha256(json.dumps([table_name, collection_id]).encode()).hexdigest()


def affected_stages(previous, current):
    """Compare the v1 inference profile without invalidating unrelated stages."""
    try:
        before = json.loads(previous)
        after = json.loads(current)
    except ValueError:
        return None
    if not isinstance(before, list) or len(before) != len(after) or before[0] != 1:
        return None
    changed = {i for i, pair in enumerate(zip(before, after)) if pair[0] != pair[1]}
    dependencies = {
        "scene": {14, 15},  # scene threshold and minimum length
        "clip": {1, 2, 17},  # backend, CLIP model, revision
        "face": {1, 3, 4, 5, 6, 7, 8, 17},
        "paddle": {1, 10, 12, 17},
        "ocr": {1, 9, 10, 11, 12, 16, 17},
        "text": {1, 13, 17},
    }
    return {stage for stage, options in dependencies.items() if changed & options}


class Journal:
    def __init__(self, cfg):
        folder = cfg.db_dir / "embedimages-status"
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        scope = scope_key(cfg.table_name, cfg.collection_id)
        path = folder / f"work-{scope}.sqlite3"
        self.db = sqlite3.connect(path)
        path.chmod(0o600)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS identity(
                name TEXT PRIMARY KEY, stamp TEXT NOT NULL, digest TEXT NOT NULL, profile TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS by_digest ON identity(digest,profile);
            CREATE TABLE IF NOT EXISTS verified_hash(
                name TEXT PRIMARY KEY, stamp TEXT NOT NULL, digest TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS partial(
                task TEXT, stage TEXT, value TEXT NOT NULL, PRIMARY KEY(task,stage));
            CREATE TABLE IF NOT EXISTS pending(
                name TEXT, kind TEXT, PRIMARY KEY(name,kind));
            CREATE TABLE IF NOT EXISTS scenes(
                digest TEXT, settings TEXT, times TEXT NOT NULL, PRIMARY KEY(digest,settings));
            CREATE TABLE IF NOT EXISTS hashes(
                digest TEXT, kind TEXT, value TEXT NOT NULL, PRIMARY KEY(digest,kind));
        """)
        self.keys = {}
        self.stamps = {}
        self.aliases = {}
        self.proven = set()
        self.invalidated = {}
        self.failed_videos = set()
        self.video_counts = Counter()
        self.profile = json.dumps(
            [
                1,
                "local" if cfg.backend == "local" else REVISION,
                cfg.clip_model,
                cfg.face_det_threshold,
                cfg.face_dedupe_cosine,
                cfg.face_min_side,
                cfg.face_skip_aspect_ratio,
                cfg.face_skip_aspect_min_side,
                cfg.max_face_embeddings_per_file,
                cfg.easyocr_max_side,
                cfg.paddle_ocr_max_side,
                cfg.easyocr_langs,
                cfg.paddle_det_model,
                cfg.ocr_text_model,
                cfg.scene_threshold,
                cfg.scene_min_scene_len,
                cfg.region_ocr,
                cfg.model_revision,
            ],
            sort_keys=True,
        )

    def register(self, api, cfg, scan, expected):
        self.dirty = set()
        self.untracked = set()
        self.changed = set()
        self.previous = {}
        proofs = migration_hashes(cfg, scan, self.previous)
        counts = Counter()
        # Never advance the indexed identity until prepare() has invalidated
        # stale inference. This cache is safe even across an interrupted scan.
        pending = []
        last_commit = monotonic()
        try:
            for entry in self._scan(api, cfg, scan, expected, proofs, counts):
                pending.append(entry)
                if len(pending) >= 1024 or monotonic() - last_commit >= 5:
                    self._checkpoint(pending)
                    last_commit = monotonic()
        finally:
            self._checkpoint(pending)
            print(
                "[hash] " + ", ".join(f"{k}={v:,}" for k, v in counts.items()),
                flush=True,
            )

    def _checkpoint(self, pending):
        if pending:
            with self.db:
                self.db.executemany(
                    "INSERT OR REPLACE INTO verified_hash VALUES(?,?,?)", pending
                )
            pending.clear()

    def _resolve(self, api, cfg, scan, proofs, counts):
        order = getattr(cfg, "hash_order", "auto")
        by_device = {}
        for path, statinfo in api.progress(
            scan.items(), desc="Check SHA-256 cache", unit="file"
        ):
            name = api.scoped_file_name(cfg, path)
            stamp = signature(statinfo)
            encoded = json.dumps(stamp)
            old = self.db.execute(
                "SELECT stamp,digest,profile FROM identity WHERE name=?", (name,)
            ).fetchone()
            checkpoint = False
            if not cfg.verify_content and old and old[0] == encoded:
                digest = old[1]
                counts["indexed"] += 1
            else:
                cached = None
                if not cfg.verify_content:
                    cached = self.db.execute(
                        "SELECT digest FROM verified_hash WHERE name=? AND stamp=?",
                        (name, encoded),
                    ).fetchone()
                if cached:
                    digest = cached[0]
                    counts["checkpoint"] += 1
                elif path in proofs:
                    digest = proofs[path]
                    counts["migration"] += 1
                    checkpoint = True
                else:
                    if order != "scan" and sys.platform == "linux":
                        device = statinfo.st_dev
                        if device not in by_device:
                            by_device[device] = (
                                []
                                if order == "physical" or _rotational(path, device)
                                else None
                            )
                        queue = by_device[device]
                        if queue is not None:
                            queue.append((path, name, old))
                            continue
                    digest = digest_file(path, stamp)
                    counts["read"] += 1
                    checkpoint = True
            yield path, name, stamp, old, digest, checkpoint

        for jobs in by_device.values():
            if not jobs:
                continue
            _order_reads(api, jobs)
            for path, name, old in api.progress(
                jobs, desc="Hash fresh files (SHA-256)", unit="file"
            ):
                stamp = signature(scan[path])
                digest = digest_file(path, stamp)
                counts["read"] += 1
                yield path, name, stamp, old, digest, True

    def _scan(self, api, cfg, scan, expected, proofs, counts):
        for path, name, stamp, old, digest, checkpoint in self._resolve(
            api, cfg, scan, proofs, counts
        ):
            encoded = json.dumps(stamp)
            if checkpoint:
                yield name, encoded, digest
            if path in expected and expected[path] != digest:
                raise ValueError("Manifest hash mismatch: regenerate the media delta")
            self.keys[name] = digest
            self.stamps[name] = stamp
            if (old and old[1:] == (digest, self.profile)) or proofs.get(
                path
            ) == digest:
                self.proven.add(name)
            if old is None or old != (encoded, digest, self.profile):
                self.dirty.add(name)
            if old and old[1:] != (digest, self.profile):
                self.changed.add(name)
                if old[1] == digest:
                    stages = affected_stages(old[2], self.profile)
                    if stages is not None:
                        self.invalidated[name] = stages
                        self.proven.add(name)
            if not old:
                self.untracked.add(name)
            if (
                not old
                and name not in self.proven
                and (
                    path in expected
                    or cfg.verify_content
                    or self.previous.get(path, digest) != digest
                )
            ):
                self.changed.add(name)
            if cfg.media_manifest:
                for candidate, saved_stamp in self.db.execute(
                    "SELECT name, stamp FROM identity WHERE digest=? AND profile=? AND name!=?",
                    (digest, self.profile, name),
                ):
                    if not candidate.startswith(cfg.collection_id + "/"):
                        continue
                    rel = candidate.removeprefix(cfg.collection_id + "/")
                    source = cfg.input_dir / rel
                    try:
                        if (
                            source.is_relative_to(cfg.input_dir)
                            and source.resolve() == source
                            and json.dumps(signature(source.stat())) == saved_stamp
                        ):
                            self.aliases.setdefault(name, []).append(candidate)
                    except OSError:
                        continue
        if not cfg.media_manifest and self.db.execute(
            "SELECT count(*) FROM identity"
        ).fetchone()[0] > len(self.keys) - len(self.untracked):
            # A rename leaves a row under the previous key. Its recorded digest
            # identifies the stored output, not the file currently at that path.
            # Never borrow from a key being replaced or a different model profile.
            sources = {}
            for candidate, digest in self.db.execute(
                "SELECT name,digest FROM identity WHERE profile=?", (self.profile,)
            ):
                if candidate not in self.keys and candidate.startswith(
                    cfg.collection_id + "/"
                ):
                    sources.setdefault(digest, []).append(candidate)
            for name in self.keys:
                if self.keys[name] in sources:
                    self.aliases[name] = sources[self.keys[name]]

    def prepare(self, api, cfg, records, table):
        # Queue side-index repair before invalidating Lance rows. Update identities
        # only AFTER those invalidations are durable (a crash repeats, never skips).
        invalid = []
        updates = []
        for position, (name, digest) in enumerate(self.keys.items(), 1):
            rec = records.get(name)
            stamp = self.stamps[name]
            if rec is not None:
                stale = name in self.changed
                if not stale and name in self.untracked and not rec["is_video"]:
                    stale = (
                        rec.get("source_size"),
                        rec.get("source_mtime_ns"),
                    ) != stamp[:2]
                kinds = {"clip", "face", "ocr"}
                if name in self.invalidated:
                    stages = set(self.invalidated[name])
                    fresh = dict(rec)
                    if "scene" in stages and rec["is_video"]:
                        stages.update(("clip", "face", "paddle", "ocr"))
                        fresh["video_frame_phashes"] = None
                    if "clip" in stages:
                        fresh["clip_groups"] = None
                        fresh["sift_match_checked"] = None
                    if "face" in stages:
                        fresh.update(face_groups=None, faces=None)
                    if "paddle" in stages:
                        fresh["ocr_groups"] = None
                    elif "ocr" in stages and rec.get("ocr_groups"):
                        fresh["ocr_groups"] = [
                            dict(group, text=None) if group["text_detected"] else group
                            for group in rec["ocr_groups"]
                        ]
                    kinds &= stages
                    if "text" in stages:
                        kinds.add("ocr")
                    if not kinds:
                        fresh = None
                elif stale:
                    fresh = api.default_record(name, rec["is_video"], cfg.collection_id)
                    fresh.update(source_size=stamp[0], source_mtime_ns=stamp[1])
                elif (
                    rec.get("dedupe_match_file")
                    and not cfg.skip_similar
                    and not rec.get("processing_error")
                ):
                    fresh = dict(
                        rec,
                        skip_processing=False,
                        dedupe_match_file=None,
                        dedupe_similarity_pct=None,
                    )
                else:
                    fresh = None
                if fresh is not None:
                    self.mark(name, kinds)
                    invalid.append(fresh)
                    if len(invalid) >= 2048:
                        self.db.commit()
                        api.upsert_records_batch(table, records, invalid)
                        invalid.clear()
                        print(
                            f"[hash] checked reuse flags and invalidations for {position:,}/{len(self.keys):,} paths",
                            flush=True,
                        )
            if name in self.dirty:
                updates.append((name, json.dumps(stamp), digest, self.profile))
        self.db.commit()
        api.upsert_records_batch(table, records, invalid)
        with self.db:
            self.db.executemany(
                "INSERT OR REPLACE INTO identity VALUES(?,?,?,?)", updates
            )
            self.db.executemany(
                "DELETE FROM verified_hash WHERE name=?",
                ((name,) for name in self.keys),
            )

    def mark(self, name, kinds=("clip", "face", "ocr")):
        self.db.executemany(
            "INSERT OR IGNORE INTO pending VALUES(?,?)", ((name, k) for k in kinds)
        )

    def pending(self, kind):
        return {
            r[0]
            for r in self.db.execute("SELECT name FROM pending WHERE kind=?", (kind,))
        }

    def done(self, kind, names):
        with self.db:
            self.db.executemany(
                "DELETE FROM pending WHERE name=? AND kind=?",
                ((n, kind) for n in names),
            )

    def sync(self, kind, names, apply):
        """Record the entire repair before creating a possibly missing search table."""
        with self.db:
            self.db.executemany(
                "INSERT OR IGNORE INTO pending VALUES(?,?)", ((n, kind) for n in names)
            )
        ordered = sorted(names)
        for start in range(0, len(ordered), 512):
            part = set(ordered[start : start + 512])
            token = defer_index.set(start + 512 < len(ordered))
            try:
                apply(part)
            finally:
                defer_index.reset(token)
            self.done(kind, part)

    def task(self, item, frame):
        return self.frame_key(item.file_name, item.is_video, frame.timestamp_sec)

    def frame_key(self, name, is_video, timestamp):
        return hashlib.sha256(
            json.dumps(
                [
                    self.keys[name],
                    self.profile,
                    is_video,
                    timestamp,
                ]
            ).encode()
        ).hexdigest()

    def scene_times(self, name, settings):
        row = self.db.execute(
            "SELECT times FROM scenes WHERE digest=? AND settings=?",
            (self.keys[name], settings),
        ).fetchone()
        return json.loads(row[0]) if row else None

    def save_times(self, name, settings, times):
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO scenes VALUES (?,?,?)",
                (self.keys[name], settings, json.dumps(times, allow_nan=False)),
            )

    def cached_hash(self, name, kind):
        row = self.db.execute(
            "SELECT value FROM hashes WHERE digest=? AND kind=?",
            (self.keys[name], kind),
        ).fetchone()
        return row[0] if row else None

    def save_hash(self, name, kind, value):
        self.db.execute(
            "INSERT OR REPLACE INTO hashes VALUES (?,?,?)",
            (self.keys[name], kind, value),
        )
        if not hasattr(self, "_hash_commit") or monotonic() - self._hash_commit > 1:
            self.db.commit()
            self._hash_commit = monotonic()

    def saved(self, key):
        return {
            k: json.loads(v)
            for k, v in self.db.execute(
                "SELECT stage,value FROM partial WHERE task=?", (key,)
            )
        }

    def save(self, stage, values):
        with self.db:
            self.db.executemany(
                "INSERT OR REPLACE INTO partial VALUES(?,?,?)",
                (
                    (key, stage, json.dumps(value, allow_nan=False))
                    for key, value in values.items()
                ),
            )

    def discard(self, keys):
        with self.db:
            self.db.executemany(
                "DELETE FROM partial WHERE task=?", ((k,) for k in keys)
            )

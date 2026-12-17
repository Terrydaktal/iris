import hashlib
import json
import sqlite3
import sys
from contextlib import closing

import pytest
from PIL import Image

import coherence_client as remote
import index_journal
import main


@pytest.mark.parametrize(
    "order,rotational,expected",
    [
        ("auto", True, [3, 4, 1, 2, 5]),
        ("physical", False, [3, 4, 1, 2, 5]),
        ("auto", False, [1, 2, 3, 4, 5]),
        ("scan", True, [1, 2, 3, 4, 5]),
    ],
)
def test_hash_order(tmp_path, monkeypatch, order, rotational, expected):
    root = tmp_path / "input"
    root.mkdir()
    paths = [root / f"{i}.jpg" for i in range(6)]
    for n, path in enumerate(paths):
        path.write_bytes(bytes([n]))
    args = ["embedimages", str(root), "--db-dir", str(tmp_path / "db")]
    if order != "auto":
        args.extend(["--hash-order", order])
    monkeypatch.setattr(sys, "argv", args)
    cfg = main.parse_args()
    assert cfg.hash_order == order
    scan = {p: p.stat() for p in paths}
    # An existing checkpoint should not trigger a mapping probe or data read.
    first = index_journal.Journal(cfg)
    with closing(first.db):
        first.register(main, cfg, {paths[0]: scan[paths[0]]}, {})
    offsets = [None, 900, None, 200, 200, None]
    probes = []
    reads = []

    def hint(path):
        probes.append(path)
        return offsets[paths.index(path)]

    digest = index_journal.digest_file

    def read(path, stamp):
        reads.append(paths.index(path))
        return digest(path, stamp)

    monkeypatch.setattr(index_journal, "_rotational", lambda path, dev: rotational)
    monkeypatch.setattr(index_journal, "_first_extent", hint)
    monkeypatch.setattr(index_journal, "digest_file", read)
    j = index_journal.Journal(cfg)
    with closing(j.db):
        j.register(main, cfg, scan, {})
        assert reads == expected
        assert probes == (paths[1:] if expected[0] == 3 else [])
        assert j.keys == {
            main.scoped_file_name(cfg, p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths
        }
        assert j.db.execute("select count(*) from verified_hash").fetchone() == (6,)
        j.prepare(main, cfg, {}, None)
    reads.clear()
    probes.clear()
    again = index_journal.Journal(cfg)
    with closing(again.db):
        again.register(main, cfg, scan, {})
        assert not reads and not probes


def test_extent_hints(tmp_path, monkeypatch):
    import fcntl
    import struct

    path = tmp_path / "fixture"
    path.write_bytes(b"data")

    def ioctl(fd, op, buf, mutate):
        assert op == 0xC020660B and mutate
        assert struct.unpack_from("=I", buf, 24)[0] == 1
        struct.pack_into("=I", buf, 20, 1)
        struct.pack_into("=QQQ16xI", buf, 32, 0, 2**34, 4096, flags)

    monkeypatch.setattr(fcntl, "ioctl", ioctl)
    for flags in (1, 8, 8192):
        assert index_journal._first_extent(path) == 2**34
    for flags in (2, 4, 512, 1024, 2048):
        assert index_journal._first_extent(path) is None

    def unsupported(*args):
        raise OSError("unavailable")

    monkeypatch.setattr(fcntl, "ioctl", unsupported)
    assert index_journal._first_extent(path) is None


def test_migration_and_interrupted_hashes(tmp_path, monkeypatch):
    root = tmp_path / "files"
    root.mkdir()
    ledger = tmp_path / "ledger.sqlite3"
    paths = [root / f"{n}.png" for n in range(4)]
    with closing(sqlite3.connect(ledger)) as db, db:
        db.execute("create table settings(k,v)")
        db.execute(
            "insert into settings values('identities',?)",
            (json.dumps(["old", str(root)]),),
        )
        db.execute("create table files(path,n,sig,sha,side,state,proof)")
        for n, path in enumerate(paths):
            path.write_bytes(bytes([n]))
            s = path.stat()
            stamp = [s.st_dev, s.st_ino, 1, s.st_mtime_ns, s.st_ctime_ns + (n == 1)]
            db.execute(
                "insert into files values(?,?,?,?,?,'regular',?)",
                (
                    path.name,
                    1,
                    json.dumps(stamp),
                    hashlib.sha256(path.read_bytes()).hexdigest(),
                    "old" if n == 2 else "new",
                    "fresh-destination-witness" if n != 3 else "unknown",
                ),
            )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "embedimages",
            str(root),
            "--db-dir",
            str(tmp_path / "db"),
            "--migration-ledger",
            str(ledger),
        ],
    )
    cfg = main.parse_args()
    scan = {p: p.stat() for p in paths}
    calls = []
    original = index_journal.digest_file

    def digest(path, stamp):
        calls.append(path)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return original(path, stamp)

    monkeypatch.setattr(index_journal, "digest_file", digest)
    j = index_journal.Journal(cfg)
    with closing(j.db), pytest.raises(KeyboardInterrupt):
        j.register(main, cfg, scan, {})
    assert calls == paths[1:3]
    j = index_journal.Journal(cfg)
    with closing(j.db):
        assert j.db.execute("select count(*) from identity").fetchone() == (0,)
        j.register(main, cfg, scan, {})
        assert calls[2:] == paths[2:]
        assert len(j.untracked) == 4
        j.prepare(main, cfg, {}, None)
        assert j.db.execute("select count(*) from verified_hash").fetchone() == (0,)
    paths[0].write_bytes(b"X")
    scan[paths[0]] = paths[0].stat()
    j = index_journal.Journal(cfg)
    with closing(j.db):
        j.register(main, cfg, scan, {})
        assert calls[4:] == [paths[0]]
        assert j.changed == {main.scoped_file_name(cfg, paths[0])}
    cfg.verify_content = True
    j = index_journal.Journal(cfg)
    with closing(j.db):
        j.register(main, cfg, scan, {})
        assert calls[5:] == paths
    cfg.verify_content = False
    cfg.input_dir = tmp_path
    with pytest.raises(ValueError, match="destination"):
        index_journal.migration_hashes(cfg, scan)

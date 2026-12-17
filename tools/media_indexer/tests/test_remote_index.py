import hashlib
import io
import socket
import sqlite3
import subprocess
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import index_journal
import main
import pytest
import remote_index
from PIL import Image
from remote_media import RemoteMedia, inventory, paired_previews, serve, stream_file


def test_verified_previews_remote_and_stale(tmp_path, monkeypatch):
    root = tmp_path / "media"
    root.mkdir()
    small, full = root / "small.png", root / "full.png"
    database = tmp_path / "preview.sqlite"
    monkeypatch.setenv("IRIS_THUMBNAIL_DB", str(database))
    db = sqlite3.connect(database)
    with db:
        db.executescript("""
            PRAGMA application_id=0x49525056;
            PRAGMA user_version=1;
            CREATE TABLE files(path,sha,size,mtime,ctime);
            CREATE TABLE pairs(preview, original, preview_sha, original_sha);
        """)
        for n, path in enumerate((small, full), 1):
            Image.new("RGB", (n, n)).save(path)
            st = path.stat()
            db.execute(
                "INSERT INTO files VALUES(?,?,?,?,?)",
                (str(path), n, st.st_size, st.st_mtime_ns, st.st_ctime_ns),
            )
        db.execute("INSERT INTO pairs VALUES(?,?,1,2)", (str(small), str(full)))
    db.close()
    assert not paired_previews(root, {small: small.stat()})
    reply = io.BytesIO()
    serve(root, io.BytesIO(b"SCAN\nDONE\n"), reply)
    reply.seek(0)
    source = RemoteMedia(io.BytesIO(), reply, tmp_path)
    worker = tmp_path / "worker"
    paths = source.scan(worker)
    assert len(paths) == 2
    assert source.previews == {worker / small.name}
    monkeypatch.setenv("IRIS_THUMBNAIL_DB", str(tmp_path / "missing.db"))
    monkeypatch.setenv("IRIS_THUMBNAIL_ARCHIVE", str(database))
    assert paired_previews(root, {small: small.stat(), full: full.stat()}) == {small}
    full.write_bytes(b"changed")
    assert not paired_previews(root, {small: small.stat(), full: full.stat()})


def test_remote_roundtrip(tmp_path):
    media = tmp_path / "media"
    media.mkdir()
    photo = media / "photo\n1.PNG"
    Image.new("RGB", (7, 11)).save(photo)
    (media / "notes.txt").write_text("excluded")
    (media / "link.jpg").symlink_to(photo)
    left, right = socket.socketpair()
    with (
        left,
        right,
        left.makefile("rwb") as host,
        right.makefile("rwb") as client,
        ThreadPoolExecutor(1) as pool,
    ):
        served = pool.submit(serve, media, host, host)
        source = RemoteMedia(client, client, tmp_path)
        root = tmp_path / "worker"
        try:
            paths = source.scan(root)
            assert len(paths) == 1
            path = next(iter(paths))
            assert main.relative_file_name(root, path) == photo.name
            sig = index_journal.signature(photo.stat())
            assert sig == index_journal.signature(path.stat())
            assert source.transfers == 0
            assert (
                index_journal.digest_file(path, sig)
                == hashlib.sha256(photo.read_bytes()).hexdigest()
            )
            assert main.safe_image_dimensions(path) == (7, 11)
            assert main.read_image_bgr(path).shape == (11, 7, 3)
            assert source.transfers == 1
            cached = path.materialize()
        finally:
            source.close()
            source.send("DONE")
        assert not cached.exists()
        assert served.result(timeout=5) == list(inventory(media))


def test_fail_closed(tmp_path):
    file = tmp_path / "sample.mp4"
    file.write_bytes(b"old")
    name, old = next(inventory(tmp_path))
    file.write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="changed"):
        stream_file(tmp_path, name, old, io.BytesIO())
    with pytest.raises(ValueError, match="Invalid"):
        stream_file(tmp_path, "../outside", old, io.BytesIO())
    with pytest.raises(RuntimeError, match="disconnected"):
        serve(tmp_path, io.BytesIO(b"SCAN\n"), io.BytesIO())
    data = io.BytesIO(b'["sample.mp4",[5,0,0,1,2]]\nEND\nx')
    source = RemoteMedia(io.BytesIO(), data, tmp_path)
    with pytest.raises(EOFError):
        next(iter(source.scan(tmp_path))).materialize()
    assert source.failed


def test_resume_refuses_changed_seed(tmp_path, monkeypatch):
    (tmp_path / "embedimages.lock").touch()
    original = remote_index.seed_fingerprint(remote_index.db_snapshot(tmp_path))
    (tmp_path / "other").touch()
    args = SimpleNamespace(
        root=tmp_path,
        db=tmp_path,
        host="worker",
        job="/job",
        collection="test",
        resume=True,
        publish=True,
        expected_seed=original,
    )
    monkeypatch.setattr(
        subprocess, "Popen", lambda *a, **k: pytest.fail("unverified publish")
    )
    with pytest.raises(RuntimeError, match="expected-seed"):
        remote_index.run(args)


@pytest.mark.parametrize("change", ["db", "media", None])
def test_handoff_preserves_original(tmp_path, monkeypatch, change):
    db = tmp_path / "live"
    db.mkdir()
    media = tmp_path / "media"
    media.mkdir()
    (media / "file.png").write_bytes(b"photo")
    (db / "embedimages.lock").touch()
    (db / "data").write_bytes(b"old")
    before = remote_index.db_snapshot(db)
    rows = list(inventory(media))
    args = SimpleNamespace(db=db, root=media, host="unused", job="/job")

    def transfer(cmd, check):
        from pathlib import Path

        folder = Path(cmd[-1])
        (folder / "embedimages.lock").touch()
        (folder / "data").write_bytes(b"new")
        if change == "db":
            (db / "added").touch()
        elif change == "media":
            (media / "added.png").touch()

    monkeypatch.setattr(subprocess, "run", transfer)
    monkeypatch.setattr(subprocess, "check_output", lambda cmd: b"")
    if change:
        with pytest.raises(RuntimeError, match="Source changed"):
            remote_index.publish(args, rows, before)
        assert (db / "data").read_bytes() == b"old"
    else:
        remote_index.publish(args, rows, before)
        assert (db / "data").read_bytes() == b"new"
        assert next(tmp_path.glob("live.handoff-*/data")).read_bytes() == b"old"

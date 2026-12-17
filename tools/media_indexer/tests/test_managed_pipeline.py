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


@pytest.mark.parametrize("split", [False, True])
def test_first_scan_reuses_later_donor(tmp_path, monkeypatch, split):
    root = tmp_path / "images"
    root.mkdir()
    db = tmp_path / "db"
    original = root / "z.png"
    Image.new("RGB", (250, 250), "blue").save(original)
    monkeypatch.setattr(
        sys,
        "argv",
        ["embedimages", str(root), "--db-dir", str(db), "--collection-id", "test"],
    )
    cfg = main.parse_args()
    table = main.connect_table(cfg.db_dir, cfg.table_name)
    seed = []
    for name in ("a.png", "z.png"):
        path = root / name
        if path != original:
            path.write_bytes(original.read_bytes())
        row = main.default_record("test/" + name, False, "test")
        row.update(
            source_size=path.stat().st_size,
            source_mtime_ns=path.stat().st_mtime_ns,
            image_width=250,
            image_height=250,
            phash_hex="1111111111111111",
            skip_processing=path != original,
        )
        if path != original:
            row["dedupe_match_file"] = "test/z.png"
        else:
            row["clip_groups"] = [
                {"timestamp_sec": 0.0, "clip_embedding": [1.0] + [0.0] * 1023}
            ]
            row["face_groups"] = [{"timestamp_sec": 0.0, "face_embeddings": []}]
            row["ocr_groups"] = [
                {"timestamp_sec": 0.0, "text_detected": True, "text": "cached"}
            ]
        seed.append(row)
    if split:
        seed[0]["face_groups"], seed[1]["face_groups"] = seed[1]["face_groups"], None
    main.upsert_records_batch(table, {}, seed)
    connection = main.lancedb.connect(str(db))
    ocr_table = connection.create_table(
        "media_index_ocr_ann", schema=main.make_ocr_ann_schema(384)
    )
    ocr_table.add(
        [
            {
                "file_name": "test/z.png",
                "id": "test/z.png|0.000",
                "text": "cached",
                "timestamp_sec": 0.0,
                "vector": [1.0] + [0.0] * 383,
            }
        ]
    )
    (root / "b.png").write_bytes(original.read_bytes())

    def request(self, name, *args, **kwargs):
        assert name == "capabilities"
        return {
            "protocol": 1,
            "models": remote.MODELS,
            "preprocessing": "siglip2-384-squash-v1",
            "max_frames": 32,
            "max_bytes": 16000000,
        }

    monkeypatch.setattr(remote.Coherence, "request", request)
    monkeypatch.setattr(
        main, "safe_image_dimensions", lambda *_: pytest.fail("unnecessary image read")
    )
    monkeypatch.setattr(
        main, "compute_phash_hex", lambda *args: pytest.fail("unnecessary pHash")
    )
    main.main()
    rows = main.load_records(connection.open_table("media_index"))
    assert len(rows) == 3
    assert all(
        r["phash_hex"] == "1111111111111111" and not r["skip_processing"]
        for r in rows.values()
    )
    assert all(r["ocr_groups"][0]["text"] == "cached" for r in rows.values())
    assert all(
        r["face_groups"][0]["face_embeddings"].as_py() == [] for r in rows.values()
    )
    assert all(r["clip_groups"] and r["image_width"] == 250 for r in rows.values())
    assert connection.open_table("media_index_ocr_ann").count_rows() == 3
    assert connection.open_table("media_index_clip_ann").count_rows() >= 2
    for file in root.glob("*.png"):
        file.rename(tmp_path / file.name)
    (tmp_path / "z.png").rename(root / "renamed.png")
    main.main()
    rows = main.load_records(connection.open_table("media_index"))
    assert rows["test/renamed.png"]["ocr_groups"][0]["text"] == "cached"


def test_delta_recovery(tmp_path, monkeypatch):
    root = tmp_path / "photos"
    root.mkdir()
    db = tmp_path / "db"
    files = [root / f"{i}.png" for i in range(3)]
    for path, colour in zip(files, ("white", "white", "red")):
        Image.new("RGB", (320, 240), colour).save(path)
    args = [
        "embedimages",
        str(root),
        "--collection-id",
        "test",
        "--db-dir",
        str(db),
        "--inference-profile",
        "bulk",
    ]
    monkeypatch.setattr(sys, "argv", args)
    calls = []
    fail = True

    def request(self, name, body=None, *args, **kwargs):
        nonlocal fail
        assert self.profile == "bulk"
        if name == "capabilities":
            return {
                "protocol": 1,
                "models": remote.MODELS,
                "preprocessing": "siglip2-384-squash-v1",
                "max_frames": 32,
                "max_bytes": 16000000,
            }
        if name == "frames":
            calls.append((name, len(json.loads(body.split(b"\n", 1)[0]))))
            return {"lease": "one", "sha256": hashlib.sha256(body).hexdigest()}
        if name == "release":
            return {}
        if name == "minilm":
            return {
                "embeddings": [[1.0] + [0.0] * 383 for _ in json.loads(body)["texts"]]
            }
        indices = json.loads(body)["indices"]
        calls.append((name, len(indices)))
        if name == "ocr/batch" and fail:
            fail = False
            raise remote.CoherenceError("offline")
        fields = {
            "clip/batch": {
                "preprocessing": "siglip2-384-squash-v1",
                "embedding": [1.0] + [0.0] * 1023,
            },
            "face/batch": {
                "faces": [{"confidence": 0.8, "embedding": [1.0] + [0.0] * 511}]
            },
            "paddle/batch": {"text_detected": True},
            "ocr/batch": {"lines": [{"text": "example"}]},
        }
        return {"items": [dict(fields[name], index=i) for i in reversed(indices)]}

    monkeypatch.setattr(remote.Coherence, "request", request)
    with pytest.raises(remote.CoherenceError, match="offline"):
        main.main()
    assert calls.count(("frames", 2)) == 1
    calls.clear()
    main.main()
    assert calls == [("frames", 2), ("ocr/batch", 2)]
    calls.clear()
    main.main()
    assert not calls
    delta = tmp_path / "changes.jsonl"

    def publish():
        digest = hashlib.sha256(files[0].read_bytes()).hexdigest()
        delta.write_text(
            json.dumps({"schema": "iris-media-v1"})
            + "\n"
            + json.dumps({"path": str(files[0]), "sha256": digest})
            + "\n"
        )

    publish()
    Image.new("RGB", (321, 240), "yellow").save(files[0])
    args.extend(["--media-manifest", str(delta)])
    with pytest.raises(ValueError, match="hash mismatch"):
        main.main()
    publish()
    main.main()
    assert ("clip/batch", 1) in calls and ("ocr/batch", 1) in calls
    database = main.lancedb.connect(str(db))
    for suffix in ("", "_clip_ann", "_face_ann", "_ocr_ann"):
        assert database.open_table("media_index" + suffix).count_rows() == 3
    calls.clear()
    main.main()
    assert not calls


def test_invalid_batch_indices(monkeypatch):
    client = remote.Coherence()
    monkeypatch.setattr(
        client, "request", lambda *a, **k: {"items": [{"index": 0}, {"index": 0}]}
    )
    with pytest.raises(remote.CoherenceError):
        client.batch("clip", "lease", [0, 1])


@pytest.mark.parametrize("expiry", ["ocr", "race", "repeated"])
def test_lease_renewal(monkeypatch, expiry):
    from collections import Counter
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from types import SimpleNamespace

    import managed_pipeline as pipeline

    calls = []
    barrier = Barrier(2, timeout=3)
    saved = {}
    stats = Counter()
    released = []
    cfg = SimpleNamespace(
        inference_profile="bulk",
        region_ocr=True,
        paddle_ocr_max_side=640,
        easyocr_max_side=640,
        face_det_threshold=0.5,
    )
    packet = [("key", {"clip", "face", "paddle", "ocr"}, False, b"image")]

    def request(self, name, body=None, *args, **kwargs):
        if name == "release":
            released.append(kwargs["headers"]["X-Frame-Lease"])
            return {}
        if name == "frames":
            return {
                "lease": str(stats["packets"] + 1),
                "sha256": hashlib.sha256(body).hexdigest(),
            }
        opts = json.loads(body)
        stage = name.split("/")[0]
        calls.append(stage)
        assert opts["indices"] == [0]
        if expiry == "race" and opts["lease"] == "old":
            barrier.wait()
            raise remote.Expired()
        if stage == "ocr":
            assert opts["regions"] == {"0": [[1, 2, 3, 4]]}
            if expiry == "repeated" or opts["lease"] == "old":
                raise remote.Expired()
        fields = {
            "clip": {
                "embedding": [1.0] + [0.0] * 1023,
                "preprocessing": "siglip2-384-squash-v1",
            },
            "face": {"faces": []},
            "paddle": {"text_detected": True, "regions": [[1, 2, 3, 4]]},
            "ocr": {"lines": [{"text": "ok"}]},
        }
        return {"items": [dict(fields[stage], index=0)]}

    monkeypatch.setattr(remote.Coherence, "request", request)
    clients = remote.Coherence(), remote.Coherence()
    clients[0].auto = True

    def save(stage, values):
        assert stage not in saved
        saved[stage] = values["key"]

    with ThreadPoolExecutor(max_workers=1) as pool:
        args = (main, cfg, packet, clients, pool, stats, save, "old")
        if expiry == "repeated":
            with pytest.raises(remote.CoherenceError, match="Repeated"):
                pipeline.process_packet(*args)
            assert stats["packets"] == 3
            assert released == ["3"]
            assert "ocr" not in saved
            return
        pipeline.process_packet(*args)
    assert saved["ocr"] == "ok"
    assert stats["packets"] == stats["lease_renewals"] == 1
    assert released == ["1"]
    assert Counter(calls) == {
        "clip": 1 + (expiry == "race"),
        "paddle": 1 + (expiry == "race"),
        "face": 1,
        "ocr": 1 + (expiry == "ocr"),
    }


def test_bulk_region_reuse():
    from types import SimpleNamespace

    from managed_pipeline import ocr_regions

    cfg = SimpleNamespace(
        inference_profile="bulk",
        region_ocr=False,
        paddle_ocr_max_side=2048,
        easyocr_max_side=1600,
    )
    box = [[128, 64], [512, 64], [512, 128], [128, 128]]
    row = {"regions": [box], "regions_reliable": True, "region_size": [2048, 1024]}
    assert ocr_regions(cfg, row) == [[[100, 50], [400, 50], [400, 100], [100, 100]]]
    for bad in (
        {"regions_reliable": False},
        {"region_size": None},
        {"regions": [box, [[0, 0]]]},
        {"regions": [box] * 256},
        {"region_size": [100, 100]},
        {"regions": [[[1, 1]] * 4]},
    ):
        assert ocr_regions(cfg, {**row, **bad}) is None
    assert ocr_regions(cfg, {"regions": [box]}) is None
    cfg.inference_profile = "quality"
    assert ocr_regions(cfg, row) is None
    cfg.inference_profile = "bulk"
    cfg.easyocr_max_side = 2560
    assert ocr_regions(cfg, row) is None

"""Exercise real Lance and SQLite writes; use generated video and fake inference."""

import hashlib
import json
import sys
from contextlib import closing

import cv2
import numpy as np
import pytest

import coherence_client as remote
import index_journal
import main


@pytest.fixture
def archive(tmp_path, monkeypatch):
    root = tmp_path / "videos"
    root.mkdir()
    db = tmp_path / "db"
    path = root / "clip.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 240))
    for i in range(30):
        writer.write(np.full((240, 320, 3), 50 * (i // 10), np.uint8))
    writer.release()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "embedimages",
            str(root),
            "--collection-id",
            "test",
            "--db-dir",
            str(db),
            "--accelerator",
            "cpu",
        ],
    )
    monkeypatch.setattr(main, "detect_scene_timestamps", lambda *_: [0.5, 1.5, 2.5])
    cfg = main.parse_args()
    return cfg, path


def forbid(*args, **kwargs):
    pytest.fail("unnecessary processing")


def seed(cfg, path, *, complete=False):
    name = main.scoped_file_name(cfg, path)
    journal = index_journal.Journal(cfg)
    with closing(journal.db):
        journal.register(main, cfg, {path: path.stat()}, {})
        journal.prepare(main, cfg, {}, None)
    times = [0.5, 1.5, 2.5]
    row = main.default_record(name, True, "test")
    row.update(
        phash_hex="a" * 16,
        skip_processing=False,
        video_frame_phashes=[
            {"timestamp_sec": ts, "phash_hex": f"{i:016x}"}
            for i, ts in enumerate(times)
        ],
        clip_groups=[
            {"timestamp_sec": ts, "clip_embedding": [1.0] + [0.0] * 1023}
            for ts in times
        ],
        face_groups=[{"timestamp_sec": ts, "face_embeddings": []} for ts in times],
        ocr_groups=[
            {
                "timestamp_sec": ts,
                "text_detected": True,
                "text": "done" if complete or ts != 1.5 else None,
            }
            for ts in times
        ],
    )
    table = main.connect_table(cfg.db_dir, cfg.table_name)
    main.upsert_record(table, {}, row)
    return name, row


def test_one_missing_frame_and_noop_replay(archive, monkeypatch):
    cfg, path = archive
    name, original = seed(cfg, path)
    calls = []

    def request(self, route, body=None, *args, **kwargs):
        calls.append(route)
        if route == "capabilities":
            return {
                "protocol": 1,
                "models": remote.MODELS,
                "preprocessing": "siglip2-384-squash-v1",
                "max_frames": 4,
                "max_bytes": 16000000,
            }
        if route == "frames":
            assert len(json.loads(body.split(b"\n", 1)[0])) == 1
            return {"lease": "test", "sha256": hashlib.sha256(body).hexdigest()}
        if route == "release":
            return {}
        if route == "minilm":
            return {
                "embeddings": [[1.0] + [0.0] * 383 for _ in json.loads(body)["texts"]]
            }
        assert route == "ocr/batch"
        return {"items": [{"index": 0, "lines": [{"text": "recovered"}]}]}

    monkeypatch.setattr(remote.Coherence, "request", request)
    for fn in ("detect_scene_timestamps", "compute_video_hash_hex", "prepare_phash"):
        monkeypatch.setattr(main, fn, forbid)
    main.main()
    folder = main.scene_stills_root(cfg.input_dir, cfg.db_dir)
    assert [p.name for p in folder.rglob("*.jpg")] == ["t_0001_0000001500.jpg"]
    table = main.connect_table(cfg.db_dir, cfg.table_name)
    row = main.materialize_record(main.load_records(table)[name])
    for key in ("video_frame_phashes", "clip_groups", "face_groups"):
        assert row[key] == original[key]
    assert [g["text"] for g in row["ocr_groups"]] == ["done", "recovered", "done"]
    assert calls.count("ocr/batch") == 1
    calls.clear()
    folder.rename(cfg.db_dir / "unavailable")
    monkeypatch.setattr(main, "extract_stills_for_video", forbid)
    monkeypatch.setattr(index_journal, "digest_file", forbid)
    main.main()
    assert not calls


def test_restart_after_detection(archive, monkeypatch):
    cfg, path = archive
    name = main.scoped_file_name(cfg, path)
    with monkeypatch.context() as patch:
        patch.setattr(main, "extract_stills_for_video", lambda *a, **kw: sys.exit(7))
        with pytest.raises(SystemExit):
            main.main()
    monkeypatch.setattr(main, "detect_scene_timestamps", forbid)
    monkeypatch.setattr(main, "compute_video_hash_hex", forbid)
    journal = index_journal.Journal(cfg)
    with closing(journal.db):
        journal.register(main, cfg, {path: path.stat()}, {})
        cfg.journal = journal
        cfg.source_digests = journal.keys
        table = main.connect_table(cfg.db_dir, cfg.table_name)
        records = main.load_records(table)
        journal.prepare(main, cfg, records, table)
        assert name in records
        _, frames = main.extract_video_stills(cfg, [path], records, journal)
        assert [f.timestamp_sec for f in frames[path]] == [0.5, 1.5, 2.5]
        assert all(f.image_path.exists() for f in frames[path])


def test_failed_seek_decodes_only_the_requested_frame(archive, monkeypatch):
    cfg, path = archive
    cfg.source_digests = {main.scoped_file_name(cfg, path): "a" * 64}
    folder = cfg.db_dir / "stills"
    refs = [
        main.FrameRef(0.5, folder / "unused.jpg"),
        main.FrameRef(1.5, folder / "t_0001_0000001500.jpg"),
    ]

    class BadSeek:
        def get(self, prop):
            return 10

        def set(self, prop, value):
            return False

        def read(self):
            return False, None

    monkeypatch.setattr(
        main.acceleration, "video_operation", lambda path, cfg, fn: fn(BadSeek(), None)
    )
    main.extract_stills_for_video(
        path, cfg, folder, force=False, planned=refs, needed={1.5}, cached={}
    )
    assert not refs[0].image_path.exists()
    assert 40 < cv2.imread(str(refs[1].image_path)).mean() < 60


def test_interrupted_stills_and_identical_paths(archive, monkeypatch):
    cfg, path = archive
    alias = path.with_name("second.mp4")
    alias.write_bytes(path.read_bytes())
    scan = {p: p.stat() for p in (path, alias)}
    original = main.cv2.imwrite
    written = []

    def write(target, *args):
        if len(written) == 1:
            raise KeyboardInterrupt
        written.append(target)
        return original(target, *args)

    def run():
        cfg.journal = j = index_journal.Journal(cfg)
        with closing(j.db):
            j.register(main, cfg, scan, {})
            j.prepare(main, cfg, {}, None)
            cfg.source_digests = j.keys
            return main.extract_video_stills(cfg, list(scan), {}, j)[1]

    with monkeypatch.context() as patch:
        patch.setattr(main.cv2, "imwrite", write)
        with pytest.raises(KeyboardInterrupt):
            run()
    monkeypatch.setattr(main, "detect_scene_timestamps", forbid)

    def resume(target, *args):
        assert target not in written
        written.append(target)
        return original(target, *args)

    monkeypatch.setattr(main.cv2, "imwrite", resume)
    refs = run()
    assert len(written) == 3
    assert refs[path] is refs[alias]


def test_stage_specific_profile_and_content_changes(archive, monkeypatch):
    cfg, path = archive
    name, row = seed(cfg, path, complete=True)
    table = main.connect_table(cfg.db_dir, cfg.table_name)
    cfg.face_det_threshold += 0.05
    records = {name: row}
    j = index_journal.Journal(cfg)
    with closing(j.db):
        j.register(main, cfg, {path: path.stat()}, {})
        j.prepare(main, cfg, records, table)
        assert records[name]["face_groups"] is None
        assert j.pending("face") == {name}
        assert not j.pending("clip") and not j.pending("ocr")
        for field in ("clip_groups", "ocr_groups", "video_frame_phashes", "phash_hex"):
            assert records[name][field] == row[field]
    path.write_bytes(b"new contents")
    j = index_journal.Journal(cfg)
    with closing(j.db):
        j.register(main, cfg, {path: path.stat()}, {})
        j.prepare(main, cfg, records, table)
        assert not records[name]["clip_groups"]
        assert not records[name]["phash_hex"]
        assert name not in j.proven


def test_sift_restart_reuses_shortlist_and_matches(archive, monkeypatch):
    cfg, path = archive
    cfg.run_sift_master_match = True
    cfg.db_dir.mkdir()
    table = main.connect_table(cfg.db_dir, cfg.table_name)
    images = [path.with_suffix(".png"), path.with_name("other.png")]
    for p in images:
        cv2.imwrite(str(p), np.zeros((64, 64, 3), np.uint8))
    items = main.build_media_items(cfg, images, [], {})
    rows = {}
    for item in items:
        row = main.default_record(item.file_name, False, cfg.collection_id)
        row["clip_groups"] = [{"timestamp_sec": 0.0, "clip_embedding": [1.0, 0.0]}]
        rows[item.file_name] = row
    db = main.lancedb.connect(str(cfg.db_dir))
    db.create_table(main.ann_table_name(cfg.table_name, "clip"), data=[{"test": 0}])
    journal = index_journal.Journal(cfg)
    cfg.journal = journal
    with closing(journal.db):
        journal.register(main, cfg, {p: p.stat() for p in images}, {})
        monkeypatch.setattr(main, "sift_clip_ann_candidates", lambda *_: [])
        with monkeypatch.context() as patch:
            patch.setattr(main, "upsert_records_batch", lambda *_: sys.exit(7))
            with pytest.raises(SystemExit):
                main.run_sift_master_match_stage(
                    cfg, table, {k: dict(v) for k, v in rows.items()}, items
                )
        monkeypatch.setattr(main, "sift_clip_ann_candidates", forbid)
        monkeypatch.setattr(main, "evaluate_sift_candidates_for_item", forbid)
        main.run_sift_master_match_stage(cfg, table, rows, items)
        assert all(row["sift_match_checked"] for row in rows.values())


def test_journal_results_cover_missing_db_frames(archive, monkeypatch):
    cfg, path = archive
    name, row = seed(cfg, path)
    j = index_journal.Journal(cfg)
    with closing(j.db):
        j.register(main, cfg, {path: path.stat()}, {})
        cfg.journal = j
        cfg.source_digests = j.keys
        j.save("ocr", {j.frame_key(name, True, 1.5): "recovered"})
        row["clip_groups"].pop(0)
        j.save("clip", {j.frame_key(name, True, 0.5): [1.0] + [0.0] * 1023})
        monkeypatch.setattr(main, "detect_scene_timestamps", forbid)
        monkeypatch.setattr(main, "extract_stills_for_video", forbid)
        refs = main.extract_video_stills(cfg, [path], {name: row}, j)[1][path]
        assert refs[1].saved["ocr"] == "recovered"
        assert refs[0].saved["clip"] == refs[1].saved["clip"]
        item = main.build_media_items(cfg, [], [path], {path: refs})[0]
        results = list(main.embed_pending_clip_items(cfg, [item], None))
        assert len(results[0][1]) == 3
        assert results[0][2] is None

from types import SimpleNamespace

import main
import managed_pipeline
import perceptual


def record(name, phash, **extra):
    row = main.default_record(name, False, "test")
    row.update(phash_hex=phash, skip_processing=False)
    row.update(extra)
    return row


def test_restore_links_from_history_without_replacing_current_results(tmp_path):
    cfg = SimpleNamespace(
        db_dir=tmp_path,
        table_name="media_index",
        collection_id="test",
        skip_similar=True,
        media_manifest=(),
        phash_skip_similarity_pct=95,
    )
    table = main.connect_table(tmp_path, cfg.table_name)
    records = {}
    phash = "0123456789abcdef"
    a, b, c = "test/a", "test/b", "test/c"
    original = record(
        a,
        phash,
        image_width=800,
        clip_groups=[{"timestamp_sec": 0.0, "clip_embedding": [1.0] * 1024}],
    )
    child = record(b, phash, skip_processing=True, dedupe_match_file=a)
    main.upsert_records_batch(table, records, [original, child])
    cfg.restore_masters_from_version = table.version
    saved_text = [{"timestamp_sec": 0.0, "text_detected": True, "text": "variant"}]
    main.upsert_records_batch(
        table, records, [record(b, phash, ocr_groups=saved_text), record(c, phash)]
    )
    before = table.version
    links = perceptual.history(main, cfg)
    assert links == {b: (a, phash)}
    assert table.version == before
    journal = SimpleNamespace(keys={a: "first", b: "second", c: "second"})
    perceptual.reconcile(main, cfg, table, records, journal, False, links)
    restored = main.load_records(table)
    for n in [b, c]:
        assert restored[n]["dedupe_match_file"] == a
        assert not restored[n]["skip_processing"]
    assert restored[b]["ocr_groups"] == saved_text
    assert restored[a]["clip_groups"]
    version = table.version
    perceptual.reconcile(main, cfg, table, restored, journal, False, {})
    assert table.version == version


def test_distinct_text_even_on_identical_phash():
    phash = "0123456789abcdef"
    a = record(
        "a",
        phash,
        ocr_groups=[{"timestamp_sec": 0.0, "text_detected": True, "text": "original"}],
    )
    b = record("b", phash, dedupe_match_file="a")
    records = {"a": a, "b": b}
    item = SimpleNamespace(
        file_name="b", is_video=False, frame_refs=[SimpleNamespace(timestamp_sec=0.0)]
    )
    journal = SimpleNamespace(keys={"a": "one", "b": "two"}, aliases={})
    assert managed_pipeline.needs(main, None, b, item) == {"ocr", "paddle"}
    work, _, combined = managed_pipeline.plan_work(main, None, records, [item], journal)
    assert "b" in work
    assert combined.get("b", b)["ocr_groups"] is None


def test_reject_stale_cross_type_and_flat_hash_links():
    phash = "0123456789abcdef"
    records = {
        "v": record("v", phash, is_video=True),
        "other": record("other", "fedcba9876543210"),
        "a": record("a", phash),
        "red": record("red", "8000000000000000"),
        "white": record("white", "8000000000000000"),
    }
    for parent in ["v", "other", "deleted", "a"]:
        result = list(
            perceptual.plan(
                main,
                records,
                {k: k for k in records},
                False,
                95,
                {"a": (parent, phash)},
            )
        )
        assert all(not m and not score for _, m, score in result)


def test_new_master_order_and_cycle_prevention():
    phash = "0123456789abcdef"
    records = {
        n: record(n, phash, image_width=w, image_height=100)
        for n, w in [("thumb", 100), ("original", 500), ("alias", 100)]
    }
    keys = {"thumb": "one", "original": "two", "alias": "one"}
    links = {"thumb": ("original", phash), "original": ("thumb", phash)}
    result = {
        n: m for n, m, _ in perceptual.plan(main, records, keys, False, 95, links)
    }
    assert result == {"thumb": "original", "original": None, "alias": "original"}


def test_master_does_not_inherit_alias_completion():
    # An OCR-only older path cannot satisfy a missing master's visual work.
    phash = "0123456789abcdef"
    records = {
        "current": record("current", phash),
        "past": record(
            "past",
            phash,
            dedupe_match_file="different",
            ocr_groups=[{"timestamp_sec": 0.0, "text_detected": False, "text": ""}],
        ),
    }
    item = SimpleNamespace(
        file_name="current",
        is_video=False,
        frame_refs=[SimpleNamespace(timestamp_sec=0.0)],
    )
    journal = SimpleNamespace(keys={"current": "hash"}, aliases={"current": ["past"]})
    work, slots, _ = managed_pipeline.plan_work(main, None, records, [item], journal)
    assert "current" in work and not slots


def test_video_alias_requires_its_own_frame_text():
    rec = record("clip", "0123456789abcdef", is_video=True, dedupe_match_file="master")
    item = SimpleNamespace(
        file_name="clip",
        is_video=True,
        frame_refs=[
            SimpleNamespace(timestamp_sec=1.0),
            SimpleNamespace(timestamp_sec=5.0),
        ],
    )
    rec["ocr_groups"] = [
        {"timestamp_sec": 1.0, "text_detected": True, "text": "caption"},
        {"timestamp_sec": 5.0, "text_detected": True, "text": None},
    ]
    assert managed_pipeline.needs(main, None, rec, item) == {"ocr"}
    rec["ocr_groups"][1]["text"] = "second caption"
    assert not managed_pipeline.needs(main, None, rec, item)

from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import lancedb
import main as indexer
import pyarrow as pa


class IndexerPerformancePathTests(unittest.TestCase):
    def test_replay_upsert_with_partially_indexed_keys(self):
        # IRIS-MERGE-REPLAY: 0.30.1 rejected a unique batch on a migrated
        # BTree. Small fresh indexes don't reliably reproduce its history,
        # so check the join strategy as well as the persisted result.
        with tempfile.TemporaryDirectory() as tmp:
            db = lancedb.connect(tmp)
            rows = [indexer.default_record(f"fixture/{i}.jpg", False, "fixture")
                    for i in range(4)]
            rows[0]["clip_groups"] = [{"timestamp_sec": 0.0, "clip_embedding": [0.5, 0.25]}]
            table = db.create_table("media_index", data=pa.Table.from_pylist(rows[:2], schema=indexer.SCHEMA))
            table.create_scalar_index("file_name")
            table.add(pa.Table.from_pylist([rows[2]], schema=indexer.SCHEMA))
            changes = [dict(rows[i], source_size=i + 10) for i in (0, 2, 3)]
            changes.insert(0, dict(rows[0], source_size=1))
            expected = [dict(row, source_size=i + 10) if i != 1 else row
                        for i, row in enumerate(rows)]
            for _ in range(2):
                builder = table.merge_insert("file_name")
                with patch.object(table, "merge_insert", return_value=builder), \
                        patch.object(builder, "use_index", wraps=builder.use_index) as strategy:
                    indexer.upsert_records_to_table(table, changes)
                    strategy.assert_called_once_with(False)
                table = db.open_table("media_index")
                stored = sorted(table.to_arrow().to_pylist(), key=lambda row: row["file_name"])
                self.assertEqual(stored, expected)
                self.assertTrue(any(idx.columns == ["file_name"] for idx in table.list_indices()))

    def test_grouped_hash_tree_matches_brute_force(self):
        rng = random.Random(127)
        data = [(f"{i:03}", rng.randrange(64)) for i in range(300)]
        tree = indexer.HammingBkTree()
        for name, value in reversed(data):
            tree.add(value, name)
        for query in range(64):
            for radius in (0, 1, 3):
                expected = sorted(
                    [(name, (value ^ query).bit_count()) for name, value in data
                     if (value ^ query).bit_count() <= radius],
                    key=lambda item: (item[1], item[0]),
                )
                self.assertEqual(tree.find_all(query, radius), expected)
                self.assertEqual(tree.find_best(query, radius), next(iter(expected), None))

    def test_streamed_vectors_survive_stage_checks_ann_and_upsert(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = lancedb.connect(tmp)
            key = "fixture/photo.jpg"
            row = indexer.default_record(key, False, "fixture")
            row["clip_groups"] = [{"timestamp_sec": 0.0, "clip_embedding": [0.5, 0.25]}]
            row["face_groups"] = [{
                "timestamp_sec": 0.0,
                "face_embeddings": [[0.125] * indexer.FACE_VECTOR_DIM],
            }]
            table = db.create_table("fixture", pa.Table.from_pylist([row], schema=indexer.SCHEMA))
            records = indexer.load_records(table)
            stored = records[key]
            self.assertIsInstance(stored["clip_groups"][0]["clip_embedding"], pa.ListScalar)
            item = SimpleNamespace(frame_refs=[SimpleNamespace(timestamp_sec=0)])
            self.assertTrue(indexer.face_stage_complete(stored, item))
            self.assertTrue(indexer.clip_stage_complete(stored, item))
            self.assertEqual(indexer.infer_clip_vector_dim(records, {key}), 2)
            self.assertEqual(indexer.build_clip_ann_rows(records, {key})[0][0]["vector"], [0.5, 0.25])
            self.assertEqual(indexer.build_face_ann_rows(records, {key})[0]["vector"][0], 0.125)
            stored["source_size"] = 123
            indexer.upsert_records_to_table(table, [stored])
            actual = table.to_arrow().to_pylist()[0]
            self.assertEqual(actual["source_size"], 123)
            self.assertEqual(actual["clip_groups"], row["clip_groups"])
            self.assertEqual(actual["face_groups"], row["face_groups"])

    def test_photo_batches_bound_gpu_work_and_keep_videos_separate(self):
        def item(name, video=False):
            return SimpleNamespace(file_name=name, frame_refs=[1] * (2 if video else 1), is_video=video)

        items = [item("a"), item("b"), item("c"), item("movie", True), item("d")]
        groups = indexer.clip_photo_batches(items, 2)
        self.assertEqual([[i.file_name for i in group] for group in groups],
                         [["a", "b"], ["c"], ["movie"], ["d"]])
        self.assertEqual(list(indexer.clip_photo_batches(items, 1)), [[i] for i in items])

    def test_discovery_preserves_symlink_file_behavior(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.jpg").write_bytes(b"test")
            (root / "link.jpg").symlink_to(root / "a.jpg")
            (root / "broken.jpg").symlink_to(root / "missing.jpg")
            (root / "b.txt").write_bytes(b"skip")
            stats = indexer.discover_media_files(root)
            self.assertEqual(set(stats), {root / "a.jpg", root / "link.jpg"})
            self.assertEqual(stats[root / "link.jpg"].st_size, 4)


if __name__ == "__main__":
    unittest.main()

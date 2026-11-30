from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest

import lancedb
import main as indexer
import pyarrow as pa


class IndexerPerformancePathTests(unittest.TestCase):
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

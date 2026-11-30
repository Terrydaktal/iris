from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest

import lancedb
import main as indexer
import pyarrow as pa


class IndexerPerformancePathTests(unittest.TestCase):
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

if __name__ == "__main__":
    unittest.main()

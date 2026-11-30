"""Focused tests for the optional advanced CLIP crop filter."""

import json
import os
from pathlib import Path
import select
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np
from PIL import Image

from region_match import RegionMatcher, read_gray


def sample_crop():
    crop = np.full((64, 112), 22, dtype=np.uint8)
    cv2.rectangle(crop, (10, 14), (29, 38), 208, -1)
    cv2.circle(crop, (75, 45), 10, 245, -1)
    cv2.line(crop, (44, 9), (99, 26), 152, 4)
    return crop


class RegionMatchTests(unittest.TestCase):
    def test_requires_a_real_region_at_an_offset_and_another_scale(self):
        crop = sample_crop()
        match = RegionMatcher(crop, 0.80)
        target = np.full((320, 224), 22, dtype=np.uint8)
        target[12:76, 11:123] = crop
        self.assertTrue(match.matches(target))

        target.fill(22)
        smaller = cv2.resize(crop, (56, 32), interpolation=cv2.INTER_AREA)
        target[192:224, 101:157] = smaller
        self.assertTrue(match.matches(target))

        target.fill(22)
        cv2.rectangle(target, (88, 80), (109, 108), 208, -1)
        cv2.circle(target, (147, 152), 10, 245, -1)
        self.assertFalse(match.matches(target))

    def test_matches_full_width_header_of_a_resized_screenshot(self):
        crop = sample_crop()
        target = np.full((220, 84), 22, dtype=np.uint8)
        target[:48] = cv2.resize(crop, (84, 48), interpolation=cv2.INTER_AREA)
        self.assertTrue(RegionMatcher(crop, 0.80).matches(target))

    def test_top_only_ignores_a_match_in_the_lower_image(self):
        crop = sample_crop()
        target = np.full((320, 224), 22, dtype=np.uint8)
        target[224:288, 11:123] = crop
        self.assertTrue(RegionMatcher(crop, 0.80).matches(target))
        self.assertFalse(RegionMatcher(crop, 0.80, top_only=True).matches(target))
        target[224:288, 11:123] = 22
        target[20:84, 11:123] = crop
        self.assertTrue(RegionMatcher(crop, 0.80, top_only=True).matches(target))

    def test_flat_crop_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "visible detail"):
            RegionMatcher(np.full((40, 60), 128, dtype=np.uint8), 0.80)

    def test_protocol_keeps_missing_and_rejected_results_distinct(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            crop_path = root / "required crop.png"
            bad_path = root / "unrelated.png"
            Image.fromarray(sample_crop()).save(crop_path)
            Image.new("L", (160, 250), 22).save(bad_path)
            self.assertEqual(read_gray(crop_path).shape, (64, 112))
            proc = subprocess.run(
                [sys.executable, str(Path(__file__).with_name("region_match.py")), str(crop_path), "0.8"],
                input=json.dumps([str(crop_path), str(root / "missing.jpg"), str(bad_path), None]) + "\n" + json.dumps([str(crop_path)]) + "\n",
                text=True, capture_output=True, check=True, timeout=10,
            )
            self.assertEqual([json.loads(line) for line in proc.stdout.splitlines()],
                             [{"ready": True}, True, None, False, None, True])

    @unittest.skipUnless(hasattr(os, "mkfifo"), "requires a POSIX FIFO")
    def test_protocol_replies_before_the_next_file_is_read(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            crop = root / "crop.png"
            Image.fromarray(sample_crop()).save(crop)
            stalled = root / "stalled.png"
            os.mkfifo(stalled)
            with subprocess.Popen(
                [sys.executable, str(Path(__file__).with_name("region_match.py")), str(crop), "0.8"],
                text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            ) as proc:
                try:
                    self.assertTrue(select.select([proc.stdout], [], [], 10)[0])
                    self.assertEqual(json.loads(proc.stdout.readline()), {"ready": True})
                    proc.stdin.write(json.dumps([str(crop), str(stalled)]) + "\n")
                    proc.stdin.flush()
                    self.assertTrue(select.select([proc.stdout], [], [], 10)[0])
                    self.assertIs(json.loads(proc.stdout.readline()), True)
                finally:
                    proc.kill()


if __name__ == "__main__":
    unittest.main()

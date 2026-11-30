#!/usr/bin/env python3
"""Match one image crop against batches of local files over a JSON-lines pipe."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageOps

MAX_SIDE = 640
MIN_PATCH_SIDE = 8
MAX_PIXELS = 100_000_000


def read_gray(path):
    with Image.open(path) as original:
        if original.width * original.height > MAX_PIXELS:
            raise ValueError("image exceeds the region search pixel limit")
        longest = max(original.size)
        if longest > MAX_SIDE and original.format == "JPEG":
            original.draft("L", tuple(max(1, n * MAX_SIDE // longest) for n in original.size))
        gray = ImageOps.exif_transpose(original).convert("L")
        gray.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.BOX)
        return np.asarray(gray)


def edges(gray):
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(x, y)


class RegionMatcher:
    def __init__(self, crop, threshold, top_only=False):
        if min(crop.shape) < MIN_PATCH_SIDE or crop.std() < 3:
            raise ValueError("the crop needs more visible detail and at least 8 pixels per side")
        if not 0 < threshold <= 1:
            raise ValueError("invalid region match threshold")
        self.crop = crop
        self.threshold = threshold
        self.top_only = top_only
        # Nearby photos commonly have the same dimensions. Reuse scaled templates across them.
        self.variants = lru_cache(maxsize=48)(self._variant)

    def _variant(self, width, height):
        gray = cv2.resize(
            self.crop, (width, height),
            interpolation=cv2.INTER_AREA if width < self.crop.shape[1] else cv2.INTER_LINEAR,
        )
        shape = edges(gray)
        if gray.std() < 3 or shape.std() < 1:
            return None
        return gray, shape

    def matches(self, candidate):
        ch, cw = candidate.shape
        th, tw = self.crop.shape
        if min(ch, cw) < MIN_PATCH_SIDE:
            return False
        # Full-width banners and common fractional widths first; then scan a scale pyramid
        # for crops centred on smaller objects or placed away from the edge.
        scales = [1.0, cw / tw, ch / th, cw / tw * 0.95, cw / tw * 0.90]
        scales.extend(2 ** (exponent / 8) for exponent in range(-24, 13))
        if self.top_only:
            candidate = candidate[:max(MIN_PATCH_SIDE, ch // 3)]
            ch = candidate.shape[0]
        tested = set()
        candidate_edges = None
        for scale in scales:
            width, height = round(tw * scale), round(th * scale)
            if (width, height) in tested or not (
                MIN_PATCH_SIDE <= width <= cw and MIN_PATCH_SIDE <= height <= ch
            ):
                continue
            tested.add((width, height))
            template = self.variants(width, height)
            if template is None:
                continue
            gray, shape = template
            intensity = cv2.matchTemplate(candidate, gray, cv2.TM_CCOEFF_NORMED)
            # Avoid computing an edge map when even a perfect edge score cannot pass.
            if 0.40 * float(intensity.max()) + 0.60 + 1e-6 < self.threshold:
                continue
            if candidate_edges is None:
                candidate_edges = edges(candidate)
            detail = cv2.matchTemplate(candidate_edges, shape, cv2.TM_CCOEFF_NORMED)
            if float((0.40 * intensity + 0.60 * detail).max()) + 1e-6 >= self.threshold:
                return True
        return False


def emit(payload):
    print(json.dumps(payload), flush=True)


def main():
    cv2.setNumThreads(1)
    try:
        matcher = RegionMatcher(read_gray(sys.argv[1]), float(sys.argv[2]), "--top" in sys.argv[3:])
    except (OSError, ValueError, Image.DecompressionBombError, cv2.error) as exc:
        emit({"error": str(exc)})
        return
    emit({"ready": True})
    def compare(candidate):
        try:
            return matcher.matches(candidate)
        except (ValueError, cv2.error):
            return None

    # Keep HDD reads serial, but compare already-decoded images in parallel.
    from queue import Queue
    from threading import Thread

    ready = Queue(maxsize=16)
    end_of_input = object()

    def read_batches(pool):
        try:
            for line in sys.stdin:
                for path in json.loads(line):
                    try:
                        candidate = read_gray(path) if path is not None else None
                    except (OSError, ValueError, Image.DecompressionBombError, cv2.error):
                        candidate = None
                    ready.put(pool.submit(compare, candidate) if candidate is not None else None)
        finally:
            ready.put(end_of_input)

    with ThreadPoolExecutor(max_workers=3) as pool:
        Thread(target=read_batches, args=(pool,), daemon=True).start()
        while (future := ready.get()) is not end_of_input:
            emit(future.result() if future is not None else None)


if __name__ == "__main__":
    main()

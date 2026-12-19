"""Warm synthetic image benchmark. No archive paths or writes."""

import argparse
import io
import json
import time
from contextlib import closing

from coherence_client import Coherence, CoherenceError
from PIL import Image, ImageDraw


def serial_image(client, worker, image):
    result = client.image(worker, image)
    # Match the orientation fallback in the batched Buffalo worker.
    if worker == "face" and not any(score >= 0.5 for score, _ in result):
        for rotation in (
            Image.Transpose.ROTATE_270,
            Image.Transpose.ROTATE_180,
            Image.Transpose.ROTATE_90,
        ):
            result.extend(client.image(worker, image.transpose(rotation)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[1, 4, 8, 16, 32])
    parser.add_argument("--precision", nargs="+", default=["fp32"])
    parser.add_argument(
        "--workers", nargs="+", default=["clip", "face", "paddle", "ocr"]
    )
    parser.add_argument(
        "--mixed",
        action="store_true",
        help="Mix dimensions and content to exercise search ranking and detector grouping",
    )
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    if not 1 <= args.repeat <= 30 or not all(1 <= s <= 32 for s in args.sizes):
        parser.error("sizes 1–32 and repeats 1–30 required")
    with closing(Coherence()) as client:
        for worker in args.workers:
            if worker == "minilm":
                from uuid import uuid4

                prefix = uuid4().hex
                for n in (1, 16, 128):
                    texts = [f"Test {prefix}, text sample {i}." for i in range(n)]
                    first = None
                    for phase in ("first", "repeat"):
                        start = time.monotonic()
                        vectors = client.embed(texts)
                        elapsed = time.monotonic() - start
                        if first is not None and vectors != first:
                            raise ValueError("Cached embedding changed")
                        first = vectors
                        print(
                            json.dumps(
                                dict(
                                    model=worker,
                                    size=n,
                                    phase=phase,
                                    ms=round(1000 * elapsed, 2),
                                )
                            ),
                            flush=True,
                        )
                continue
            frames = []
            for i in range(max(args.sizes)):
                img = Image.new(
                    "RGB", (640 + 64 * (i % 3 if args.mixed else 0), 384), "white"
                )
                if args.mixed:
                    ImageDraw.Draw(img).ellipse(
                        (20 + i * 5, 205, 280 + i * 4, 350),
                        fill=(i * 47 % 255, i * 71 % 255, i * 19 % 255),
                    )
                ImageDraw.Draw(img).text(
                    (40, 100), f"LIGHTHOUSE {i}", fill="black", font_size=48
                )
                buf = io.BytesIO()
                img.save(buf, "PNG", compress_level=1)
                frames.append((img, buf.getvalue()))
            client.image(worker, frames[0][0])
            start = time.monotonic()
            reference = [serial_image(client, worker, img) for img, _ in frames]
            print(
                json.dumps(
                    {
                        "model": worker,
                        "mode": "serial",
                        "fps": len(frames) / (time.monotonic() - start),
                    }
                ),
                flush=True,
            )
            for size in args.sizes * args.repeat:
                encoded = [data for _, data in frames[:size]]
                packet = (
                    json.dumps(list(map(len, encoded))).encode()
                    + b"\n"
                    + b"".join(encoded)
                )
                for precision in args.precision if worker == "clip" else ["fp32"]:
                    start = time.monotonic()
                    lease = client.upload(packet)
                    try:
                        rows = client.batch(
                            worker,
                            lease,
                            list(range(size)),
                            size=size,
                            precision=precision,
                        )
                        elapsed = time.monotonic() - start
                        scores = []
                        embeddings = {}
                        for i, row in rows.items():
                            result = client.parse_image(worker, row)
                            if worker == "clip":
                                embeddings[i] = result
                            scores.append(
                                sum(a * b for a, b in zip(result, reference[i]))
                                if worker == "clip"
                                else int(result == reference[i])
                            )
                        ranks = {}
                        if embeddings and size > 1:
                            import numpy as np

                            def nearest(matrix):
                                similarities = matrix @ matrix.T
                                np.fill_diagonal(similarities, -np.inf)
                                return np.argmax(similarities, axis=1)

                            ranks["neighbour_agreement"] = float(
                                np.mean(
                                    nearest(np.array(reference[:size]))
                                    == nearest(
                                        np.array([embeddings[j] for j in range(size)])
                                    )
                                )
                            )
                        print(
                            json.dumps(
                                {
                                    "model": worker,
                                    "size": size,
                                    **ranks,
                                    "execution": client.batch_metrics,
                                    "precision": precision,
                                    "lowest_agreement": min(scores),
                                    "fps": size / elapsed,
                                    "bytes": len(packet),
                                }
                            ),
                            flush=True,
                        )
                    except CoherenceError as exc:
                        print(str(exc), flush=True)
                    finally:
                        client.request("release", b"", headers={"X-Frame-Lease": lease})


if __name__ == "__main__":
    main()

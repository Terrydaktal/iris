"""Warm synthetic image benchmark. No archive paths or writes."""

import argparse
import io
import json
import time
from contextlib import closing

from coherence_client import Coherence, CoherenceError
from PIL import Image, ImageDraw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[1, 4, 8, 16, 32])
    parser.add_argument("--precision", nargs="+", default=["fp32"])
    parser.add_argument(
        "--workers", nargs="+", default=["clip", "face", "paddle", "ocr"]
    )
    args = parser.parse_args()
    with closing(Coherence()) as client:
        for worker in args.workers:
            frames = []
            for i in range(max(args.sizes)):
                img = Image.new("RGB", (640, 384), "white")
                ImageDraw.Draw(img).text(
                    (40, 100), f"LIGHTHOUSE {i}", fill="black", font_size=48
                )
                buf = io.BytesIO()
                img.save(buf, "PNG", compress_level=1)
                frames.append((img, buf.getvalue()))
            client.image(worker, frames[0][0])
            start = time.monotonic()
            reference = [client.image(worker, img) for img, _ in frames]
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
            for size in args.sizes:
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
                        for i, row in rows.items():
                            result = client.parse_image(worker, row)
                            scores.append(
                                sum(a * b for a, b in zip(result, reference[i]))
                                if worker == "clip"
                                else int(result == reference[i])
                            )
                        print(
                            json.dumps(
                                {
                                    "model": worker,
                                    "size": size,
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

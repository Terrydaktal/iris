#!/usr/bin/env python3
from __future__ import annotations

import argparse
import contextlib
import gc
import json
import os
import select
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute CLIP and/or face embeddings for a single image path."
    )
    parser.add_argument("--backend", choices=("aimgr", "local"), default="aimgr")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--clip", action="store_true")
    parser.add_argument("--faces", action="store_true")
    parser.add_argument(
        "--face-details",
        action="store_true",
        help="Return normalized bounding boxes with face embeddings.",
    )
    return parser.parse_args()


def emit(payload: dict) -> int:
    print(json.dumps(payload, ensure_ascii=True), flush=True)
    return 0


def resolve_media_indexer_root() -> Path:
    from_env = os.environ.get("IRIS_MEDIA_INDEXER_DIR", "").strip()
    if from_env:
        return Path(from_env).expanduser()

    here = Path(__file__).resolve()
    candidates = [
        here.parent / "media_indexer",
        here.parent.parent / "tools" / "media_indexer",
        Path.cwd() / "tools" / "media_indexer",
    ]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate.resolve()
    return Path("tools/media_indexer")


def clear_cuda_cache() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    gc.collect()


def detect_face_details(frame, face_embedder=None, *, managed=None) -> list[dict]:
    import cv2
    import numpy as np

    height, width = frame.shape[:2]
    variants = [
        (None, "none"),
        (cv2.ROTATE_90_CLOCKWISE, "cw"),
        (cv2.ROTATE_180, "180"),
        (cv2.ROTATE_90_COUNTERCLOCKWISE, "ccw"),
    ]

    def original_bbox(bbox_raw, rotation: str) -> list[float]:
        x1, y1, x2, y2 = (float(value) for value in bbox_raw[:4])
        if rotation == "cw":
            return [y1, height - x2, y2, height - x1]
        if rotation == "180":
            return [width - x2, height - y2, width - x1, height - y1]
        if rotation == "ccw":
            return [width - y2, x1, width - y1, x2]
        return [x1, y1, x2, y2]

    def detections(variant):
        if managed is not None:
            yield from managed(variant)
            return
        for detected in face_embedder.app.get(variant):
            vec = getattr(detected, "normed_embedding", None)
            if vec is None:
                vec = getattr(detected, "embedding", None)
            box = getattr(detected, "bbox", None)
            if vec is not None and box is not None:
                yield vec, box

    # The managed detector has one fixed input size. Apply the same rotation
    # transforms to both providers before returning normalised coordinates.
    sizes = (640,) if managed is not None else (face_embedder.det_size, face_embedder.fallback_det_size)
    for det_size in sizes:
        if det_size <= 0:
            continue
        if managed is None:
            face_embedder._prepare_det_size(det_size)
        for rotation_code, rotation in variants:
            variant = frame if rotation_code is None else cv2.rotate(frame, rotation_code)
            details = []
            for vec_raw, bbox_raw in detections(variant):
                vector = np.asarray(vec_raw, dtype=np.float32).flatten()
                norm = float(np.linalg.norm(vector))
                if norm <= 0:
                    continue
                vector = vector / norm
                x1, y1, x2, y2 = original_bbox(bbox_raw, rotation)
                details.append(
                    {
                        "embedding": vector.tolist(),
                        "bbox": [
                            max(0.0, min(1.0, x1 / width)),
                            max(0.0, min(1.0, y1 / height)),
                            max(0.0, min(1.0, x2 / width)),
                            max(0.0, min(1.0, y2 / height)),
                        ],
                    }
                )
            if details:
                return details
    return []


class EmbeddingModels:
    def __init__(self, backend="aimgr"):
        sys.path.insert(0, str(resolve_media_indexer_root()))
        import main as indexer

        self.api = indexer
        self.managed = indexer.remote.Coherence() if backend == "aimgr" else None
        self.clip = None
        self.face = None
        self.ocr_query_model = None

    def request(self, request):
        if "ocr_query" in request:
            query = request["ocr_query"].strip()
            if not query:
                raise ValueError("Empty OCR query")
            # Keep search text local, even when image inference uses aimgr.
            if self.ocr_query_model is None:
                from sentence_transformers import SentenceTransformer

                self.ocr_query_model = SentenceTransformer(
                    self.api.remote.MINILM, device="cpu", local_files_only=True
                )
            vector = self.ocr_query_model.encode(
                query, normalize_embeddings=True, show_progress_bar=False
            )
            return dict(ok=True, ocr_embedding=vector.tolist())

        path = Path(request["image"]).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"image does not exist: {path}")
        want_details = bool(request.get("face_details"))
        want_faces = want_details or bool(request.get("faces"))
        want_clip = bool(request.get("clip")) or not want_faces
        if self.managed is not None:
            api = self.api
            clip = None
            details = []
            if want_clip:
                rgb = api.bgr_to_pil(api.read_image_bgr(path))
                clip = self.managed.image("clip", api.clamp_pil_max_side(rgb, api.CLIP_PREPROCESS_MAX_SIDE))
            if want_faces:
                frame = api.read_image_bgr_resized(path, 2048)
                details = detect_face_details(
                    frame, managed=lambda variant: self.managed.image(
                        "face", api.bgr_to_pil(variant), face_details=True
                    )
                )
            return dict(ok=True, clip_embedding=clip, face_embeddings=[d["embedding"] for d in details],
                        face_details=details if want_details else [])
        frame = self.api.read_image_bgr(path)
        clip_embedding = None
        face_embeddings = []
        face_details = []
        if want_clip:
            if self.face is not None:
                self.face = None
                clear_cuda_cache()
            try:
                if self.clip is None:
                    self.clip = self.api.ClipEmbedder(self.api.DEFAULT_CLIP_MODEL, 1)
                vectors = self.clip.embed_frames([frame])
                clip_embedding = vectors[0] if vectors else None
            except Exception as exc:
                if not self.api.is_cuda_oom_error(exc):
                    raise
                self.clip = None
            if self.clip is None:
                # Leave the failed CUDA frame and traceback before releasing allocator caches.
                clear_cuda_cache()
                cpu_model = self.api.ClipEmbedder(self.api.DEFAULT_CLIP_MODEL, 1, device="cpu")
                vectors = cpu_model.embed_frames([frame])
                clip_embedding = vectors[0] if vectors else None
        if want_faces:
            if self.clip is not None:
                self.clip = None
                clear_cuda_cache()
            if self.face is None:
                self.face = self.api.FaceEmbedder(self.api.default_insightface_root())
            if want_details:
                face_details = detect_face_details(frame, self.face)
                face_embeddings = [detail["embedding"] for detail in face_details]
            else:
                face_embeddings = self.face.detect_and_embed_frame(frame)
        return dict(ok=True, clip_embedding=clip_embedding,
                    face_embeddings=face_embeddings, face_details=face_details)


def main() -> int:
    args = parse_args()
    if not args.serve and not args.image:
        return emit({"ok": False, "error": "--image is required"})
    try:
        with contextlib.redirect_stdout(sys.stderr):
            models = EmbeddingModels(args.backend)
    except Exception as exc:
        return emit({"ok": False, "error": f"failed to import media_indexer main.py: {exc}"})

    def handle(request):
        try:
            with contextlib.redirect_stdout(sys.stderr):
                return models.request(request)
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    if not args.serve:
        request = dict(image=str(args.image), face_details=args.face_details,
                       clip=args.clip or not (args.faces or args.face_details),
                       faces=args.faces or not (args.clip or args.face_details))
        return emit(handle(request))

    while select.select([sys.stdin], [], [], 30)[0]:
        line = sys.stdin.readline()
        if not line:
            break
        try:
            request = json.loads(line)
        except ValueError as exc:
            emit({"ok": False, "error": str(exc)})
        else:
            emit(handle(request))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

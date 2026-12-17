"""Local accelerators, independent of the host that serves the inference models."""

from contextlib import contextmanager
from itertools import islice
from threading import BoundedSemaphore, Lock

import cv2
import numpy as np
import torch
from remote_media import local_media

_decoders = BoundedSemaphore(2)
_matcher = Lock()
_messages = set()


def report(message):
    if message not in _messages:
        _messages.add(message)
        print(f"[accelerator] {message}", flush=True)


def enabled(cfg):
    return getattr(cfg, "accelerator", "cpu") == "cuda"


class NVDecoder:
    """NVDEC stream for PySceneDetect's VideoCaptureAdapter and sampled frames."""

    def __init__(self, container, metadata):
        self.container = container
        self.metadata = metadata
        if not container.streams.video:
            raise ValueError("No video stream")
        self.stream = container.streams.video[0]
        self.stream.codec_context.open()
        if not getattr(self.stream.codec_context, "is_hwaccel", False):
            raise RuntimeError("No hardware decoder")
        self.frames = container.decode(self.stream)
        self.frame = None
        self.fps = metadata.get(cv2.CAP_PROP_FPS)
        if not self.fps > 0 or metadata.get(cv2.CAP_PROP_ORIENTATION_META):
            raise ValueError("Unsupported timing or rotation")

    def isOpened(self):
        return True

    def get(self, prop):
        if prop == cv2.CAP_PROP_POS_MSEC:
            return 1000 * (self.frame.time or 0) if self.frame else 0
        return self.metadata.get(prop)

    def grab(self):
        self.frame = next(self.frames, None)
        if self.frame is None:
            return False
        if self.frame.is_corrupt or self.frame.rotation:
            raise ValueError("Damaged or rotated frame")
        return True

    def retrieve(self):
        # Match OpenCV's planar 4:2:0 conversion instead of swscale's
        # different NV12 -> BGR rounding path.
        frame = self.frame
        if frame.format.name == "nv12":
            frame = frame.reformat(format="yuv420p")
        return True, frame.to_ndarray(format="bgr24")

    def sample(self, index):
        # Only accept a seek when the decoded presentation time agrees with
        # the requested OpenCV frame number. Fall back for VFR/ambiguous PTS.
        start = self.stream.start_time or 0
        if not self.stream.time_base:
            raise ValueError("No frame time base")
        step = float(self.stream.time_base) * self.fps
        self.container.seek(start + int(index / step), stream=self.stream)
        self.frames = self.container.decode(self.stream)
        while self.grab():
            if self.frame.pts is None:
                raise ValueError("Missing presentation timestamp")
            position = (self.frame.pts - start) * step
            if position < index - 0.05:
                continue
            if abs(position - index) <= 0.05:
                return self.retrieve()[1]
            break
        raise ValueError("Cannot confirm requested frame")


@contextmanager
def nvdec(path, metadata):
    import av
    from av.codec.hwaccel import HWAccel

    try:
        with (
            _decoders,
            av.open(
                str(path), hwaccel=HWAccel("cuda", allow_software_fallback=False)
            ) as container,
        ):
            yield NVDecoder(container, metadata)
    except av.error.FFmpegError as exc:
        raise RuntimeError("FFmpeg hardware decode failed") from exc


def video_operation(path, cfg, operation):
    """Retry from the beginning on CPU, never accept a partial GPU result."""
    path = local_media(path)
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {path}")
        if enabled(cfg):
            try:
                with nvdec(path, cap) as decoder:
                    result = operation(cap, decoder)
                report("NVDEC video decoding active")
                return result
            except (
                RuntimeError,
                ValueError,
                ArithmeticError,
                OSError,
                ImportError,
                cv2.error,
            ) as exc:
                report(
                    f"NVDEC unavailable for a video ({type(exc).__name__}); retrying on CPU"
                )
        return operation(cap, None)
    finally:
        cap.release()


def _signs(values):
    # Every pair of equal bits contributes +1, unequal bits -1. All sums
    # are integers in [-64, 64] and are exact even in half precision.
    packed = np.asarray(values, dtype=np.uint64).view(np.uint8).reshape(-1, 8)
    bits = np.unpackbits(packed, axis=1)
    return torch.from_numpy(bits).to(device="cuda", dtype=torch.float16).mul_(2).sub_(1)


def phash_batches(pool, jobs, prepare, cpu_hash, cuda):
    """Bound decoded thumbnails in memory and keep failures scoped to one file."""
    jobs = iter(jobs)
    while batch := list(islice(jobs, 256)):
        pending = [(key, pool.submit(prepare, path)) for key, path in batch]
        keys, thumbnails = [], []
        for key, future in pending:
            try:
                thumbnail = future.result()
            except (RuntimeError, ValueError, OSError, cv2.error) as exc:
                yield key, None, exc
                continue
            keys.append(key)
            thumbnails.append(thumbnail)
        hashes = None
        if (
            cuda
            and len(keys) >= 16
            and torch.get_float32_matmul_precision() == "highest"
        ):
            try:
                hashes = _phashes_cuda(thumbnails, cpu_hash)
                report("CUDA batched image and still pHash active")
            except RuntimeError:
                report("CUDA pHash unavailable; using OpenCV")
                cuda = False
        if hashes is None:
            hashes = map(cpu_hash, thumbnails)
        for key, bits in zip(keys, hashes, strict=True):
            yield key, f"{bits:016x}", None


def _phashes_cuda(thumbnails, cpu_hash):
    # Only the first eight orthonormal DCT rows are needed in each axis.
    basis = np.cos(np.pi / 32 * np.arange(8)[:, None] * (np.arange(32) + 0.5)) / 4
    basis[0] /= np.sqrt(2)
    transform = torch.as_tensor(basis, device="cuda", dtype=torch.float32)
    pixels = torch.as_tensor(np.stack(thumbnails), device="cuda", dtype=torch.float32)
    # Reduced precision matmuls can move coefficients across the median.
    coeffs = (transform @ pixels @ transform.T).flatten(1)
    ordered = coeffs[:, 1:].sort(dim=1).values
    median = ordered[:, 31:32]
    bits = (coeffs > median).cpu().numpy()
    packed = np.packbits(bits, axis=1).view(">u8").ravel().tolist()
    # Near ties (common for solid images, borders and text) must use the
    # historical OpenCV coefficient rounding, including the DC bit.
    ambiguous = (ordered[:, 32] - ordered[:, 31] <= 0.02) | (
        (coeffs[:, 0] - median[:, 0]).abs() <= 0.02
    )
    for i in ambiguous.nonzero().flatten().tolist():
        packed[i] = cpu_hash(thumbnails[i])
    return packed


class HashSearch:
    """Bounded, exact cross-media Hamming search with a lazy CPU fallback."""

    def __init__(self, tree_factory):
        self.tree_factory = tree_factory
        self.values = []
        self.names = []

    def add(self, value, name):
        self.values.append(value)
        self.names.append(name)

    def search(self, queries, limit):
        queries = iter(queries)
        if not self.values:
            for _ in queries:
                yield []
            return
        try:
            reference = _signs(self.values)
        except RuntimeError:
            reference = None
        # Keep the dense score matrix below ~16 MiB. A single-query tile
        # underuses the GPU on large archives, so split dense *results* too.
        size = max(1, min(512, 8388608 // len(self.values)))
        tree = None
        while batch := list(islice(queries, size)):
            if reference is not None:
                delivered = 0
                scores = None
                try:
                    scores = _signs(batch) @ reference.T
                    for matches in self._matches(scores, limit):
                        delivered += 1
                        yield matches
                except RuntimeError:
                    reference = None
                    batch = batch[delivered:]
                else:
                    report("CUDA cross-media hash matching active")
                    continue
                finally:
                    del scores
            if tree is None:
                report("CUDA hash matching unavailable; using CPU BK-tree")
                tree = self.tree_factory()
                for value, name in zip(self.values, self.names):
                    tree.add(value, name)
            for value in batch:
                yield tree.find_all(value, max_distance=limit)

    def _matches(self, scores, limit):
        mask = scores >= 64 - 2 * limit
        if len(scores) > 1 and mask.count_nonzero().item() > 131072:
            for block in scores.chunk(2):
                yield from self._matches(block, limit)
            return
        rows, cols = torch.where(mask)
        distances = ((64 - scores[rows, cols]) / 2).int()
        matches = [[] for _ in range(len(scores))]
        for row, col, distance in zip(rows.tolist(), cols.tolist(), distances.tolist()):
            matches[row].append((self.names[col], distance))
        for group in matches:
            group.sort(key=lambda pair: (pair[1], pair[0]))
        yield from matches


def sift_matches(cfg, a, b):
    # SIFT features are integer-valued float32. Squared L2 distances for
    # these 128-byte descriptors fit exactly in a float32 mantissa.
    if (
        enabled(cfg)
        and len(b) >= 2
        and len(a) * len(b) >= 65536
        and torch.get_float32_matmul_precision() == "highest"
    ):
        try:
            with _matcher:
                result = _sift_cuda(a, b, cfg.sift_min_ratio)
            report("CUDA SIFT descriptor matching active")
            return result
        except RuntimeError:
            report("CUDA SIFT matching unavailable; using CPU BFMatcher")
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(a, b, k=2)
    return [
        p[0]
        for p in pairs
        if len(p) == 2 and p[0].distance < cfg.sift_min_ratio * p[1].distance
    ]


def _sift_cuda(a, b, ratio):
    train = torch.from_numpy(b).cuda()
    norms = train.square().sum(1)
    matches = []
    # Serialize GPU allocations across CPU feature-extraction threads and
    # bound each distance matrix to 16 MiB for large feature sets.
    chunk = max(1, (4 * 1024**2) // len(b))
    for start in range(0, len(a), chunk):
        query = torch.from_numpy(a[start : start + chunk]).cuda()
        d2 = (
            (query @ train.T)
            .mul_(-2)
            .add_(norms)
            .add_(query.square().sum(1, keepdim=True))
        )
        values, indices = d2.topk(2, largest=False)
        distances = np.sqrt(values.cpu().numpy())
        for i, (j, (first, second)) in enumerate(
            zip(indices[:, 0].tolist(), distances)
        ):
            if float(first) < ratio * float(second):
                matches.append(cv2.DMatch(start + i, j, 0, float(first)))
    return matches

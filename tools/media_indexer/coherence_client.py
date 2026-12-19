"""Iris client for aimgr. No filesystem paths or credentials in request bodies."""

from __future__ import annotations

import hashlib
import http.client
import io
import json
import math
import re
import select
import socket
import subprocess
import time
from contextlib import closing

from PIL import Image

CLIP = "ViT-L-16-SigLIP2-384"
PADDLE = "PP-OCRv5_mobile_det"
MINILM = "sentence-transformers/all-MiniLM-L6-v2"
MODELS = {
    "clip": CLIP,
    "face": "buffalo_l",
    "paddle": PADDLE,
    "ocr": "easyocr-english",
    "minilm": MINILM,
}
CLIP_DIM = 1024
REVISION = "siglip2-buffalo-pp5-easyocr-en-minilm-v1"
ROUTES = {
    "capabilities": "/v1/images/capabilities",
    "frames": "/v1/images/upload",
    "release": "/v1/images/release",
    "clip": "/v1/images/clip/embed",
    "face": "/v1/images/face/detect",
    "paddle": "/v1/images/ocr/detect",
    "ocr": "/v1/images/ocr/recognize",
    "minilm": "/v1/text/embed",
}
MAX_RESPONSE = 16 * 1024**2
BULK_WAIT_SECONDS = 30 * 60


class CoherenceError(RuntimeError):
    """Stop this run without committing the failed item as an empty result."""


class Expired(CoherenceError):
    pass


def validate_target(host: str, port: int) -> None:
    if not re.fullmatch(r"(?:[\w.][\w.-]*@)?[\w][\w.-]*", host, re.ASCII):
        raise ValueError("Use localhost or a trusted SSH alias, optionally user@host")
    if not 1 <= port <= 65535:
        raise ValueError("Invalid aimgr port")


class _Tunnel(http.client.HTTPConnection):
    """Persistent OpenSSH stdio forwarding, with no additional listening port."""

    def __init__(self, target, port, timeout):
        super().__init__("127.0.0.1", port, timeout=timeout)
        self.target = target
        self.process = None

    def connect(self):
        client, child = socket.socketpair()
        try:
            with child:
                self.process = subprocess.Popen(
                    [
                        "ssh",
                        "-T",
                        "-o",
                        "BatchMode=yes",
                        "-o",
                        "StrictHostKeyChecking=yes",
                        "-o",
                        "ConnectTimeout=10",
                        "-W",
                        f"127.0.0.1:{self.port}",
                        self.target,
                    ],
                    stdin=child,
                    stdout=child,
                )
            client.settimeout(self.timeout)
            self.sock = client
        except BaseException:
            client.close()
            self.close()
            raise

    def close(self):
        super().close()
        if self.process is not None:
            try:
                self.process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                self.process.wait(timeout=5)
            self.process = None


def vector(values, dimension):
    if (
        not isinstance(values, list)
        or len(values) != dimension
        or any(type(v) not in (int, float) or not -1.001 <= v <= 1.001 for v in values)
    ):
        raise CoherenceError(f"Invalid {dimension}-dimensional embedding")
    if not math.isclose(math.hypot(*values), 1.0, abs_tol=0.005):
        raise CoherenceError("Expected a normalized embedding")
    return values


def admission_delay(status, data, retry_after, attempt):
    """Only extend retries for known scheduler refusals, never worker failures."""
    if status == 503:
        try:
            error = json.loads(data)["error"]
            if error["type"] != "aimgr_error" or not re.match(
                r"^\w+ queue timed out\.", error["message"]
            ):
                return None
        except (KeyError, TypeError, ValueError, RecursionError):
            return None
    elif status != 429:
        return None
    delay = min(30, 2 ** min(attempt, 5))
    if isinstance(retry_after, str) and retry_after.isdecimal():
        delay = max(delay, int(retry_after[:9]))
    return delay


class Coherence:
    def __init__(self, host="localhost", port=18000, *, profile="interactive"):
        validate_target(host, port)
        self.host, self.port = host, port
        self.http = self._connection(200)
        self.profile = profile
        self.stop = None
        self.devices = {}
        self.next_probe = {}
        self.reductions = {}

    def _connection(self, timeout):
        return (
            http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
            if self.host in ("localhost", "127.0.0.1")
            else _Tunnel(self.host, self.port, timeout=timeout)
        )

    def close(self):
        self.http.close()

    def _snapshot(self, detail=False):
        try:
            with closing(self._connection(2)) as conn:
                path = "/v1/manager/workers" if detail else "/v1/manager/telemetry"
                conn.request("GET", path)
                with conn.getresponse() as reply:
                    if reply.status == 200:
                        snapshot = json.loads(reply.read(512 * 1024))
                        if isinstance(snapshot, dict):
                            return snapshot
        except (
            OSError,
            http.client.HTTPException,
            subprocess.SubprocessError,
            ValueError,
            RecursionError,
        ):
            pass
        return {}

    def _progress(self, worker):
        try:
            row = self._snapshot()["workers"][worker]
            iris = row["clients"]["iris"]
            if iris["active"]:
                return "inference active"
            if iris["queued"]:
                reason = row.get("waiting_for")
                if reason in (
                    "Waiting for chat to finish",
                    "Waiting for interactive chat",
                ):
                    return "waiting for interactive chat (Qwen)"
                return (
                    "waiting for GPU slot"
                    if reason == "Waiting for GPU slot"
                    else "queued"
                )
        except (TypeError, KeyError):
            pass
        return "awaiting response"

    def _watch(self, worker):
        # Wait on the inference socket itself. Fast requests never poll telemetry.
        sock = self.http.sock
        if not isinstance(sock, socket.socket):
            return
        start = time.monotonic()
        report = start + 10
        deadline = start + self.http.timeout
        poller = select.poll()
        poller.register(sock, select.POLLIN)
        while True:
            if self.stop is not None and self.stop.is_set():
                self.close()
                raise CoherenceError("Indexing interrupted")
            now = time.monotonic()
            if now >= deadline:
                raise TimeoutError("aimgr response timed out")
            if now >= report:
                print(
                    f"[aimgr] {worker}: {self._progress(worker)} ({now - start:.0f}s)",
                    flush=True,
                )
                report = now + 30
            if poller.poll(math.ceil(1000 * min(1, report - now, deadline - now))):
                return

    def _placement(self, worker, result):
        device = result.get("device")
        # MiniLM and serial workers omit the device. Sample current placement
        # at most once per minute; never use this estimate for batch accounting.
        if device is None and time.monotonic() >= self.next_probe.get(worker, 0):
            self.next_probe[worker] = time.monotonic() + 60
            try:
                device = self._snapshot(detail=True)["workers"][worker]["device"]
            except (KeyError, TypeError):
                return
        if device in ("cpu", "gpu") and self.devices.get(worker) != device:
            print(f"[aimgr] {worker}: running on {device.upper()}", flush=True)
            self.devices[worker] = device

    def _post(self, name, body, mime):
        return self.request(name, body, mime, expected=MODELS[name])

    def request(
        self, name, body=None, mime="application/json", *, expected=None, headers=None
    ):
        worker, _, operation = name.partition("/")
        path = ROUTES[worker]
        if operation:
            if operation != "batch" or worker not in ("clip", "face", "paddle", "ocr"):
                raise ValueError("Unsupported frame operation")
            path += "/batch"
        elif worker == "face":
            path += "?embeddings=1"
        bulk = self.profile == "bulk" and name != "release"
        deadline = time.monotonic() + BULK_WAIT_SECONDS
        attempt = deferred = 0
        while True:
            if bulk and self.stop is not None and self.stop.is_set():
                raise CoherenceError("Indexing interrupted")
            try:
                self.http.request(
                    "GET" if body is None else "POST",
                    path,
                    body,
                    {
                        "Content-Type": mime,
                        "X-Aimgr-Client": "iris",
                        **(
                            {"X-Aimgr-Vectors": "f32-v1"}
                            if name in {"clip/batch", "minilm"}
                            else {}
                        ),
                        "X-Aimgr-Profile": self.profile,
                        **(headers or {}),
                    },
                )
                if bulk and worker in MODELS:
                    self._watch(worker)
                with self.http.getresponse() as reply:
                    data = reply.read(MAX_RESPONSE + 1)
                    if len(data) > MAX_RESPONSE:
                        raise CoherenceError("Oversized aimgr response")
                    if reply.status == 410:
                        raise Expired("Frame lease expired")
                    if reply.status == 404 and name == "capabilities":
                        return None
                    if reply.status in (429, 502, 503, 504):
                        delay = (
                            admission_delay(
                                reply.status,
                                data,
                                reply.getheader("Retry-After"),
                                deferred,
                            )
                            if bulk
                            else None
                        )
                        if delay is not None:
                            if time.monotonic() + delay >= deadline:
                                raise CoherenceError(
                                    f"aimgr {name} queue wait limit reached; resume with the same command"
                                )
                            deferred += 1
                            reason = (
                                "queue full"
                                if reply.status == 429
                                else "queue timed out"
                            )
                            print(
                                f"[aimgr] {worker}: {reason}; retry {deferred} in {delay}s",
                                flush=True,
                            )
                            if self.stop is None:
                                time.sleep(delay)
                            else:
                                self.stop.wait(delay)
                            continue
                        raise ConnectionError(f"HTTP {reply.status}")
                    if reply.status != 200:
                        raise CoherenceError(f"aimgr {name}: HTTP {reply.status}")
                try:
                    if data.startswith(b"F32V1\n") and name in {"clip/batch", "minilm"}:
                        import struct

                        _, meta, raw = data.split(b"\n", 2)
                        result = json.loads(meta)
                        dim = 384 if name == "minilm" else 1024
                        if (
                            not isinstance(result, dict)
                            or len(raw) % (4 * dim)
                            or result.get("matrix") != [len(raw) // (4 * dim), dim]
                        ):
                            raise ValueError
                        rows = [
                            list(row) for row in struct.iter_unpack(f"<{dim}f", raw)
                        ]
                        if name == "minilm":
                            result["embeddings"] = rows
                        else:
                            items = result.get("items")
                            if not isinstance(items, list) or not all(
                                isinstance(x, dict) for x in items
                            ):
                                raise ValueError
                            for item, vector_row in zip(
                                (x for x in items if "error" not in x),
                                rows,
                                strict=True,
                            ):
                                item["embedding"] = vector_row
                    else:
                        result = json.loads(data)
                except (ValueError, RecursionError):
                    raise CoherenceError(f"Malformed {name} response") from None
                if not isinstance(result, dict) or (
                    expected and result.get("model") != expected
                ):
                    raise CoherenceError(f"Unexpected aimgr {name} model")
                if bulk and worker in MODELS:
                    self._placement(worker, result)
                return result
            except (OSError, http.client.HTTPException) as exc:
                self.close()
                if attempt == 2:
                    raise CoherenceError(
                        f"aimgr {name} unavailable; retry the same command"
                    ) from exc
                time.sleep(2**attempt)
                attempt += 1

    def image(self, name, rgb: Image.Image, *, face_details=False):
        with io.BytesIO() as buf:
            rgb.save(buf, "PNG", compress_level=1)
            data = buf.getvalue()
        if len(data) >= 16 * 1024**2:
            raise CoherenceError("Encoded image exceeds aimgr limit")
        result = self._post(name, data, "image/png")
        return self.parse_image(name, result, rgb, face_details)

    @staticmethod
    def parse_image(name, result, rgb=None, face_details=False):
        if name == "clip":
            if result.get("preprocessing") != "siglip2-384-squash-v1":
                raise CoherenceError(
                    "Incompatible SigLIP2 preprocessing; update the aimgr worker"
                )
            return vector(result.get("embedding"), CLIP_DIM)
        if name == "paddle":
            detected = result.get("text_detected")
            if type(detected) is not bool:
                raise CoherenceError("Missing Paddle detection result")
            return detected
        if name == "ocr":
            lines = result.get("lines")
            if not isinstance(lines, list):
                raise CoherenceError("Missing EasyOCR output")
            text = {}
            for line in lines:
                if not isinstance(line, dict) or not isinstance(line.get("text"), str):
                    raise CoherenceError("Malformed OCR line")
                value = line["text"].strip()
                if value:
                    text.setdefault(value.lower(), value)
            return "\n".join(text.values())
        faces = result.get("faces")
        if not isinstance(faces, list):
            raise CoherenceError("Missing face output")
        output = []
        for face in faces:
            if (
                not isinstance(face, dict)
                or type(face.get("confidence")) not in (int, float)
                or not 0 <= face["confidence"] <= 1
            ):
                raise CoherenceError("Malformed face result")
            embedding = vector(face.get("embedding"), 512)
            if not face_details:
                output.append((face["confidence"], embedding))
                continue
            box = face.get("xywh")
            if (
                not isinstance(box, list)
                or len(box) != 4
                or not all(type(v) in (int, float) and math.isfinite(v) for v in box)
            ):
                raise CoherenceError("Malformed face bounding box")
            x, y, w, h = box
            if (
                min(x, y) < 0
                or min(w, h) <= 0
                or x + w > rgb.width + 0.01
                or y + h > rgb.height + 0.01
            ):
                raise CoherenceError("Face bounding box outside image")
            output.append((embedding, [x, y, x + w, y + h]))
        return output

    def upload(self, packet):
        reply = self.request("frames", packet, "application/octet-stream")
        if reply.get("sha256") != hashlib.sha256(packet).hexdigest() or not isinstance(
            reply.get("lease"), str
        ):
            raise CoherenceError("Corrupt frame upload")
        return reply["lease"]

    def batch(self, name, lease, indices, **options):
        if not indices:
            return {}
        body = json.dumps(dict(options, lease=lease, indices=indices)).encode()
        result = self.request(name + "/batch", body, expected=MODELS[name])
        rows = result.get("items")
        if (
            not isinstance(rows, list)
            or len(rows) != len(indices)
            or not all(
                isinstance(row, dict) and type(row.get("index")) is int for row in rows
            )
            or {row["index"] for row in rows} != set(indices)
        ):
            raise CoherenceError("Missing or duplicate batch outputs")
        self.last_device = result.get("device", "unknown")
        self.batch_metrics = {
            key: result.get(key)
            for key in (
                "batch_widths",
                "elapsed_ms",
                "decode_ms",
                "precision",
                "device",
                "oom_reductions",
            )
        }
        reductions = result.get("oom_reductions", 0)
        if reductions > self.reductions.get(name, 0):
            print(
                f"[aimgr] {name} recovered from memory pressure; batch cap "
                f"{result.get('batch_cap', 'unknown')} ({reductions} reductions)",
                flush=True,
            )
        self.reductions[name] = reductions
        return {row["index"]: row for row in rows}

    def embed(self, texts, batch_size=128):
        if batch_size < 1:
            raise ValueError("Text batch size must be positive")
        vectors = []
        start = 0
        while start < len(texts):
            count = min(128, batch_size, len(texts) - start)
            while True:
                batch = texts[start : start + count]
                body = json.dumps({"texts": batch}, ensure_ascii=False).encode()
                if len(body) <= 2 * 1024**2:
                    break
                if count == 1:
                    raise CoherenceError("OCR text exceeds MiniLM request limit")
                count //= 2
            result = self._post("minilm", body, "application/json")
            values = result.get("embeddings")
            if not isinstance(values, list) or len(values) != len(batch):
                raise CoherenceError("Incomplete MiniLM batch")
            vectors.extend(vector(row, 384) for row in values)
            start += count
        return vectors

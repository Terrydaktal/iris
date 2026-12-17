from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import torch

import acceleration
import main
import managed_pipeline


@pytest.fixture
def movie(tmp_path):
    import av

    path = tmp_path / "test.mp4"
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=24)
        stream.codec_context.width, stream.codec_context.height = 320, 240
        stream.codec_context.pix_fmt = "yuv420p"
        for i in range(72):
            image = np.full(
                (240, 320, 3), [0, 0, 220] if i < 36 else [200, 20, 0], np.uint8
            )
            cv2.putText(
                image, str(i), (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2
            )
            container.mux(
                stream.encode(av.VideoFrame.from_ndarray(image, format="bgr24"))
            )
        container.mux(stream.encode())
    return path


def config(device):
    return SimpleNamespace(
        accelerator=device, scene_threshold=27, scene_min_scene_len=8
    )


def test_decode_retry_and_cleanup(movie, monkeypatch):
    def unavailable(*args):
        raise RuntimeError("decoder busy")

    monkeypatch.setattr(acceleration, "nvdec", unavailable)
    assert main.detect_scene_timestamps(movie, config("cuda")) == [0.75, 2.25]
    assert main.compute_video_hash_hex(
        movie, cfg=config("cuda")
    ) == main.compute_video_hash_hex(movie)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip, reason="requires NVIDIA"
)
def test_hardware_video(movie, tmp_path, monkeypatch):
    def check(message):
        assert "retrying" not in message, message

    monkeypatch.setattr(acceleration, "report", check)
    cpu, gpu = config("cpu"), config("cuda")
    assert main.compute_video_hash_hex(movie, cfg=gpu) == main.compute_video_hash_hex(
        movie, cfg=cpu
    )
    assert main.detect_scene_timestamps(movie, gpu) == main.detect_scene_timestamps(
        movie, cpu
    )
    refs = main.extract_stills_for_video(movie, gpu, tmp_path / "gpu")
    expected = main.extract_stills_for_video(movie, cpu, tmp_path / "cpu")
    assert [f.timestamp_sec for f in refs] == [0.75, 2.25]
    for a, b in zip(refs, expected, strict=True):
        assert a.image_path.read_bytes() == b.image_path.read_bytes()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_exact_hash_search():
    index = acceleration.HashSearch(main.HammingBkTree)
    cpu = main.HammingBkTree()
    rng = np.random.default_rng(732)
    hashes = [0, 0, 2**64 - 1, 1, 1, 8] + rng.bit_generator.random_raw(80).tolist()
    for i, value in enumerate(hashes):
        index.add(value, str(i))
        cpu.add(value, str(i))
    for limit in (0, 3, 32, 64):
        assert list(index.search(hashes, limit)) == list(cpu.search(hashes, limit))
    assert "CUDA cross-media hash matching active" in acceleration._messages


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_phash_parity():
    rng = np.random.default_rng(32)
    tiles = list(rng.integers(0, 256, size=(800, 32, 32), dtype=np.uint8))
    tiles.extend(
        [
            np.zeros((32, 32), dtype=np.uint8),
            np.full((32, 32), 255, dtype=np.uint8),
            np.tile(np.arange(32, dtype=np.uint8), (32, 1)),
        ]
    )
    cpu = Mock(side_effect=main.thumbnail_bits)
    assert acceleration._phashes_cuda(tiles, cpu) == list(
        map(main.thumbnail_bits, tiles)
    )
    assert 3 <= cpu.call_count < len(tiles)


def test_hash_batch_does_not_shift_results_on_decode_failure():
    def prepare(i):
        if i == 2:
            raise ValueError("corrupt")
        return i

    with ThreadPoolExecutor(2) as pool:
        results = list(
            acceleration.phash_batches(pool, enumerate(range(4)), prepare, int, False)
        )
    assert sorted((key, value) for key, value, exc in results if exc is None) == [
        (i, f"{i:016x}") for i in (0, 1, 3)
    ]
    assert [key for key, _, exc in results if isinstance(exc, ValueError)] == [2]


def test_match_fallback_after_partial_batch(monkeypatch):
    index = acceleration.HashSearch(main.HammingBkTree)
    index.add(42, "file")

    def fail(*_):
        yield [("file", 0)]
        raise RuntimeError("out of memory")

    monkeypatch.setattr(
        acceleration, "_signs", lambda values: torch.ones((len(values), 1))
    )
    monkeypatch.setattr(index, "_matches", fail)
    assert list(index.search([42, 15, 42], 0)) == [[("file", 0)], [], [("file", 0)]]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_sift_parity():
    rng = np.random.default_rng(84)
    a = rng.integers(0, 150, (450, 128)).astype(np.float32)
    b = rng.integers(0, 150, (520, 128)).astype(np.float32)
    b[:90] = a[:90] + 1
    b[90] = b[0]  # ambiguous duplicate descriptor
    expected = acceleration.sift_matches(
        SimpleNamespace(accelerator="cpu", sift_min_ratio=0.78), a, b
    )
    actual = acceleration._sift_cuda(a, b, 0.78)
    assert len(actual) == 89
    assert [(m.queryIdx, m.trainIdx, m.distance) for m in expected] == [
        (m.queryIdx, m.trainIdx, m.distance) for m in actual
    ]


def test_only_verified_complete_videos_skip_missing_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "sys.argv", ["embedimages", str(tmp_path), "--db-dir", str(tmp_path)]
    )
    cfg = main.parse_args()
    path = tmp_path / "test.mp4"
    name = main.scoped_file_name(cfg, path)
    journal = SimpleNamespace(keys={name: "hash"}, untracked=set(), changed=set())
    record = {
        "is_video": True,
        "video_frame_phashes": [{"timestamp_sec": 0.5, "phash_hex": "1" * 16}],
        "clip_groups": [{"timestamp_sec": 0.5, "clip_embedding": [1]}],
        "face_groups": [{"timestamp_sec": 0.5, "face_embeddings": []}],
        "ocr_groups": [{"timestamp_sec": 0.5, "text_detected": False, "text": ""}],
    }
    extract = Mock(return_value=[])
    monkeypatch.setattr(main, "extract_stills_for_video", extract)

    def run():
        extract.reset_mock()
        main.extract_video_stills(cfg, [path], {name: record}, journal)
        return extract.called

    assert not run()
    for names in (journal.untracked, journal.changed):
        names.add(name)
        assert run()
        names.clear()
    cfg.rerun_stages.add("3c")
    assert run()
    cfg.rerun_stages.clear()
    record["ocr_groups"][0].update(text_detected=True, text=None)
    assert run()
    record["ocr_groups"][0].update(text="example", timestamp_sec=0.7)
    assert run()


def test_managed_local_paddle(monkeypatch, tmp_path):
    cfg = SimpleNamespace(
        paddle_device="gpu:0",
        paddle_python="worker",
        paddle_det_model="test",
        paddle_ocr_max_side=640,
        region_ocr=False,
        inference_profile="interactive",
        face_det_threshold=0.5,
        easyocr_max_side=640,
    )
    api = Mock()
    api.PaddleTextDetector.return_value.has_text.return_value = False
    client = main.remote.Coherence()
    monkeypatch.setattr(
        client, "batch", Mock(side_effect=AssertionError("unexpected remote inference"))
    )
    monkeypatch.setattr(client, "request", Mock())
    packet = [("key", {"paddle", "ocr"}, False, tmp_path / "image.png", b"image")]
    saved = {}
    stats = Counter()
    with (
        closing(managed_pipeline.LocalPaddle(api, cfg)) as paddle,
        ThreadPoolExecutor(1) as pool,
    ):
        managed_pipeline.process_packet(
            api,
            cfg,
            packet,
            (client, paddle),
            pool,
            stats,
            lambda k, v: saved.update({k: v}),
            "lease",
        )
    assert saved["paddle"] == {"key": False}
    assert stats["paddle_gpu"] == 1
    api.PaddleTextDetector.return_value.close.assert_called_once()

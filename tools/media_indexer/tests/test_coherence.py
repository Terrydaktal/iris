"""Synthetic local and Coherence pipeline checks. No network, models or archive."""

import json
import sys
from unittest.mock import MagicMock, Mock, patch

import lancedb
import pytest
from PIL import Image

import coherence_client as remote
import main


def config(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["embedimages", ".", *args])
    return main.parse_args()


def test_selection(monkeypatch):
    assert config(monkeypatch).inference_profile == "interactive"
    for flag in ("--inference-profile", "--vision-profile"):
        assert config(monkeypatch, flag, "bulk").inference_profile == "bulk"
    assert config(monkeypatch).backend == "aimgr"
    assert config(monkeypatch, "--backend", "local").backend == "local"
    local = config(monkeypatch, "--backend", "coherence")
    assert local.host == "localhost"
    assert type(main.CoherenceWorker(local).http) is remote.http.client.HTTPConnection
    via_ssh = config(monkeypatch, "--backend", "coherence", "--host", "ai")
    assert isinstance(main.CoherenceWorker(via_ssh).http, remote._Tunnel)
    for options in [
        ["--backend", "local", "--host", "ai"],
        ["--backend", "coherence", "--host=-oProxyCommand=anything"],
        ["--backend", "coherence", "--coherence-port", "0"],
        ["--backend", "coherence", "--easyocr-langs", "fr"],
        ["--backend", "coherence", "--clip-model", "other"],
    ]:
        with pytest.raises(SystemExit):
            config(monkeypatch, *options)


def test_bad_outputs_are_not_negative_detections(monkeypatch):
    client = remote.Coherence()
    image = Image.new("RGB", (4, 4))
    for name, result in (
        ("paddle", {"text_detected": "false"}),
        ("clip", {"embedding": [1.0] + [0] * 1023}),  # old crop-only worker
        ("clip", {"embedding": [1], "preprocessing": "siglip2-384-squash-v1"}),
        (
            "clip",
            {
                "embedding": [float("nan")] * 1024,
                "preprocessing": "siglip2-384-squash-v1",
            },
        ),
        ("ocr", {"lines": [{}]}),
        ("face", {"faces": [{"confidence": 0.99}]}),
        ("face", {"faces": [{"embedding": [0] * 512, "confidence": 0.99}]}),
    ):
        monkeypatch.setattr(client, "_post", Mock(return_value=result))
        with pytest.raises(remote.CoherenceError):
            client.image(name, image)
    monkeypatch.setattr(client, "_post", lambda *args: {"embeddings": []})
    with pytest.raises(remote.CoherenceError):
        client.embed(["text"])


def test_transport_retries_and_rejects_wrong_model(monkeypatch):
    client = remote.Coherence()
    connection = Mock()
    client.http = connection
    connection.request.side_effect = [TimeoutError(), None]
    response = connection.getresponse.return_value.__enter__ = Mock()
    response.return_value.status = 200
    response.return_value.read.return_value = b'{"model":"other"}'
    connection.getresponse.return_value.__exit__ = Mock(return_value=False)
    monkeypatch.setattr(remote.time, "sleep", lambda _: None)
    with pytest.raises(remote.CoherenceError, match="model"):
        client.image("clip", Image.new("RGB", (4, 4)))
    assert connection.request.call_count == 2
    connection.close.assert_called_once()


def response(status, data, retry_after=None):
    reply = MagicMock(status=status)
    reply.__enter__.return_value = reply
    reply.read.return_value = json.dumps(data).encode()
    reply.getheader.return_value = retry_after
    return reply


def test_iris_manager_requests():
    client = remote.Coherence()
    conn = Mock()
    client._connection = Mock(return_value=conn)
    conn.getresponse.return_value = response(200, {"workers": {}})
    for detail, path in [(False, "/v1/manager/telemetry"), (True, "/v1/manager/workers")]:
        assert client._snapshot(detail=detail) == {"workers": {}}
        conn.request.assert_called_with("GET", path)


def test_iris_workload_requests():
    client = remote.Coherence()
    client.http = Mock()
    client.http.getresponse.return_value = response(200, {})
    client.request("capabilities")
    assert client.http.request.call_args.args[:2] == ("GET", "/v1/images/capabilities")
    for name, path in {
        "frames": "/v1/images/upload",
        "release": "/v1/images/release",
        "face": "/v1/images/face/detect?embeddings=1",
        "face/batch": "/v1/images/face/detect/batch",
        "clip": "/v1/images/clip/embed",
        "clip/batch": "/v1/images/clip/embed/batch",
        "paddle": "/v1/images/ocr/detect",
        "paddle/batch": "/v1/images/ocr/detect/batch",
        "ocr": "/v1/images/ocr/recognize",
        "ocr/batch": "/v1/images/ocr/recognize/batch",
        "minilm": "/v1/text/embed",
    }.items():
        client.request(name, b"payload")
        assert client.http.request.call_args.args[:3] == ("POST", path, b"payload")
    with pytest.raises(ValueError):
        client.request("minilm/batch", b"payload")


QUEUE = {
    "error": {
        "type": "aimgr_error",
        "message": "minilm queue timed out. Waiting for chat to finish",
    }
}


def test_bulk_backpressure_and_minilm_placement(monkeypatch, capsys):
    client = main.CoherenceWorker(config(monkeypatch, "--inference-profile", "bulk"))
    client.http = Mock()
    client.http.getresponse.side_effect = [
        response(503, QUEUE),
        response(503, QUEUE),
        response(503, QUEUE),
        response(429, {}, "12"),
        response(200, {"model": remote.MINILM, "embeddings": [[1.0] + [0.0] * 383]}),
    ]
    client._snapshot = Mock(
        return_value={"workers": {"minilm": {"device": "cpu"}}}
    )
    delays = []
    monkeypatch.setattr(remote.time, "sleep", delays.append)
    assert len(client.embed(["test"])) == 1
    assert delays == [1, 2, 4, 12]
    for call in client.http.request.call_args_list:
        assert call.args[3]["X-Aimgr-Profile"] == "bulk"
        assert call.args[3]["X-Aimgr-Client"] == "iris"
    assert "minilm: running on CPU" in capsys.readouterr().out


@pytest.mark.parametrize(
    "profile, failure",
    [
        ("interactive", QUEUE),
        ("bulk", {"error": {"type": "aimgr_error", "message": "clip failed to start"}}),
        ("bulk", "worker error"),
    ],
)
def test_no_long_retry_for_other_errors(monkeypatch, profile, failure):
    client = remote.Coherence(profile=profile)
    client.http = Mock()
    client.http.getresponse.return_value = response(503, failure)
    monkeypatch.setattr(remote.time, "sleep", lambda _: None)
    with pytest.raises(remote.CoherenceError, match="unavailable"):
        client.request("clip/batch", b"{}")
    assert client.http.request.call_count == 3


def test_queue_wait_bound_and_cancel(monkeypatch):
    from threading import Event

    client = remote.Coherence(profile="bulk")
    client.http = Mock()
    client.http.getresponse.return_value = response(429, {}, "3600")
    with pytest.raises(remote.CoherenceError, match="queue wait limit"):
        client.request("frames", b"x")
    client.stop = Event()
    client.stop.set()
    with pytest.raises(remote.CoherenceError, match="interrupted"):
        client.request("frames", b"x")
    assert client.http.request.call_count == 1


def test_slow_bulk_telemetry_and_device_changes(monkeypatch, capsys):
    import socket

    client = remote.Coherence(profile="bulk")
    timeline = iter([0, 0, 10, 40])
    reader, writer = socket.socketpair()
    with reader, writer, monkeypatch.context() as patcher:
        client.http.sock = reader
        poller = Mock()
        poller.poll.side_effect = [[], [], [1]]
        patcher.setattr(remote.select, "poll", lambda: poller)
        patcher.setattr(remote.time, "monotonic", lambda: next(timeline))
        probe = Mock()
        probe.getresponse.side_effect = [
            response(
                200,
                {
                    "workers": {
                        "clip": {
                            "waiting_for": "Waiting for chat to finish",
                            "clients": {"iris": {"active": 0, "queued": 1}},
                        }
                    }
                },
            ),
            TimeoutError(),
        ]
        client._connection = Mock(return_value=probe)
        client._watch("clip")
    assert probe.request.call_count == 2
    client.http = Mock()
    result = {
        "model": remote.CLIP,
        "items": [{"index": 0}],
        "device": "gpu",
        "oom_reductions": 1,
        "batch_cap": 4,
    }
    client.http.getresponse.side_effect = [
        response(200, result),
        response(200, result),
        response(200, dict(result, device="cpu", oom_reductions=0)),
    ]
    for _ in range(3):
        client.batch("clip", "lease", [0])
    output = capsys.readouterr().out
    assert (
        "waiting for interactive chat (Qwen)" in output
        and "awaiting response" in output
    )
    assert output.count("running on GPU") == output.count("running on CPU") == 1
    assert output.count("batch cap 4") == 1


def test_full_pipeline_and_interrupted_resume(monkeypatch, tmp_path):
    images = tmp_path / "photos"
    images.mkdir()
    Image.new("RGB", (512, 384), "white").save(images / "a.png")
    database = tmp_path / "db"
    args = [
        "embedimages",
        str(images),
        "--db-dir",
        str(database),
        "--collection-id",
        "synthetic",
        "--backend",
        "coherence",
        "--host",
        "ai",
        "--hash-workers",
        "1",
    ]
    monkeypatch.setattr(sys, "argv", args)
    calls = []
    fail = True

    def infer(self, name, body, mime):
        calls.append(name)
        if name == "minilm":
            assert json.loads(body) == {"texts": ["Beacon"]}
            if fail:
                raise remote.CoherenceError("dropped connection")
            return {"embeddings": [[1.0] + [0.0] * 383]}
        assert body.startswith(b"\x89PNG")
        assert mime == "image/png"
        return {
            "clip": {
                "embedding": [1.0] + [0.0] * 1023,
                "preprocessing": "siglip2-384-squash-v1",
            },
            "face": {"faces": [{"confidence": 0.91, "embedding": [1.0] + [0.0] * 511}]},
            "paddle": {"text_detected": True},
            "ocr": {"lines": [{"text": "Beacon"}, {"text": "beacon"}]},
        }[name]

    monkeypatch.setattr(remote.Coherence, "_post", infer)
    with pytest.raises(remote.CoherenceError, match="dropped"):
        main.main()
    assert calls == ["clip", "face", "paddle", "ocr", "minilm"]
    assert main.pending_ann(main.parse_args(), "ocr")
    fail = False
    calls.clear()
    main.main()
    assert calls == ["minilm"]
    assert not main.pending_ann(main.parse_args(), "ocr")
    db = lancedb.connect(str(database))
    for kind, dim in (("face", 512), ("ocr", 384), ("clip", 1024)):
        table = db.open_table(main.ann_table_name("media_index", kind))
        assert main.get_fixed_vector_dim(table.schema) == dim
        assert table.count_rows() == 1
    calls.clear()
    main.main()
    assert not calls
    monkeypatch.setattr(sys, "argv", args[:6])
    with patch.object(
        main, "ClipEmbedder", side_effect=AssertionError("unexpected CLIP")
    ):
        main.main()
    assert not calls


def test_interactive_embeddings_share_aimgr_and_undo_rotation(monkeypatch, tmp_path):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    import on_demand_embeddings as interactive

    path = tmp_path / "example.png"
    Image.new("RGB", (100, 50)).save(path)
    models = interactive.EmbeddingModels()
    calls = []

    def fake(name, body, mime):
        calls.append(name)
        if name == "clip":
            return {
                "preprocessing": "siglip2-384-squash-v1",
                "embedding": [1.0] + [0.0] * 1023,
            }
        face = {
            "confidence": 0.95,
            "xywh": [5, 10, 20, 50],
            "embedding": [1.0] + [0.0] * 511,
        }
        return {"faces": [] if len(calls) == 2 else [face]}

    monkeypatch.setattr(models.managed, "_post", fake)
    result = models.request({"image": str(path), "clip": True, "face_details": True})
    assert calls == ["clip", "face", "face"]
    assert result["face_details"][0]["bbox"] == pytest.approx([0.1, 0.5, 0.6, 0.9])
    assert len(result["clip_embedding"]) == 1024
    assert len(result["face_embeddings"][0]) == 512
    assert models.face is models.clip is None


def test_managed_face_rerun_preserves_row_on_busy_gateway(monkeypatch, tmp_path):
    from tools import rerun_face_for_file as rerun

    path = tmp_path / "sample.png"
    Image.new("RGB", (64, 64)).save(path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rerun_face_for_file",
            "--db-dir",
            str(tmp_path),
            "--file-name",
            "images/sample.png",
            "--collection-root",
            f"images={tmp_path}",
        ],
    )
    assert rerun.parse_args().det_threshold == 0.5
    table = Mock()
    table.to_arrow.return_value.to_pylist.return_value = [
        {"file_name": "images/sample.png"}
    ]
    monkeypatch.setattr(
        rerun.lancedb, "connect", Mock(return_value=Mock(open_table=lambda _: table))
    )
    monkeypatch.setattr(
        rerun,
        "managed_face_embeddings",
        Mock(side_effect=remote.CoherenceError("busy")),
    )
    with pytest.raises(remote.CoherenceError):
        rerun.main()
    table.merge_insert.assert_not_called()
    table.delete.assert_not_called()


def test_binary_embedding_framing_and_shape_checks():
    import struct

    client = remote.Coherence()
    client.http = MagicMock()
    reply = client.http.getresponse.return_value.__enter__.return_value
    reply.status = 200
    meta = {"model": remote.MINILM, "matrix": [1, 384]}
    frame = b"F32V1\n" + json.dumps(meta).encode() + b"\n" + struct.pack("<384f", 1, *([0] * 383))
    reply.read.return_value = frame
    assert client.embed(["test"])[0][0] == 1
    for malformed in (frame[:-1], frame + b"x", frame.replace(b"384", b"383")):
        reply.read.return_value = malformed
        with pytest.raises(remote.CoherenceError):
            client.embed(["test"])

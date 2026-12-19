"""Bounded image preparation and shared-frame inference for the aimgr v1 protocol."""

from __future__ import annotations

import io
import json
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from itertools import islice
from threading import Event, Lock

import coherence_client as remote
from index_journal import signature


def capabilities(cfg):
    with closing(
        remote.Coherence(cfg.host, cfg.coherence_port, profile=cfg.inference_profile)
    ) as client:
        caps = client.request("capabilities")
    if caps is None:
        return None
    if (
        caps.get("protocol") != 1
        or caps.get("revision", remote.REVISION) != remote.REVISION
        or caps.get("preprocessing") != "siglip2-384-squash-v1"
        or any(caps["models"].get(n) != v for n, v in remote.MODELS.items())
    ):
        raise remote.CoherenceError("Incompatible aimgr inference profile")
    return caps


def prepared(api, cfg, job):
    key, frame, need = job
    try:
        image = api.read_image_bgr(frame.image_path)
        h, w = image.shape[:2]
        small = min(w, h)
        skip = small < cfg.face_min_side or (
            small < cfg.face_skip_aspect_min_side
            and max(w, h) / small >= cfg.face_skip_aspect_ratio
        )
        side = max(2048, cfg.paddle_ocr_max_side, cfg.easyocr_max_side)
        image = api.resize_frame_max_side(image, side)
        buf = io.BytesIO()
        api.bgr_to_pil(image).save(buf, "PNG", compress_level=1)
        return key, need, skip, frame.image_path, buf.getvalue()
    except (OSError, ValueError, RuntimeError, api.cv2.error) as e:
        print(f"[aimgr] frame preparation failed: {type(e).__name__}")
        return key, need, False, frame.image_path, None


def packets(api, cfg, caps, jobs, failures):
    count = min(
        cfg.clip_batch_size,
        caps["max_frames"],
        32 if cfg.inference_profile == "bulk" else 4,
    )
    limit = min(caps["max_bytes"], 16 * 1024**2 - 65536) - 1024
    with ThreadPoolExecutor(max_workers=cfg.prefetch) as pool:
        futures = deque()
        jobs = iter(jobs)

        def fill():
            for job in islice(jobs, cfg.prefetch - len(futures)):
                futures.append(pool.submit(prepared, api, cfg, job))

        fill()
        group, size = [], 0
        while futures:
            entry = futures.popleft().result()
            fill()
            encoded = entry[-1]
            if not encoded or len(encoded) > limit:
                failures.add(entry[0])
                continue
            if group and (len(group) == count or size + len(encoded) > limit):
                yield group
                group, size = [], 0
            group.append(entry)
            size += len(encoded)
        if group:
            yield group


def upload(client, group, stats):
    payload = (
        json.dumps([len(row[-1]) for row in group]).encode()
        + b"\n"
        + b"".join(row[-1] for row in group)
    )
    token = client.upload(payload)
    stats["uploaded"] += len(payload)
    stats["packets"] += 1
    return token


class LocalPaddle:
    """One isolated worker, created only when a frame still needs detection."""

    def __init__(self, api, cfg):
        self.api = api
        self.cfg = cfg
        self.worker = None
        self.last_device = "gpu" if cfg.paddle_device.startswith("gpu") else "cpu"

    def detect(self, group, indices):
        if self.worker is None:
            self.worker = self.api.PaddleTextDetector(
                self.cfg.paddle_python,
                self.cfg.paddle_det_model,
                self.cfg.paddle_device,
            )
            print(f"[paddle] local worker on {self.cfg.paddle_device}", flush=True)
        return {
            i: {
                "text_detected": self.worker.has_text(
                    group[i][3], self.cfg.paddle_ocr_max_side
                )
            }
            for i in indices
        }

    def close(self):
        if self.worker is not None:
            self.worker.close()


def ocr_regions(cfg, row):
    """Map verified Paddle boxes onto the same leased frame at EasyOCR size."""
    boxes = row.get("regions")
    if not isinstance(boxes, list) or not 0 < len(boxes) < 256:
        return None
    if cfg.region_ocr and cfg.paddle_ocr_max_side == cfg.easyocr_max_side:
        return boxes  # Explicit legacy opt-in, even with older workers.
    if cfg.inference_profile != "bulk" or row.get("regions_reliable") is not True:
        return None
    size = row.get("region_size")
    if (
        not isinstance(size, list)
        or len(size) != 2
        or not all(type(n) is int and 0 < n <= cfg.paddle_ocr_max_side for n in size)
        or cfg.easyocr_max_side > cfg.paddle_ocr_max_side
    ):
        return None
    scale = min(1, cfg.easyocr_max_side / max(size))
    target = [max(1, round(n * scale)) for n in size]
    mapped = []
    for box in boxes:
        if not isinstance(box, list) or len(box) != 4:
            return None
        corners = []
        for point in box:
            if (
                not isinstance(point, list)
                or len(point) != 2
                or not all(
                    type(v) in (int, float) and 0 <= v <= n for v, n in zip(point, size)
                )
            ):
                return None
            corners.append([round(v * m / n) for v, m, n in zip(point, target, size)])
        if any(max(axis) - min(axis) < 10 for axis in zip(*corners)):
            return None
        mapped.append(corners)
    return sorted(mapped, key=lambda box: (box[0][1], box[0][0]))


def process_packet(api, cfg, group, clients, parallel, stats, save, token):
    client, paddle = clients
    lease_lock = Lock()
    renewals = 0
    size = len(group)
    todo = {
        n: [i for i, row in enumerate(group) if n in row[1]]
        for n in ("clip", "face", "paddle", "ocr")
    }

    def submit(name, indices, conn, **opts):
        nonlocal token, renewals
        if not indices:
            return {}
        before = time.monotonic()
        while True:
            if isinstance(conn, LocalPaddle):
                result = conn.detect(group, indices)
                break
            with lease_lock:
                current = token
            try:
                result = conn.batch(
                    name,
                    current,
                    indices,
                    size=size,
                    tune=cfg.inference_profile == "bulk",
                    **opts,
                )
                break
            except remote.Expired:
                # Paddle can race CLIP on the same expired lease. Replace it once,
                # keeping the original indices and all completed stage outputs.
                with lease_lock:
                    if current != token:
                        continue
                    if renewals >= 3:
                        raise remote.CoherenceError(
                            "Repeated frame lease expiry; resume with the same command"
                        )
                    token = upload(conn, group, stats)
                    renewals += 1
                    stats["lease_renewals"] += 1
                    print(f"[aimgr] renewed expired frame lease for {name}", flush=True)
        stats[name + "_" + conn.last_device] += len(indices)
        stats[name + "_ms"] += round((time.monotonic() - before) * 1000)
        stats[name] += len(indices)
        return result

    def store(name, values):
        save(name, {group[i][0]: v for i, v in values.items()})

    def detect():
        detected = submit(
            "paddle", todo["paddle"], paddle, side=cfg.paddle_ocr_max_side
        )
        positive = {
            i: client.parse_image("paddle", row)
            for i, row in detected.items()
            if "error" not in row
        }
        store("paddle", positive)
        return detected, positive

    detection = parallel.submit(detect)
    try:
        clip = submit(
            "clip",
            todo["clip"],
            client,
            **(
                {"next_worker": "face"}
                if todo["face"] and cfg.inference_profile == "bulk"
                else {}
            ),
            precision="auto"
            if cfg.inference_profile == "bulk" and client.auto
            else "fp32",
        )
        store(
            "clip",
            {
                i: client.parse_image("clip", row)
                for i, row in clip.items()
                if "error" not in row
            },
        )
        faces = submit(
            "face",
            [i for i in todo["face"] if not group[i][2]],
            client,
            threshold=cfg.face_det_threshold,
            **(
                {"next_worker": "ocr"}
                if todo["ocr"]
                and cfg.inference_profile == "bulk"
                and detection.done()
                and any(detection.result()[1].values())
                else {}
            ),
        )
        results = {i: [] for i in todo["face"] if group[i][2]}
        for i, row in faces.items():
            if "error" in row:
                continue
            vectors = [
                v
                for conf, v in client.parse_image("face", row)
                if conf >= cfg.face_det_threshold
            ]
            if any(f.get("rotated") for f in row["faces"]):
                vectors = api.FaceEmbedder._dedupe_embeddings(
                    [], vectors, cfg.face_dedupe_cosine
                )
            results[i] = vectors
        store("face", results)

        detected, positive = detection.result()
        selected = [i for i in todo["ocr"] if positive.get(i, i not in todo["paddle"])]
        regions = {}
        budget = 55000
        for i in selected:
            boxes = ocr_regions(cfg, detected.get(i, {}))
            if boxes:
                cost = len(json.dumps({str(i): boxes}))
                if cost <= budget:
                    regions[str(i)] = boxes
                    budget -= cost
        ocr = submit(
            "ocr", selected, client, side=cfg.easyocr_max_side, regions=regions
        )
        stats["regions_offered"] += len(regions)
        stats["regions_reused"] += sum(
            row.get("regions_reused") is True for row in ocr.values()
        )
        store(
            "ocr",
            {
                i: client.parse_image("ocr", row)
                for i, row in ocr.items()
                if "error" not in row
            },
        )
    except BaseException:
        if client.stop is not None:
            client.stop.set()
        raise
    finally:
        detection.exception()
        try:
            client.request("release", b"", headers={"X-Frame-Lease": token})
        except remote.CoherenceError:
            pass  # Manager also expires abandoned leases.


def needs(api, cfg, rec, item):
    if api.skip_processing_applies(rec):
        return set()
    stages = set()
    if not api.clip_stage_complete(rec, item):
        stages.add("clip")
    if not api.face_stage_complete(rec, item):
        stages.add("face")
    if not api.paddle_stage_complete(rec, item):
        stages.update(("paddle", "ocr"))
    elif api.easyocr_stage_needed(rec, item):
        stages.add("ocr")
    return stages


def groups(items):
    batch = []
    count = 0
    for item in items:
        if batch and (len(batch) >= 64 or count + len(item.frame_refs) > 128):
            yield batch
            batch = []
            count = 0
        count += len(item.frame_refs)
        batch.append(item)
    if batch:
        yield batch


def plan_work(api, cfg, records, items, journal):
    """Choose donors before scheduling work, independent of filename order."""
    donors = {}
    partial = {}
    pending = []
    for item in items:
        name = item.file_name
        rec = records[name]
        if api.skip_processing_applies(rec):
            continue
        key = (
            journal.keys[name],
            item.is_video,
            tuple(api.item_timestamps(item)),
            bool(rec.get("dedupe_match_file")),
        )
        missing = needs(api, cfg, rec, item)
        if not missing:
            donors[key] = name
        else:
            pending.append((item, key))
            for candidate in (name, *journal.aliases.get(name, ())):
                if key in donors:
                    break
                source = records.get(candidate)
                if (
                    source
                    and source["is_video"] == item.is_video
                    and (key[3] or not source.get("dedupe_match_file"))
                    and journal.keys.get(candidate, key[0]) == key[0]
                    and not api.skip_processing_applies(source)
                ):
                    absent = (
                        missing if candidate == name else needs(api, cfg, source, item)
                    )
                    if not absent:
                        donors[key] = candidate
                        break
                    for stage in ("clip", "face", "ocr", "paddle"):
                        if stage not in absent:
                            partial.setdefault(key, {}).setdefault(stage, source)

    work, slots, combined = {}, {}, {}
    for item, key in pending:
        name = item.file_name
        source = donors.setdefault(key, name)
        if source == name:
            work[name] = item
            if key in partial:
                # Keep the original row intact: persist() needs the original
                # missing stages to write borrowed results and queue ANN repairs.
                combined[name] = row = dict(records[name])
                wanted = needs(api, cfg, row, item)
                for stage, donor in partial[key].items():
                    if stage not in wanted:
                        continue
                    if stage == "paddle" and "ocr" in partial[key]:
                        continue
                    field = "ocr_groups" if stage == "paddle" else stage + "_groups"
                    row[field] = donor[field]
            continue
        slots.setdefault(source, []).append(item)
    return work, slots, combined


def run(api, cfg, table, records, items, journal, caps):
    # Only the main thread mutates Lance and SQLite. One packet may be executing
    # while the previous packet is checkpointed and CPU threads prepare the next.
    import queue

    stats = Counter()
    started = time.monotonic()
    work, slots, combined = plan_work(api, cfg, records, items, journal)
    visual_aliases = sum(bool(records[n].get("dedupe_match_file")) for n in work)
    print(
        f"[masters] {visual_aliases:,} unique visual variants queued for text only",
        flush=True,
    )
    errors = set()
    changed = set()
    stats["reused_paths"] = sum(map(len, slots.values()))
    reused = sum(len(v) for k, v in slots.items() if k not in work)
    print(
        f"[aimgr] {reused:,} paths reuse existing results; "
        f"{stats['reused_paths'] - reused:,} share pending results; "
        f"{len(work):,} unique items to complete",
        flush=True,
    )

    output = []
    cleanup = []

    def flush():
        if not output:
            return
        journal.db.commit()
        api.upsert_records_batch(table, records, output)
        journal.discard(cleanup)
        changed.update(rec["file_name"] for rec in output)
        output.clear()
        cleanup.clear()

    def persist(item, record):
        if signature(item.source_path.stat()) != journal.stamps[item.file_name]:
            raise RuntimeError("File changed during inference; rerun indexing")
        base = dict(records[item.file_name])
        missing = needs(api, cfg, base, item)
        for stage in ("clip", "face", "ocr"):
            if stage in missing:
                field = stage + "_groups"
                base[field] = record[field]
        base.update(processing_error=None, processing_error_stage=None)
        api.recompute_aggregate_fields(base)
        journal.mark(item.file_name, missing & {"clip", "face", "ocr"})
        output.append(base)
        if len(output) >= 1024:
            flush()

    for source, aliases in slots.items():
        if source not in work:
            for alias in aliases:
                persist(alias, records[source])
    flush()

    with (
        closing(remote.Coherence(cfg.host, cfg.coherence_port)) as client,
        closing(
            LocalPaddle(api, cfg)
            if getattr(cfg, "local_paddle", False)
            else remote.Coherence(cfg.host, cfg.coherence_port)
        ) as paddle,
        closing(remote.Coherence(cfg.host, cfg.coherence_port)) as uploader,
        ThreadPoolExecutor(max_workers=1) as uploads,
        ThreadPoolExecutor(max_workers=1) as parallel,
        ThreadPoolExecutor(max_workers=1) as network,
    ):
        client.profile = paddle.profile = uploader.profile = cfg.inference_profile
        client.auto = caps.get("clip_auto", False)
        for chunk in groups(work.values()):
            jobs = []
            data = {}
            targets = {}
            for item in chunk:
                name = item.file_name
                rec = combined.get(name, records[name])
                wanted = needs(api, cfg, rec, item)
                for i, frame in enumerate(item.frame_refs):
                    key = journal.task(item, frame)
                    saved = (
                        journal.saved(key) if frame.saved is None else dict(frame.saved)
                    )
                    needed = wanted - set(saved)
                    if "paddle" not in wanted and "ocr" in wanted:
                        old = rec["ocr_groups"][i]
                        if old["text"] is not None or not old["text_detected"]:
                            needed.discard("ocr")
                    if saved.get("paddle") is False:
                        needed.discard("ocr")
                    targets[name, i] = key
                    data[key] = saved
                    if needed:
                        jobs.append((key, frame, needed))
            events = queue.Queue(maxsize=4)
            stop = Event()
            client.stop = paddle.stop = uploader.stop = stop

            def save(stage, values, stop=stop, events=events):
                while not stop.is_set():
                    try:
                        events.put((stage, values), timeout=0.2)
                        return
                    except queue.Full:
                        pass

            def send(jobs=jobs, stop=stop, save=save):
                stream = packets(api, cfg, caps, jobs, errors)

                def ahead():
                    packet = next(stream, None)
                    return (packet, upload(uploader, packet, stats)) if packet else None

                future_packet = uploads.submit(ahead)
                try:
                    while not stop.is_set() and (pair := future_packet.result()):
                        packet, token = pair
                        future_packet = uploads.submit(ahead)
                        process_packet(
                            api,
                            cfg,
                            packet,
                            (client, paddle),
                            parallel,
                            stats,
                            save,
                            token,
                        )
                finally:
                    try:
                        # Don't mask the original failure with a cancelled prefetch.
                        if not future_packet.exception():
                            leftover = future_packet.result()
                            if leftover:
                                try:
                                    uploader.request(
                                        "release",
                                        b"",
                                        headers={"X-Frame-Lease": leftover[1]},
                                    )
                                except remote.CoherenceError:
                                    pass
                    finally:
                        stream.close()

            future = network.submit(send)
            try:
                while not future.done() or not events.empty():
                    try:
                        stage, values = events.get(timeout=0.05)
                    except queue.Empty:
                        continue
                    if values:
                        journal.save(stage, values)
                        for key, value in values.items():
                            data[key][stage] = value
                future.result()
            finally:
                stop.set()

            for item in chunk:
                name = item.file_name
                rec = combined.get(name, records[name])
                wanted = needs(api, cfg, rec, item)
                remaining = cfg.max_face_embeddings_per_file
                clip, faces, text = [], [], []
                try:
                    for i, frame in enumerate(item.frame_refs):
                        saved = data[targets[name, i]]
                        ts = frame.timestamp_sec
                        if "clip" in wanted:
                            clip.append(
                                {"timestamp_sec": ts, "clip_embedding": saved["clip"]}
                            )
                        if "face" in wanted:
                            vectors = saved["face"]
                            if hasattr(vectors, "as_py"):
                                vectors = vectors.as_py()
                            vectors = vectors[:remaining]
                            remaining -= len(vectors)
                            faces.append(
                                {"timestamp_sec": ts, "face_embeddings": vectors}
                            )
                        if "paddle" in wanted:
                            yes = saved["paddle"]
                            text.append(
                                {
                                    "timestamp_sec": ts,
                                    "text_detected": yes,
                                    "text": saved["ocr"] if yes else "",
                                }
                            )
                        elif "ocr" in wanted:
                            group = dict(rec["ocr_groups"][i])
                            if group["text_detected"] and group["text"] is None:
                                group["text"] = saved["ocr"]
                            text.append(group)
                except KeyError as e:
                    errors.add(name)
                    print(f"[aimgr] incomplete {e} for {name}; retained for retry")
                    continue
                updated = dict(
                    rec,
                    clip_groups=clip or rec["clip_groups"],
                    face_groups=faces or rec["face_groups"],
                    ocr_groups=text or rec["ocr_groups"],
                )
                cleanup.extend(targets[name, i] for i in range(len(item.frame_refs)))
                persist(item, updated)
                for alias in slots.get(name, []):
                    persist(alias, updated)
            flush()
            elapsed = time.monotonic() - started
            stats["files"] += len(chunk)
            print(
                f"[aimgr] {stats['files']}/{len(work)} unique files, {stats['files'] / elapsed:.2f} files/s; "
                f"{stats['uploaded'] / 2**20:.1f} MiB uploaded; {len(errors)} errors",
                flush=True,
            )
            api.write_status(
                cfg,
                stage="inference",
                state="checkpoint",
                file_index=stats["files"],
                file_total=len(work),
                counters=dict(stats),
            )
        flush()
    print(
        "[aimgr] summary",
        json.dumps(dict(stats, elapsed=round(time.monotonic() - started, 3))),
    )
    return changed, errors

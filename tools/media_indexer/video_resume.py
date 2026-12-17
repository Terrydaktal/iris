"""Plan video work by source digest and timestamp, before decoding any frames."""

import json
import math
from collections import defaultdict
from pathlib import Path

from index_journal import signature


def _time(api, value):
    try:
        value = api.round_timestamp(float(value))
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value >= 0 else None


def _outputs(api, rows):
    values = defaultdict(dict)
    for row in rows:
        for field, stage, column in (
            ("video_frame_phashes", "hash", "phash_hex"),
            ("clip_groups", "clip", "clip_embedding"),
            ("face_groups", "face", "face_embeddings"),
            ("ocr_groups", "paddle", "text_detected"),
        ):
            for group in row.get(field) or ():
                ts = _time(api, group.get("timestamp_sec"))
                if ts is None:
                    continue
                saved = values[ts]
                value = group.get(column)
                if stage == "hash":
                    value = api.normalize_phash_hex(value)
                if value is not None:
                    saved.setdefault(stage, value)
                if (
                    stage == "paddle"
                    and value is True
                    and group.get("text") is not None
                ):
                    saved.setdefault("ocr", group["text"])
    return values


def _cached_frames(api, cfg, folder, digest):
    manifest = api.load_manifest(folder / "manifest.json")
    if (
        not isinstance(manifest, dict)
        or not digest
        or (
            manifest.get("sha256") != digest
            or manifest.get("scene_threshold") != cfg.scene_threshold
            or manifest.get("scene_min_scene_len") != cfg.scene_min_scene_len
            or manifest.get("max_stills_per_video") != api.MAX_STILLS_PER_VIDEO
        )
    ):
        return [], {}
    times, frames = [], {}
    entries = manifest.get("frames")
    if not isinstance(entries, list) or len(entries) > api.MAX_STILLS_PER_VIDEO:
        return [], {}
    for entry in entries:
        if not isinstance(entry, dict):
            return [], {}
        ts = _time(api, entry.get("timestamp_sec"))
        if ts is None or ts in times:
            return [], {}
        times.append(ts)
        filename = entry.get("image_file")
        if not isinstance(filename, str) or Path(filename).name != filename:
            continue
        path = folder / filename
        if not path.is_symlink() and path.is_file() and path.stat().st_size:
            frames[ts] = path
    return times, frames


def _needs_pixels(api, cfg, saved):
    def force(stage):
        return api.should_rerun_stage(cfg, stage)

    if force("2") or force("3c") or force("4a") or force("6a"):
        return True
    if any(k not in saved for k in ("hash", "clip", "face")):
        return True
    if force("7") or cfg.rerun_paddle_ocr:
        return True
    if "paddle" not in saved:
        return not cfg.skip_paddle_ocr
    return saved["paddle"] and (force("8a") or "ocr" not in saved)


def plan(api, cfg, journal, records, paths, root):
    path = paths[0]
    name = api.scoped_file_name(cfg, path)
    digest = journal.keys[name]
    settings = json.dumps(
        [cfg.scene_threshold, cfg.scene_min_scene_len, api.MAX_STILLS_PER_VIDEO]
    )
    forced = api.should_rerun_stage(cfg, "2")
    rows = []
    for source in paths:
        key = api.scoped_file_name(cfg, source)
        if key in journal.proven and (
            key not in journal.changed or key in journal.invalidated
        ):
            rows.append(records.get(key, {}))
        for donor in journal.aliases.get(key, ()):
            if records.get(donor, {}).get("is_video"):
                rows.append(records[donor])
    times = journal.scene_times(name, settings)

    def complete(source):
        key = api.scoped_file_name(cfg, source)
        row = records.get(key)
        return (
            key in journal.proven
            and (key not in journal.changed or key in journal.invalidated)
            and api.video_results_complete(cfg, source, key, row)
            and (not times or times == api.group_timestamps(row["video_frame_phashes"]))
        )

    if not forced and all(map(complete, paths)):
        return []

    saved = _outputs(api, rows)
    retry_faces = any(
        (cfg.rerun_face_failures and row.get("processing_error_stage") == "faces")
        or (
            cfg.rerun_zero_face_detections
            and not api.face_groups_have_embeddings(row.get("face_groups"))
        )
        for row in rows
    )
    retry_detection = cfg.wipe_paddle_failures_before_run and any(
        row.get("processing_error_stage") == "paddle_ocr" for row in rows
    )
    frames = {}
    if not forced:
        for source in paths:
            folder = api.build_video_output_dir(cfg.input_dir, source, root)
            existing, cached = _cached_frames(api, cfg, folder, digest)
            times = times or existing
            frames.update(cached)
        times = times or sorted(saved)
    if forced or not times or len(times) > api.MAX_STILLS_PER_VIDEO:
        times = api.detect_scene_timestamps(path, cfg)
        journal.video_counts["scene_scans"] += 1
    else:
        journal.video_counts["saved_plans"] += 1
    if signature(path.stat()) != journal.stamps[name]:
        raise RuntimeError("Video changed during scene planning")
    if times != journal.scene_times(name, settings):
        journal.save_times(name, settings, times)
    refs, needed = [], set()
    folder = api.build_video_output_dir(cfg.input_dir, path, root)
    for i, ts in enumerate(times):
        state = saved[ts]
        for stage, value in journal.saved(journal.frame_key(name, True, ts)).items():
            state.setdefault(stage, value)
        if "hash" not in state:
            value = api.normalize_phash_hex(journal.cached_hash(name, f"frame:{ts}"))
            if value:
                state["hash"] = value
        if ts not in frames and (
            retry_faces or retry_detection or _needs_pixels(api, cfg, state)
        ):
            needed.add(ts)
        filename = f"t_{i:04d}_{round(ts * 1000):010d}.jpg"
        refs.append(api.FrameRef(ts, frames.get(ts, folder / filename), state))
    if needed:
        api.extract_stills_for_video(
            path, cfg, folder, force=forced, planned=refs, needed=needed, cached=frames
        )
        journal.video_counts["decoded_stills"] += len(needed)
    if signature(path.stat()) != journal.stamps[name]:
        raise RuntimeError("Video changed during extraction; retry the scan")
    return refs

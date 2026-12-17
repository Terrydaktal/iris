"""Visual-only pHash links. OCR is never inherited on perceptual evidence."""

from collections import Counter


def history(api, cfg):
    """Read just the link metadata from a separate, pinned Lance snapshot."""
    if cfg.restore_masters_from_version is None:
        return {}
    old = api.lancedb.connect(str(cfg.db_dir)).open_table(cfg.table_name)
    old.checkout(cfg.restore_masters_from_version)
    fields = ["file_name", "dedupe_match_file", "phash_hex"]
    links = {}
    for batch in old.search().select(fields).limit(None).to_batches(batch_size=16384):
        for name, parent, phash in zip(*(batch[k].to_pylist() for k in fields)):
            if parent and name.startswith(cfg.collection_id + "/"):
                links[name] = (parent, phash)
    if not links:
        raise ValueError("No historical master links in this collection/version")
    print(
        f"[masters] read {len(links):,} historical links from version {old.version}",
        flush=True,
    )
    return links


def plan(api, records, keys, video, threshold, historical):
    """One decision per SHA. Only use direct masters in this scan, never chains."""
    groups = {}
    values = {}
    preferred = {}
    visual = set()
    for name, digest in keys.items():
        row = records.get(name)
        if not row or row["is_video"] != video or row.get("processing_error"):
            continue
        phash = api.normalize_phash_hex(row.get("phash_hex"))
        if not phash:
            continue
        values[name] = int(phash, 16)
        groups.setdefault(digest, []).append(name)
        if row.get("clip_groups") or row.get("face_groups"):
            visual.add(digest)
        parent = row.get("dedupe_match_file")
        if name in historical:
            old, old_hash = historical[name]
            if api.normalize_phash_hex(old_hash) == phash:
                parent = old
        if parent:
            preferred[name] = parent

    limit = api.max_hamming_for_similarity(threshold)
    links = {}
    roots = set()
    # Reserve known masters before restoring links, including when a variant
    # has since acquired its own embeddings. Never discard those embeddings.
    for name, parent in preferred.items():
        if parent not in values or keys[parent] == keys[name]:
            continue
        if parent in preferred:
            continue
        if (values[name] ^ values[parent]).bit_count() <= limit:
            roots.add(keys[parent])
            links.setdefault(keys[name], {})[name] = parent

    def rank(n):
        row = records[n]
        return (
            not bool(row.get("clip_groups")),
            -(row.get("image_width") or 0) * (row.get("image_height") or 0),
            -(row.get("source_size") or 0),
            n,
        )

    tree = api.HammingBkTree()
    pending = []
    for digest, names in groups.items():
        if digest in roots:
            links.pop(digest, None)
        if digest in links:
            continue
        best = min(names, key=rank)
        if digest in visual:
            tree.add(values[best], best)
        else:
            pending.append(best)

    # Missing or stale references get a fresh comparison. Prefer indexed
    # originals, then the highest resolution representative of a new group.
    for name in sorted(pending, key=rank):
        # Flat colours can all collapse to the DC bit. Do not invent a
        # visual alias from that hash (e.g. a red page vs a white page).
        if values[name].bit_count() < 4:
            continue
        match = tree.find_best(values[name], max_distance=limit)
        if match:
            links[keys[name]] = {name: match[0]}
        else:
            tree.add(values[name], name)

    for digest, names in groups.items():
        targets = links.get(digest, {})
        default = next(iter(targets.values()), None)
        for name in names:
            parent = targets.get(name, default)
            similarity = None
            if parent:
                distance = (values[name] ^ values[parent]).bit_count()
                if distance > limit:
                    parent = None
                else:
                    similarity = round(100 * (64 - distance) / 64, 3)
            yield name, parent, similarity


def reconcile(api, cfg, table, records, journal, video, historical):
    if not cfg.skip_similar or cfg.media_manifest:
        return
    threshold = (
        cfg.video_hash_skip_similarity_pct if video else cfg.phash_skip_similarity_pct
    )
    counts = Counter()
    updates = []
    linked = set()
    excluded = getattr(journal, "preview_keys", set())
    keys = (
        {k: v for k, v in journal.keys.items() if k not in excluded}
        if excluded
        else journal.keys
    )
    for name, parent, score in plan(api, records, keys, video, threshold, historical):
        row = records[name]
        if parent:
            linked.add(journal.keys[name])
            if name in historical and historical[name][0] == parent:
                counts["historical"] += 1
        if (
            row.get("dedupe_match_file") == parent
            and row.get("dedupe_similarity_pct") == score
            and row.get("skip_processing") is False
        ):
            continue
        # skip_processing hides even independently recognised text in Iris.
        # Keep it false; the direct link suppresses visual stages only.
        updates.append(
            dict(
                row,
                skip_processing=False,
                dedupe_match_file=parent,
                dedupe_similarity_pct=score,
            )
        )
        counts["updated"] += 1
        if len(updates) >= 2048:
            api.upsert_records_batch(table, records, updates)
            updates.clear()
    api.upsert_records_batch(table, records, updates)
    kind = "video" if video else "image"
    print(
        f"[masters] {kind}: {len(linked):,} distinct variants; "
        f"{counts['historical']:,} historical path links confirmed; "
        f"{counts['updated']:,} metadata updates",
        flush=True,
    )

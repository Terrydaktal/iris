# Media Indexer

Incremental media indexing pipeline. Local GPU preprocessing and inference placement
are independent. The indexer delegates CLIP/SigLIP2, face and OCR inference to aimgr by default.

## Shared Telegram preview cache

The local scanner and SSH media host consult the optional tgbackman cache at
`$XDG_CACHE_HOME/iris/thumbnails.sqlite3` (default `~/.cache/iris/thumbnails.sqlite3`,
override with `IRIS_THUMBNAIL_DB`). Run `tgbackman-thumbnails build --root
/archive/chats --archive /archive/database/telegram_backup.db` on the storage
host first. The same SQLite schema holds original Telegram thumbnails and generated
previews. If the local copy is absent, the scanner and viewer can read the disk
copy specified by `IRIS_THUMBNAIL_ARCHIVE` or `~/.config/iris/thumbnail-archive`.
Keep the SSH worker code in sync; neither database is sent to the inference host.

Only uniquely linked Telegram previews with matching identities and current
file stamps on both sides of the scan are excluded from model work. A name
ending in `_thumb` or a similar pHash is not enough. The scanner retains the
file identities. If the cache is unavailable or the original is missing, the
preview remains eligible. This does not purge old embeddings or delete files.

## Local GPU acceleration

`--accelerator auto` (default) probes CUDA on the scanning computer. Use
`--accelerator cuda` to require that probe to succeed, or `--accelerator cpu` to
disable local preprocessing acceleration without changing model placement.
The indexer reports which paths run and when an operation falls back to CPU.

- NVIDIA NVDEC through PyAV accelerates video sampling, scene decoding and
  still extraction. PySceneDetect still scores scene changes on CPU. Unsupported
  codecs, rotations, uncertain seeks or incomplete hardware reads retry via OpenCV.
- CUDA batches image and still DCT hashes, cross-media Hamming comparisons
  and large SIFT descriptor comparisons. Small jobs, near-tied DCT coefficients
  and GPU resource failures use the CPU implementation.
- Filesystem scans, SHA-256 verification, metadata, image resizing, incremental
  duplicate grouping, SIFT feature detection, RANSAC, and database and ANN
  maintenance remain on the CPU. Remote devices are scheduled by aimgr.

Changing acceleration alone does **not** invalidate the identity journal. With
the same digest and processing profile, videos with complete, timestamp-aligned
frame hashes, CLIP, face and OCR results do not need the JPEG cache to resume.
Use `--rerun-stage 2` only if you intend to regenerate those stills.

## Run the entire indexer on an SSH worker

`--host ai` alone moves only inference. Use `remote_index.py` for CPU
preprocessing, video decoding, matching and database work on a trusted SSH
host too. The storage machine lists files, serves requested bytes over SSH,
and handles index transfer. No file server port or reverse login is required.
Originals, including those requested for decoding, are sensitive: the worker
receives their bytes and a private copy of the complete index.

For a single-collection index, prepare a **new private job directory** on
the worker. Use a fresh directory for each independent run. It needs:

- `app/`: matching copies of `remote_index.py`, `remote_media.py`, `main.py`,
  `acceleration.py`, `video_resume.py`, `index_journal.py`, `managed_pipeline.py`
  `perceptual.py` and `coherence_client.py`.
- `runtime/.venv/bin/python`: a uv environment with compatible LanceDB, PyArrow,
  NumPy, Pillow, OpenCV (headless), PySceneDetect, CPU Torch and tqdm.
  Run aimgr on the worker's loopback port 18000.
- `db/`: seed once from the idle local database with `rsync -a --no-owner
  --no-group`, including the full journal and video cache. Don't overwrite
  a partially processed worker database with an older seed.
- An empty directory named after the media root (e.g. `chats/`).

From the storage machine, using absolute paths and the original collection ID:

```sh
python3 remote_index.py ai /private/job /archive/chats /indexes/iris my_collection --publish
```

Keep the disk mounted, both hosts awake and the archive unchanged. The
launcher holds the local writer lock. The worker uses the bulk profile,
batch size 16 for CLIP and prefetch 4. Each decoder thread keeps at most
one temporary original. Generated stills remain in the index cache.
Without `--publish` the result stays on the worker. With it, the launcher
checks the journal, row keys, ANN tables and transfer, rechecks both local
inputs, then atomically exchanges directories on Linux, retaining the old
index alongside the new one. Reopen readers after the exchange.
If disconnected, repeat with `--resume` and the same private job directory
to keep the worker's checkpoints. To publish a resumed job, also provide
`--publish --expected-seed <fingerprint>` using the local index seed printed
at the start of the original job. Never substitute the fingerprint of a
different or subsequently modified local database.

## Select the inference backend

Run from this directory. Keep the same input directory, collection ID and
LanceDB directory when changing machines. The default is `--backend aimgr`. Both the indexer and
`../on_demand_embeddings.py` reuse the shared SSH tunnel to the AI host.
An unavailable manager leaves the failed item available for retry.
The indexer still accepts `--backend coherence` for the legacy single-image transport.

```sh
uv run python main.py /path/to/photos --db-dir /path/to/lancedb --collection-id photos
uv run python main.py /path/to/photos --db-dir /path/to/lancedb --collection-id photos --backend aimgr --host ai
uv run python main.py /path/to/photos --db-dir /path/to/lancedb --collection-id photos --backend local
```

The same flags work with `embedimages`. aimgr defaults to localhost,
port 18000 (override with `--aimgr-port`). Localhost uses whatever is
listening on the loopback port, **including any existing SSH tunnel**. Choose
`--backend local` for on-machine models without aimgr. Other host names
are trusted OpenSSH destinations, not HTTP URLs. Set up the host key and
noninteractive SSH authentication before using them.

Scanning, deduplication, video still extraction, SIFT, LanceDB and index
writes stay on this computer. Only re-encoded image pixels and OCR text go to
the selected gateway. It must provide SigLIP2,
Buffalo L, PP-OCRv5 mobile detection, English EasyOCR and MiniLM-L6-v2.
aimgr chooses device placement, model weights and worker batch settings;
local CUDA and worker options do not control its devices. The remote face
detector uses 640px detection with rotation retries, without the local larger
detector fallback. Results can differ between runtimes.

The single-file face rerun tool also defaults to aimgr. Its managed detector
uses a minimum confidence of 0.5. Choose `--backend local` for the previous
0.25 threshold or custom InsightFace weights. A failed remote request leaves
the existing database row untouched.

On a connection or model error, restore the gateway and repeat the command.
Completed media rows are reused; pending search-index updates are tracked in
`embedimages-status/`. Keep this directory private. A forced rerun repeats
the requested stages. Don't run multiple writers against the same database.

## Incremental and bulk indexing

Run from this directory, preserving the existing collection ID, root and database:

```sh
uv run embedimages /archive/media --db-dir /indexes/iris --collection-id photos --inference-profile bulk
uv run embedimages /archive/media --db-dir /indexes/iris --collection-id photos --media-manifest /private/deltas/run.jsonl
uv run python benchmark_workers.py --workers clip --precision fp32 fp16 bf16
```

Use the default interactive profile for smaller jobs. Bulk requests yield to interactive
requests and can keep automatic workers warm for four minutes. Bulk SigLIP uses
FP16 on supported GPUs and FP32 on CPU. No mode unloads a chat model.
The benchmark sends generated frames to the shared gateway, not collection files.

The bulk profile applies to every stage, including MiniLM and serial reruns.
For requests still waiting after 10 seconds, Iris checks aimgr telemetry and
reports progress every 30 seconds. It reports CPU/GPU placement changes and
reduced batch limits after GPU memory pressure. MiniLM and single-image calls
can omit the device; Iris samples worker placement at most once per minute
per client in that case. Inference continues if telemetry is unavailable.

Bulk mode retries queue saturation (429) and aimgr queue timeouts (503) with
backoff and a 30-minute retry budget per request. Other transport failures
keep the three-attempt limit. If an uploaded frame lease expires, Iris renews
it up to three times per packet and retries only the affected stage. If the
run stops, rerun the same command to resume from saved checkpoints.

On capable gateways, `managed_pipeline.py` overlaps decode, one upload ahead,
Paddle detection and inference. It uploads each packet to `/v1/images/upload`.
The CLIP, face and two OCR stages share that packet through the batch routes
under `/v1/images/`. Iris releases it at `/v1/images/release` and sends OCR
text to `/v1/text/embed` for text embeddings.
`--clip-batch-size` bounds each packet (default 8; interactive cap 4, bulk cap 32);
`--prefetch` bounds parallel preparation. The worker may use smaller GPU batches.
Bulk mode can reuse Paddle's text boxes on the same frame when the worker
reports high detection scores, simple geometry and no unexplained edges.
Iris rescales those boxes to EasyOCR's input size. Missing or ambiguous boxes,
low recognition confidence or missing lines trigger full EasyOCR detection.
The inference checkpoint counts frames offered and successfully reused in
`regions_offered` and `regions_reused`. This is a heuristic, not a guarantee
of identical text. The default interactive profile keeps independent detection.
Experimental `--region-ocr` bypasses the detection-quality gate and requires
equal Paddle and EasyOCR max sides.
Forced stage reruns and older gateways use the serial path.

`index_journal.py` keeps private SQLite checkpoints in `embedimages-status/`.
The first full scan reads file contents for SHA-256 unless you supply
`--migration-ledger /path/to/audit.sqlite3` from a trusted tgbackman migration.
The ledger is opened read-only. The scan root must match its destination.
Only directly verified regular files matching path, device, inode, size,
mtime and ctime qualify. A hash belonging to a different copy does not qualify.
Missing proofs fall back to reading files. Later runs need no ledger.
Hashes checkpoint separately from indexed results every 1,024 new hashes
or after five seconds at the next new hash, and on normal interruption.
On Linux, `--hash-order auto` (default) groups fresh SHA-256 reads on
rotational drives by filesystem and sorts them by the first mapped extent
using FIEMAP. This is a seek hint, not guaranteed platter order, especially
on Btrfs, fragmented files or layered storage. Unmapped files follow in
discovery order. SSDs and unknown devices keep discovery order. Use
`--hash-order physical` to try extent ordering regardless of drive detection,
or `--hash-order scan` to disable it. This does not change the hash algorithm,
verification rules, or the processing order of the AI models.

Unchanged file signatures reuse hashes; `--verify-content` bypasses the
ledger and caches and reprocesses untracked legacy rows.
Use `--model-revision` when replacing weights. The managed pipeline shares
results across exact matches with matching media type and frame timestamps,
even if the completed copy sorts last. Full scans can reuse MiniLM vectors
for identical OCR text in the same collection.

Full scans group perceptually similar images and videos by default.
`perceptual.py` checks direct master links against the current collection,
prefers indexed masters, then prioritises higher-resolution images. A link
in `dedupe_match_file` avoids new CLIP and face inference for that variant;
it does not copy the master's results or discard existing embeddings.
`skip_processing` stays false so each byte-distinct variant can have its own
searchable text, even at 100% pHash similarity. A pHash match is not proof
that the files, faces or text are identical. Use `--no-skip-similar` on a
full indexer scan to compute visual results independently. Manifest-only
runs do not regroup the collection.

To recover previously cleared associations, pass
`--restore-masters-from-version N` once to the indexer or remote launcher.
Use a retained version of the **media_index Lance table** from before the
links were cleared. This reads historical master names and pHashes only,
checks current targets and similarity, and writes links to the current
working version. It never rolls back the index. Future full scans reuse
the links without the historical version.

Repeat `--media-manifest` for multiple tgbackman deltas in chronological order.
Only list files within the original root. The indexer checks hashes before
processing. Deltas don't remove rows, migrate legacy keys or refresh global
cross-media links. Run an occasional full scan for those links. Missing search
tables may require reading all database rows even for a delta.

## Stage Implementation Reference

The table below describes the original local stages. Managed inference groups
the image stages together; the backend controls device selection.

| Stage | Purpose | Model, algorithm, or tool |
| --- | --- | --- |
| `0a` | Scan media files | Python `Path.rglob` filesystem traversal and supported-extension filtering |
| `0b` | Split images and videos | Extension-based classification |
| `0c` | Open/check the database | LanceDB with a PyArrow schema; creates or migrates `media_index` |
| `0d` | Ensure the file-name index | LanceDB scalar index on `file_name` |
| `0e` | Load database rows | LanceDB/Apache Arrow table read |
| `0f` | Normalize rows | Python schema normalization into the in-memory record map |
| `0g` | Check legacy keys | Filesystem-to-database key comparison |
| `0h` | Migrate legacy keys | LanceDB row delete/upsert migration |
| `1a` | Hash videos | NVDEC or OpenCV, up to 16 evenly spaced frames, a custom 64-bit DCT pHash per frame, then per-bit majority vote |
| `1b` | Apply video duplicate groups | Hamming-distance BK-tree; default duplicate threshold `80%` |
| `2` | Extract video stills | PySceneDetect `ContentDetector` with NVDEC or OpenCV; defaults: threshold `27`, minimum scene length `15`, scene-midpoint JPEGs, maximum `100` stills per video |
| `3a` | Cache image metadata | Filesystem stat plus Pillow dimensions |
| `3b` | Hash images | Iris custom OpenCV 64-bit DCT pHash: grayscale, `32x32`, DCT, median threshold over the low-frequency `8x8` block |
| `3c` | Hash video stills | The same custom 64-bit DCT pHash used by Stage `3b` |
| `3d` | Apply image pHash groups | Hamming-distance BK-tree; default threshold `95%`; prefers the highest-resolution image as group master |
| `3e` | Match images to video frames | CUDA Hamming search or CPU BK-tree over still pHashes; default threshold `95%` |
| `3f` | Match video frames to images | Reverse search using the same pHashes and cross-media threshold |
| `4a` | Embed images and video stills | OpenCLIP `model.encode_image` on CUDA; default model `hf-hub:timm/ViT-L-16-SigLIP2-384`; output vectors are mean-pooled when needed and L2-normalized; default batch size `8` |
| `4b` | Build/delete CLIP/SigLIP2 ANN rows | LanceDB side-table sync for changed rows, or a full rebuild when the ANN table is missing/recreated |
| `4c` | Build/finalize the CLIP/SigLIP2 ANN index | LanceDB `IVF_HNSW_SQ` vector index with cosine distance |
| `5a` | Shortlist SIFT candidates | LanceDB cosine search over the Stage `4b` SigLIP2 index; default top `64` eligible image masters |
| `5b` | Verify and group SIFT matches | OpenCV SIFT, L2 brute-force KNN matcher, Lowe ratio test, and homography RANSAC; defaults: ratio `0.75`, minimum `10` inliers, minimum inlier ratio `0.75` |
| `6a` | Detect and embed faces | InsightFace `buffalo_l` detection/recognition through ONNX Runtime CUDA; normalized 512-dimensional ArcFace-compatible vectors, with rotation and larger-detector fallback |
| `6b` | Build/delete face ANN rows | LanceDB side-table sync for changed rows, or a full rebuild when the ANN table is missing/recreated |
| `6c` | Build/finalize the face ANN index | LanceDB `IVF_HNSW_SQ` vector index with cosine distance |
| `7` | Detect whether text exists | PaddleOCR `TextDetection`; default model `PP-OCRv5_mobile_det`, default device `gpu:0` |
| `8a` | Extract detected text | EasyOCR; default language `en`, default device CUDA, with reduced-GPU then per-frame CPU fallback after CUDA failure |
| `8b` | Build/delete OCR ANN rows | SentenceTransformers `sentence-transformers/all-MiniLM-L6-v2` on CUDA by default; LanceDB side-table sync for changed text rows, or a full rebuild when the ANN table is missing/recreated |
| `8c` | Build/finalize the OCR ANN index | LanceDB `IVF_HNSW_SQ` vector index with cosine distance |

The application calls Stage `4a` and its search mode "CLIP," but the default image
embedder is specifically SigLIP2 loaded through `open_clip.create_model_and_transforms`.
Iris text-to-image search uses an ONNX export of the same model's text tower from
`models/clip-text`. On-demand image and face embedding imports the same OpenCLIP and
InsightFace implementations from this directory.

`tools/sift_similarity.py` is the viewer's on-demand SIFT helper. Its normal mode
returns pairwise match statistics as JSON. Its `--align-all` mode compares each
candidate with a reference image, computes a RANSAC homography, and writes
temporary reference-sized aligned PNGs for Iris to display; it does not modify
the source media or the database.

The searchable vector indexes are maintained in LanceDB side tables:

- `<table>_face_ann`
- `<table>_clip_ann`
- `<table>_ocr_ann`

Results are stored in LanceDB with one record per file:
- `file_name`
- `collection_id`
- `is_video`
- `faces` (y/n)
- `phash_hex`
- `skip_processing`
- `dedupe_match_file`
- `dedupe_similarity_pct`
- `sift_match_file`
- `sift_match_score`
- `sift_match_inliers`
- `sift_match_good_matches`
- `sift_match_inlier_ratio`
- `sift_match_checked`
- `processing_error_stage`
- `processing_error`
- `face_groups` (timestamped face vectors)
- `clip_groups` (timestamped clip vectors)
- cached source metadata (`source_size`, `source_mtime_ns`, `image_width`, and `image_height`)
- `ocr_groups` (timestamped OCR detect/text)

## Run

```bash
UV_CACHE_DIR="/data/.cache/uv" uv run embedimages /path/to/media --db-dir ./lancedb
```

## Relocate A Collection From A Tgbackman Manifest

After `tgbackman-media-reorganize` has completed and its manifest says
`db_committed: true`, relocate the corresponding Iris collection without
recomputing Iris perceptual hashes, OCR, faces, SIFT data, or embeddings:

```bash
UV_CACHE_DIR="/data/.cache/uv" uv run iris-relocate-collection \
  --db-dir ./lancedb \
  --manifest /path/to/reorganize.json \
  --collection-id telegram_backup
```

That is a strict read-only dry run. It verifies every manifest destination by
size and SHA-256 and reports mapped, unmapped, colliding, and unused manifest
keys. Applying always builds a separate database; it never edits the current
database or either media tree:

```bash
UV_CACHE_DIR="/data/.cache/uv" uv run iris-relocate-collection \
  --db-dir ./lancedb \
  --manifest /path/to/reorganize.json \
  --collection-id telegram_backup \
  --output-db-dir ./lancedb-relocated \
  --apply
```

The command rewrites the primary file keys, duplicate and SIFT references,
cross-media references, every `file_name` ANN side table, path-derived ANN IDs,
and `collection_roots`. One old file mapped to several per-chat reflinks becomes
several database rows with the existing computed metadata and vectors preserved.
All source tables are version-checked before publication, all existing scalar
and vector indexes are rebuilt, and the completed database includes
`relocation-report.json` with the source manifest digest, row counts, and exact
captured source table versions for independent post-copy conservation checks.

Size/SHA proofs are bound to each file's device, inode, size, nanosecond mtime
and ctime before hashing, and checked again before publication. Restoring mtime
after a rewrite cannot retain a valid proof. Both media roots and the output
parent are bound to their directory and mounted-ancestor identities; missing
destinations must remain absent. Unchanged file identities reuse the verified
digest rather than rereading the full archive during the final checks. Stop
external writers while migrating; changed files or mounts abort publication.

For a later archive consolidation, `--coalesce-equivalent-sources` explicitly
permits several old Iris paths to converge on one new per-chat media path.
The default still refuses such collisions. Opting in hashes the actual old
files (including aliases) and requires identical size/SHA-256 to the already
verified new destination; pHash similarity and missing files cannot establish
equivalence. Each old source still fans out to every visible destination.

Compatible null metadata may fill missing fields, but conflicting metadata
requires an explicit `primary: true` media record in the manifest; `iris_source`
identifies its logical old Iris row when the physical source differs.
Every contributing original main/ANN row is retained unchanged in typed
`relocation_observations_<table>` evidence with source versions and generation
bindings. Conflicting ANN payloads keep distinct, deterministic variant IDs
and remain searchable without re-embedding. Historical `relocation_paths`
events remain immutable, and the new generation appends its own mappings.
Exact manifest exclusions and explicitly dropped unmapped paths are selected
using path-only metadata before active main/ANN payloads are decoded. Immutable
historical rows are copied as opaque Arrow batches; validation decodes only
the new generation's typed observations, not historical excluded payloads.
Reports separate coalesced occurrences, conflicts, variants and added evidence;
canonical row conservation subtracts `coalesced_rows` and audit tables add
`added_rows`. Copying uses a private disk-backed spool rather than retaining
the complete collection in memory.

An apply refuses unmapped collection rows because changing the collection root
would make those keys invalid. For a preservation-first tgbackman migration,
export an inventory before planning the media copy:

```bash
UV_CACHE_DIR="/data/.cache/uv" uv run iris-relocate-collection \
  --db-dir ./lancedb \
  --collection-id telegram_backup \
  --export-inventory /path/to/iris-path-inventory.json
```

This reads only scoped file names, collection roots, table versions and filesystem
stat metadata, not image contents, OCR text, or vectors. It creates a new `0600`
file. The key set includes all active main, ANN and other path-bearing tables,
including ANN-only paths absent from the main table, but excludes immutable
historical relocation and observation ledgers. Unmapped active keys block a
root switch; explicitly mapped missing ANN rows keep their vectors without
inventing main metadata. The inventory reports its main and side-only counts.
It refuses to overwrite an existing inventory. Pass it to tgbackman's
media planner with `--iris-inventory`: existing Iris-only files are copied under
`legacy-unreferenced`, while absent files get explicit `missing_media` entries.
The committed manifest must set `preserve_missing: true` to permit those entries.
Iris retains the missing media rows and ANN vectors, remaps their keys to the
intended absent destination, and records original paths and missing status in
the `relocation_paths` helper table. Missing files are never marked verified.

`--drop-unmapped` remains available for separately reviewed legacy manifests,
but is rejected for preservation-first migrations. A row absent from the
preservation manifest remains an apply blocker, never silently discarded.
Explicit `excluded_sources` entries for previously purged files or quarantine
paths are different: only those exact scoped keys and their ANN rows are omitted
from the new database, and incoming references are cleared. A retained path with
identical image bytes is unaffected. The original database remains untouched;
`relocation_paths` records the targeted exclusion with no destination key.
Blacklisting alone does not authorize this exclusion.
Interrupted or failed work remains in a clearly named `.partial-*` directory for
diagnosis, while the source database remains usable. Derived scene-still and
cross-media work caches are deliberately invalidated because their directory
keys encode the old layout; the SIFT BoVW codebook is copied.

The relocation tool snapshots the selected collection's SQLite work journal
when present. It remaps indexed identities and pending ANN work to each verified
destination, including fan-out. It keeps source-digest-keyed scene plans,
perceptual hashes and partial model results. A changed digest or conflicting
profile does not authorize reuse. Stop the indexer before relocating. The source
database and its journal are not rewritten.

## Progress Status

Each run publishes one atomic status file per collection and run under the
`embedimages-status/` directory in the database directory. The unique run ID
prevents concurrent runs from overwriting each other. It is a best-effort
operational record with schema `2`, process id, run id, stage, file/frame
coordinates, and the latest known error. Per-file updates are
coalesced and written at most every 0.5 seconds by default; stage completion,
failure, fatal GPU errors, and database flush states are written immediately.
This avoids synchronous status-file I/O on every image while retaining useful
evidence if a run stalls. Change the interval with
`EMBEDIMAGES_STATUS_INTERVAL_SECONDS` (minimum 50 ms).
Each status record also includes bounded `effective_configuration` provenance:
models, devices, batch sizes, thresholds, worker counts, and explicit rerun
decisions. Error messages retain bounded Python exception cause/context chains.

## Text Model Export

Iris uses an exported ONNX text tower from the default
`hf-hub:timm/ViT-L-16-SigLIP2-384` model in `models/clip-text` for in-app CLIP text
search. Rebuild it with:

```bash
UV_CACHE_DIR="/data/.cache/uv" uv run python tools/export_clip_text_onnx.py --out-dir models/clip-text
```

## GPU Paddle with aimgr or local inference

The current aimgr Paddle worker and the main Python environment use CPU
Paddle. For NVIDIA CUDA 13, use the isolated project so Paddle's CUDA libraries
do not replace PyTorch's. Run from `tools/media_indexer`:

```bash
uv sync --locked --project paddle_cuda
uv run embedimages /path/to/media --db-dir /path/to/lancedb --collection-id photos --backend aimgr --accelerator cuda --local-paddle
```

`--local-paddle` runs only detection locally, including in the managed batch
pipeline. English recognition still runs through aimgr. This option does not
provide regions for `--region-ocr`. With `--backend local`, the isolated runtime
is selected automatically when installed. Use `--paddle-python` to select
another worker interpreter or `--paddle-device cpu` for local CPU detection.
Verify the isolated runtime:

```bash
uv run --project paddle_cuda python -c "import paddle; print(paddle.__version__); print(paddle.device.cuda.device_count())"
```

Add multiple folders into the same DB by using different collection ids:

```bash
UV_CACHE_DIR="/data/.cache/uv" uv run embedimages "/path/to/photo-archive" --db-dir ./lancedb --collection-id photo_archive
UV_CACHE_DIR="/data/.cache/uv" uv run embedimages "/path/to/screenshots" --db-dir ./lancedb --collection-id screenshots
```

Notes:
- If `--collection-id` is omitted, it defaults to `<folder-name>@<path-hash>`.
- `file_name` is stored as `<collection_id>/<relative/path/to/file>`.
- Visual master selection is restricted to the current full scan and media type.

Optional pHash skip threshold:

```bash
UV_CACHE_DIR="/data/.cache/uv" uv run embedimages /path/to/media --phash-skip-similarity-pct 95
```

Image-to-video-frame relationships use a separate threshold, which also defaults to `95%`:

```bash
UV_CACHE_DIR="/data/.cache/uv" uv run embedimages /path/to/media --cross-media-similarity-pct 95
```

Optional hash worker count for CPU pHash/VideoHash:

```bash
UV_CACHE_DIR="/data/.cache/uv" uv run embedimages /path/to/media --hash-workers 16
```

Optional InsightFace model cache:

```bash
UV_CACHE_DIR="/data/.cache/uv" uv run embedimages /path/to/media --insightface-root /data/.cache/insightface
```

Optional video hash skip threshold:

```bash
UV_CACHE_DIR="/data/.cache/uv" uv run embedimages /path/to/media --video-hash-skip-similarity-pct 80
```

Optional SIFT master-match annotation stage (uses CLIP shortlist + SIFT verify):

```bash
UV_CACHE_DIR="/data/.cache/uv" uv run python main.py /path/to/media \
  --run-sift-master-match \
  --sift-candidate-topk 64 \
  --sift-min-ratio 0.75 \
  --sift-min-inliers 14 \
  --sift-contrast-threshold 0.03
```

Existing SIFT checks, including checks produced by the earlier DINO shortlist pipeline, count as
complete. Process only unchecked masters with `--run-sift-master-match`, or explicitly recompute
all eligible masters with the current CLIP shortlist:

```bash
UV_CACHE_DIR="/data/.cache/uv" uv run embedimages /path/to/media --rerun-stage 5
```

Keep stages 8b and 8c enabled for Semantic OCR in Iris. Use `--skip-ocr-ann`
only if you need text extraction and literal word or phrase search without
updating the semantic vectors. To catch up later, remove the flag and pass
`--rerun-stage 8b`.

For faster CLIP indexing on GPUs with enough memory, use `--clip-batch-files` to
batch photos together up to `--clip-batch-size`. The default keeps photo
inference at one file at a time. Existing video-still batching is unchanged.

Optional OCR ANN text model:

```bash
UV_CACHE_DIR="/data/.cache/uv" uv run embedimages /path/to/media --ocr-text-model sentence-transformers/all-MiniLM-L6-v2
```

Optional PaddleOCR input cap for very large screenshots:

```bash
UV_CACHE_DIR="/data/.cache/uv" uv run embedimages /path/to/media --paddle-ocr-max-side 2048
```

Stage 7 uses Paddle's detection-only model for text y/n detection. It defaults to the faster mobile detector:

```bash
UV_CACHE_DIR="/data/.cache/uv" uv run embedimages /path/to/media --paddle-det-model PP-OCRv5_mobile_det
```

Force Stage 7 text y/n detection to rerun without redoing faces or CLIP:

```bash
UV_CACHE_DIR="/data/.cache/uv" uv run embedimages /path/to/media --rerun-paddle-ocr
```

Any completed stage can be rerun with the repeatable `--rerun-stage` option. A numbered parent
includes all of its lettered substages:

```bash
# Rerun image metadata, image/still pHashes, grouping, and cross-media matching.
UV_CACHE_DIR="/data/.cache/uv" uv run embedimages /path/to/media --rerun-stage 3

# Rerun only image pHash grouping and EasyOCR extraction.
UV_CACHE_DIR="/data/.cache/uv" uv run embedimages /path/to/media --rerun-stage 3d --rerun-stage 8a

# Rebuild only the OCR text search side table from current DB rows.
UV_CACHE_DIR="/data/.cache/uv" uv run embedimages /path/to/media --rerun-stage 8b

# Rerun every stage.
UV_CACHE_DIR="/data/.cache/uv" uv run embedimages /path/to/media --rerun-stage all
```

Speed/quality knobs for Stage 8a EasyOCR extraction:

```bash
UV_CACHE_DIR="/data/.cache/uv" uv run embedimages /path/to/media --easyocr-max-side 1600 --easyocr-canvas-size 1600 --easyocr-batch-size 8
```

If Paddle's CUDA runtime conflicts with PyTorch CUDA, keep Paddle text detection on CPU while EasyOCR still uses CUDA:

```bash
uv run embedimages /path/to/media --backend local --paddle-device cpu --easyocr-device cuda --ocr-text-device cuda
```

## Resume Behavior

Resume by running the same command against the same database and collection.
Keep the private `embedimages-status/work-*.sqlite3` files with LanceDB. The
per-run status JSON is diagnostic, not a substitute for the journal.

Iris checks the source digest, settings, per-frame database results and durable
checkpoints before scheduling work. Verified identical copies share a frame
plan. A missing JPEG alone does not require scene detection or inference.
For example, if only one timestamp is missing OCR text, only that frame needs
pixels. The video summary counts **scene scans** and **stills extracted**
separately from the number of video identities checked.

A crash can repeat work still in flight or not yet committed. Changed inputs,
unverified history, invalid caches, incompatible settings and explicit reruns
can require fresh processing. Changing the set of media can invalidate global
matching results. A missing search table is reconstructed from stored records;
text embeddings without a usable saved vector may need recomputing.

Stage details:

- Stages with no pending work print a completed count instead of silently disappearing from the run output
- Interactive terminal output colors stage numbers yellow, stage names cyan, completed states green, warnings/skips/incomplete states orange, and errors red; colors are disabled when output is redirected or `NO_COLOR` is set
- Stage 0 is startup: filesystem scan, LanceDB open/schema checks, DB row loading, DB row normalization, and legacy key migration checks
- Stage 3a caches image dimensions and file sizes in the database, refreshing them only when source size or modification time changes
- Stages 1a/1b reuse saved VideoHashes. Full scans link similar visuals by default;
  `--no-skip-similar` opts out without recalculating hashes.
- Stage 2 saves selected timestamps before extraction and records each successfully written JPEG separately.
- Stage 3b computes missing image pHashes
- Stage 3c computes missing or changed extracted-video-still pHashes
- Stage 3d applies image pHash grouping results
- Stages 3e/3f maintain bidirectional image-to-video-frame relationships
- Stages 3e/3f are skipped when their saved completion fingerprint still matches the file scope, image pHashes, video-still pHashes, and similarity threshold
- Stage 4a computes missing CLIP embeddings for images and video stills
- Stage 4b syncs the CLIP ANN side table rows from changed records, or from all records when the table is missing/recreated or `--rerun-stage 4b` is used
- Stage 4c builds or refreshes the CLIP ANN vector index after Stage 4b changes the side table
- Stages 5a/5b checkpoint shortlists and SIFT/RANSAC results until the database update succeeds.
- Existing `sift_match_checked=true` rows are treated as complete regardless of whether DINO or CLIP originally produced them
- `--run-sift-master-match` processes unchecked SIFT masters; `--rerun-stage 5` explicitly recomputes completed SIFT checks with CLIP
- Stage 6a runs face detection where `face_groups` are missing or outdated
- Stage 6b syncs the face ANN side table rows from changed records, or from all records when the table is missing/recreated or `--rerun-stage 6b` is used
- Stage 6c builds or refreshes the face ANN vector index after Stage 6b changes the side table
- Stage 7 runs PaddleOCR where `ocr_groups` are missing or outdated
- Stage 8a runs EasyOCR where an `ocr_groups` entry has `text_detected=true` and `text=null`
- Stage 8b syncs the OCR text ANN side table rows from PaddleOCR/EasyOCR changes, or from all rows when the table is missing/recreated or `--rerun-stage 8b` is used
- Stage 8c builds or refreshes the OCR ANN vector index after Stage 8b changes the side table
- Missing CLIP, face, and OCR ANN side tables are rebuilt inside their own `4b`/`4c`, `6b`/`6c`, and `8b`/`8c` stages instead of a separate final verification stage
- Existing search-index side tables are updated only for rows changed by the processing stages
- Search-index side tables are incrementally updated for processed files and indexed with IVF-HNSW-SQ
- Database writes are batched during hash, face, CLIP, PaddleOCR, and EasyOCR stages to reduce LanceDB write overhead

## Repair paths after inserting export date-range folders

`tools/repair_range_paths.py` repairs an existing collection whose files moved
from `<chat>/<type>/<file>` to `<chat>/<date-range>/<type>/<file>`. It does not
move media or run the embedding/OCR pipeline. Candidates must be unique within
the original chat, match a recorded size when available, and contain no symlinks.
Ambiguous, missing, and colliding paths remain unchanged.

Close Iris and stop its indexer before applying. Preview first:

```bash
uv run python tools/repair_range_paths.py \
  --db-dir /path/to/iris-lancedb --collection-id archive
```

Apply with a new private rollback-journal path:

```bash
uv run python tools/repair_range_paths.py \
  --db-dir /path/to/iris-lancedb --collection-id archive \
  --apply --report /path/to/private-reports/date-range-repair.json
```

The repair updates main keys, duplicate/SIFT/cross-media references, and ANN keys
and path-derived IDs together. It retains OCR, vectors, other metadata, collection
roots, row counts, index definitions, and historical Lance versions. A detected
failure restores touched tables when their heads are still exclusively owned by
the repair. Concurrent writes or uncertain commits require manual recovery rather
than discarding another writer's changes. Do not prune historical table versions
until the repair has been checked. Reopen Iris afterward to clear cached paths.

The utility defaults to a 1 GiB Lance execution-pool budget; use
`--memory-pool-mib` to adjust it. An existing `LANCE_MEM_POOL_SIZE` overrides that
default and must contain an integer byte count. Disk spilling must remain enabled
(`LANCE_BYPASS_SPILLING` must be unset). This is not a total process-memory cap.

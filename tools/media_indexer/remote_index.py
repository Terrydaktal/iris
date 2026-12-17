"""Run on an SSH worker with a private, pre-seeded index copy and a read-only media feed."""

import argparse
import fcntl
import hashlib
import os
import re
import shlex
import sqlite3
import subprocess
import sys
import tempfile
from contextlib import closing
from pathlib import Path

from remote_media import RemoteMedia, inventory, serve, stamp


def verify_worker(main, cfg, count, previews=()):
    from index_journal import scope_key

    key = scope_key(cfg.table_name, cfg.collection_id)
    work = cfg.db_dir / "embedimages-status" / f"work-{key}.sqlite3"
    with closing(sqlite3.connect(work.as_uri() + "?mode=ro", uri=True)) as conn:
        if conn.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
            raise RuntimeError("Journal check failed")
        if conn.execute("SELECT 1 FROM pending LIMIT 1").fetchone():
            raise RuntimeError("ANN repairs remain pending")
        if conn.execute("SELECT 1 FROM partial LIMIT 1").fetchone():
            raise RuntimeError("Model work remains pending")
        names = {row[0] for row in conn.execute("SELECT name FROM identity")}
    db = main.lancedb.connect(str(cfg.db_dir))
    table = db.open_table(cfg.table_name)
    seen = set()
    for batch in table.search().select(["file_name"]).limit(None).to_batches():
        seen.update(batch["file_name"].to_pylist())
    excluded = {main.scoped_file_name(cfg, path) for path in previews}
    if (
        len(seen) != table.count_rows()
        or len(names) != count
        or not names - excluded <= seen
    ):
        raise RuntimeError("Duplicate or missing index keys; retain for review")
    for kind in ("clip", "ocr", "face"):
        db.open_table(main.ann_table_name(cfg.table_name, kind)).count_rows()
    print(f"[remote] Verified {count:,} identities and {len(seen):,} unique keys")


def worker():
    # Keep stdout exclusively for the SSH protocol, including native library output.
    requests = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    os.environ["EMBEDIMAGES_CUDA_ENV_BOOTSTRAPPED"] = "1"
    import main
    import managed_pipeline

    cfg = main.parse_args()
    if cfg.backend != "aimgr" or cfg.host != "localhost" or cfg.accelerator != "cpu":
        raise ValueError("Worker requires local aimgr and CPU preprocessing")
    if not managed_pipeline.capabilities(cfg):
        raise RuntimeError("Missing aimgr capabilities")
    print(
        f"[remote] Worker {os.uname().nodename}, PID {os.getpid()}; aimgr profile validated"
    )
    with tempfile.TemporaryDirectory(dir=cfg.db_dir.parent) as scratch:
        source = RemoteMedia(requests, sys.stdin.buffer, scratch)
        try:
            main.main(source=source)
            if source.failed:
                raise RuntimeError("Media transport failed")
            verify_worker(main, cfg, source.count, source.previews)
            source.send("DONE")
        finally:
            source.close()


def db_snapshot(folder):
    result = {}
    for path in folder.rglob("*"):
        if path.is_symlink():
            raise RuntimeError("Refusing linked index files")
        if not path.is_dir():
            result[path.relative_to(folder)] = stamp(path.stat())
    return result


def seed_fingerprint(before):
    digest = hashlib.sha256()
    for key, value in sorted(before.items()):
        digest.update(os.fsencode(key) + b"\0" + repr(tuple(value)).encode() + b"\n")
    return digest.hexdigest()


def publish(args, rows, before):
    import ctypes

    db = args.db
    candidate = Path(tempfile.mkdtemp(prefix=db.name + ".handoff-", dir=db.parent))
    print(f"[remote] Receiving verified index into {candidate}", flush=True)
    transfer = [
        "rsync",
        "-a",
        "--no-owner",
        "--no-group",
        "--no-links",
        "--no-devices",
        "--no-specials",
        f"{args.host}:{args.job}/db/",
        str(candidate) + "/",
    ]
    subprocess.run(transfer, check=True)
    if subprocess.check_output([*transfer[:1], "-ni", *transfer[1:]]):
        raise RuntimeError("Remote database changed during transfer")
    staged = db_snapshot(candidate)
    if not before.keys() <= staged.keys():
        raise RuntimeError(
            "Missing original index files; review staged result before activation"
        )
    with (candidate / "embedimages.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if dict(rows) != dict(inventory(args.root)) or before != db_snapshot(db):
            raise RuntimeError("Source changed; leaving staged result for review")
        # Same-filesystem atomic exchange. The old index remains in candidate.
        exchange = ctypes.CDLL(None, use_errno=True).renameat2
        if exchange(-100, os.fsencode(db), -100, os.fsencode(candidate), 2):
            raise OSError(ctypes.get_errno(), "Could not activate new index")
        print(
            f"[remote] Activated index; previous copy retained at {candidate}",
            flush=True,
        )


def run(args):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", args.host):
        raise ValueError("Invalid SSH alias")
    if not re.fullmatch(r"/[a-zA-Z0-9_./-]+", args.job) or ".." in Path(args.job).parts:
        raise ValueError("Invalid worker directory")
    if (
        args.root.resolve(strict=True) != args.root
        or args.db.resolve(strict=True) != args.db
    ):
        raise ValueError("Expected absolute unlinked paths")
    job = args.job
    command = [
        "env",
        "OMP_NUM_THREADS=2",
        "OPENBLAS_NUM_THREADS=1",
        "RAYON_NUM_THREADS=6",
        f"{job}/runtime/.venv/bin/python",
        "-u",
        f"{job}/app/remote_index.py",
        "worker",
        f"{job}/{args.root.name}",
        "--db-dir",
        f"{job}/db",
        "--backend",
        "aimgr",
        "--collection-id",
        args.collection,
        "--accelerator",
        "cpu",
        "--hash-order",
        "scan",
        "--inference-profile",
        "bulk",
        "--clip-batch-size",
        "16",
        "--prefetch",
        "4",
    ]
    if getattr(args, "restore_masters_from_version", None) is not None:
        command.extend(
            ["--restore-masters-from-version", str(args.restore_masters_from_version)]
        )
    ssh = [
        "ssh",
        "-T",
        "-o",
        "BatchMode=yes",
        "-o",
        "ServerAliveInterval=20",
        "-o",
        "ServerAliveCountMax=5",
        args.host,
        shlex.join(command),
    ]
    with (args.db / "embedimages.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        before = db_snapshot(args.db)
        fingerprint = seed_fingerprint(before)
        print(f"[remote] Local index seed: {fingerprint}", flush=True)
        if args.resume and args.publish and args.expected_seed != fingerprint:
            raise RuntimeError("Resume requires the original matching --expected-seed")
        if not args.resume and subprocess.check_output(
            [
                "rsync",
                "-ani",
                "--no-owner",
                "--no-group",
                str(args.db) + "/",
                f"{args.host}:{job}/db/",
            ]
        ):
            raise RuntimeError("Worker seed differs from source")
        with subprocess.Popen(
            ssh, stdin=subprocess.PIPE, stdout=subprocess.PIPE
        ) as proc:
            try:
                rows = serve(args.root, proc.stdout, proc.stdin)
                proc.stdin.close()
                if proc.wait(timeout=120) != 0:
                    raise RuntimeError("Worker failed")
            except BaseException:
                if proc.poll() is None:
                    proc.terminate()
                raise
        if args.publish:
            publish(args, rows, before)


if __name__ == "__main__":
    if sys.argv[1:2] == ["worker"]:
        del sys.argv[1]
        worker()
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("host")
        parser.add_argument("job")
        parser.add_argument("root", type=Path)
        parser.add_argument("db", type=Path)
        parser.add_argument("collection")
        parser.add_argument("--resume", action="store_true")
        parser.add_argument("--publish", action="store_true")
        parser.add_argument("--expected-seed")
        parser.add_argument("--restore-masters-from-version", type=int)
        run(parser.parse_args())

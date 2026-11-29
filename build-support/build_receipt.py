#!/usr/bin/env python3
"""Wrap a normal build with an exact-artifact, declared-input content receipt.

This is a build-time declaration, not a universal build-system verifier. Only
explicit files and regular files beneath explicit directories are covered.
No source baseline is manufactured retrospectively for an existing artifact.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

MAX_RECEIPT = 4 * 1024 * 1024
MAX_FILES = 8192
MAX_SCOPES = 16
MAX_INPUT = 16 * 1024 * 1024
MAX_TOTAL = 256 * 1024 * 1024
MAX_ARTIFACT = 2 * 1024 * 1024 * 1024
SUFFIX = ".program-build.json"
FIELDS = {
    "schema_version",
    "artifact_sha256",
    "artifact_size",
    "input_root_depth",
    "files",
    "directories",
    "command_sha256",
    "environment",
    "scope",
}
HEX = re.compile(r"[0-9a-f]{64}\Z")
ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,127}\Z")


def identity(value: os.stat_result) -> tuple[int, ...]:
    return (
        value.st_dev,
        value.st_ino,
        value.st_size,
        value.st_mode,
        value.st_uid,
        value.st_mtime_ns,
        value.st_ctime_ns,
    )


def relative(value: str) -> str:
    if (
        not value
        or len(value.encode()) > 512
        or value.startswith("/")
        or any(ord(char) < 32 for char in value)
        or any(part in ("", ".", "..") for part in value.split("/"))
    ):
        raise ValueError(f"not a normalized relative path: {value!r}")
    return value


def no_links(root: Path, name: str, *, missing: bool = False) -> Path:
    path = root
    parts = relative(name).split("/")
    for index, part in enumerate(parts):
        path = path / part
        try:
            info = path.lstat()
        except FileNotFoundError:
            if missing and index == len(parts) - 1:
                return path
            raise
        if stat.S_ISLNK(info.st_mode):
            raise ValueError(f"symlink in declared path: {path}")
        if index < len(parts) - 1 and not stat.S_ISDIR(info.st_mode):
            raise ValueError(f"non-directory ancestor: {path}")
    return path


def digest_file(path: Path, limit: int) -> tuple[str, os.stat_result]:
    descriptor = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, "rb") as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode) or before.st_size > limit:
            raise ValueError(f"not a bounded regular file: {path}")
        digest = hashlib.sha256()
        count = 0
        while block := stream.read(1024 * 1024):
            count += len(block)
            if count > limit:
                raise ValueError(f"file exceeds content limit: {path}")
            digest.update(block)
        if identity(before) != identity(os.fstat(stream.fileno())):
            raise ValueError(f"file changed while hashing: {path}")
        if identity(before) != identity(path.lstat()):
            raise ValueError(f"file was replaced while hashing: {path}")
        return digest.hexdigest(), before


@dataclass
class Snapshot:
    files: list[dict]
    identities: dict[str, tuple[int, ...]]
    directory_identities: dict[str, tuple[int, ...]]


def snapshot(root: Path, inputs: list[str], directories: list[str]) -> Snapshot:
    names = set(inputs)
    directory_ids = {}
    pending = list(directories)
    while pending:
        name = pending.pop()
        path = no_links(root, name)
        info = path.lstat()
        if not stat.S_ISDIR(info.st_mode):
            raise ValueError(f"declared directory is not a directory: {path}")
        if name in directory_ids:
            continue
        if len(directory_ids) >= MAX_FILES:
            raise ValueError("declared directory count exceeds inspection limit")
        directory_ids[name] = identity(info)
        with os.scandir(path) as entries:
            for entry in entries:
                child = relative(f"{name}/{entry.name}")
                mode = entry.stat(follow_symlinks=False).st_mode
                if stat.S_ISDIR(mode):
                    pending.append(child)
                elif stat.S_ISREG(mode):
                    names.add(child)
                else:
                    raise ValueError(f"non-regular entry in declared scope: {child}")
                if len(names) > MAX_FILES or len(pending) + len(directory_ids) > MAX_FILES:
                    raise ValueError("declared input count exceeds inspection limit")
    if not names:
        raise ValueError("at least one declared regular input is required")
    files, ids, total = [], {}, 0
    for name in sorted(names):
        path = no_links(root, name)
        digest, info = digest_file(path, MAX_INPUT)
        if not -(2**63) <= info.st_mtime_ns < 2**63:
            raise ValueError(f"input timestamp outside supported range: {path}")
        total += info.st_size
        if total > MAX_TOTAL:
            raise ValueError("declared input bytes exceed inspection limit")
        files.append(
            {"path": name, "sha256": digest, "size": info.st_size, "mtime_ns": info.st_mtime_ns}
        )
        ids[name] = identity(info)
    result = Snapshot(files, ids, directory_ids)
    ensure_snapshot(root, result)
    return result


def ensure_snapshot(root: Path, value: Snapshot) -> None:
    for name, stamp in {**value.identities, **value.directory_identities}.items():
        if identity(no_links(root, name).lstat()) != stamp:
            raise ValueError(f"declared input changed during build/inspection: {name}")


def strict_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate receipt field: {key}")
        result[key] = value
    return result


def old_receipt(path: Path) -> dict | None:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_uid not in (0, os.getuid())
        or info.st_mode & 0o077
        or info.st_size > MAX_RECEIPT
    ):
        raise ValueError(f"existing receipt is not a protected bounded regular file: {path}")
    descriptor = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, "rb") as stream:
        raw = stream.read(MAX_RECEIPT + 1)
        if (
            len(raw) > MAX_RECEIPT
            or identity(info) != identity(os.fstat(stream.fileno()))
            or identity(info) != identity(path.lstat())
        ):
            raise ValueError("existing receipt changed during inspection")
    value = json.loads(raw, object_pairs_hook=strict_object)
    if not isinstance(value, dict) or set(value) != FIELDS:
        raise ValueError("existing receipt has an unsupported schema")
    if (
        type(value["schema_version"]) is not int
        or value["schema_version"] != 1
        or value["scope"] != "declared-inputs"
        or type(value["input_root_depth"]) is not int
        or not 0 <= value["input_root_depth"] <= 8
        or type(value["artifact_size"]) is not int
        or not 0 <= value["artifact_size"] <= MAX_ARTIFACT
        or not isinstance(value["artifact_sha256"], str)
        or not HEX.fullmatch(value["artifact_sha256"])
        or not isinstance(value["command_sha256"], str)
        or not HEX.fullmatch(value["command_sha256"])
    ):
        raise ValueError("existing receipt has invalid artifact/schema fields")
    files, directories, environment = value["files"], value["directories"], value["environment"]
    if (
        not isinstance(files, list)
        or not 1 <= len(files) <= MAX_FILES
        or not isinstance(directories, list)
        or len(directories) > MAX_SCOPES
        or not isinstance(environment, list)
        or len(environment) > 64
    ):
        raise ValueError("existing receipt has invalid declaration counts")
    names, total = set(), 0
    for item in files:
        if (
            not isinstance(item, dict)
            or set(item) != {"path", "sha256", "size", "mtime_ns"}
            or not isinstance(item["path"], str)
            or relative(item["path"]) in names
            or not isinstance(item["sha256"], str)
            or not HEX.fullmatch(item["sha256"])
            or type(item["size"]) is not int
            or not 0 <= item["size"] <= MAX_INPUT
            or type(item["mtime_ns"]) is not int
            or not -(2**63) <= item["mtime_ns"] < 2**63
        ):
            raise ValueError("existing receipt has invalid file declarations")
        names.add(item["path"])
        total += item["size"]
    if total > MAX_TOTAL or any(not isinstance(name, str) for name in directories):
        raise ValueError("existing receipt declarations exceed bounds")
    if len({relative(name) for name in directories}) != len(directories):
        raise ValueError("existing receipt repeats a directory scope")
    names = set()
    for item in environment:
        if (
            not isinstance(item, dict)
            or set(item) != {"name", "sha256"}
            or not isinstance(item["name"], str)
            or not ENV_NAME.fullmatch(item["name"])
            or item["name"] in names
            or (
                item["sha256"] is not None
                and (not isinstance(item["sha256"], str) or not HEX.fullmatch(item["sha256"]))
            )
        ):
            raise ValueError("existing receipt has invalid environment declarations")
        names.add(item["name"])
    return value


def content_signature(files: list[dict]) -> list[tuple]:
    return [(item["path"], item["sha256"], item["size"]) for item in files]


def write_receipt(path: Path, value: dict) -> None:
    raw = (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()
    if len(raw) > MAX_RECEIPT:
        raise ValueError("generated receipt exceeds size limit")
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            os.fchmod(stream.fileno(), 0o600)
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.lexists(temporary):
            os.unlink(temporary)


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--artifact", action="append", required=True)
    parser.add_argument("--input", action="append", default=[])
    parser.add_argument("--directory", action="append", default=[])
    parser.add_argument("--env", action="append", default=[])
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(arguments)
    try:
        root = args.root.resolve(strict=True)
        command = args.command[1:] if args.command[:1] == ["--"] else args.command
        if root == Path("/") or not root.is_dir() or not command:
            raise ValueError("a source root and an explicit build command are required")
        inputs = sorted({relative(name) for name in args.input})
        directories = sorted({relative(name) for name in args.directory})
        if len(inputs) > MAX_FILES or len(directories) > MAX_SCOPES:
            raise ValueError("declared input/scope count exceeds limit")
        names = sorted({relative(name) for name in args.artifact})
        if len(names) > MAX_SCOPES:
            raise ValueError("artifact count exceeds limit")
        env_names = sorted(set(args.env))
        if len(env_names) > 64 or any(not ENV_NAME.fullmatch(name) for name in env_names):
            raise ValueError("invalid explicit environment names")
        environment = [
            {
                "name": name,
                "sha256": hashlib.sha256(os.environ[name].encode()).hexdigest()
                if name in os.environ
                else None,
            }
            for name in env_names
        ]
        command_digest = hashlib.sha256(
            json.dumps(command, separators=(",", ":")).encode()
        ).hexdigest()
        before = snapshot(root, inputs, directories)
        artifacts = []
        for name in names:
            path = root / name
            if len(path.parent.relative_to(root).parts) > 8:
                raise ValueError("artifact is too deeply nested")
            # Parents may be created by the build, but existing components must
            # not redirect the build/receipt through symlinks.
            ancestor = root
            for component in name.split("/"):
                ancestor = ancestor / component
                if ancestor.is_symlink():
                    raise ValueError(f"symlink in artifact path: {ancestor}")
            prior = digest_file(path, MAX_ARTIFACT)[0] if path.exists() else None
            receipt_path = Path(str(path) + SUFFIX)
            prior_receipt = old_receipt(receipt_path)
            receipt_identity = identity(receipt_path.lstat()) if prior_receipt is not None else None
            artifacts.append((name, prior, prior_receipt, receipt_identity))
        result = subprocess.run(command, cwd=root, check=False)
        if result.returncode:
            return result.returncode if result.returncode > 0 else 1
        after = snapshot(root, inputs, directories)
        if before != after:
            raise ValueError("declared input content, membership or identity changed during build")
        ensure_snapshot(root, before)
        ready = []
        for name, prior, prior_receipt, receipt_identity in artifacts:
            path = no_links(root, name)
            receipt_path = Path(str(path) + SUFFIX)
            current_receipt_identity = (
                identity(receipt_path.lstat()) if os.path.lexists(receipt_path) else None
            )
            if current_receipt_identity != receipt_identity:
                raise ValueError("existing receipt changed during build")
            digest, info = digest_file(path, MAX_ARTIFACT)
            record = {
                "schema_version": 1,
                "artifact_sha256": digest,
                "artifact_size": info.st_size,
                "input_root_depth": len(path.parent.relative_to(root).parts),
                "files": after.files,
                "directories": directories,
                "command_sha256": command_digest,
                "environment": environment,
                "scope": "declared-inputs",
            }
            if digest == prior:
                if (
                    prior_receipt is None
                    or {key: prior_receipt[key] for key in FIELDS - {"files"}}
                    != {key: record[key] for key in FIELDS - {"files"}}
                    or content_signature(prior_receipt["files"])
                    != content_signature(record["files"])
                ):
                    raise ValueError(
                        f"unchanged output has no valid current receipt; refusing retroactive baseline: {name}"
                    )
                # Keep the original build baseline and receipt identity.
                continue
            ready.append((Path(str(path) + SUFFIX), record, info, path))
        ensure_snapshot(root, after)
        for receipt_path, record, stamp, path in ready:
            if identity(path.lstat()) != identity(stamp):
                raise ValueError("artifact changed before receipt publication")
            write_receipt(receipt_path, record)
        return 0
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"build receipt: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

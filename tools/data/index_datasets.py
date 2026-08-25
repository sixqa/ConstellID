"""Build and inspect the dataset-level catalogue."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10
    import tomli as tomllib


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _load_registry(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        registry = tomllib.load(handle)
    if registry.get("schema_version") != 1:
        raise ValueError(f"Unsupported registry schema in {path}")
    entries = registry.get("dataset", [])
    ids = [entry.get("id") for entry in entries]
    if not entries or any(not value for value in ids) or len(ids) != len(set(ids)):
        raise ValueError("Dataset registry must contain unique, non-empty ids")
    return registry


def _resolve_root(configured_root: str) -> Path:
    root = Path(configured_root)
    if root.is_absolute():
        return root.resolve()
    return (_project_root() / root).resolve()


def _iter_files(path: Path) -> Iterable[Path]:
    if path.is_file():
        yield path
    elif path.is_dir():
        for parent, directories, files in os.walk(path):
            directories.sort()
            for name in sorted(files):
                yield Path(parent) / name


def _summarize(data_root: Path, entry: dict[str, Any]) -> dict[str, Any]:
    relative_root = Path(entry["path"])
    absolute_root = (data_root / relative_root).resolve()
    if not absolute_root.is_relative_to(data_root):
        raise ValueError(f"Dataset path escapes the data root: {relative_root}")

    extensions: Counter[str] = Counter()
    total_bytes = 0
    file_count = 0
    fingerprint = hashlib.sha256()

    if absolute_root.exists():
        for file_path in _iter_files(absolute_root):
            stat = file_path.stat()
            relative_file = file_path.relative_to(data_root).as_posix()
            extension = file_path.suffix.lower() or "<none>"
            extensions[extension] += 1
            file_count += 1
            total_bytes += stat.st_size
            fingerprint.update(relative_file.encode("utf-8"))
            fingerprint.update(b"\0")
            fingerprint.update(str(stat.st_size).encode("ascii"))
            fingerprint.update(b"\n")

    return {
        "id": entry["id"],
        "path": relative_root.as_posix(),
        "role": entry["role"],
        "description": entry["description"],
        "exists": absolute_root.exists(),
        "file_count": file_count,
        "total_bytes": total_bytes,
        "extensions": dict(sorted(extensions.items())),
        "fingerprint": fingerprint.hexdigest(),
    }


def build_index(registry_path: Path, output_path: Path | None) -> int:
    registry_path = registry_path.resolve()
    registry = _load_registry(registry_path)
    data_root = _resolve_root(registry["root"])
    data_root.mkdir(parents=True, exist_ok=True)
    output_path = (output_path or data_root / "dataset_index.json").resolve()

    summaries = [_summarize(data_root, entry) for entry in registry["dataset"]]
    payload = {
        "schema_version": registry["schema_version"],
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "data_root": str(data_root),
        "registry": str(registry_path),
        "dataset_count": len(summaries),
        "file_count": sum(item["file_count"] for item in summaries),
        "total_bytes": sum(item["total_bytes"] for item in summaries),
        "missing_datasets": [item["id"] for item in summaries if not item["exists"]],
        "datasets": summaries,
    }
    temporary_output = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary_output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary_output, output_path)

    print(f"Indexed {len(summaries)} datasets ({payload['file_count']:,} files total)")
    print(f"Summary: {output_path}")
    if payload["missing_datasets"]:
        print("Missing: " + ", ".join(payload["missing_datasets"]), file=sys.stderr)
        return 1
    return 0


def list_datasets(index_path: Path) -> int:
    if not index_path.exists():
        raise FileNotFoundError(f"Build the dataset index first: {index_path}")
    payload = json.loads(index_path.read_text(encoding="utf-8"))
    for item in payload["datasets"]:
        state = "ok" if item["exists"] else "missing"
        print(
            f"{item['id']:24} {item['role']:14} {state:7} "
            f"{item['file_count']:8,d} {item['total_bytes']:14,d}  {item['path']}"
        )
    return int(bool(payload["missing_datasets"]))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--registry",
        type=Path,
        default=_project_root() / "configs" / "datasets.toml",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    build = subparsers.add_parser("build", help="rebuild the JSON dataset summary")
    build.add_argument("--output", type=Path)

    listing = subparsers.add_parser("list", help="list registered datasets")
    listing.add_argument("--index", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    registry = _load_registry(args.registry.resolve())
    data_root = _resolve_root(registry["root"])
    if args.command == "build":
        return build_index(args.registry, args.output)
    return list_datasets(args.index or data_root / "dataset_index.json")


if __name__ == "__main__":
    raise SystemExit(main())

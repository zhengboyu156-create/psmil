#!/usr/bin/env python3
"""Hash the BRACS feature and zoom-map files referenced by the five splits."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

DATASETS = {
    "BRACS7": Path(r"C:\Users\Administrator\Desktop\new spilt"),
    "BRACS3": Path(r"C:\Users\Administrator\Desktop\实验结果汇总\bracs3-conch\数据划分task_bracs_multires_3class_100"),
}
SCALES = ("5x", "10x", "20x")
FEATURE_ROOT = Path(r"D:\数据---------------------------------------------------------------------\bracs\bracs-conch")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_split(path: Path) -> dict[str, list[str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not {"train", "val", "test"}.issubset(set(reader.fieldnames or ())):
            raise ValueError(f"Unexpected split columns in {path}: {reader.fieldnames}")
        result = {role: [] for role in ("train", "val", "test")}
        for row in reader:
            for role in result:
                value = (row.get(role) or "").strip()
                if value:
                    result[role].append(value)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", required=True, type=Path)
    args = parser.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)

    dataset_ids: dict[str, set[str]] = {}
    split_records: dict[str, Any] = {}
    for dataset, split_dir in DATASETS.items():
        ids: set[str] = set()
        folds: dict[str, Any] = {}
        for fold in range(5):
            split_path = split_dir / f"splits_{fold}.csv"
            if not split_path.is_file():
                raise FileNotFoundError(split_path)
            membership = read_split(split_path)
            for values in membership.values():
                ids.update(values)
            folds[str(fold)] = {
                "counts": {role: len(values) for role, values in membership.items()},
                "split_csv": str(split_path),
                "split_csv_bytes": split_path.stat().st_size,
                "split_csv_sha256": sha256(split_path),
            }
        dataset_ids[dataset] = ids
        split_records[dataset] = {"split_dir": str(split_dir), "five_split_union_count": len(ids), "folds": folds}

    combined_ids = set.union(*dataset_ids.values())
    per_path_hash: dict[Path, tuple[int, str]] = {}
    records: list[dict[str, Any]] = []
    for dataset, ids in dataset_ids.items():
        for slide_id in sorted(ids):
            paths = [("feature", scale, FEATURE_ROOT / f"pt_files_{scale}" / f"{slide_id}.pt") for scale in SCALES]
            paths.append(("map_info", "multi_zoom_map", FEATURE_ROOT / "multi_zoom_map" / f"{slide_id}_map_info.pt"))
            for kind, scale, path in paths:
                if not path.is_file():
                    raise FileNotFoundError(path)
                if path not in per_path_hash:
                    print(f"hashing {len(per_path_hash)+1} / {len(combined_ids)*4}: {path.name}", flush=True) if (len(per_path_hash) + 1) % 100 == 0 else None
                    per_path_hash[path] = (path.stat().st_size, sha256(path))
                size, digest = per_path_hash[path]
                records.append({"dataset": dataset, "asset_type": kind, "scale": scale, "slide_id": slide_id, "path": str(path), "bytes": size, "sha256": digest})

    manifest_path = args.output_root / "feature_cache_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=["dataset", "asset_type", "scale", "slide_id", "path", "bytes", "sha256"])
        writer.writeheader()
        writer.writerows(records)
    summary = {
        "feature_root": str(FEATURE_ROOT),
        "datasets": split_records,
        "unique_slide_ids_hashed": len(combined_ids),
        "unique_asset_files_hashed": len(per_path_hash),
        "unique_asset_total_bytes": sum(size for size, _ in per_path_hash.values()),
        "dataset_asset_rows": len(records),
        "identical_split_unions": len({tuple(sorted(x)) for x in dataset_ids.values()}) == 1,
        "feature_cache_manifest": str(manifest_path),
        "feature_cache_manifest_bytes": manifest_path.stat().st_size,
        "feature_cache_manifest_sha256": sha256(manifest_path),
    }
    summary_path = args.output_root / "feature_cache_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()

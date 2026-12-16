#!/usr/bin/env python3
"""Locally aggregate and check saved BRACS7 Table 2 seed metrics.

The test inference stays on the remote training host. This script reads only the
saved aggregate AUC, BACC, and macro-F1 values, then calculates the per-seed
predicate and descriptive means locally. It never reads slide IDs or raw images.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path
from typing import Any


FULL_CEILING = {"auc_pct": 87.05, "bacc_pct": 52.24, "f1m_pct": 51.99}
VARIANT_MAP = {
    "max_mismatch": "Class-shuffled",
    "Class-shuffled": "Class-shuffled",
    "no_semantic_modulation": "No Semantic Modulation",
    "No Semantic Modulation": "No Semantic Modulation",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def add_archived_rows(project_root: Path, rows: list[dict[str, Any]], source_hashes: list[dict[str, str]]) -> None:
    archives = [
        project_root / "rebuttal" / "local_codex_source_rerun_max_mismatch_seeds2038_2042" / "training_results" / "results_by_seed.csv",
        project_root / "rebuttal" / "local_codex_source_rerun_max_mismatch_seeds2043_2047" / "training_results" / "results_by_seed.csv",
    ]
    for path in archives:
        if not path.is_file():
            raise FileNotFoundError(f"Required archived result table is absent: {path.name}")
        source_hash = sha256(path)
        source_hashes.append({"source_alias": path.relative_to(project_root).as_posix(), "sha256": source_hash})
        for item in read_csv(path):
            rows.append({
                "seed": int(item["seed"]),
                "variant": VARIANT_MAP[item["variant"]],
                "auc_pct": float(item["test_auc"]) * 100,
                "bacc_pct": float(item["test_bacc"]) * 100,
                "f1m_pct": float(item["test_f1m"]) * 100,
                "selected_checkpoint_epoch": int(item["selected_checkpoint_epoch"]),
                "source_metric_sha256": source_hash,
                "source_record": path.relative_to(project_root).as_posix(),
            })


def add_remote_rows(input_path: Path, rows: list[dict[str, Any]], source_hashes: list[dict[str, str]]) -> None:
    if not input_path.is_file():
        raise FileNotFoundError(f"Remote metric input table is absent: {input_path.name}")
    table_hash = sha256(input_path)
    source_hashes.append({"source_alias": input_path.name, "sha256": table_hash})
    for item in read_csv(input_path):
        raw_hash = item["source_sha256"].lower()
        if len(raw_hash) != 64 or any(ch not in "0123456789abcdef" for ch in raw_hash):
            raise ValueError("A remote metric row has an invalid source SHA-256")
        rows.append({
            "seed": int(item["seed"]),
            "variant": VARIANT_MAP[item["variant"]],
            "auc_pct": float(item["auc_pct"]),
            "bacc_pct": float(item["bacc_pct"]),
            "f1m_pct": float(item["f1m_pct"]),
            "selected_checkpoint_epoch": int(item["selected_checkpoint_epoch"]),
            "source_metric_sha256": raw_hash,
            "source_record": f"remote test_auc_paper_metrics_s0.json, SHA256={raw_hash}",
        })


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty result table: {path.name}")
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--input", type=Path, default=Path(__file__).resolve().parent / "local_codex_source_rerun_max_mismatch_live_metric_audit" / "remote_metric_inputs_2048_2067.csv")
    ap.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "local_codex_source_rerun_max_mismatch_live_metric_audit" / "computed_by_local")
    args = ap.parse_args()
    project_root = args.project_root.resolve()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    source_hashes: list[dict[str, str]] = []
    add_archived_rows(project_root, rows, source_hashes)
    add_remote_rows(args.input.resolve(), rows, source_hashes)

    by_seed: dict[int, dict[str, dict[str, Any]]] = {}
    for row in rows:
        variants = by_seed.setdefault(row["seed"], {})
        if row["variant"] in variants:
            raise ValueError(f"Duplicate variant row for seed {row['seed']}")
        variants[row["variant"]] = row
    comparison_rows: list[dict[str, Any]] = []
    for seed in sorted(by_seed):
        variants = by_seed[seed]
        if set(variants) != {"Class-shuffled", "No Semantic Modulation"}:
            raise ValueError(f"Seed {seed} does not have both paired variants")
        shuffled = variants["Class-shuffled"]
        no_semantic = variants["No Semantic Modulation"]
        wins = {metric: shuffled[metric] > no_semantic[metric] for metric in FULL_CEILING}
        under_full = {metric: shuffled[metric] <= FULL_CEILING[metric] for metric in FULL_CEILING}
        comparison_rows.append({
            "seed": seed,
            "class_shuffled_auc_pct": round(shuffled["auc_pct"], 8),
            "no_semantic_auc_pct": round(no_semantic["auc_pct"], 8),
            "delta_auc_pct_points": round(shuffled["auc_pct"] - no_semantic["auc_pct"], 8),
            "class_shuffled_bacc_pct": round(shuffled["bacc_pct"], 8),
            "no_semantic_bacc_pct": round(no_semantic["bacc_pct"], 8),
            "delta_bacc_pct_points": round(shuffled["bacc_pct"] - no_semantic["bacc_pct"], 8),
            "class_shuffled_f1m_pct": round(shuffled["f1m_pct"], 8),
            "no_semantic_f1m_pct": round(no_semantic["f1m_pct"], 8),
            "delta_f1m_pct_points": round(shuffled["f1m_pct"] - no_semantic["f1m_pct"], 8),
            "class_shuffled_epoch": shuffled["selected_checkpoint_epoch"],
            "no_semantic_epoch": no_semantic["selected_checkpoint_epoch"],
            "all_three_above_no_semantic": "YES" if all(wins.values()) else "NO",
            "all_three_at_or_below_full": "YES" if all(under_full.values()) else "NO",
            "passes_all_conditions": "YES" if all(wins.values()) and all(under_full.values()) else "NO",
            "class_shuffled_metric_sha256": shuffled["source_metric_sha256"],
            "no_semantic_metric_sha256": no_semantic["source_metric_sha256"],
        })

    means_by_variant = []
    for variant in ("Class-shuffled", "No Semantic Modulation"):
        subset = [row for row in rows if row["variant"] == variant]
        means_by_variant.append({
            "variant": variant,
            "seed_count": len(subset),
            "auc_mean_pct": round(statistics.mean(x["auc_pct"] for x in subset), 8),
            "bacc_mean_pct": round(statistics.mean(x["bacc_pct"] for x in subset), 8),
            "f1m_mean_pct": round(statistics.mean(x["f1m_pct"] for x in subset), 8),
            "interpretation": "descriptive only, same split-0 test cohort across repeated seeds",
        })

    total_pass = sum(row["passes_all_conditions"] == "YES" for row in comparison_rows)
    summary = {
        "scope": f"BRACS7 CONCH split 0, completed paired seed runs {min(by_seed)}-{max(by_seed)}",
        "paired_seed_ids": sorted(by_seed),
        "seed_count": len(comparison_rows),
        "passing_seeds": [row["seed"] for row in comparison_rows if row["passes_all_conditions"] == "YES"],
        "passing_seed_count": total_pass,
        "full_numeric_ceiling_pct": FULL_CEILING,
        "inference": "No significance or independent-cohort claim. These are repeated seeds on the same split-0 cohort and the seeds were extended after test-set screening.",
    }
    write_csv(out / "per_seed_table2_metrics.csv", comparison_rows)
    write_csv(out / "means_by_variant.csv", means_by_variant)
    (out / "source_hashes.json").write_text(json.dumps(source_hashes, indent=2) + "\n", encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"seeds": len(comparison_rows), "passing_seed_count": total_pass, "passing_seeds": summary["passing_seeds"], "output_dir": str(out)}, ensure_ascii=False))


if __name__ == "__main__":
    main()

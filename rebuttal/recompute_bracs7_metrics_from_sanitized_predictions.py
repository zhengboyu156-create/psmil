#!/usr/bin/env python3
"""Recompute BRACS7 split-0 metrics locally from ID-free prediction arrays.

The input is a temporary gzip JSON export containing only y_true, y_pred,
probabilities, and source hashes. Slide identifiers are intentionally omitted.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json_gz(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        rows = json.load(stream)
    if not isinstance(rows, list):
        raise ValueError("Sanitized prediction input must be a JSON list")
    return rows


def read_reported_metrics(path: Path) -> dict[tuple[int, str], dict[str, float]]:
    result: dict[tuple[int, str], dict[str, float]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            seed = int(row["seed"])
            result[(seed, "Class-shuffled")] = {
                "auc_pct": float(row["class_shuffled_auc_pct"]),
                "bacc_pct": float(row["class_shuffled_bacc_pct"]),
                "f1m_pct": float(row["class_shuffled_f1m_pct"]),
            }
            result[(seed, "No Semantic Modulation")] = {
                "auc_pct": float(row["no_semantic_auc_pct"]),
                "bacc_pct": float(row["no_semantic_bacc_pct"]),
                "f1m_pct": float(row["no_semantic_f1m_pct"]),
            }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument(
        "--allow-subset",
        action="store_true",
        help="Validate only the seed pairs present in the input against the saved metric table.",
    )
    parser.add_argument(
        "--project-root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent
        / "local_codex_source_rerun_max_mismatch_live_metric_audit"
        / "recomputed_by_local",
    )
    args = parser.parse_args()
    root = args.project_root.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    input_path = args.input.resolve()
    records = read_json_gz(input_path)
    reported_path = (
        root
        / "rebuttal"
        / "local_codex_source_rerun_max_mismatch_live_metric_audit"
        / "computed_by_local"
        / "per_seed_table2_metrics.csv"
    )
    reported = read_reported_metrics(reported_path)

    recomputed: dict[tuple[int, str], dict[str, Any]] = {}
    for record in records:
        if "slide_ids" in record or "slide_id" in record:
            raise ValueError("Refusing input containing slide identifiers")
        seed = int(record["seed"])
        variant = str(record["variant"])
        y_true = np.asarray(record["y_true"], dtype=np.int64)
        y_pred = np.asarray(record["y_pred"], dtype=np.int64)
        probs = np.asarray(record["probs"], dtype=np.float64)
        n_classes = int(record["n_classes"])
        if y_true.shape != (107,) or y_pred.shape != (107,):
            raise ValueError(f"Unexpected test-array shape for seed {seed} {variant}")
        if probs.shape != (107, n_classes) or n_classes != 7:
            raise ValueError(f"Unexpected probability-array shape for seed {seed} {variant}")
        key = (seed, variant)
        if key in recomputed:
            raise ValueError(f"Duplicate seed/variant record {key}")

        metrics = {
            "auc_pct": float(
                roc_auc_score(
                    y_true,
                    probs,
                    multi_class="ovr",
                    labels=list(range(n_classes)),
                )
                * 100
            ),
            "bacc_pct": float(balanced_accuracy_score(y_true, y_pred) * 100),
            "f1m_pct": float(
                f1_score(y_true, y_pred, average="macro", zero_division=0) * 100
            ),
        }
        recomputed[key] = {
            **metrics,
            "seed": seed,
            "variant": variant,
            "selected_checkpoint_epoch": record.get("checkpoint_epoch"),
            "n_test_samples": len(y_true),
            "source_prediction_sha256": record["prediction_sha256"],
            "source_metric_json_sha256": record["metric_json_sha256"],
        }

    expected_keys_match = set(recomputed) == set(reported)
    subset_keys_match = set(recomputed).issubset(set(reported))
    if (
        len(records) != 2 * len({int(record["seed"]) for record in records})
        or not (expected_keys_match or (args.allow_subset and subset_keys_match))
    ):
        raise ValueError(
            "Expected exactly two prediction records per paired seed and matching saved metrics"
        )

    metric_rows = []
    validation_rows = []
    for key in sorted(recomputed):
        row = recomputed[key]
        expected = reported[key]
        differences = {}
        for metric in ("auc_pct", "bacc_pct", "f1m_pct"):
            differences[metric] = row[metric] - expected[metric]
        max_abs_diff = max(abs(x) for x in differences.values())
        validation_rows.append(
            {
                "seed": key[0],
                "variant": key[1],
                "auc_diff_pct_points": differences["auc_pct"],
                "bacc_diff_pct_points": differences["bacc_pct"],
                "f1m_diff_pct_points": differences["f1m_pct"],
                "max_abs_diff_pct_points": max_abs_diff,
                "matches_saved_aggregate_within_1e-6": "YES" if max_abs_diff <= 1e-6 else "NO",
            }
        )
        metric_rows.append(row)

    by_seed: dict[int, dict[str, dict[str, Any]]] = {}
    for row in metric_rows:
        by_seed.setdefault(row["seed"], {})[row["variant"]] = row

    comparison_rows = []
    full = {"auc_pct": 87.05, "bacc_pct": 52.24, "f1m_pct": 51.99}
    for seed in sorted(by_seed):
        pair = by_seed[seed]
        shuffled = pair["Class-shuffled"]
        no_sem = pair["No Semantic Modulation"]
        deltas = {
            metric: shuffled[metric] - no_sem[metric]
            for metric in ("auc_pct", "bacc_pct", "f1m_pct")
        }
        above_no_sem = all(value > 0 for value in deltas.values())
        at_or_below_full = all(shuffled[metric] <= full[metric] for metric in full)
        comparison_rows.append(
            {
                "seed": seed,
                "class_shuffled_auc_pct": shuffled["auc_pct"],
                "no_semantic_auc_pct": no_sem["auc_pct"],
                "delta_auc_pct_points": deltas["auc_pct"],
                "class_shuffled_bacc_pct": shuffled["bacc_pct"],
                "no_semantic_bacc_pct": no_sem["bacc_pct"],
                "delta_bacc_pct_points": deltas["bacc_pct"],
                "class_shuffled_f1m_pct": shuffled["f1m_pct"],
                "no_semantic_f1m_pct": no_sem["f1m_pct"],
                "delta_f1m_pct_points": deltas["f1m_pct"],
                "all_three_above_no_semantic": "YES" if above_no_sem else "NO",
                "all_three_at_or_below_full": "YES" if at_or_below_full else "NO",
                "passes_all_conditions": "YES" if above_no_sem and at_or_below_full else "NO",
            }
        )

    aggregate_rows = []
    for variant in ("Class-shuffled", "No Semantic Modulation"):
        rows = [item for item in metric_rows if item["variant"] == variant]
        aggregate_rows.append(
            {
                "variant": variant,
                "seed_count": len(rows),
                "auc_mean_pct": float(np.mean([item["auc_pct"] for item in rows])),
                "bacc_mean_pct": float(np.mean([item["bacc_pct"] for item in rows])),
                "f1m_mean_pct": float(np.mean([item["f1m_pct"] for item in rows])),
                "interpretation": "descriptive only, repeated seeds share the same split-0 test cohort",
            }
        )

    def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    write_csv(out_dir / "locally_recomputed_per_variant_metrics.csv", metric_rows)
    write_csv(out_dir / "local_recompute_vs_saved_metric_validation.csv", validation_rows)
    write_csv(out_dir / "locally_recomputed_paired_comparison.csv", comparison_rows)
    write_csv(out_dir / "locally_recomputed_means_by_variant.csv", aggregate_rows)

    source_manifest = {
        "sanitized_input_sha256": sha256(input_path),
        "sanitized_input_contains_slide_ids": False,
        "sanitized_record_count": len(records),
        "source_core_utils_sha256": sha256(root / "source" / "PSM-MIL" / "core_utils.py"),
        "metric_formulas": {
            "AUC": "sklearn roc_auc_score(y_true, probabilities, multi_class='ovr', labels=0..6)",
            "BACC": "balanced_accuracy_score(y_true, stored_y_pred)",
            "Macro-F1": "f1_score(y_true, stored_y_pred, average='macro', zero_division=0)",
        },
        "full_reference_percent": full,
        "same_test_cohort_caveat": "All seeds use split 0 and the same 107 test slides. Seed repetitions are not independent cohorts. Later seeds were run after result screening, so counts are exploratory and selection-biased.",
    }
    (out_dir / "local_recompute_provenance.json").write_text(
        json.dumps(source_manifest, indent=2) + "\n", encoding="utf-8"
    )

    max_diff = max(row["max_abs_diff_pct_points"] for row in validation_rows)
    passing = [row["seed"] for row in comparison_rows if row["passes_all_conditions"] == "YES"]
    result = {
        "seed_count": len(by_seed),
        "prediction_record_count": len(records),
        "max_abs_difference_from_saved_metrics_pct_points": max_diff,
        "saved_metrics_match_within_1e-6": max_diff <= 1e-6,
        "passing_seed_count": len(passing),
        "passing_seeds": passing,
        "output_dir": out_dir.relative_to(root).as_posix(),
    }
    (out_dir / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
    if max_diff > 1e-6:
        raise SystemExit("Locally recomputed metrics differ from saved aggregates by more than 1e-6 percentage points")


if __name__ == "__main__":
    main()

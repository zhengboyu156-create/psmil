#!/usr/bin/env python3
"""Audit an older BRACS7 five-fold shuffled-text ablation archive.

This script reads local prediction JSON files, but writes only aggregate metrics,
configuration checks, and SHA-256 hashes. Slide identifiers and prediction arrays
are never copied into the audit outputs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

FULL_TABLE2 = {"auc_pct": 87.05, "bacc_pct": 52.24, "macro_f1_pct": 51.99}
VARIANTS = {
    "class_shuffled": "类别打乱文本原型",
    "no_semantic_modulation": "去除文本门控",
    "full": "完整模型",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_config(folder: Path) -> dict[str, Any]:
    path = folder / "debug_logs" / "run_config.json"
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def load_fold(folder: Path, fold: int) -> tuple[dict[str, float], dict[str, Any], str, str]:
    pred_path = folder / f"test_auc_detailed_preds_s{fold}.json"
    metric_path = folder / f"test_auc_paper_metrics_s{fold}.json"
    with pred_path.open("r", encoding="utf-8") as stream:
        record = json.load(stream)
    with metric_path.open("r", encoding="utf-8") as stream:
        saved = json.load(stream)

    y_true = np.asarray(record["y_true"], dtype=np.int64)
    y_pred = np.asarray(record["y_pred"], dtype=np.int64)
    probs = np.asarray(record["probs"], dtype=np.float64)
    n_classes = int(record["n_classes"])
    if n_classes != 7 or y_true.ndim != 1 or y_pred.shape != y_true.shape:
        raise ValueError(f"Unexpected label shape or class count in {pred_path.name}")
    if probs.shape != (len(y_true), 7):
        raise ValueError(f"Unexpected probability shape in {pred_path.name}")

    metrics = {
        "auc_pct": float(100 * roc_auc_score(y_true, probs, multi_class="ovr", labels=list(range(7)))),
        "bacc_pct": float(100 * balanced_accuracy_score(y_true, y_pred)),
        "macro_f1_pct": float(100 * f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }
    return metrics, saved, sha256(pred_path), sha256(metric_path)


def audit_content_shuffle_with_mismatched_budget(source_root: Path, out_dir: Path) -> dict[str, Any]:
    """Check a later class-shuffled run against the older no-gate run, separately.

    The split and seed are aligned, while early stopping differs. Keep this as an
    ineligible historical screen and expose the mismatch in the saved record.
    """
    shuffled_folder = (
        source_root.parent
        / "文本内容有效性消融"
        / "BRACS7_CONCH_TEXTCTRL_CLASS_SHUFFLED_TEXT_s2021"
    )
    no_gate_folder = source_root / "去除文本门控"
    shuffled_config = load_config(shuffled_folder)
    no_gate_config = load_config(no_gate_folder)
    shuffled_args = shuffled_config.get("args", {})
    no_gate_args = no_gate_config.get("args", {})

    rows: list[dict[str, Any]] = []
    same_splits = True
    same_test_order = True
    for fold in range(5):
        shuffled_split = shuffled_folder / f"splits_{fold}.csv"
        no_gate_split = no_gate_folder / f"splits_{fold}.csv"
        shuffled_split_hash = sha256(shuffled_split)
        no_gate_split_hash = sha256(no_gate_split)
        same_splits &= shuffled_split_hash == no_gate_split_hash

        shuffled, _, shuffled_pred_hash, shuffled_metric_hash = load_fold(shuffled_folder, fold)
        no_gate, _, no_gate_pred_hash, no_gate_metric_hash = load_fold(no_gate_folder, fold)
        with (shuffled_folder / f"test_auc_detailed_preds_s{fold}.json").open("r", encoding="utf-8") as stream:
            shuffled_ids = json.load(stream)["slide_ids"]
        with (no_gate_folder / f"test_auc_detailed_preds_s{fold}.json").open("r", encoding="utf-8") as stream:
            no_gate_ids = json.load(stream)["slide_ids"]
        same_test_order &= shuffled_ids == no_gate_ids

        deltas = {key: shuffled[key] - no_gate[key] for key in FULL_TABLE2}
        numeric_pass = all(deltas[key] > 0 for key in deltas) and all(
            shuffled[key] <= FULL_TABLE2[key] for key in FULL_TABLE2
        )
        budget_match = (
            shuffled_args.get("max_epochs") == no_gate_args.get("max_epochs")
            and shuffled_args.get("early_stopping") == no_gate_args.get("early_stopping")
        )
        rows.append({
            "fold": fold,
            "n_test_samples": len(shuffled_ids),
            "class_shuffled_auc_pct": shuffled["auc_pct"],
            "class_shuffled_bacc_pct": shuffled["bacc_pct"],
            "class_shuffled_macro_f1_pct": shuffled["macro_f1_pct"],
            "no_semantic_modulation_auc_pct": no_gate["auc_pct"],
            "no_semantic_modulation_bacc_pct": no_gate["bacc_pct"],
            "no_semantic_modulation_macro_f1_pct": no_gate["macro_f1_pct"],
            "delta_auc_pct_points": deltas["auc_pct"],
            "delta_bacc_pct_points": deltas["bacc_pct"],
            "delta_macro_f1_pct_points": deltas["macro_f1_pct"],
            "numeric_screen_pass": numeric_pass,
            "same_test_split": shuffled_split_hash == no_gate_split_hash,
            "same_test_slide_order": shuffled_ids == no_gate_ids,
            "same_training_budget": budget_match,
            "eligible_for_matched_protocol_count": False,
            "class_shuffled_split_sha256": shuffled_split_hash,
            "no_gate_split_sha256": no_gate_split_hash,
            "class_shuffled_prediction_sha256": shuffled_pred_hash,
            "class_shuffled_metric_sha256": shuffled_metric_hash,
            "no_gate_prediction_sha256": no_gate_pred_hash,
            "no_gate_metric_sha256": no_gate_metric_hash,
        })

    csv_path = out_dir / "historical_bracs7_2021_text_content_vs_earlystop_no_gate.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "archive_label": "seed 2021 class-shuffled text-content run compared with older no-text-gate run",
        "folds": 5,
        "numeric_passes_before_configuration_check": sum(bool(row["numeric_screen_pass"]) for row in rows),
        "eligible_pairs_for_matched_protocol_count": 0,
        "all_test_split_files_match": same_splits,
        "all_test_slide_orders_match": same_test_order,
        "class_shuffled_max_epochs": shuffled_args.get("max_epochs"),
        "class_shuffled_early_stopping": shuffled_args.get("early_stopping"),
        "no_gate_max_epochs": no_gate_args.get("max_epochs"),
        "no_gate_early_stopping": no_gate_args.get("early_stopping"),
        "full_table2_reference_percent": FULL_TABLE2,
        "interpretation": "One fold passes the numerical screen, but the class-shuffled run disabled early stopping while the no-gate run enabled it. Keep the candidate separate and do not count it as a matched-budget seed pair.",
        "outputs_exclude_slide_ids_and_prediction_arrays": True,
        "csv_sha256": sha256(csv_path),
    }
    summary_path = out_dir / "historical_bracs7_2021_text_content_vs_earlystop_no_gate_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    source_root = args.source_root.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    folders = {key: source_root / name for key, name in VARIANTS.items()}
    configs = {key: load_config(folder) for key, folder in folders.items()}
    args_by_variant = {key: config.get("args", {}) for key, config in configs.items()}

    rows: list[dict[str, Any]] = []
    max_saved_difference = 0.0
    same_split_hashes = True
    same_test_slide_order = True
    for fold in range(5):
        split_paths = [folders[key] / f"splits_{fold}.csv" for key in VARIANTS]
        split_hashes = [sha256(path) for path in split_paths]
        same_split_hashes &= len(set(split_hashes)) == 1

        metrics_by_variant: dict[str, dict[str, float]] = {}
        hashes_by_variant: dict[str, dict[str, str]] = {}
        slide_ids_by_variant: dict[str, list[str]] = {}
        for key in ("class_shuffled", "no_semantic_modulation"):
            metrics, saved, pred_hash, metric_hash = load_fold(folders[key], fold)
            max_saved_difference = max(
                max_saved_difference,
                abs(metrics["auc_pct"] - 100 * float(saved["auc"])),
                abs(metrics["bacc_pct"] - 100 * float(saved["balanced_accuracy"])),
                abs(metrics["macro_f1_pct"] - 100 * float(saved["f1_macro"])),
            )
            metrics_by_variant[key] = metrics
            hashes_by_variant[key] = {"prediction": pred_hash, "metric": metric_hash}
            with (folders[key] / f"test_auc_detailed_preds_s{fold}.json").open("r", encoding="utf-8") as stream:
                slide_ids_by_variant[key] = json.load(stream)["slide_ids"]
        same_test_slide_order &= slide_ids_by_variant["class_shuffled"] == slide_ids_by_variant["no_semantic_modulation"]

        shuffled = metrics_by_variant["class_shuffled"]
        no_semantic = metrics_by_variant["no_semantic_modulation"]
        deltas = {key: shuffled[key] - no_semantic[key] for key in FULL_TABLE2}
        all_better = all(deltas[key] > 0 for key in deltas)
        within_full = all(shuffled[key] <= FULL_TABLE2[key] for key in FULL_TABLE2)
        rows.append({
            "fold": fold,
            "n_test_samples": len(slide_ids_by_variant["class_shuffled"]),
            "class_shuffled_auc_pct": shuffled["auc_pct"],
            "class_shuffled_bacc_pct": shuffled["bacc_pct"],
            "class_shuffled_macro_f1_pct": shuffled["macro_f1_pct"],
            "no_semantic_auc_pct": no_semantic["auc_pct"],
            "no_semantic_bacc_pct": no_semantic["bacc_pct"],
            "no_semantic_macro_f1_pct": no_semantic["macro_f1_pct"],
            "delta_auc_pct_points": deltas["auc_pct"],
            "delta_bacc_pct_points": deltas["bacc_pct"],
            "delta_macro_f1_pct_points": deltas["macro_f1_pct"],
            "class_shuffled_better_on_all_three": all_better,
            "class_shuffled_at_or_below_table2_full_on_all_three": within_full,
            "screen_pass": all_better and within_full,
            "paired_split_sha256": split_hashes[0],
            "class_shuffled_prediction_sha256": hashes_by_variant["class_shuffled"]["prediction"],
            "class_shuffled_metric_sha256": hashes_by_variant["class_shuffled"]["metric"],
            "no_semantic_prediction_sha256": hashes_by_variant["no_semantic_modulation"]["prediction"],
            "no_semantic_metric_sha256": hashes_by_variant["no_semantic_modulation"]["metric"],
        })

    csv_path = out_dir / "historical_bracs7_2021_fivefold_screen.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    class_args = args_by_variant["class_shuffled"]
    no_semantic_args = args_by_variant["no_semantic_modulation"]
    shuffle_keys = [key for key in class_args if key in {"class_shuffle_seed", "class_shuffle_permutation"} and class_args[key] not in (None, "", [], {})]
    summary = {
        "archive_label": "older BRACS7 text-guidance ablation archive, seed 2021, five folds",
        "folds": 5,
        "pairs_passing_screen": sum(bool(row["screen_pass"]) for row in rows),
        "pairs_total": len(rows),
        "all_three_split_csv_hashes_match_across_full_shuffled_and_no_gate": same_split_hashes,
        "same_test_slide_order_in_shuffled_and_no_gate_predictions_each_fold": same_test_slide_order,
        "max_recomputed_vs_saved_metric_difference_percentage_points": max_saved_difference,
        "metric_selection": "test_auc_detailed_preds_sN.json, AUC-selected checkpoint",
        "full_table2_reference_percent": FULL_TABLE2,
        "class_shuffled_configuration": {
            "seed": configs["class_shuffled"].get("random_seed"),
            "max_epochs": class_args.get("max_epochs"),
            "early_stopping": class_args.get("early_stopping"),
            "disable_text_gate": class_args.get("disable_text_gate"),
            "disable_text_classifier": class_args.get("disable_text_classifier"),
            "class_shuffled_prompt_feature_file_names": [
                Path(str(class_args.get(key, ""))).name
                for key in ("text_prompt_5x_path", "text_prompt_10x_path", "text_prompt_20x_path")
            ],
            "class_shuffle_seed_or_permutation_saved_in_run_config": bool(shuffle_keys),
        },
        "no_semantic_modulation_configuration": {
            "seed": configs["no_semantic_modulation"].get("random_seed"),
            "max_epochs": no_semantic_args.get("max_epochs"),
            "early_stopping": no_semantic_args.get("early_stopping"),
            "disable_text_gate": no_semantic_args.get("disable_text_gate"),
            "disable_text_classifier": no_semantic_args.get("disable_text_classifier"),
        },
        "interpretation": "Keep this historical five-fold archive separate from the later max-mismatch, fixed-split matched-seed runs. Its class-shuffle mapping is not recorded in the copied run config, and early stopping was enabled.",
        "outputs_exclude_slide_ids_and_prediction_arrays": True,
        "csv_sha256": sha256(csv_path),
    }
    summary_path = out_dir / "historical_bracs7_2021_fivefold_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    mismatched_budget_summary = audit_content_shuffle_with_mismatched_budget(source_root, out_dir)

    print(json.dumps({"csv": str(csv_path), "summary": str(summary_path), "pairs_passing": f"{summary['pairs_passing_screen']}/{summary['pairs_total']}", "max_metric_difference_pp": max_saved_difference, "same_splits": same_split_hashes, "same_test_order": same_test_slide_order, "content_control_numeric_passes_but_ineligible": mismatched_budget_summary["numeric_passes_before_configuration_check"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()

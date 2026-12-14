#!/usr/bin/env python
"""Audit patient grouping and add paired patient-cluster bootstrap CIs.

BRACS7 has no patient identifier in the available master CSV. BRACS3 reuses
test cases across folds, so it is excluded from unique OOF pooling. BRCA4 and
TCGA-Lung are eligible only if the local metadata and per-slide outputs pass
the checks in this script.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import pickle
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)


ANALYSIS_SCRIPT = Path(__file__).with_name("analyze_reviewer5_comment2.py")
SPEC = importlib.util.spec_from_file_location("reviewer5_analysis", ANALYSIS_SCRIPT)
ANALYSIS = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(ANALYSIS)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def relative_source(path: Path, roots: list[tuple[str, Path]]) -> str:
    resolved = path.resolve()
    matches = [
        (alias, root.resolve())
        for alias, root in roots
        if resolved.is_relative_to(root.resolve())
    ]
    if matches:
        alias, root = max(matches, key=lambda item: len(item[1].parts))
        return f"{alias}/{resolved.relative_to(root)}"
    return f"external/{path.name}"


def label_vector(values) -> np.ndarray:
    labels = []
    for value in values:
        array = np.asarray(value).squeeze()
        labels.append(
            int(array.reshape(-1)[0]) if array.ndim == 0 or array.size == 1
            else int(np.argmax(array))
        )
    return np.asarray(labels, dtype=int)


def load_prediction_bundle(run_path: Path, fold: int, row: pd.Series):
    """Load per-slide predictions and verify they reproduce the saved scores."""
    if row["source_type"] == "split_results_pkl":
        prediction_path = run_path / f"split_{fold}_results.pkl"
        with prediction_path.open("rb") as stream:
            payload = pickle.load(stream)
        ids = ANALYSIS.load_test_ids(run_path, fold)
        by_id = {}
        for outer_id, value in payload.items():
            if not isinstance(value, dict) or "prob" not in value or "label" not in value:
                continue
            slide_id = value.get("slide_id", outer_id)
            if hasattr(slide_id, "item"):
                slide_id = slide_id.item()
            by_id[str(slide_id)] = value
        missing = sorted(set(ids) - set(by_id))
        if missing:
            raise ValueError(f"Prediction pickle misses {len(missing)} test slides")
        values = [by_id[slide_id] for slide_id in ids]
        y_true = label_vector([value["label"] for value in values])
        probs = np.vstack(
            [np.asarray(value["prob"], dtype=float).reshape(1, -1) for value in values]
        )
        source = prediction_path
        selection = {}
        test_ids = ids
        best_metrics = None
        best_path = None
    else:
        best_path = run_path / f"test_best_paper_metrics_s{fold}.json"
        best_metrics = json.loads(best_path.read_text(encoding="utf-8-sig"))
        direct = (
            "slide_ids" in best_metrics
            and "y_true" in best_metrics
            and ("y_prob" in best_metrics or "probs" in best_metrics)
        )
        if direct:
            pred_data = best_metrics
            source = best_path
        else:
            info = best_metrics.get("checkpoint_info") or {}
            selected_by = str(
                info.get("es_metric")
                or best_metrics.get("checkpoint_selection_metric")
                or best_metrics.get("selected_checkpoint")
                or ""
            ).lower()
            if "auc" in selected_by:
                prefix = "auc"
            elif "f1" in selected_by:
                prefix = "f1"
            elif "acc" in selected_by:
                prefix = "acc"
            elif "loss" in selected_by:
                prefix = "loss"
            else:
                config = run_path / "debug_logs" / "run_config.json"
                args = json.loads(config.read_text(encoding="utf-8-sig")).get("args", {})
                configured = str(args.get("es_metric", "")).lower()
                prefix = configured if configured in {"auc", "f1", "acc", "loss"} else ""
            candidates = []
            if prefix:
                candidates.append(run_path / f"test_{prefix}_detailed_preds_s{fold}.json")
            candidates.append(run_path / f"test_detailed_preds_s{fold}.json")
            source = next((path for path in candidates if path.is_file()), None)
            if source is None:
                raise FileNotFoundError(
                    f"No saved per-slide prediction matching fold {fold} under {run_path}"
                )
            pred_data = json.loads(source.read_text(encoding="utf-8-sig"))
        test_ids = [str(value) for value in pred_data["slide_ids"]]
        y_true = label_vector(pred_data["y_true"])
        probability_key = "y_prob" if "y_prob" in pred_data else "probs"
        probs = np.asarray(pred_data[probability_key], dtype=float)
        if probs.ndim == 1:
            probs = probs.reshape(-1, 1)
        if len(test_ids) != len(y_true) or probs.shape[0] != len(test_ids):
            raise ValueError(f"Misaligned IDs, labels, and probabilities in {source}")
        split_ids = ANALYSIS.load_test_ids(run_path, fold)
        if set(test_ids) != set(split_ids):
            raise ValueError(f"Per-slide predictions do not match test split in {source}")
        if best_path is not None:
            selection = {
                "es_metric": str((best_metrics.get("checkpoint_info") or {}).get("es_metric", "")),
                "checkpoint_epoch": str(
                    (best_metrics.get("checkpoint_info") or {}).get("checkpoint_epoch", "")
                ),
            }
        else:
            selection = {}

    predicted = probs.argmax(axis=1)
    if probs.shape[1] == 2:
        auc = roc_auc_score(y_true, probs[:, 1])
    else:
        auc = roc_auc_score(
            y_true,
            probs,
            labels=np.arange(probs.shape[1]),
            multi_class="ovr",
            average="macro",
        )
    scores = {
        "AUC": auc * 100,
        "BACC": balanced_accuracy_score(y_true, predicted) * 100,
        "F1m": f1_score(y_true, predicted, average="macro", zero_division=0) * 100,
    }
    if best_metrics is not None:
        for metric, keys in ANALYSIS.METRIC_KEYS.items():
            expected = next(
                (best_metrics[key] for key in keys if key in best_metrics), None
            )
            if expected is None:
                continue
            if abs(scores[metric] - float(expected) * 100) > 0.02:
                raise ValueError(
                    f"Saved predictions do not reproduce {metric} in {best_path}"
                )
    return {
        "slide_ids": test_ids,
        "y_true": y_true,
        "probs": probs,
        "scores": scores,
        "source": source,
        "selection": selection,
        "best_metrics_path": best_path,
    }


def load_role_ids(run_path: Path, fold: int) -> dict[str, list[str]]:
    split_path = ANALYSIS.find_split_file(run_path, fold)
    if split_path is None:
        return {"train": [], "val": [], "test": ANALYSIS.load_test_ids(run_path, fold)}
    with split_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = {"train", "val", "test"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing split columns {missing} in {split_path}")
        # DictReader is a one-pass iterator; materialize it before collecting
        # the three columns so that val/test are not silently left empty.
        records = list(reader)
        return {
            role: [str(record[role]).strip() for record in records if record.get(role)]
            for role in ("train", "val", "test")
        }


def compute_metric_vector(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    prediction = probs.argmax(axis=1)
    if probs.shape[1] == 2:
        auc = roc_auc_score(y_true, probs[:, 1])
    else:
        auc = roc_auc_score(
            y_true,
            probs,
            labels=np.arange(probs.shape[1]),
            multi_class="ovr",
            average="macro",
        )
    return {
        "AUC": auc * 100,
        "BACC": balanced_accuracy_score(y_true, prediction) * 100,
        "F1m": f1_score(y_true, prediction, average="macro", zero_division=0) * 100,
    }


def cluster_bootstrap(
    y_true: np.ndarray,
    left_probs: np.ndarray,
    right_probs: np.ndarray,
    patient_ids: list[str],
    metric: str,
    dataset: str,
    backbone: str,
    replicates: int,
) -> tuple[float, float, float]:
    by_patient: dict[str, list[int]] = defaultdict(list)
    labels_by_patient: dict[str, set[int]] = defaultdict(set)
    for index, (patient_id, label) in enumerate(zip(patient_ids, y_true)):
        by_patient[patient_id].append(index)
        labels_by_patient[patient_id].add(int(label))
    inconsistent = [patient for patient, labels in labels_by_patient.items() if len(labels) != 1]
    if inconsistent:
        raise ValueError(f"{len(inconsistent)} patients have inconsistent labels")
    classes = sorted({next(iter(labels)) for labels in labels_by_patient.values()})
    patients_by_class = {
        label: sorted(
            patient
            for patient, labels in labels_by_patient.items()
            if next(iter(labels)) == label
        )
        for label in classes
    }
    full = compute_metric_vector(y_true, left_probs)[metric] - compute_metric_vector(
        y_true, right_probs
    )[metric]
    seed = 20261214 + sum(ord(char) for char in f"{dataset}:{backbone}:{metric}")
    rng = np.random.default_rng(seed)
    sampled_differences = np.empty(replicates, dtype=float)
    for replicate in range(replicates):
        sampled_patient_ids: list[str] = []
        for patients in patients_by_class.values():
            sampled_patient_ids.extend(
                rng.choice(patients, size=len(patients), replace=True).tolist()
            )
        indices = [
            index
            for patient_id in sampled_patient_ids
            for index in by_patient[patient_id]
        ]
        sample_y = y_true[indices]
        left = compute_metric_vector(sample_y, left_probs[indices])[metric]
        right = compute_metric_vector(sample_y, right_probs[indices])[metric]
        sampled_differences[replicate] = left - right
    low, high = np.quantile(sampled_differences, [0.025, 0.975])
    return float(full), float(low), float(high)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-root",
        type=Path,
        default=os.environ.get("BSPC_RESULTS_ROOT"),
    )
    parser.add_argument(
        "--candidate-root",
        type=Path,
        action="append",
        default=[],
    )
    parser.add_argument("--analysis-dir", required=True, type=Path)
    parser.add_argument("--replicates", type=int, default=2000)
    args = parser.parse_args()
    if args.results_root is None:
        parser.error("provide --results-root or set BSPC_RESULTS_ROOT")
    root = args.results_root.resolve()
    candidate_roots = [path.resolve() for path in args.candidate_root]
    analysis_dir = args.analysis_dir.resolve()
    sources = [("results_root", root)] + [
        (f"candidate_root_{index}", value)
        for index, value in enumerate(candidate_roots, start=1)
    ]
    audit = pd.read_csv(root / "paper_table_mean_std_audit.csv", encoding="utf-8-sig")
    table1 = pd.read_csv(analysis_dir / "table1_paired_tests.csv")
    metadata_paths = {
        "BRACS7": os.environ.get("BSPC_BRACS7_METADATA"),
        "BRACS3": os.environ.get("BSPC_BRACS3_METADATA"),
        "BRCA4": os.environ.get("BSPC_BRCA4_METADATA"),
        "TCGA-Lung": os.environ.get("BSPC_TCGA_METADATA"),
    }
    patient_maps: dict[str, dict[str, str]] = {}
    metadata_info: dict[str, dict] = {}
    manifest: dict[Path, str] = {}
    for dataset, raw_path in metadata_paths.items():
        if not raw_path:
            metadata_info[dataset] = {
                "available": False,
                "reason": "metadata path not supplied",
            }
            continue
        path = Path(raw_path).resolve()
        if not path.is_file():
            metadata_info[dataset] = {
                "available": False,
                "reason": "metadata file missing",
                "path": path,
            }
            continue
        frame = pd.read_csv(path, encoding="utf-8-sig", dtype=str).fillna("")
        if "slide_id" not in frame.columns or "case_id" not in frame.columns:
            metadata_info[dataset] = {
                "available": False,
                "reason": "no slide_id and case_id columns",
                "path": path,
            }
            manifest[path] = f"{dataset} slide/patient metadata inspected"
            continue
        patient_maps[dataset] = {
            str(slide).strip(): str(case).strip()
            for slide, case in zip(frame["slide_id"], frame["case_id"])
            if str(slide).strip() and str(case).strip()
        }
        metadata_info[dataset] = {
            "available": True,
            "path": path,
            "n_metadata_rows": len(frame),
        }
        manifest[path] = f"{dataset} slide-to-case mapping"

    patient_audit_rows = []
    eligible: dict[tuple[str, str], dict] = {}
    for dataset in ("BRACS7", "BRACS3", "BRCA4", "TCGA-Lung"):
        for backbone in ("CONCH", "PLIP"):
            psm_row = audit[
                (audit["table"] == "main_results")
                & (audit["dataset"] == dataset)
                & (audit["backbone"] == backbone)
                & audit["row_key"].astype(str).str.contains("ours", case=False)
            ].iloc[0]
            run_path, _ = ANALYSIS.resolve_run(root, psm_row, candidate_roots)
            fold_roles = [load_role_ids(run_path, fold) for fold in range(5)]
            all_test_ids = [slide for fold in fold_roles for slide in fold["test"]]
            unique_test_ids = set(all_test_ids)
            repeated_slide_count = len(all_test_ids) - len(unique_test_ids)
            metadata = metadata_info.get(dataset, {})
            patient_map = patient_maps.get(dataset)
            missing_case_ids = (
                len(unique_test_ids)
                if patient_map is None
                else sum(slide_id not in patient_map for slide_id in unique_test_ids)
            )
            patient_test_folds: dict[str, set[int]] = defaultdict(set)
            patient_fold_slide_counts: Counter = Counter()
            role_overlap_patients = 0
            role_overlap_by_fold: list[int] = []
            if patient_map is not None:
                for fold_index, roles in enumerate(fold_roles):
                    patient_roles = {
                        role: {
                            patient_map[slide]
                            for slide in roles[role]
                            if slide in patient_map
                        }
                        for role in ("train", "val", "test")
                    }
                    intersections = [
                        patient_roles["train"] & patient_roles["val"],
                        patient_roles["train"] & patient_roles["test"],
                        patient_roles["val"] & patient_roles["test"],
                    ]
                    overlap_count = len(set.union(*intersections)) if intersections else 0
                    role_overlap_by_fold.append(overlap_count)
                    role_overlap_patients += overlap_count
                    for slide_id in roles["test"]:
                        if slide_id in patient_map:
                            patient_id = patient_map[slide_id]
                            patient_test_folds[patient_id].add(fold_index)
                            patient_fold_slide_counts[(patient_id, fold_index)] += 1
            cases_multi_test_folds = (
                sum(len(folds) > 1 for folds in patient_test_folds.values())
                if patient_map is not None
                else ""
            )
            unique_patients = len(patient_test_folds) if patient_map is not None else ""
            max_slides_per_patient_fold = (
                max(patient_fold_slide_counts.values(), default=0)
                if patient_map is not None
                else ""
            )
            one_test_fold_per_patient = (
                patient_map is not None
                and missing_case_ids == 0
                and cases_multi_test_folds == 0
            )
            roles_disjoint = (
                patient_map is not None
                and all(count == 0 for count in role_overlap_by_fold)
            )
            eligible_flag = (
                bool(one_test_fold_per_patient)
                and roles_disjoint
                and repeated_slide_count == 0
            )
            reason = (
                "eligible for cluster bootstrap"
                if eligible_flag
                else "patient metadata unavailable"
                if patient_map is None
                else "patients repeat across test folds"
                if cases_multi_test_folds
                else "patient overlap across train/validation/test roles"
                if not roles_disjoint
                else "slide repeats or incomplete patient mapping"
            )
            patient_audit_rows.append(
                {
                    "dataset": dataset,
                    "backbone": backbone,
                    "n_test_occurrences": len(all_test_ids),
                    "n_unique_test_slides": len(unique_test_ids),
                    "repeated_slide_appearances": repeated_slide_count,
                    "patient_metadata_available": patient_map is not None,
                    "metadata_file": (
                        str(metadata.get("path", "")) if metadata.get("path") else ""
                    ),
                    "unmapped_test_slides": missing_case_ids,
                    "n_unique_test_patients": unique_patients,
                    "patients_in_multiple_test_folds": cases_multi_test_folds,
                    "max_slides_for_patient_in_one_test_fold": max_slides_per_patient_fold,
                    "patients_leaking_across_roles_total": role_overlap_patients,
                    "max_role_leaks_in_one_fold": max(role_overlap_by_fold, default=0),
                    "cluster_bootstrap_eligible": eligible_flag,
                    "reason": reason,
                }
            )
            if eligible_flag:
                eligible[(dataset, backbone)] = {
                    "run_path": run_path,
                    "patient_map": patient_map,
                    "fold_roles": fold_roles,
                }

    bootstrap_rows = []
    for _, comparison in table1[
        table1["dataset"].isin(("BRCA4", "TCGA-Lung"))
    ].iterrows():
        dataset, backbone = comparison["dataset"], comparison["setting"]
        eligible_data = eligible.get((dataset, backbone))
        if eligible_data is None:
            continue
        baseline_name = comparison["fixed_comparator"]
        psm_row = audit[
            (audit["table"] == "main_results")
            & (audit["dataset"] == dataset)
            & (audit["backbone"] == backbone)
            & audit["row_key"].astype(str).str.contains("ours", case=False)
        ].iloc[0]
        baseline_row = audit[
            (audit["table"] == "main_results")
            & (audit["dataset"] == dataset)
            & (audit["backbone"] == backbone)
            & (audit["row_key"] == baseline_name)
        ].iloc[0]
        psm_path, _ = ANALYSIS.resolve_run(root, psm_row, candidate_roots)
        baseline_path, _ = ANALYSIS.resolve_run(root, baseline_row, candidate_roots)
        y_all: list[int] = []
        psm_all: list[np.ndarray] = []
        base_all: list[np.ndarray] = []
        patient_ids: list[str] = []
        fold_sources = []
        for fold in range(5):
            psm_bundle = load_prediction_bundle(psm_path, fold, psm_row)
            base_bundle = load_prediction_bundle(baseline_path, fold, baseline_row)
            if set(psm_bundle["slide_ids"]) != set(base_bundle["slide_ids"]):
                raise ValueError(
                    f"Paired OOF predictions differ for {dataset}/{backbone}/{fold}"
                )
            psm_by_id = {
                slide: (label, probs)
                for slide, label, probs in zip(
                    psm_bundle["slide_ids"], psm_bundle["y_true"], psm_bundle["probs"]
                )
            }
            base_by_id = {
                slide: (label, probs)
                for slide, label, probs in zip(
                    base_bundle["slide_ids"], base_bundle["y_true"], base_bundle["probs"]
                )
            }
            ordered_ids = sorted(psm_by_id)
            for slide_id in ordered_ids:
                patient_id = eligible_data["patient_map"].get(slide_id)
                if not patient_id:
                    raise ValueError(f"Missing case ID for {dataset}/{slide_id}")
                label_psm, psm_prob = psm_by_id[slide_id]
                label_base, base_prob = base_by_id[slide_id]
                if int(label_psm) != int(label_base):
                    raise ValueError(f"Paired labels differ for {dataset}/{slide_id}")
                y_all.append(int(label_psm))
                psm_all.append(np.asarray(psm_prob, dtype=float))
                base_all.append(np.asarray(base_prob, dtype=float))
                patient_ids.append(patient_id)
            fold_sources.extend(
                [
                    psm_bundle["source"],
                    base_bundle["source"],
                    psm_bundle["best_metrics_path"],
                    base_bundle["best_metrics_path"],
                    ANALYSIS.find_split_file(psm_path, fold),
                    ANALYSIS.find_split_file(baseline_path, fold),
                ]
            )
        y = np.asarray(y_all, dtype=int)
        psm_probability = np.vstack(psm_all)
        baseline_probability = np.vstack(base_all)
        psm_scores = ANALYSIS.audit_fold_values(psm_row["fold_values_pct"], comparison["metric"])
        base_scores = ANALYSIS.audit_fold_values(
            baseline_row["fold_values_pct"], comparison["metric"]
        )
        for index, fold in enumerate(range(5)):
            observed_psm = load_prediction_bundle(psm_path, fold, psm_row)["scores"][
                comparison["metric"]
            ]
            observed_base = load_prediction_bundle(baseline_path, fold, baseline_row)["scores"][
                comparison["metric"]
            ]
            if abs(observed_psm - psm_scores[fold]) > 0.02:
                raise ValueError(f"PSM prediction score mismatch: {dataset}/{backbone}/{fold}")
            if abs(observed_base - base_scores[fold]) > 0.02:
                raise ValueError(f"Baseline prediction score mismatch: {dataset}/{backbone}/{fold}")
        mean_diff, low, high = cluster_bootstrap(
            y,
            psm_probability,
            baseline_probability,
            patient_ids,
            comparison["metric"],
            dataset,
            backbone,
            args.replicates,
        )
        bootstrap_rows.append(
            {
                "dataset": dataset,
                "backbone": backbone,
                "metric": comparison["metric"],
                "fixed_baseline": baseline_name,
                "n_patients": len(set(patient_ids)),
                "n_slides": len(patient_ids),
                "slides_per_patient_max": max(Counter(patient_ids).values()),
                "oof_aggregate_difference_pp": mean_diff,
                "paired_patient_cluster_bootstrap_ci95_low_pp": low,
                "paired_patient_cluster_bootstrap_ci95_high_pp": high,
                "bootstrap_resamples": args.replicates,
                "bootstrap_seed": 20261214
                + sum(ord(char) for char in f"{dataset}:{backbone}:{comparison['metric']}"),
                "resampling": "stratified patient-cluster percentile bootstrap; shared patient resamples",
            }
        )
        for source in fold_sources:
            if source is not None and source.is_file():
                manifest[source] = (
                    f"{dataset}/{backbone}/{baseline_name} paired OOF prediction/input"
                )

    pd.DataFrame(patient_audit_rows).to_csv(
        analysis_dir / "patient_split_audit.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(bootstrap_rows).to_csv(
        analysis_dir / "patient_bootstrap_table1.csv",
        index=False,
        encoding="utf-8-sig",
    )
    manifest_rows = []
    for path, role in sorted(manifest.items(), key=lambda item: str(item[0]).casefold()):
        manifest_rows.append(
            {
                "source_relpath": relative_source(path, sources),
                "input_role": role,
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
    pd.DataFrame(manifest_rows).to_csv(
        analysis_dir / "patient_bootstrap_manifest.csv",
        index=False,
        encoding="utf-8-sig",
    )
    (analysis_dir / "patient_bootstrap_environment.json").write_text(
        json.dumps(
            {
                "bootstrap": "stratified patient-cluster percentile bootstrap",
                "replicates": args.replicates,
                "master_seed": 20261214,
                "metadata": {
                    dataset: {
                        "available": info.get("available", False),
                        "rows": info.get("n_metadata_rows", ""),
                        "has_case_id": info.get("available", False),
                    }
                    for dataset, info in metadata_info.items()
                },
                "training_started": False,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

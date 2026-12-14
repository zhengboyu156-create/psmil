#!/usr/bin/env python
"""Reproduce paired split-level tests for Reviewer 5, Comment 2.

This script reads the local experiment archive, recomputes metrics from saved
JSON fold metrics or saved per-slide prediction pickles, verifies paired test
membership, and writes aggregate tables plus an input SHA-256 manifest.

The test family is exploratory: five split scores are not independent training
replicates, and BRACS3 test sets overlap. No training is performed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import pickle
import re
import statistics
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.stats import rankdata, t
import sklearn
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)


METRIC_KEYS = {
    "AUC": ("auc", "test_auc", "roc_auc", "auc_macro"),
    "BACC": ("balanced_accuracy", "bacc", "test_bacc", "bal_acc"),
    "F1m": ("f1_macro", "macro_f1", "test_f1_macro"),
}
DATASETS = ("BRACS7", "BRACS3", "BRCA4", "TCGA-Lung")
ABLATION_DATASETS = ("BRACS7", "BRACS3", "BRCA4")
ABLATION_ROWS = ("Full model", "Random Text", "Class-shuffled Text", "No Text Guidance")
ABLATION_CONTRASTS = (
    ("Full model", "Random Text"),
    ("Full model", "Class-shuffled Text"),
    ("Full model", "No Text Guidance"),
    ("Class-shuffled Text", "Random Text"),
    ("Class-shuffled Text", "No Text Guidance"),
)
TABLE1_FAMILY = "Table1_best_baseline"
TABLE2_FAMILY = "Table2_core_ablations"
SOURCE_OVERRIDES = {
    # The archived summary folder contains an older BRACS3/PLIP three-scale
    # run. These two exact table-matching runs are preserved in the local
    # plip/results archive and are selected by their reported mean metrics.
    ("main_results", "BRACS3", "PLIP", "PI-MVLR (ours)"):
        Path("bracs3_plip_threebranch_aux_w453520_v17")
        / "BRACS3_PLIP_ThreeBranch_TEXT_AUX045_AUXW453520_V17_3SCALE_s2021",
    ("main_results", "BRACS3", "PLIP", "MAP-MIL"):
        Path("bracs3_plip_mapmil20_seed3407")
        / "BRACS3_PLIP_MAPMIL_20x_FORMAL_s3407",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def find_split_file(run_path: Path, fold: int) -> Path | None:
    for directory in (run_path, *run_path.parents):
        candidate = directory / f"splits_{fold}.csv"
        if candidate.is_file():
            return candidate
    return None


def load_test_ids(run_path: Path, fold: int) -> list[str]:
    split_path = find_split_file(run_path, fold)
    if split_path is not None:
        with split_path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if "test" not in (reader.fieldnames or []):
                raise ValueError(f"Missing test column in {split_path}")
            values = [str(row["test"]).strip() for row in reader if row.get("test")]
        # Cross-check CSV membership against saved per-slide test outputs when
        # both exist, rather than silently trusting either source.
        metric_path = run_path / f"test_best_paper_metrics_s{fold}.json"
        if metric_path.is_file():
            data = json.loads(metric_path.read_text(encoding="utf-8-sig"))
            if data.get("slide_ids") is not None:
                json_ids = [str(value) for value in data["slide_ids"]]
                if set(json_ids) != set(values):
                    raise ValueError(
                        f"Split CSV and JSON prediction IDs differ for {run_path}, fold {fold}"
                    )
    else:
        candidates = (
            run_path / f"test_best_paper_metrics_s{fold}.json",
            run_path / f"test_auc_paper_metrics_s{fold}.json",
            run_path / f"test_paper_metrics_s{fold}.json",
        )
        metric_path = next((path for path in candidates if path.is_file()), None)
        if metric_path is None:
            raise FileNotFoundError(
                f"No split CSV or per-slide test IDs for fold {fold} in {run_path}"
            )
        data = json.loads(metric_path.read_text(encoding="utf-8-sig"))
        if data.get("slide_ids") is None:
            raise ValueError(f"No slide_ids in fallback test JSON: {metric_path}")
        values = [str(value) for value in data["slide_ids"]]
    if len(values) != len(set(values)):
        raise ValueError(f"Duplicate test IDs within {split_path}")
    return values


def json_metric_record(
    run_path: Path, fold: int
) -> tuple[dict[str, float], Path, dict[str, str]]:
    candidates = (
        run_path / f"test_best_paper_metrics_s{fold}.json",
        run_path / f"test_auc_paper_metrics_s{fold}.json",
        run_path / f"test_paper_metrics_s{fold}.json",
    )
    metric_path = next((path for path in candidates if path.is_file()), None)
    if metric_path is None:
        raise FileNotFoundError(
            f"No saved test metric JSON for split {fold} under {run_path}"
        )
    data = json.loads(metric_path.read_text(encoding="utf-8-sig"))
    record: dict[str, float] = {}
    for metric, keys in METRIC_KEYS.items():
        found = next((data[key] for key in keys if key in data), None)
        if found is None:
            raise ValueError(f"{metric} not found in {metric_path}")
        record[metric] = float(found) * 100.0
    selection = {
        "selected_by": str(data.get("selected_by", "")),
        "checkpoint_selection_metric": str(data.get("checkpoint_selection_metric", "")),
        "checkpoint_epoch": str(data.get("best_epoch", "")),
    }
    checkpoint_info = data.get("checkpoint_info")
    if isinstance(checkpoint_info, dict):
        selection["checkpoint_selection_metric"] = str(
            checkpoint_info.get("es_metric", selection["checkpoint_selection_metric"])
        )
        selection["checkpoint_epoch"] = str(
            checkpoint_info.get("checkpoint_epoch", selection["checkpoint_epoch"])
        )
    return record, metric_path, selection


def pkl_metric_record(
    run_path: Path, fold: int, test_ids: list[str]
) -> tuple[dict[str, float], Path, dict[str, str]]:
    """Recompute test metrics from local saved per-slide probabilities."""
    path = run_path / f"split_{fold}_results.pkl"
    if not path.is_file():
        raise FileNotFoundError(f"Missing saved prediction pickle: {path}")
    with path.open("rb") as stream:
        payload = pickle.load(stream)
    by_id: dict[str, dict] = {}
    for outer_key, value in payload.items():
        if not isinstance(value, dict) or "prob" not in value or "label" not in value:
            continue
        raw_id = value.get("slide_id", outer_key)
        if hasattr(raw_id, "item"):
            raw_id = raw_id.item()
        by_id[str(raw_id)] = value
    missing = sorted(set(test_ids) - set(by_id))
    extra = sorted(set(by_id) - set(test_ids))
    if missing:
        raise ValueError(
            f"{path} lacks {len(missing)} of {len(test_ids)} split test IDs"
        )
    # Some legacy result dictionaries include non-test records. Restrict all
    # recomputation to the exact test membership in splits_<fold>.csv.
    ordered = [by_id[slide_id] for slide_id in test_ids]
    labels: list[int] = []
    for item in ordered:
        label = np.asarray(item["label"]).squeeze()
        if label.ndim == 0 or label.size == 1:
            labels.append(int(label.reshape(-1)[0]))
        else:
            labels.append(int(np.argmax(label)))
    y_true = np.asarray(labels, dtype=int)
    y_prob = np.vstack(
        [np.asarray(item["prob"], dtype=float).reshape(1, -1) for item in ordered]
    )
    y_pred = y_prob.argmax(axis=1)
    if not np.isfinite(y_prob).all():
        raise ValueError(f"Non-finite prediction probability in {path}")
    if y_prob.shape[1] == 2:
        auc = roc_auc_score(y_true, y_prob[:, 1])
    else:
        auc = roc_auc_score(
            y_true,
            y_prob,
            labels=np.arange(y_prob.shape[1]),
            multi_class="ovr",
            average="macro",
        )
    bacc = balanced_accuracy_score(y_true, y_pred)
    f1m = f1_score(y_true, y_pred, average="macro", zero_division=0)
    return (
        {"AUC": auc * 100.0, "BACC": bacc * 100.0, "F1m": f1m * 100.0},
        path,
        {"selected_by": "", "checkpoint_selection_metric": "", "checkpoint_epoch": ""},
    )


def raw_fold_metrics(
    run_path: Path, fold: int, row: pd.Series
) -> tuple[dict[str, float], Path, dict[str, str]]:
    if row["source_type"] == "split_results_pkl":
        test_ids = load_test_ids(run_path, fold)
        return pkl_metric_record(run_path, fold, test_ids)
    return json_metric_record(run_path, fold)


def audit_fold_values(value: str, metric: str) -> list[float]:
    match = re.search(rf"{re.escape(metric)}_folds=([^|]+)", str(value))
    if match is None:
        raise ValueError(f"{metric} fold values missing from audit row")
    return [float(item.strip()) for item in match.group(1).split(";")]


def audit_target_means(value: str) -> dict[str, float]:
    matches = re.findall(r"(AUC|BACC|F1m)=([0-9.]+)", str(value))
    return {metric: float(number) for metric, number in matches}


def verify_matches(
    observed: list[float], expected: list[float], label: str, tolerance: float = 0.02
) -> None:
    if len(observed) != 5 or len(expected) != 5:
        raise ValueError(f"{label}: expected exactly five fold values")
    errors = [abs(a - b) for a, b in zip(observed, expected)]
    if max(errors) > tolerance:
        raise ValueError(
            f"{label}: raw values disagree with local audit (max {max(errors):.6f} pp)"
        )


def exact_wilcoxon(differences: list[float]) -> tuple[float, float, int, float]:
    """Two-sided exact signed-rank p by enumerating all sign assignments.

    Zero differences are discarded (Wilcox convention). Tied absolute ranks use
    average ranks. This is the exact conditional sign-flip distribution of the
    Wilcoxon signed-rank statistic for the observed nonzero differences.
    """
    nonzero = [float(d) for d in differences if not math.isclose(d, 0.0, abs_tol=1e-12)]
    n = len(nonzero)
    if n == 0:
        return 0.0, 1.0, 0, 1.0
    ranks = rankdata(np.abs(nonzero), method="average").astype(float)
    positive = float(ranks[np.asarray(nonzero) > 0].sum())
    total = float(ranks.sum())
    statistic = min(positive, total - positive)
    distribution = []
    for signs in itertools.product((0, 1), repeat=n):
        positive_sum = sum(rank for rank, sign in zip(ranks, signs) if sign)
        distribution.append(min(positive_sum, total - positive_sum))
    p_value = sum(value <= statistic + 1e-12 for value in distribution) / (2**n)
    return statistic, min(1.0, p_value), n, 2.0 / (2**n)


def holm_adjust(rows: list[dict], family: str) -> None:
    selected = [row for row in rows if row["family"] == family]
    order = sorted(range(len(selected)), key=lambda i: selected[i]["p_raw"])
    running = 0.0
    m = len(order)
    for rank, index in enumerate(order):
        adjusted = min(1.0, (m - rank) * selected[index]["p_raw"])
        running = max(running, adjusted)
        selected[index]["p_holm"] = running


def summarize_comparison(
    *,
    family: str,
    dataset: str,
    setting: str,
    metric: str,
    contrast: str,
    comparator: str,
    differences: list[float],
) -> dict:
    statistic, p_value, n_nonzero, p_min = exact_wilcoxon(differences)
    mean_diff = statistics.mean(differences)
    sd_sample = statistics.stdev(differences) if len(differences) > 1 else 0.0
    critical = float(t.ppf(0.975, df=len(differences) - 1)) if len(differences) > 1 else math.nan
    margin = critical * sd_sample / math.sqrt(len(differences)) if len(differences) > 1 else math.nan
    return {
        "family": family,
        "dataset": dataset,
        "setting": setting,
        "metric": metric,
        "contrast": contrast,
        "fixed_comparator": comparator,
        "n_splits": len(differences),
        "n_nonzero_differences": n_nonzero,
        "mean_difference_pp": mean_diff,
        "sd_difference_pp_sample": sd_sample,
        "median_difference_pp": statistics.median(differences),
        "ci95_t_low_pp": mean_diff - margin,
        "ci95_t_high_pp": mean_diff + margin,
        "wilcoxon_W": statistic,
        "p_raw": p_value,
        "p_min_resolution": p_min,
        "p_holm": math.nan,
        "fold_differences_pp": ";".join(f"{x:.8f}" for x in differences),
    }


def resolve_run(
    root: Path, row: pd.Series, candidate_roots: list[Path]
) -> tuple[Path, str]:
    key = (
        str(row.get("table", "")),
        str(row["dataset"]),
        str(row["backbone"]),
        str(row["row_key"]),
    )
    if key in SOURCE_OVERRIDES:
        if not candidate_roots:
            raise ValueError(
                f"Source override required; pass --candidate-root for {key}"
            )
        return candidate_roots[0] / SOURCE_OVERRIDES[key], "candidate_root_1"
    rel = Path(str(row["matched_relpath"]))
    return root / rel, "results_root"


def path_under_alias(
    run_path: Path, alias: str, root: Path, candidate_roots: list[Path]
) -> str:
    base = root if alias == "results_root" else candidate_roots[int(alias.rsplit("_", 1)[1]) - 1]
    return str(run_path.resolve().relative_to(base.resolve()))


def load_run_row(audit: pd.DataFrame, dataset: str, row_key: str, backbone: str = "CONCH") -> pd.Series:
    rows = audit[
        (audit["table"] == "text_ablation")
        & (audit["dataset"] == dataset)
        & (audit["backbone"] == backbone)
        & (audit["row_key"] == row_key)
    ]
    if len(rows) != 1:
        raise ValueError(f"Expected one text-ablation row: {dataset}/{row_key}")
    return rows.iloc[0]


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-root",
        type=Path,
        default=os.environ.get("BSPC_RESULTS_ROOT"),
        help="Local results archive; may be set through BSPC_RESULTS_ROOT on Windows.",
    )
    parser.add_argument(
        "--candidate-root",
        type=Path,
        action="append",
        default=[],
        help="Additional local source root used for verified table-matching runs.",
    )
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    if args.results_root is None:
        parser.error("provide --results-root or set BSPC_RESULTS_ROOT")
    root = args.results_root.resolve()
    candidate_roots = [path.resolve() for path in args.candidate_root]
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    audit_path = root / "paper_table_mean_std_audit.csv"
    audit = pd.read_csv(audit_path, encoding="utf-8-sig")

    table1_rows: list[dict] = []
    table1_folds: list[dict] = []
    split_audit: list[dict] = []
    manifest: dict[Path, str] = {audit_path: "mean/std audit used to select fixed best baseline"}
    config_rows: dict[str, dict] = {}
    selected_rows: dict[tuple[str, str, str], pd.Series] = {}

    # Select the strongest baseline by the archived five-fold mean, excluding
    # rows explicitly flagged as nearest/non-exact provenance.
    main_rows = audit[
        (audit["table"] == "main_results")
        & (audit["match_status"] == "OK_ROUNDED")
    ]
    for dataset in DATASETS:
        for backbone in ("CONCH", "PLIP"):
            group = main_rows[
                (main_rows["dataset"] == dataset)
                & (main_rows["backbone"] == backbone)
            ]
            ours = group[group["row_key"].astype(str).str.contains("ours", case=False)]
            if len(ours) != 1:
                raise ValueError(f"Expected one PSM-MIL result for {dataset}/{backbone}")
            ours_row = ours.iloc[0]
            ours_path, ours_source_root = resolve_run(root, ours_row, candidate_roots)
            setting = f"{dataset}_{backbone}"
            config_path = ours_path / "debug_logs" / "run_config.json"
            if config_path.is_file():
                psm_config = json.loads(config_path.read_text(encoding="utf-8-sig"))
                psm_args = psm_config.get("args", {})
                config_rows[f"{setting}:PSM-MIL"] = {
                    "dataset": dataset,
                    "backbone": backbone,
                    "method": "PSM-MIL",
                    "seed": psm_args.get("seed"),
                    "model_type": psm_config.get("model_type"),
                    "es_metric": psm_args.get("es_metric"),
                    "disable_text_gate": psm_args.get("disable_text_gate", False),
                    "disable_text_classifier": psm_args.get("disable_text_classifier", False),
                    "text_modulation_stage": psm_args.get("text_modulation_stage", "pre"),
                    "config_sha256": sha256(config_path),
                    "source_root_alias": ours_source_root,
                    "run_path_rel": path_under_alias(
                        ours_path, ours_source_root, root, candidate_roots
                    ),
                }
                manifest[config_path] = "PSM-MIL run config"
            baseline_candidates = group[
                ~group["row_key"].astype(str).str.contains("ours", case=False)
            ]
            for metric in METRIC_KEYS:
                candidate_means = {
                    idx: audit_target_means(row["target_means_pct"])[metric]
                    for idx, row in baseline_candidates.iterrows()
                }
                best = max(candidate_means.values())
                tied = [
                    baseline_candidates.loc[idx]
                    for idx, mean_value in candidate_means.items()
                    if math.isclose(mean_value, best, abs_tol=1e-10)
                ]
                for baseline_row in tied:
                    baseline_path, baseline_source_root = resolve_run(
                        root, baseline_row, candidate_roots
                    )
                    selected_rows[(dataset, backbone, f"{metric}:{baseline_row['row_key']}")] = baseline_row
                    comparison = (
                        f"PSM-MIL minus {baseline_row['row_key']}"
                        if len(tied) == 1
                        else f"PSM-MIL minus tied best {baseline_row['row_key']}"
                    )
                    ours_folds: list[float] = []
                    baseline_folds: list[float] = []
                    for fold in range(5):
                        ours_record, ours_metric_path, ours_selection = raw_fold_metrics(ours_path, fold, ours_row)
                        base_record, base_metric_path, base_selection = raw_fold_metrics(baseline_path, fold, baseline_row)
                        ours_folds.append(ours_record[metric])
                        baseline_folds.append(base_record[metric])
                        test_ours = load_test_ids(ours_path, fold)
                        test_base = load_test_ids(baseline_path, fold)
                        if set(test_ours) != set(test_base):
                            raise ValueError(
                                f"Unpaired test membership: {dataset}/{backbone}/{fold}/"
                                f"{baseline_row['row_key']}"
                            )
                        for metric_path, note in (
                            (ours_metric_path, "PSM-MIL raw test metric/prediction input"),
                            (base_metric_path, "fixed best-baseline raw test metric/prediction input"),
                        ):
                            manifest[metric_path] = note
                        for membership_path, note in (
                            (find_split_file(ours_path, fold), "PSM-MIL split membership CSV"),
                            (find_split_file(baseline_path, fold), "baseline split membership CSV"),
                        ):
                            if membership_path is not None:
                                manifest[membership_path] = note
                        if fold == 0:
                            config_rows[f"{setting}:PSM-MIL"].update(
                                {
                                    "metric_file_selection": ours_selection.get("selected_by", ""),
                                    "checkpoint_selection_metric": ours_selection.get("checkpoint_selection_metric", ""),
                                    "checkpoint_epoch_fold0": ours_selection.get("checkpoint_epoch", ""),
                                }
                            )
                            base_config_path = baseline_path / "debug_logs" / "run_config.json"
                            base_config: dict = {}
                            if base_config_path.is_file():
                                base_config = json.loads(
                                    base_config_path.read_text(encoding="utf-8-sig")
                                )
                                manifest[base_config_path] = (
                                    f"{dataset}/{backbone}/{baseline_row['row_key']} run config"
                                )
                            base_args = base_config.get("args", {})
                            config_rows[f"{setting}:baseline:{baseline_row['row_key']}"] = {
                                "dataset": dataset,
                                "backbone": backbone,
                                "method": str(baseline_row["row_key"]),
                                "seed": base_args.get("seed"),
                                "model_type": base_config.get("model_type"),
                                "checkpoint_selection_metric": (
                                    base_selection.get("checkpoint_selection_metric")
                                    or base_args.get("es_metric")
                                ),
                                "metric_file_selection": base_selection.get("selected_by", ""),
                                "checkpoint_epoch_fold0": base_selection.get("checkpoint_epoch", ""),
                                "config_sha256": sha256(base_config_path) if base_config_path.is_file() else "",
                                "source_root_alias": baseline_source_root,
                                "run_path_rel": path_under_alias(
                                    baseline_path,
                                    baseline_source_root,
                                    root,
                                    candidate_roots,
                                ),
                            }
                    verify_matches(
                        ours_folds,
                        audit_fold_values(ours_row["fold_values_pct"], metric),
                        f"{dataset}/{backbone}/PSM-MIL/{metric}",
                    )
                    verify_matches(
                        baseline_folds,
                        audit_fold_values(baseline_row["fold_values_pct"], metric),
                        f"{dataset}/{backbone}/{baseline_row['row_key']}/{metric}",
                    )
                    if round(statistics.mean(ours_folds) + 1e-9, 2) != round(
                        audit_target_means(ours_row["target_means_pct"])[metric] + 1e-9,
                        2,
                    ):
                        raise ValueError(
                            f"PSM-MIL raw mean does not match published table: "
                            f"{dataset}/{backbone}/{metric}"
                        )
                    if round(statistics.mean(baseline_folds) + 1e-9, 2) != round(
                        audit_target_means(baseline_row["target_means_pct"])[metric] + 1e-9,
                        2,
                    ):
                        raise ValueError(
                            f"Baseline raw mean does not match published table: "
                            f"{dataset}/{backbone}/{metric}/{baseline_row['row_key']}"
                        )
                    differences = [
                        ours_value - base_value
                        for ours_value, base_value in zip(ours_folds, baseline_folds)
                    ]
                    result = summarize_comparison(
                        family=TABLE1_FAMILY,
                        dataset=dataset,
                        setting=backbone,
                        metric=metric,
                        contrast=comparison,
                        comparator=str(baseline_row["row_key"]),
                        differences=differences,
                    )
                    result.update(
                        {
                            "psm_mean_pct": statistics.mean(ours_folds),
                            "baseline_mean_pct": statistics.mean(baseline_folds),
                            "baseline_match_status": baseline_row["match_status"],
                            "baseline_source_type": baseline_row["source_type"],
                            "baseline_relpath": path_under_alias(
                                baseline_path,
                                baseline_source_root,
                                root,
                                candidate_roots,
                            ),
                            "psm_source_root_alias": ours_source_root,
                            "baseline_source_root_alias": baseline_source_root,
                        }
                    )
                    table1_rows.append(result)
                    for fold, (ours_value, base_value, difference) in enumerate(
                        zip(ours_folds, baseline_folds, differences)
                    ):
                        table1_folds.append(
                            {
                                "dataset": dataset,
                                "backbone": backbone,
                                "metric": metric,
                                "split_id": fold,
                                "psm_mil_pct": ours_value,
                                "fixed_baseline": str(baseline_row["row_key"]),
                                "baseline_pct": base_value,
                                "difference_pp": difference,
                            }
                        )
            # Record slide-level fold sizes and reuse for the PSM-MIL split set.
            all_test_ids: list[str] = []
            psm_test_sets: list[set[str]] = []
            for fold in range(5):
                ids = load_test_ids(ours_path, fold)
                psm_test_sets.append(set(ids))
                all_test_ids.extend(ids)
                split_audit.append(
                    {
                        "dataset": dataset,
                        "backbone": backbone,
                        "split_id": fold,
                        "n_test_slides": len(ids),
                        "n_distinct_test_slides_across_splits": "",
                        "test_ids_overlap_across_splits": "",
                    }
                )
            unique_n = len(set(all_test_ids))
            overlap = len(all_test_ids) != unique_n
            for row in split_audit[-5:]:
                row["n_distinct_test_slides_across_splits"] = unique_n
                row["test_ids_overlap_across_splits"] = overlap

    table2_rows: list[dict] = []
    table2_folds: list[dict] = []
    for dataset in ABLATION_DATASETS:
        run_rows = {name: load_run_row(audit, dataset, name) for name in ABLATION_ROWS}
        resolved = {
            name: resolve_run(root, row, candidate_roots)
            for name, row in run_rows.items()
        }
        run_paths = {name: value[0] for name, value in resolved.items()}
        split_sets: dict[int, dict[str, set[str]]] = {}
        for name, run_path in run_paths.items():
            config_path = run_path / "debug_logs" / "run_config.json"
            config_data = json.loads(config_path.read_text(encoding="utf-8-sig"))
            config_args = config_data.get("args", {})
            config_rows[f"{dataset}:ablation:{name}"] = {
                "dataset": dataset,
                "backbone": "CONCH",
                "method": name,
                "seed": config_args.get("seed"),
                "model_type": config_data.get("model_type"),
                "disable_text_gate": config_args.get("disable_text_gate", False),
                "disable_text_classifier": config_args.get("disable_text_classifier", False),
                "text_modulation_stage": config_args.get("text_modulation_stage", "pre"),
                "es_metric": config_args.get("es_metric"),
                "max_epochs": config_args.get("max_epochs"),
                "config_sha256": sha256(config_path),
                "run_path_rel": str(run_rows[name]["matched_relpath"]),
                "source_root_alias": resolved[name][1],
            }
            manifest[config_path] = f"{dataset} {name} run config"
            for fold in range(5):
                split_path = find_split_file(run_path, fold)
                if split_path is not None:
                    manifest[split_path] = f"{dataset} {name} split membership"
        for fold in range(5):
            split_sets[fold] = {
                name: set(load_test_ids(run_paths[name], fold))
                for name in ABLATION_ROWS
            }
            membership_values = list(split_sets[fold].values())
            if any(value != membership_values[0] for value in membership_values[1:]):
                raise ValueError(f"Unpaired ablation split membership: {dataset}/{fold}")
        for name, row in run_rows.items():
            for metric in METRIC_KEYS:
                raw_values = []
                for fold in range(5):
                    raw, metric_path, _ = raw_fold_metrics(run_paths[name], fold, row)
                    raw_values.append(raw[metric])
                    manifest[metric_path] = f"{dataset} {name} raw fold metric"
                verify_matches(
                    raw_values,
                    audit_fold_values(row["fold_values_pct"], metric),
                    f"{dataset}/{name}/{metric}",
                )
                if round(statistics.mean(raw_values) + 1e-9, 2) != round(
                    audit_target_means(row["target_means_pct"])[metric] + 1e-9, 2
                ):
                    raise ValueError(
                        f"Ablation raw mean does not match published table: {dataset}/{name}/{metric}"
                    )
        for left_name, right_name in ABLATION_CONTRASTS:
            left_row, right_row = run_rows[left_name], run_rows[right_name]
            for metric in METRIC_KEYS:
                left_scores = []
                right_scores = []
                for fold in range(5):
                    left_record, left_metric_path, _ = raw_fold_metrics(
                        run_paths[left_name], fold, left_row
                    )
                    right_record, right_metric_path, _ = raw_fold_metrics(
                        run_paths[right_name], fold, right_row
                    )
                    left_scores.append(left_record[metric])
                    right_scores.append(right_record[metric])
                    manifest[left_metric_path] = f"{dataset} {left_name} raw fold metric"
                    manifest[right_metric_path] = f"{dataset} {right_name} raw fold metric"
                differences = [
                    left_value - right_value
                    for left_value, right_value in zip(left_scores, right_scores)
                ]
                result = summarize_comparison(
                    family=TABLE2_FAMILY,
                    dataset=dataset,
                    setting="CONCH",
                    metric=metric,
                    contrast=f"{left_name} minus {right_name}",
                    comparator=right_name,
                    differences=differences,
                )
                result.update(
                    {
                        "left_mean_pct": statistics.mean(left_scores),
                        "right_mean_pct": statistics.mean(right_scores),
                    }
                )
                table2_rows.append(result)
                for fold, (left_value, right_value, difference) in enumerate(
                    zip(left_scores, right_scores, differences)
                ):
                    table2_folds.append(
                        {
                            "dataset": dataset,
                            "metric": metric,
                            "split_id": fold,
                            "left_condition": left_name,
                            "left_pct": left_value,
                            "right_condition": right_name,
                            "right_pct": right_value,
                            "difference_pp": difference,
                        }
                    )

    holm_adjust(table1_rows, TABLE1_FAMILY)
    holm_adjust(table2_rows, TABLE2_FAMILY)
    write_csv(out / "table1_paired_tests.csv", table1_rows)
    write_csv(out / "table1_fold_differences.csv", table1_folds)
    write_csv(out / "table2_paired_tests.csv", table2_rows)
    write_csv(out / "table2_fold_differences.csv", table2_folds)
    write_csv(out / "split_audit.csv", split_audit)
    write_csv(out / "run_config_audit.csv", list(config_rows.values()))

    code_path = Path(__file__).resolve()
    manifest[code_path] = "analysis script"
    source_roots = [("results_root", root)] + [
        (f"candidate_root_{index}", path)
        for index, path in enumerate(candidate_roots, start=1)
    ]
    manifest_rows = []
    for path, note in sorted(manifest.items(), key=lambda item: str(item[0]).casefold()):
        try:
            resolved_path = path.resolve()
            applicable = [
                (alias, base)
                for alias, base in source_roots
                if resolved_path.is_relative_to(base)
            ]
            if applicable:
                alias, base = max(applicable, key=lambda value: len(value[1].parts))
                rel_path = f"{alias}/{resolved_path.relative_to(base)}"
            elif resolved_path == code_path:
                rel_path = "analysis_script/analyze_reviewer5_comment2.py"
            else:
                rel_path = f"external/{path.name}"
        except ValueError:
            rel_path = f"external/{path.name}"
        if not path.is_file():
            raise FileNotFoundError(f"Manifest input disappeared: {path}")
        manifest_rows.append(
            {
                "source_relpath": rel_path,
                "input_role": note,
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
    write_csv(out / "input_manifest.csv", manifest_rows)
    software = {
        "python": __import__("sys").version,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "paired_test": "two-sided exact Wilcoxon signed-rank by enumeration",
        "zero_differences": "discarded (Wilcox convention)",
        "ties": "average absolute ranks; all 2^n sign assignments enumerated",
        "confidence_interval": "two-sided 95% Student-t interval for mean paired difference, df=4",
        "holm_families": {
            "Table1": len(table1_rows),
            "Table2": len(table2_rows),
        },
        "training_started": False,
    }
    (out / "analysis_environment.json").write_text(
        json.dumps(software, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()

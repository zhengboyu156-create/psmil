#!/usr/bin/env python3
"""Audit and summarize the 80 matched BRACS ablation runs without case-level data."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

DATASETS = ("BRACS7", "BRACS3")
SPLITS = tuple(range(5))
SEEDS = (2022, 2023)
VARIANTS = ("FULL", "RANDOM_SEMANTIC", "CLASS_SHUFFLED_SEMANTIC", "NO_TEXT_GUIDANCE")
METRICS = ("auc", "balanced_accuracy", "f1_macro", "accuracy")
def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty table: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def mean(values: list[float]) -> float:
    return statistics.mean(values)


def sample_sd(values: list[float]) -> float | None:
    return statistics.stdev(values) if len(values) > 1 else None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def metric_percent(metrics: dict[str, Any], key: str) -> float:
    value = metrics.get(key)
    if not isinstance(value, (float, int)) or not math.isfinite(float(value)):
        raise ValueError(f"Missing numeric metric {key!r}")
    if not 0.0 <= float(value) <= 1.0:
        raise ValueError(f"Metric {key!r} is outside [0, 1]: {value!r}")
    return float(value) * 100.0


def percent_or_none(value: Any) -> float | None:
    if not isinstance(value, (float, int)) or not math.isfinite(float(value)):
        return None
    return float(value) * 100.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.results_root.resolve()
    out_dir = args.out_dir.resolve()
    status_path = root / "matched_run_status.csv"
    with status_path.open("r", newline="", encoding="utf-8-sig") as stream:
        status_rows = list(csv.DictReader(stream))

    expected = {
        (dataset, split, seed, variant)
        for dataset in DATASETS for split in SPLITS for seed in SEEDS for variant in VARIANTS
    }
    by_key: dict[tuple[str, int, int, str], dict[str, Any]] = {}
    for row in status_rows:
        key = (row["dataset"], int(row["split_id"]), int(row["model_seed"]), row["variant"])
        if key in by_key:
            raise ValueError(f"Duplicate run in status file: {key}")
        by_key[key] = row
    missing, extra = expected - set(by_key), set(by_key) - expected
    if missing or extra:
        raise ValueError(f"Run matrix mismatch; missing={sorted(missing)}, extra={sorted(extra)}")

    raw_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    epoch_log_rows: list[dict[str, Any]] = []
    run_status_rows: list[dict[str, Any]] = []
    effective_configs: dict[tuple[str, int, int, str], dict[str, Any]] = {}
    for key in sorted(expected):
        dataset, split, seed, variant = key
        status = by_key[key]
        if status["status"] != "completed" or int(status["exit_code"]) != 0:
            raise ValueError(f"Run not completed cleanly: {status['run_id']} ({status['status']}, {status['exit_code']})")
        result_dir = Path(status["result_dir"])
        run_config_candidates = list(result_dir.rglob("run_config.json"))
        test_candidates = list(result_dir.rglob(f"test_best_paper_metrics_s{split}.json"))
        val_summary_candidates = list(result_dir.rglob(f"val_auc_paper_metrics_s{split}.json"))
        train_candidates = list(result_dir.rglob("train_epoch_summary.jsonl"))
        val_log_candidates = list(result_dir.rglob("val_epoch_summary.jsonl"))
        checkpoint_candidates = list(result_dir.rglob(f"s_{split}_checkpoint_auc.pt"))
        candidates = {
            "run_config": run_config_candidates,
            "test_best_metrics": test_candidates,
            "val_auc_summary": val_summary_candidates,
            "train_epoch_log": train_candidates,
            "validation_epoch_log": val_log_candidates,
            "selected_checkpoint": checkpoint_candidates,
        }
        for name, found in candidates.items():
            if len(found) != 1:
                raise ValueError(f"Expected one {name} for {status['run_id']}, found {len(found)}")

        config = read_json(run_config_candidates[0])
        cfg = config.get("args", {})
        effective_configs[key] = cfg
        required_settings = {
            "max_epochs": 20,
            "early_stopping": False,
            "es_metric": "auc",
            "no_preload": True,
            "seed": seed,
        }
        for name, expected_value in required_settings.items():
            if cfg.get(name) != expected_value:
                raise ValueError(f"{status['run_id']} config {name}={cfg.get(name)!r}; expected {expected_value!r}")

        test = read_json(test_candidates[0])
        if test.get("checkpoint_selection_metric") != "validation_auc":
            raise ValueError(f"{status['run_id']} did not select by validation AUC")
        checkpoint_info = test.get("checkpoint_info", {})
        if checkpoint_info.get("checkpoint_epoch") is None:
            raise ValueError(f"No selected checkpoint epoch in {status['run_id']}")
        selected_val_auc = checkpoint_info.get("checkpoint_val_auc")
        if not isinstance(selected_val_auc, (float, int)) or not math.isfinite(float(selected_val_auc)):
            raise ValueError(f"No finite selected validation AUC for {status['run_id']}")
        selected_epoch = int(checkpoint_info["checkpoint_epoch"])
        selected_epoch_val_candidates = list(result_dir.rglob(f"val_metrics_s{split}_e{selected_epoch}.json"))
        if len(selected_epoch_val_candidates) != 1:
            raise ValueError(f"Expected one selected-epoch validation record for {status['run_id']}, found {len(selected_epoch_val_candidates)}")
        selected_epoch_val = read_json(selected_epoch_val_candidates[0])
        selected_epoch_auc = selected_epoch_val.get("auc_roc")
        if not isinstance(selected_epoch_auc, (float, int)) or not math.isfinite(float(selected_epoch_auc)):
            raise ValueError(f"Selected-epoch validation AUC is not finite for {status['run_id']}")
        if abs(float(selected_val_auc) - float(selected_epoch_auc)) > 1e-8:
            raise ValueError(f"Checkpoint validation AUC does not match the selected epoch record for {status['run_id']}")

        train_epoch_events = read_jsonl(train_candidates[0])
        val_epoch_events = read_jsonl(val_log_candidates[0])
        epoch_events = train_epoch_events + val_epoch_events
        train_events = [row for row in train_epoch_events if row.get("phase") == "train" and isinstance(row.get("loss_mean"), (int, float))]
        val_events = [row for row in val_epoch_events if row.get("phase") == "val" and isinstance(row.get("loss_mean"), (int, float))]
        if not train_events:
            raise ValueError(f"No numeric training loss evidence for {status['run_id']}")
        first_event = min(train_events, key=lambda row: int(row.get("epoch", 0)))
        last_event = max(train_events, key=lambda row: int(row.get("epoch", 0)))
        epochs = sorted({int(item["epoch"]) for item in train_events})
        if epochs != list(range(20)):
            raise ValueError(f"{status['run_id']} has unexpected completed training epochs: {epochs}")
        if sorted({int(item["epoch"]) for item in val_events}) != list(range(20)):
            raise ValueError(f"{status['run_id']} has incomplete validation epoch summaries")
        if any(not math.isfinite(float(row["loss_mean"])) for row in train_events):
            raise ValueError(f"Non-finite training loss in {status['run_id']}")
        checkpoint = checkpoint_candidates[0]
        metrics_pct = {f"test_{metric}_pct": metric_percent(test, metric) for metric in METRICS}
        val_auc_pct = float(selected_epoch_auc) * 100.0
        row = {
            "dataset": dataset,
            "split_id": split,
            "model_seed": seed,
            "variant": variant,
            "run_id": status["run_id"],
            "status": status["status"],
            "duration_seconds": float(status["duration_seconds"]),
            "max_epochs": int(cfg["max_epochs"]),
            "epochs_with_train_loss": len({int(item["epoch"]) for item in train_events}),
            "first_epoch": int(first_event["epoch"]),
            "first_epoch_loss_mean": float(first_event["loss_mean"]),
            "last_epoch": int(last_event["epoch"]),
            "last_epoch_loss_mean": float(last_event["loss_mean"]),
            "selection_metric": "validation_auc",
            "selected_checkpoint_epoch": selected_epoch,
            "selected_checkpoint_val_auc_pct": float(checkpoint_info["checkpoint_val_auc"]) * 100.0,
            "validation_auc_pct": val_auc_pct,
            "validation_auc_definition": "macro one-vs-rest over class columns present in validation labels; absent classes ignored by training loop nanmean",
            **metrics_pct,
            "checkpoint_file": checkpoint.name,
            "checkpoint_bytes": checkpoint.stat().st_size,
            "checkpoint_sha256": sha256_file(checkpoint),
            "run_config_sha256": sha256_file(run_config_candidates[0]),
            "test_metrics_sha256": sha256_file(test_candidates[0]),
            "validation_metrics_sha256": sha256_file(selected_epoch_val_candidates[0]),
            "validation_epoch_log_sha256": sha256_file(val_log_candidates[0]),
            "final_fixed_label_validation_summary_sha256": sha256_file(val_summary_candidates[0]),
        }
        raw_rows.append(row)
        for event in epoch_events:
            if event.get("phase") not in {"train", "val"}:
                continue
            epoch_log_rows.append({
                "dataset": dataset, "split_id": split, "model_seed": seed, "variant": variant,
                "phase": event.get("phase"), "epoch": event.get("epoch"),
                "n_samples": event.get("n_samples"), "loss_mean": event.get("loss_mean"),
                "auc_roc_pct": percent_or_none(event.get("auc_roc", event.get("auc"))),
                "accuracy_pct": percent_or_none(event.get("accuracy")),
                "balanced_accuracy_pct": percent_or_none(event.get("balanced_accuracy")),
                "f1_macro_pct": percent_or_none(event.get("f1_macro")),
                "learning_rate": event.get("lr"),
            })
        run_status_rows.append({
            "dataset": dataset, "split_id": split, "model_seed": seed, "variant": variant,
            "run_id": status["run_id"], "status": status["status"], "exit_code": int(status["exit_code"]),
            "started_utc": status["started_utc"], "ended_utc": status["ended_utc"],
            "duration_seconds": float(status["duration_seconds"]),
            "gpu_at_start": status["gpu_at_start"], "gpu_at_end": status["gpu_at_end"],
            "first_epoch_loss_mean": float(first_event["loss_mean"]),
            "selected_checkpoint_epoch": selected_epoch,
            "checkpoint_sha256": row["checkpoint_sha256"],
        })
        audit_rows.append({
            "run_id": status["run_id"], "dataset": dataset, "split_id": split, "model_seed": seed,
            "variant": variant, "status": "PASS", "selection_metric": "validation_auc",
            "epochs_with_train_loss": row["epochs_with_train_loss"], "first_epoch_loss_mean": row["first_epoch_loss_mean"],
            "selected_checkpoint_epoch": row["selected_checkpoint_epoch"], "checkpoint_bytes": row["checkpoint_bytes"],
            "checkpoint_sha256": row["checkpoint_sha256"],
            "run_config_sha256": row["run_config_sha256"], "test_metrics_sha256": row["test_metrics_sha256"],
            "selected_epoch_validation_metrics_sha256": row["validation_metrics_sha256"],
            "validation_epoch_log_sha256": row["validation_epoch_log_sha256"],
            "final_fixed_label_validation_summary_sha256": row["final_fixed_label_validation_summary_sha256"],
        })

    # Check all four variants within each split/seed pair use identical effective
    # training arguments apart from the declared control input, No Text flags,
    # and isolated output naming.
    allowed_variant_fields = {
        "disable_text_classifier", "disable_text_gate", "exp_code", "results_dir",
        "text_prompt_5x_path", "text_prompt_10x_path", "text_prompt_20x_path",
        "text_prompt_feature_path",
    }
    config_audit_rows = []
    config_core_hashes: dict[tuple[str, int, int, str], str] = {}
    for dataset in DATASETS:
        for split in SPLITS:
            for seed in SEEDS:
                group = {variant: effective_configs[(dataset, split, seed, variant)] for variant in VARIANTS}
                all_keys = set().union(*(set(value) for value in group.values()))
                varying = {
                    name for name in all_keys
                    if len({json.dumps(group[variant].get(name), sort_keys=True, ensure_ascii=False) for variant in VARIANTS}) > 1
                }
                if not varying.issubset(allowed_variant_fields):
                    raise ValueError(f"Unexpected effective config differences for {(dataset, split, seed)}: {sorted(varying - allowed_variant_fields)}")
                for variant in VARIANTS:
                    args_for_variant = group[variant]
                    expected_no_text = variant == "NO_TEXT_GUIDANCE"
                    if bool(args_for_variant.get("disable_text_classifier")) != expected_no_text or bool(args_for_variant.get("disable_text_gate")) != expected_no_text:
                        raise ValueError(f"Unexpected No Text flags for {(dataset, split, seed, variant)}")
                    core = {k: v for k, v in args_for_variant.items() if k not in allowed_variant_fields}
                    signature = hashlib.sha256(json.dumps(core, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()
                    config_core_hashes[(dataset, split, seed, variant)] = signature
                if len({config_core_hashes[(dataset, split, seed, variant)] for variant in VARIANTS}) != 1:
                    raise ValueError(f"Core training argument hashes differ within matched group {(dataset, split, seed)}")
                config_audit_rows.append({
                    "dataset": dataset, "split_id": split, "model_seed": seed,
                    "variants": "|".join(VARIANTS), "varying_fields": "|".join(sorted(varying)),
                    "invariant_core_config_sha256": config_core_hashes[(dataset, split, seed, "FULL")],
                    "status": "PASS",
                })

    # Ensure the dataset-level training configuration remains fixed across the
    # five splits and two seeds after excluding known run/control-specific values.
    dataset_config_signatures: dict[str, set[str]] = defaultdict(set)
    safe_configs: dict[str, dict[str, Any]] = {}
    for dataset in DATASETS:
        for split in SPLITS:
            for seed in SEEDS:
                for variant in VARIANTS:
                    cfg = effective_configs[(dataset, split, seed, variant)]
                    stable = {k: v for k, v in cfg.items() if k not in allowed_variant_fields and k not in {"seed", "k_start", "k_end"}}
                    signature = hashlib.sha256(json.dumps(stable, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()
                    dataset_config_signatures[dataset].add(signature)
        if len(dataset_config_signatures[dataset]) != 1:
            raise ValueError(f"Dataset training arguments vary across splits/seeds for {dataset}: {len(dataset_config_signatures[dataset])} core configs")

        normalized_variants = {}
        for variant in VARIANTS:
            cfg = dict(effective_configs[(dataset, 0, 2022, variant)])
            normalized = {}
            for name, value in cfg.items():
                if name == "seed":
                    normalized[name] = "2022 or 2023, paired within split"
                elif name in {"k_start", "k_end"}:
                    normalized[name] = "fold-specific (0-4)"
                elif name == "exp_code":
                    normalized[name] = f"MATCHED_{dataset}_F<split>_{variant}"
                elif name == "results_dir":
                    normalized[name] = "<per-run output path omitted>"
                elif name in {"csv_path", "split_dir", "data_root_dir"} or re.search(r"(_path|_dir|_folder)$", name):
                    if name.startswith("text_prompt_") and variant == "RANDOM_SEMANTIC":
                        normalized[name] = "random semantic tensor; see control hashes in matched_seed_provenance.json"
                    elif name.startswith("text_prompt_") and variant == "CLASS_SHUFFLED_SEMANTIC":
                        normalized[name] = "class-shuffled semantic tensor; see control hashes in matched_seed_provenance.json"
                    elif name.startswith("text_prompt_"):
                        normalized[name] = "source prompt tensor; see source hashes in matched_seed_provenance.json"
                    elif name == "csv_path":
                        normalized[name] = "master label table; file hash in local input audit"
                    elif name == "split_dir":
                        normalized[name] = "five split CSVs; hashes/counts in matched_seed_provenance.json"
                    elif name == "data_root_dir" or name.startswith("data_folder_"):
                        normalized[name] = "precomputed feature cache; aggregate manifest hash in matched_seed_provenance.json"
                    elif isinstance(value, str) and re.match(r"^[A-Za-z]:[\\/]", value):
                        normalized[name] = "<local path omitted>"
                    else:
                        normalized[name] = "<local path omitted>" if isinstance(value, str) and (":" in value or value.startswith("/")) else value
                elif isinstance(value, str) and re.match(r"^[A-Za-z]:[\\/]", value):
                    normalized[name] = "<local path omitted>"
                else:
                    normalized[name] = value
            normalized_variants[variant] = normalized
        safe_configs[dataset] = normalized_variants

    # Replace the launcher's earlier regex-only evidence field (which could match
    # the bag_loss config label) with measured loss_mean from the epoch log.
    audit_by_id = {row["run_id"]: row for row in raw_rows}
    status_fields = list(status_rows[0])
    for row in status_rows:
        evidence = audit_by_id[row["run_id"]]
        row["first_train_evidence"] = f"train_epoch_summary.jsonl: epoch={evidence['first_epoch']} loss_mean={evidence['first_epoch_loss_mean']:.6f}"
    for dataset in DATASETS:
        for seed in SEEDS:
            subset = [row for row in status_rows if row["dataset"] == dataset and int(row["model_seed"]) == seed]
            random_seeds = {row["random_semantic_seed"] for row in subset if row["variant"] == "RANDOM_SEMANTIC"}
            permutations = {row["class_shuffle_permutation"] for row in subset if row["variant"] == "CLASS_SHUFFLED_SEMANTIC"}
            shuffle_seeds = {row["class_shuffle_seed"] for row in subset if row["variant"] == "CLASS_SHUFFLED_SEMANTIC"}
            if len(random_seeds) != 1 or len(permutations) != 1 or len(shuffle_seeds) != 1:
                raise ValueError(f"Random/shuffle controls are not shared consistently across splits: {dataset} seed {seed}")
    with status_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=status_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(status_rows)

    # Per split and variant: average the two matched seeds; their sample SD is
    # descriptive run-to-run variability, not an independent test-sample SD.
    groups: dict[tuple[str, int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in raw_rows:
        groups[(row["dataset"], row["split_id"], row["variant"])].append(row)
    variant_rows = []
    for (dataset, split, variant), group in sorted(groups.items()):
        if len(group) != 2 or {int(r["model_seed"]) for r in group} != set(SEEDS):
            raise ValueError(f"Unmatched seeds for {(dataset, split, variant)}")
        record: dict[str, Any] = {"dataset": dataset, "split_id": split, "variant": variant, "n_matched_seeds": 2}
        for metric in ("test_auc_pct", "test_balanced_accuracy_pct", "test_f1_macro_pct", "test_accuracy_pct"):
            values = [float(r[metric]) for r in group]
            record[f"{metric}_mean"] = mean(values)
            record[f"{metric}_sd_across_seeds"] = sample_sd(values)
            record[f"{metric}_min"] = min(values)
            record[f"{metric}_max"] = max(values)
        variant_rows.append(record)

    raw_index = {(r["dataset"], r["split_id"], r["model_seed"], r["variant"]): r for r in raw_rows}
    fold_diffs = []
    seed_diffs = []
    controls = VARIANTS[1:]
    for dataset in DATASETS:
        for split in SPLITS:
            for control in controls:
                matched = []
                for seed in SEEDS:
                    full = raw_index[(dataset, split, seed, "FULL")]
                    abl = raw_index[(dataset, split, seed, control)]
                    delta = {
                        "dataset": dataset, "split_id": split, "model_seed": seed,
                        "contrast": f"FULL - {control}",
                    }
                    for metric in ("test_auc_pct", "test_balanced_accuracy_pct", "test_f1_macro_pct", "test_accuracy_pct"):
                        diff = float(full[metric]) - float(abl[metric])
                        delta[f"{metric}_difference_pp"] = diff
                    seed_diffs.append(delta)
                    matched.append(delta)
                record = {"dataset": dataset, "split_id": split, "contrast": f"FULL - {control}", "n_matched_seeds": len(matched)}
                for metric in ("test_auc_pct", "test_balanced_accuracy_pct", "test_f1_macro_pct", "test_accuracy_pct"):
                    vals = [float(item[f"{metric}_difference_pp"]) for item in matched]
                    record[f"{metric}_difference_pp_mean_over_seeds"] = mean(vals)
                    record[f"{metric}_difference_pp_sd_across_seeds"] = sample_sd(vals)
                fold_diffs.append(record)

    aggregates = []
    for dataset in DATASETS:
        for variant in VARIANTS:
            selected = [r for r in variant_rows if r["dataset"] == dataset and r["variant"] == variant]
            item: dict[str, Any] = {
                "dataset": dataset, "variant": variant, "n_splits": 5, "seeds_per_split": 2,
                "interpretation": "descriptive; split partitions may overlap; no independent-replicate inference",
            }
            for metric in ("test_auc_pct", "test_balanced_accuracy_pct", "test_f1_macro_pct", "test_accuracy_pct"):
                values = [float(r[f"{metric}_mean"]) for r in selected]
                item[f"{metric}_mean_of_split_means"] = mean(values)
                item[f"{metric}_split_sd_descriptive"] = sample_sd(values)
                item[f"{metric}_split_min"] = min(values)
                item[f"{metric}_split_max"] = max(values)
            aggregates.append(item)

    delta_aggregates = []
    for dataset in DATASETS:
        for control in controls:
            selected = [r for r in fold_diffs if r["dataset"] == dataset and r["contrast"] == f"FULL - {control}"]
            item = {
                "dataset": dataset, "contrast": f"FULL - {control}", "n_splits": 5, "seeds_averaged_within_split": 2,
                "interpretation": "descriptive paired difference across five original splits; no new significance test",
            }
            for metric in ("test_auc_pct", "test_balanced_accuracy_pct", "test_f1_macro_pct", "test_accuracy_pct"):
                vals = [float(r[f"{metric}_difference_pp_mean_over_seeds"]) for r in selected]
                item[f"{metric}_mean_difference_pp"] = mean(vals)
                item[f"{metric}_split_sd_descriptive_pp"] = sample_sd(vals)
                item[f"{metric}_difference_pp_min"] = min(vals)
                item[f"{metric}_difference_pp_max"] = max(vals)
            delta_aggregates.append(item)

    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "Supplementary_Table_S4_MatchedSeed_Ablations.csv", raw_rows)
    write_csv(out_dir / "matched_seed_variant_by_split.csv", variant_rows)
    write_csv(out_dir / "matched_seed_differences_by_split.csv", fold_diffs)
    write_csv(out_dir / "matched_seed_differences_per_seed.csv", seed_diffs)
    write_csv(out_dir / "matched_seed_artifact_audit.csv", audit_rows)
    write_csv(out_dir / "matched_seed_effective_config_audit.csv", config_audit_rows)
    write_csv(out_dir / "matched_seed_epoch_logs.csv", epoch_log_rows)
    write_csv(out_dir / "matched_seed_run_status.csv", run_status_rows)
    write_csv(out_dir / "matched_seed_descriptive_summary.csv", aggregates)
    write_csv(out_dir / "matched_seed_descriptive_differences.csv", delta_aggregates)
    report = {
        "status": "complete",
        "planned_runs": 80,
        "completed_runs": len(raw_rows),
        "failed_runs": 0,
        "datasets": list(DATASETS),
        "splits": list(SPLITS),
        "model_seeds": list(SEEDS),
        "variants": list(VARIANTS),
        "selection": "validation AUC for all variants",
        "selection_auc_definition": "The training loop averages one-vs-rest AUC over class columns with both positive and negative validation examples; missing validation classes are excluded from that fold's macro mean. The separate fixed-label final validation summary can therefore be NaN on BRACS7 folds with absent classes; selected checkpoints were verified against finite per-epoch records.",
        "training_budget": {"max_epochs": 20, "early_stopping": False, "no_preload": True},
        "metric_scale": "percentage (0-100); difference columns are percentage points",
        "interpretation": "The two model seeds are matched within each of the five original splits. Seed variability is summarized within split. Split averages are descriptive because the original partitions may overlap; no new inferential test was performed.",
        "variant_summaries": aggregates,
        "paired_fold_differences": delta_aggregates,
        "files": [
            "Supplementary_Table_S4_MatchedSeed_Ablations.csv",
            "matched_seed_variant_by_split.csv",
            "matched_seed_differences_by_split.csv",
            "matched_seed_differences_per_seed.csv",
            "matched_seed_artifact_audit.csv",
            "matched_seed_effective_config_audit.csv",
            "matched_seed_epoch_logs.csv",
            "matched_seed_run_status.csv",
            "matched_seed_descriptive_summary.csv",
            "matched_seed_descriptive_differences.csv",
            "matched_seed_summary.json",
            "matched_seed_provenance.json",
            "matched_seed_effective_configs.json",
        ],
    }
    (out_dir / "matched_seed_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Emit a path-free provenance record. It retains hashes and settings without
    # slide IDs, patient IDs, local absolute paths, predictions, or model weights.
    input_audit = read_json(root / "input_audit_summary.json")
    feature_summary = read_json(root / "feature_cache_summary.json")
    training_env = read_json(root / "training_environment.json")
    source_manifest_path = root / "training_source_manifest.csv"
    source_hashes = {}
    with source_manifest_path.open("r", newline="", encoding="utf-8-sig") as stream:
        for item in csv.DictReader(stream):
            normalized = item["relative_path"].replace("\\", "/")
            if normalized in {"main.py", "core_utils.py", "model_MultiRes.py", "datasets/dataset_generic.py"}:
                source_hashes[normalized] = item["sha256"]
    controls = {}
    for dataset in DATASETS:
        for seed in SEEDS:
            metadata = read_json(root / "controls" / dataset / f"seed_{seed}" / "control_metadata.json")
            controls[f"{dataset}_seed_{seed}"] = {
                "class_order": metadata["class_order"],
                "control_seeds": metadata["control_seeds"],
                "class_shuffle_permutation": metadata["class_shuffle_permutation"],
                "class_shuffle_mapping": metadata["class_shuffle_mapping"],
                "random_generation": metadata["random_generation"],
                "class_shuffle_generation": metadata["class_shuffle_generation"],
                "files": [
                    {
                        "scale": item["scale"], "shape": item["shape"],
                        "source_sha256": item["source_sha256"],
                        "random_sha256": item["random_sha256"],
                        "class_shuffled_sha256": item["class_shuffled_sha256"],
                    }
                    for item in metadata["files"]
                ],
            }

    split_provenance = {}
    validation_class_counts = {}
    for dataset, details in input_audit["datasets"].items():
        split_provenance[dataset] = {
            "master_slide_count": details["master_slide_count"],
            "five_split_union_count": details["five_split_union_count"],
            "class_count": details["n_classes"],
            "folds": {
                fold: {"counts": item["counts"], "split_sha256": item["split_sha256"]}
                for fold, item in details["five_splits"].items()
            },
        }
        master_path = Path(details["master_csv"])
        split_dir = Path(details["split_dir"])
        with master_path.open("r", newline="", encoding="utf-8-sig") as stream:
            master_rows = list(csv.DictReader(stream))
        label_field = "label_3class" if dataset == "BRACS3" else "type"
        labels = {item["slide_id"].strip(): item[label_field].strip() for item in master_rows if item.get("slide_id", "").strip()}
        fold_class_counts = {}
        for split in SPLITS:
            counts: dict[str, int] = defaultdict(int)
            with (split_dir / f"splits_{split}.csv").open("r", newline="", encoding="utf-8-sig") as stream:
                for row in csv.DictReader(stream):
                    slide_id = (row.get("val") or "").strip()
                    if slide_id:
                        counts[labels[slide_id]] += 1
            fold_class_counts[str(split)] = {
                "counts": dict(sorted(counts.items())),
                "classes_present": len(counts),
                "classes_missing": int(details["n_classes"]) - len(counts),
            }
        validation_class_counts[dataset] = fold_class_counts

    safe_environment = {key: value for key, value in training_env.items() if key not in {"h5py_path"}}
    provenance = {
        "experiment": "Reviewer 5 matched-seed ablation reruns",
        "status": "80/80 complete; 0 failed",
        "scope": {"datasets": list(DATASETS), "splits": list(SPLITS), "model_seeds": list(SEEDS), "variants": list(VARIANTS)},
        "training_protocol": {
            "max_epochs": 20, "early_stopping": False, "checkpoint_selection": "best validation AUC",
            "no_preload": True, "feature_cache_asset_count": feature_summary["unique_asset_files_hashed"],
            "feature_cache_total_bytes": feature_summary["unique_asset_total_bytes"],
            "feature_cache_manifest_sha256": feature_summary["feature_cache_manifest_sha256"],
            "training_code_manifest_sha256": input_audit["training_source_manifest_sha256"],
            "training_sources_sha256": source_hashes,
            "selection_auc_definition": report["selection_auc_definition"],
        },
        "splits": split_provenance,
        "validation_class_counts": validation_class_counts,
        "semantic_controls": controls,
        "software_environment": safe_environment,
        "limitations": [
            "Seed differences are summarized within each original split; the two seeds are matched training replicates, not additional test cohorts.",
            "Five-fold summaries are descriptive; BRACS3 test appearances overlap across the original splits.",
            "The final fixed-label BRACS7 validation summary is NaN on folds missing a class, while the training checkpoint metric averages only evaluable class-wise OVR AUCs; all selected checkpoints were checked against finite per-epoch records.",
        ],
        "local_checkpoint_hashes_recorded": True,
        "weights_uploaded": False,
        "slide_ids_patient_ids_and_predictions_in_this_record": False,
    }
    provenance_path = out_dir / "matched_seed_provenance.json"
    provenance_path.write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    effective_configs_path = out_dir / "matched_seed_effective_configs.json"
    effective_configs_path.write_text(json.dumps({
        "config_status": "sanitized effective CLI arguments; local paths are replaced with source/control aliases",
        "dataset_common_args_verified_across_all_splits_and_seeds": True,
        "configs_by_dataset_and_variant": safe_configs,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    deliverable_names = report["files"]
    upload_manifest = []
    for name in deliverable_names:
        p = out_dir / name
        upload_manifest.append({"file": name, "bytes": p.stat().st_size, "sha256": sha256_file(p)})
    write_csv(out_dir / "matched_seed_upload_manifest.csv", upload_manifest)
    print(json.dumps({"completed_runs": len(raw_rows), "failed_runs": 0, "output_dir": str(out_dir), "summary": report["paired_fold_differences"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()

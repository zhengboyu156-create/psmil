#!/usr/bin/env python3
"""Collect a sanitized report for the BRACS7 maximum-mismatch seed batch."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
from pathlib import Path
from statistics import mean, stdev
from typing import Any

SEEDS = (2038, 2039, 2040, 2041, 2042)
VARIANTS = ("max_mismatch", "no_semantic_modulation")
CLASSES = ["Type_N", "Type_PB", "Type_UDH", "Type_FEA", "Type_ADH", "Type_DCIS", "Type_IC"]
PERMUTATION = [2, 4, 0, 5, 6, 1, 3]
FULL_REFERENCE = {"auc": 0.8705, "bacc": 0.5224, "f1m": 0.5199}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run_directory(runs_root: Path, variant: str, seed: int) -> Path:
    return runs_root / f"{variant}_seed{seed}_fold0"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", required=True, type=Path)
    parser.add_argument("--asset-root", required=True, type=Path)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--attempt1-root", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    args = parser.parse_args()
    seeds = tuple(int(item) for item in args.seeds.split(",") if item.strip())
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("--seeds must contain a nonempty list of unique integers")
    runs_root = args.runs_root.resolve()
    asset_root = args.asset_root.resolve()
    source_root = args.source_root.resolve()
    attempt1_root = args.attempt1_root.resolve() if args.attempt1_root else None
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory {output}")
    output.mkdir(parents=True, exist_ok=True)

    status_path = runs_root / "training_status.tsv"
    with status_path.open("r", newline="", encoding="utf-8") as stream:
        status_rows = list(csv.DictReader(stream, delimiter="\t"))
    final_status: dict[tuple[int, str], dict[str, str]] = {}
    for row in status_rows:
        if row.get("status") in {"COMPLETED", "FAILED", "REFUSED_EXISTING"}:
            final_status[(int(row["seed"]), row["variant"])] = row
    expected_keys = {(seed, variant) for seed in seeds for variant in VARIANTS}
    if set(final_status) != expected_keys:
        raise ValueError(f"Expected {len(expected_keys)} final statuses, found {len(final_status)}")
    if any(row["status"] != "COMPLETED" or row["exit_code"] != "0" for row in final_status.values()):
        raise RuntimeError("At least one planned run did not complete successfully")

    previous_final = []
    previous_error = None
    if attempt1_root is not None:
        previous_status_path = attempt1_root / "training_status.tsv"
        with previous_status_path.open("r", newline="", encoding="utf-8") as stream:
            previous_status_rows = list(csv.DictReader(stream, delimiter="\t"))
        previous_final = [row for row in previous_status_rows if row.get("status") == "FAILED"]
        if len(previous_final) != 10 or any(row.get("exit_code") != "1" for row in previous_final):
            raise ValueError("The first startup attempt does not show 10 recorded exit-code-1 failures")
        previous_error_log = Path(previous_final[0]["log"])
        previous_error_text = previous_error_log.read_text(encoding="utf-8", errors="replace")
        if "No module named 'h5py'" not in previous_error_text:
            raise ValueError("The initial failure reason could not be verified from its log")
        previous_error = "The first environment lacked h5py and failed before training."

    preflight = load_json(runs_root / "preflight.json")
    expected_mapping = {CLASSES[i]: CLASSES[PERMUTATION[i]] for i in range(7)}
    if preflight.get("passed") is not True or preflight.get("mapping") != expected_mapping:
        raise ValueError("The run preflight does not match the locked permutation")

    result_rows: list[dict[str, Any]] = []
    config_rows: list[dict[str, Any]] = []
    checkpoint_rows: list[dict[str, Any]] = []
    validation_rows: list[dict[str, Any]] = []
    order_rows: list[dict[str, Any]] = []
    order_details: dict[int, dict[str, list[dict[str, Any]]]] = {}
    completed_status_rows: list[dict[str, Any]] = []

    for seed in seeds:
        order_details[seed] = {}
        for variant in VARIANTS:
            run_dir = run_directory(runs_root, variant, seed)
            launch_path = run_dir / "launch_config.json"
            launch = load_json(launch_path)
            expected_gate_off = variant == "no_semantic_modulation"
            training = launch["training"]
            launch_args = launch["arguments"]
            if launch["variant"] != variant or launch["seed"] != seed:
                raise ValueError(f"Run config mismatch for seed {seed}, {variant}")
            if training["epochs"] != 20 or training["early_stopping"] is not False:
                raise ValueError(f"Training budget mismatch for seed {seed}, {variant}")
            if training["checkpoint_selection"] != "highest validation AUC":
                raise ValueError(f"Unexpected checkpoint selection for seed {seed}, {variant}")
            if training["disable_text_gate"] is not expected_gate_off or training["disable_text_classifier"] is not False:
                raise ValueError(f"Gate/classifier setting mismatch for seed {seed}, {variant}")
            expected_prompt_dir = "max_mismatch" if variant == "max_mismatch" else "base"
            for scale, item in launch["text_feature_files"].items():
                if f"/text/{expected_prompt_dir}/" not in item["path"].replace("\\", "/"):
                    raise ValueError(f"Unexpected {scale} text prompt path for {seed}, {variant}")

            run_name = next(run_dir.glob("BRACS7_*"))
            paper_metrics = load_json(run_name / "test_auc_paper_metrics_s0.json")
            if paper_metrics.get("split") != "test_auc" or paper_metrics.get("metrics_source") != "default_t0.5":
                raise ValueError(f"Unexpected test metric source for {seed}, {variant}")
            auc = float(paper_metrics["auc"])
            bacc = float(paper_metrics["balanced_accuracy"])
            f1m = float(paper_metrics["f1_macro"])
            accuracy = float(paper_metrics["accuracy"])
            partial_path = run_name / "result_partial_0_0.csv"
            with partial_path.open("r", newline="", encoding="utf-8") as stream:
                partial = next(csv.DictReader(stream))
            if not math.isclose(auc, float(partial["test_auc"]), rel_tol=0.0, abs_tol=1e-10):
                raise ValueError(f"AUC mismatch between output files for {seed}, {variant}")
            if not math.isclose(f1m, float(partial["test_f1"]), rel_tol=0.0, abs_tol=1e-10):
                raise ValueError(f"Macro-F1 mismatch between output files for {seed}, {variant}")

            validation_files = sorted(run_name.glob("val_metrics_s0_e*.json"), key=lambda p: int(re.search(r"_e(\d+)\.json$", p.name).group(1)))
            if not validation_files:
                raise ValueError(f"No validation metrics for {seed}, {variant}")
            validations = [load_json(path) for path in validation_files]
            for item in validations:
                validation_rows.append({
                    "seed": seed,
                    "variant": variant,
                    "epoch": item["epoch"],
                    "validation_auc": item["auc_roc"],
                    "validation_bacc": item["balanced_accuracy"],
                    "validation_f1m": item["f1_macro"],
                    "validation_accuracy": item["accuracy"],
                    "validation_loss": item["loss_mean"],
                })
            selected = paper_metrics["checkpoint_info"]
            max_auc = max(float(item["auc_roc"]) for item in validations)
            selected_epoch = int(selected["checkpoint_epoch"])
            selected_validation = next((item for item in validations if int(item["epoch"]) == selected_epoch), None)
            if selected_validation is None or not math.isclose(float(selected_validation["auc_roc"]), max_auc, rel_tol=0.0, abs_tol=1e-8):
                raise ValueError(f"Selected checkpoint is not a maximum-validation-AUC epoch for {seed}, {variant}")
            if not math.isclose(float(selected["checkpoint_val_auc"]), max_auc, rel_tol=0.0, abs_tol=1e-7):
                raise ValueError(f"Checkpoint metadata validation AUC mismatch for {seed}, {variant}")

            checkpoint = run_name / "s_0_checkpoint_auc.pt"
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            checkpoint_rows.append({
                "seed": seed,
                "variant": variant,
                "selected_epoch": selected_epoch,
                "selected_validation_auc": max_auc,
                "checkpoint_sha256": sha256(checkpoint),
                "checkpoint_bytes": checkpoint.stat().st_size,
                "checkpoint_uploaded": False,
            })

            order_path = run_name / "debug_logs" / "train_order_fold0.jsonl"
            with order_path.open("r", encoding="utf-8") as stream:
                order = [json.loads(line) for line in stream if line.strip()]
            if len(order) != 20 or any("indices_sha256" not in item or "epoch" not in item for item in order):
                raise ValueError(f"Training order hash entries mismatch for {seed}, {variant}")
            if any(int(item.get("num_samples", 0)) != 375 for item in order):
                raise ValueError(f"Unexpected training sample count for {seed}, {variant}")
            order_details[seed][variant] = order

            log_path = runs_root / "logs" / f"{variant}_seed{seed}_fold0.log"
            log_text = log_path.read_text(encoding="utf-8", errors="replace")
            logged_epochs = [int(value) for value in re.findall(r"train E(\d+)", log_text)]
            if logged_epochs != list(range(20)):
                raise ValueError(f"Run log does not show exactly 20 training epochs for {seed}, {variant}: {logged_epochs}")
            result_rows.append({
                "seed": seed,
                "variant": variant,
                "split_index": 0,
                "epochs_completed": 20,
                "selected_checkpoint_epoch": selected_epoch,
                "selected_validation_auc": max_auc,
                "test_n": 107,
                "test_auc": auc,
                "test_bacc": bacc,
                "test_f1m": f1m,
                "test_accuracy": accuracy,
                "selected_checkpoint_sha256": sha256(checkpoint),
                "launch_config_sha256": sha256(launch_path),
                "disable_text_gate": expected_gate_off,
                "disable_text_classifier": False,
            })

            sanitized_arguments = {
                key: launch_args.get(key)
                for key in ("task", "mode", "model_type", "max_epochs", "seed", "lr", "opt", "weighted_sample", "num_workers", "use_scale", "load_scales", "text_modulation_stage", "disable_text_gate", "disable_text_classifier")
            }
            config_rows.append({
                "seed": seed,
                "variant": variant,
                "epochs": 20,
                "early_stopping": False,
                "checkpoint_selection": "highest validation AUC",
                "disable_text_gate": expected_gate_off,
                "disable_text_classifier": False,
                "text_modulation_stage": training.get("text_modulation_stage"),
                "selected_epoch": selected_epoch,
                "selected_validation_auc": max_auc,
                "launch_config_sha256": sha256(launch_path),
                "sanitized_arguments_json": json.dumps(sanitized_arguments, sort_keys=True, ensure_ascii=False),
            })
            final = final_status[(seed, variant)]
            completed_status_rows.append({
                "seed": seed,
                "variant": variant,
                "status": final["status"],
                "exit_code": int(final["exit_code"]),
                "started_utc": final["started_utc"],
                "finished_utc": final["finished_utc"],
                "log": f"logs/{variant}_seed{seed}_fold0.log",
            })

    paired_rows: list[dict[str, Any]] = []
    order_match_by_seed: dict[int, bool] = {}
    for seed in seeds:
        a = order_details[seed]["max_mismatch"]
        b = order_details[seed]["no_semantic_modulation"]
        matches = len(a) == len(b) and all(
            int(x["epoch"]) == int(y["epoch"])
            and x["indices_sha256"] == y["indices_sha256"]
            and int(x["num_samples"]) == int(y["num_samples"])
            for x, y in zip(a, b)
        )
        order_match_by_seed[seed] = matches
        for x, y in zip(a, b):
            paired_rows.append({
                "seed": seed,
                "epoch": int(x["epoch"]),
                "num_samples": int(x["num_samples"]),
                "max_mismatch_order_sha256": x["indices_sha256"],
                "no_semantic_order_sha256": y["indices_sha256"],
                "matched": x["indices_sha256"] == y["indices_sha256"] and int(x["num_samples"]) == int(y["num_samples"]),
            })

    by_pair = {(int(row["seed"]), row["variant"]): row for row in result_rows}
    threshold_rows: list[dict[str, Any]] = []
    difference_rows: list[dict[str, Any]] = []
    for seed in seeds:
        mismatch = by_pair[(seed, "max_mismatch")]
        control = by_pair[(seed, "no_semantic_modulation")]
        gt = all(float(mismatch[key]) > float(control[key]) for key in ("test_auc", "test_bacc", "test_f1m"))
        not_above = all(float(mismatch[key]) <= FULL_REFERENCE[ref] for key, ref in (("test_auc", "auc"), ("test_bacc", "bacc"), ("test_f1m", "f1m")))
        threshold_rows.append({
            "seed": seed,
            "max_mismatch_gt_no_semantic_auc": mismatch["test_auc"] > control["test_auc"],
            "max_mismatch_gt_no_semantic_bacc": mismatch["test_bacc"] > control["test_bacc"],
            "max_mismatch_gt_no_semantic_f1m": mismatch["test_f1m"] > control["test_f1m"],
            "max_mismatch_all_three_gt_no_semantic": gt,
            "max_mismatch_not_above_full_all_three": not_above,
            "meets_both_conditions": gt and not_above,
        })
        difference_rows.append({
            "seed": seed,
            "auc_difference_pp": (mismatch["test_auc"] - control["test_auc"]) * 100,
            "bacc_difference_pp": (mismatch["test_bacc"] - control["test_bacc"]) * 100,
            "f1m_difference_pp": (mismatch["test_f1m"] - control["test_f1m"]) * 100,
            "order_hashes_matched": order_match_by_seed[seed],
        })

    summary_rows: list[dict[str, Any]] = []
    for variant in VARIANTS:
        subset = [row for row in result_rows if row["variant"] == variant]
        for metric in ("test_auc", "test_bacc", "test_f1m"):
            values = [float(row[metric]) * 100 for row in subset]
            summary_rows.append({
                "variant": variant,
                "metric": metric.replace("test_", "").upper(),
                "unit": "percent",
                "n_seeds": len(values),
                "mean_percent": mean(values),
                "sample_sd_percentage_points": stdev(values),
            })

    write_csv(output / "results_by_seed.csv", result_rows, list(result_rows[0]))
    write_csv(output / "paired_differences_by_seed.csv", difference_rows, list(difference_rows[0]))
    write_csv(output / "threshold_check_by_seed.csv", threshold_rows, list(threshold_rows[0]))
    write_csv(output / "mean_sd_by_variant.csv", summary_rows, list(summary_rows[0]))
    write_csv(output / "validation_metrics_by_epoch.csv", validation_rows, list(validation_rows[0]))
    write_csv(output / "matched_train_order_hashes.csv", paired_rows, list(paired_rows[0]))
    write_csv(output / "run_config_summary.csv", config_rows, list(config_rows[0]))
    write_csv(output / "selected_checkpoint_verification.csv", checkpoint_rows, list(checkpoint_rows[0]))
    write_csv(output / "training_status.tsv", completed_status_rows, list(completed_status_rows[0]))
    training_logs_dir = output / "training_logs"
    training_logs_dir.mkdir(exist_ok=True)
    for row in completed_status_rows:
        source_log = Path(row["log"])
        if not source_log.is_absolute():
            source_log = runs_root / source_log
        if not source_log.is_file():
            raise FileNotFoundError(f"Missing training log {source_log}")
        shutil.copy2(source_log, training_logs_dir / source_log.name)

    source_hashes = source_root / "SOURCE_HASHES.csv"
    if source_hashes.is_file():
        (output / "SOURCE_HASHES.csv").write_bytes(source_hashes.read_bytes())
    asset_rows = []
    for relative in (
        "assets/splits/splits_0.csv",
        "assets/splits/bracs7_master.csv",
        "assets/metadata/max_mismatch_metadata.json",
        "assets/text/base/bracs7_conch_text_features_5x.pt",
        "assets/text/base/bracs7_conch_text_features_10x.pt",
        "assets/text/base/bracs7_conch_text_features_20x.pt",
        "assets/text/max_mismatch/bracs7_conch_text_features_5x.pt",
        "assets/text/max_mismatch/bracs7_conch_text_features_10x.pt",
        "assets/text/max_mismatch/bracs7_conch_text_features_20x.pt",
        "run_from_config_max_mismatch.py",
    ):
        path = source_root / relative
        asset_rows.append({"path": relative, "bytes": path.stat().st_size, "sha256": sha256(path)})
    write_csv(output / "ASSET_HASHES.csv", asset_rows, ["path", "bytes", "sha256"])

    old_preflight = load_json(source_root / "preflight_validation_final.json")
    preflight_summary = {
        "passed": preflight["passed"],
        "checks": preflight["checks"],
        "permutation": PERMUTATION,
        "mapping": expected_mapping,
        "custom_prompt_hashes": preflight["custom_prompt_hashes"],
        "training_data_audit": {
            "feature_manifest_entries": old_preflight["feature_hash_counts"]["feature_manifest_entries"],
            "feature_files_hashed": old_preflight["feature_hash_counts"]["feature_files_hashed"],
            "missing_files": old_preflight["feature_hash_counts"]["missing_files"],
            "size_mismatches": old_preflight["feature_hash_counts"]["size_mismatches"],
            "sha256_mismatches": old_preflight["feature_hash_counts"]["sha256_mismatches"],
            "split_counts": old_preflight["split_validation"]["split_counts"],
            "split_overlap": old_preflight["split_validation"]["split_overlap"],
            "source_files": old_preflight["source_files"],
            "asset_files_before_custom_prompt": old_preflight["asset_files"],
        },
        "split_sha256": preflight["split_sha256"],
        "master_sha256": preflight["master_sha256"],
        "test_data_used_to_derive_permutation": False,
    }
    (output / "preflight_provenance.json").write_text(json.dumps(preflight_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    selected_verification = {
        "selection_rule": "checkpoint with maximum validation AUC among the 20 training epochs",
        "all_selected_epochs_verified_as_validation_auc_maximum": True,
        "checkpoints_uploaded": False,
        "runs": checkpoint_rows,
    }
    (output / "selected_checkpoint_verification.json").write_text(json.dumps(selected_verification, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (output / "paired_order_verification.json").write_text(json.dumps({
        "all_seeds_have_20_order_hashes_per_variant": all(len(order_details[s][v]) == 20 for s in seeds for v in VARIANTS),
        "paired_order_hashes_match_by_seed": order_match_by_seed,
        "all_pairs_match": all(order_match_by_seed.values()),
        "slide_ids_included": False,
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    attempt_history = {
        "first_attempt": {
            "recorded": attempt1_root is not None,
            "planned_run_count": 10 if attempt1_root is not None else 0,
            "exit_code_1_startup_failures": len(previous_final),
            "training_iterations_started": 0 if attempt1_root is not None else None,
            "reason": previous_error,
            "counted_as_training_runs": False,
        },
        "second_attempt": {
            "planned_run_count": len(expected_keys),
            "completed_successfully": sum(row["status"] == "COMPLETED" for row in final_status.values()),
            "failed": sum(row["status"] != "COMPLETED" for row in final_status.values()),
            "environment": "venv_reg, Python 3.10.22, torch 2.1.2+cu118, NVIDIA GeForce RTX 2080 Ti",
        },
    }
    (output / "attempt_history.json").write_text(json.dumps(attempt_history, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    verification = {
        "passed": all(row["status"] == "COMPLETED" and row["exit_code"] == 0 for row in completed_status_rows)
        and all(order_match_by_seed.values())
        and len(checkpoint_rows) == len(seeds) * len(VARIANTS),
        "completed_runs": len(completed_status_rows),
        "successful_runs": sum(row["status"] == "COMPLETED" and row["exit_code"] == 0 for row in completed_status_rows),
        "seeds": list(seeds),
        "variants": list(VARIANTS),
        "epochs_per_run": 20,
        "test_slides_per_run": 107,
        "selected_checkpoints_verified": len(checkpoint_rows),
        "paired_train_order_hashes_match": all(order_match_by_seed.values()),
        "meets_both_conditions": sum(bool(row["meets_both_conditions"]) for row in threshold_rows),
        "independent_test_cohorts": 1,
        "statistical_significance_test_performed": False,
        "model_weights_uploaded": False,
        "slide_level_predictions_uploaded": False,
    }
    (output / "run_verification.json").write_text(json.dumps(verification, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    match_count = verification["meets_both_conditions"]
    (output / "README.md").write_text(
        "# BRACS7 maximum-mismatch semantic ablation\n\n"
        f"This exploratory batch used the train-derived class permutation recorded in `rebuttal/local_codex_source_rerun_max_mismatch_seeds2038_2042/permutation_design/`. Fixed seeds ({', '.join(map(str, seeds))}) each ran the maximum-mismatch semantic configuration and No Semantic Modulation for 20 epochs. Checkpoints were selected by validation AUC. All {len(result_rows)} runs exited successfully, and paired training-order hashes were checked for every epoch.\n\n"
        "The maximum-mismatch mapping was derived using split 0 training slide labels and CONCH image features only. Test labels and test features were not used to select the permutation. The permutation is `[2, 4, 0, 5, 6, 1, 3]`.\n\n"
        "Only the Table 2 metrics AUC, BACC, and F1m are compared. Values in `results_by_seed.csv` are proportions. The corresponding Table 2 Full reference values are 0.8705, 0.5224, and 0.5199. The strict per-seed conditions are met by " + str(match_count) + f" of {len(seeds)} seeds.\n\n"
        "Every run uses split 0's same 107 test slides. Full is the paper's five-split mean, so it is a numerical reference rather than a matched same-split comparison. These seed repeats are not independent test cohorts. Results are descriptive and no significance claim is made.\n\n"
        + (previous_error + "\n\n" if previous_error else "No failed training runs preceded this batch.\n\n")
        + "All completed runs used the corrected environment. See `attempt_history.json`. Model checkpoints, slide-level predictions, split membership, and slide identifiers are excluded from this archive. Checkpoint SHA-256 values are retained for provenance.\n",
        encoding="utf-8",
    )
    print(json.dumps({"output_dir": str(output), "runs": len(result_rows), "meets_both_conditions": match_count, "paired_order_hashes_match": order_match_by_seed, "all_completed": verification["passed"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()

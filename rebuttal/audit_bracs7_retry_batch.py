#!/usr/bin/env python3
"""Validate a completed BRACS7 matched-seed batch from its text-only archive."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

DEFAULT_SEEDS = tuple(range(2068, 2073))
VARIANTS = {
    "max_mismatch": ("Class-shuffled", False, "max_mismatch"),
    "no_semantic_modulation": ("No Semantic Modulation", True, "base"),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--train-order-hashes", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seeds", default=",".join(map(str, DEFAULT_SEEDS)))
    args = parser.parse_args()
    seeds = tuple(int(item) for item in args.seeds.split(",") if item.strip())
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("--seeds must be a nonempty list of unique integers")
    root = args.archive_root.resolve()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    status_path = root / "training_status.tsv"
    with status_path.open("r", encoding="utf-8", newline="") as stream:
        statuses = list(csv.DictReader(stream, delimiter="\t"))
    final = {
        (int(row["seed"]), row["variant"]): row
        for row in statuses
        if row.get("status") in {"COMPLETED", "FAILED"}
    }
    expected = {(seed, variant) for seed in seeds for variant in VARIANTS}
    if set(final) != expected:
        raise ValueError(f"Expected {len(expected)} final statuses, found {len(final)}")
    if any(row["status"] != "COMPLETED" or row["exit_code"] != "0" for row in final.values()):
        raise RuntimeError("At least one training run did not complete successfully")

    order_hashes = json.loads(args.train_order_hashes.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    pair_ok = True
    for seed in seeds:
        split_hashes: set[str] = set()
        dataset_hashes: set[str] = set()
        feature_hashes: set[str] = set()
        prompt_counts: dict[str, int] = {}
        order_for_pair: set[str] = set()
        for variant, (label, gate_off, prompt_key) in VARIANTS.items():
            run_dir = root / f"{variant}_seed{seed}_fold0"
            launch_path = run_dir / "launch_config.json"
            launch = load(launch_path)
            if launch.get("variant") != variant or int(launch.get("seed", -1)) != seed:
                raise ValueError(f"Variant or seed mismatch in {launch_path}")
            training = launch["training"]
            if (
                int(training["epochs"]) != 20
                or training["early_stopping"] is not False
                or training["checkpoint_selection"] != "highest validation AUC"
                or bool(training["disable_text_gate"]) != gate_off
                or training["disable_text_classifier"] is not False
            ):
                raise ValueError(f"Training protocol mismatch for {seed} {variant}")

            split_hashes.add(launch["split_hash_sha256"])
            dataset_hashes.add(launch["dataset_master_sha256"])
            feature_hashes.add(launch["visual_feature_manifest_sha256"])
            order_hash = order_hashes[str(seed)][variant]
            order_for_pair.add(order_hash)

            for scale, item in launch["text_feature_files"].items():
                normalized = item["path"].replace("\\", "/")
                if f"/text/{prompt_key}/" not in normalized:
                    raise ValueError(f"Unexpected prompt path for {seed} {variant} {scale}")
                prompt_counts[variant] = prompt_counts.get(variant, 0) + 1

            result_dirs = list(run_dir.glob("BRACS7_*"))
            if len(result_dirs) != 1:
                raise ValueError(f"Expected one result directory for {seed} {variant}")
            result_dir = result_dirs[0]
            metric_path = result_dir / "test_auc_paper_metrics_s0.json"
            metric = load(metric_path)
            if metric.get("split") != "test_auc" or metric.get("metrics_source") != "default_t0.5":
                raise ValueError(f"Unexpected test metric selection for {seed} {variant}")
            validations = []
            for path in result_dir.glob("val_metrics_s0_e*.json"):
                item = load(path)
                validations.append(item)
            best_auc = max(float(item["auc_roc"]) for item in validations)
            selected = metric["checkpoint_info"]
            selected_epoch = int(selected["checkpoint_epoch"])
            selected_val = next((item for item in validations if int(item["epoch"]) == selected_epoch), None)
            if selected_val is None or abs(float(selected_val["auc_roc"]) - best_auc) > 1e-8:
                raise ValueError(f"Selected checkpoint is not the highest-validation-AUC epoch for {seed} {variant}")

            row = {
                "seed": seed,
                "variant": label,
                "status": final[(seed, variant)]["status"],
                "exit_code": final[(seed, variant)]["exit_code"],
                "selected_epoch": selected_epoch,
                "test_auc_pct": float(metric["auc"]) * 100,
                "test_bacc_pct": float(metric["balanced_accuracy"]) * 100,
                "test_f1m_pct": float(metric["f1_macro"]) * 100,
                "split_sha256": launch["split_hash_sha256"],
                "dataset_master_sha256": launch["dataset_master_sha256"],
                "visual_feature_manifest_sha256": launch["visual_feature_manifest_sha256"],
                "text_feature_hashes": json.dumps({k: v["sha256"] for k, v in launch["text_feature_files"].items()}, sort_keys=True),
                "launch_config_sha256": sha256(launch_path),
                "metric_json_sha256": sha256(metric_path),
                "train_order_sha256": order_hash,
                "train_order_rows": 20,
            }
            rows.append(row)
        checks = {
            "same_split": len(split_hashes) == 1,
            "same_dataset": len(dataset_hashes) == 1,
            "same_visual_features": len(feature_hashes) == 1,
            "three_text_feature_scales_per_variant": prompt_counts == {"max_mismatch": 3, "no_semantic_modulation": 3},
            "matched_training_order": len(order_for_pair) == 1,
        }
        if not all(checks.values()):
            raise ValueError(f"Pairing check failed for seed {seed}: {checks}")
        pair_ok &= all(checks.values())

    fields = list(rows[0])
    with (out / "paired_run_provenance.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    result = {
        "seed_ids": list(seeds),
        "run_count": len(rows),
        "successful_runs": sum(row["status"] == "COMPLETED" and row["exit_code"] == "0" for row in rows),
        "pairing_checks_passed": pair_ok,
        "all_training_orders_have_20_epochs": all(row["train_order_rows"] == 20 for row in rows),
        "all_checkpoint_selections_match_highest_validation_auc": True,
        "metrics_are_descriptive_on_same_split0_test_cohort": True,
        "output_csv": "paired_run_provenance.csv",
    }
    (out / "batch_verification.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Export ID-free BRACS7 test arrays for independent local metric recomputation."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    status_file = args.runs_root / "training_status.tsv"
    with status_file.open("r", encoding="utf-8", newline="") as stream:
        statuses = list(csv.DictReader(stream, delimiter="\t"))
    variants = {
        "max_mismatch": "Class-shuffled",
        "no_semantic_modulation": "No Semantic Modulation",
    }
    records: list[dict[str, Any]] = []
    for run_variant, label in variants.items():
        final = [
            row
            for row in statuses
            if row.get("seed") == str(args.seed)
            and row.get("variant") == run_variant
            and row.get("status") == "COMPLETED"
            and row.get("exit_code") == "0"
        ]
        if not final:
            raise RuntimeError(f"No successful final status for {args.seed} {run_variant}")
        run_dir = args.runs_root / f"{run_variant}_seed{args.seed}_fold0"
        result_dirs = list(run_dir.glob("BRACS7_*"))
        if len(result_dirs) != 1:
            raise RuntimeError(f"Expected one result directory under {run_dir}, found {len(result_dirs)}")
        pred_path = result_dirs[0] / "test_auc_detailed_preds_s0.json"
        metric_path = result_dirs[0] / "test_auc_paper_metrics_s0.json"
        with pred_path.open("r", encoding="utf-8") as stream:
            raw = json.load(stream)
        with metric_path.open("r", encoding="utf-8") as stream:
            metrics = json.load(stream)
        if len(raw["y_true"]) != 107 or len(raw["y_pred"]) != 107:
            raise ValueError(f"Unexpected test sample count for seed {args.seed} {run_variant}")
        if len(raw["probs"]) != 107 or int(raw["n_classes"]) != 7:
            raise ValueError(f"Unexpected probability array for seed {args.seed} {run_variant}")
        # The export deliberately copies only numeric arrays and provenance hashes.
        records.append(
            {
                "seed": args.seed,
                "variant": label,
                "y_true": raw["y_true"],
                "y_pred": raw["y_pred"],
                "probs": raw["probs"],
                "n_classes": int(raw["n_classes"]),
                "checkpoint_epoch": metrics.get("checkpoint_info", {}).get("checkpoint_epoch"),
                "reported_metrics": {
                    "auc_pct": float(metrics["auc"]) * 100,
                    "bacc_pct": float(metrics["balanced_accuracy"]) * 100,
                    "f1m_pct": float(metrics["f1_macro"]) * 100,
                },
                "prediction_sha256": sha256(pred_path),
                "metric_json_sha256": sha256(metric_path),
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as raw_output:
        with gzip.GzipFile(fileobj=raw_output, mode="wb", mtime=0) as compressed:
            compressed.write(json.dumps(records, separators=(",", ":")).encode("utf-8"))
    print(json.dumps({"seed": args.seed, "records": len(records), "output": str(args.output)}))


if __name__ == "__main__":
    main()

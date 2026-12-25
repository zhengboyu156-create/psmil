#!/usr/bin/env python
"""
Summarize sanitized Reviewer 4 Comment 4 benchmark JSON logs into a machine-readable CSV
and print a concise Markdown comparison table.

Usage:
    python summarize_benchmark.py
"""
import csv
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "raw_logs"
OUT_CSV = BASE_DIR / "resource_benchmark_summary.csv"

METHOD_ORDER = [
    "psm_static",
    "psm_hist",
    "map_mil",
    "cod_mil",
    "vila_mil",
    "mgpath",
]

FIELDNAMES = [
    "method_id",
    "method",
    "status",
    "scales",
    "extra_inputs",
    "input_dim",
    "patch_cap",
    "precision",
    "batch_size",
    "configured_epochs",
    "seed",
    "optimizer",
    "checkpoint_selection",
    "inference_checkpoint_source",
    "params_total",
    "params_trainable",
    "params_active_forward",
    "train_total_wall_s",
    "train_epoch_total_median_s",
    "train_epoch_total_mean_s",
    "train_epoch_total_iqr_s",
    "train_epoch_compute_median_s",
    "train_epoch_compute_mean_s",
    "train_epoch_compute_sum_s",
    "train_epoch_io_h2d_median_s",
    "train_peak_alloc_mib",
    "train_peak_reserved_mib",
    "infer_test_slides",
    "infer_passes",
    "infer_model_only_pass_mean_s",
    "infer_model_only_pass_std_s",
    "infer_model_only_pass_median_s",
    "infer_model_only_per_wsi_median_ms",
    "infer_model_only_per_wsi_iqr_ms",
    "infer_model_only_per_wsi_mean_ms",
    "infer_model_only_per_wsi_std_ms",
    "infer_model_only_per_wsi_p90_ms",
    "infer_model_only_per_wsi_max_ms",
    "infer_peak_alloc_mib",
    "infer_peak_reserved_mib",
    "infer_io_h2d_pass_median_s",
    "infer_io_h2d_pass_min_s",
    "infer_io_h2d_pass_max_s",
    "infer_io_h2d_per_wsi_median_ms",
    "split_sha256",
    "python_version",
    "torch_version",
    "cuda_version",
    "gpu_name",
]


def main():
    rows = []
    for key in METHOD_ORDER:
        p = RAW_DIR / f"result_{key}.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing raw log: {p}")
        d = json.loads(p.read_text(encoding="utf-8"))
        tr = d["training"]
        inf = d["inference_model_only"]
        io = d["inference_io_h2d"]
        env = d["environment"]
        sp = d["split_provenance"]
        comp_sum = sum(e["train_compute_s"] for e in tr["epochs"])

        rows.append({
            "method_id": d["method_id"],
            "method": d["method"],
            "status": d["status"],
            "scales": d["scales"],
            "extra_inputs": d["extra_inputs"],
            "input_dim": d["input_dim"],
            "patch_cap": d["patch_cap"],
            "precision": d["precision"],
            "batch_size": d["batch_size"],
            "configured_epochs": d["configured_epochs"],
            "seed": d["seed"],
            "optimizer": d["optimizer"],
            "checkpoint_selection": d["checkpoint_selection"],
            "inference_checkpoint_source": d["inference_checkpoint_source"],
            "params_total": d["params_total"],
            "params_trainable": d["params_trainable"],
            "params_active_forward": d["params_active_forward"],
            "train_total_wall_s": round(tr["total_wall_s"], 3),
            "train_epoch_total_median_s": round(tr["epoch_total_s"]["median"], 3),
            "train_epoch_total_mean_s": round(tr["epoch_total_s"]["mean"], 3),
            "train_epoch_total_iqr_s": round(tr["epoch_total_s"]["iqr"], 3),
            "train_epoch_compute_median_s": round(tr["epoch_train_compute_s"]["median"], 3),
            "train_epoch_compute_mean_s": round(tr["epoch_train_compute_s"]["mean"], 3),
            "train_epoch_compute_sum_s": round(comp_sum, 3),
            "train_epoch_io_h2d_median_s": round(tr["epoch_train_io_h2d_s"]["median"], 3),
            "train_peak_alloc_mib": round(tr["peak_alloc_mb"], 2),
            "train_peak_reserved_mib": round(tr["peak_reserved_mb"], 2),
            "infer_test_slides": inf["n_slides"],
            "infer_passes": inf["n_passes"],
            "infer_model_only_pass_mean_s": round(inf["pass_total_s"]["mean"], 4),
            "infer_model_only_pass_std_s": round(inf["pass_total_s"]["std"], 4),
            "infer_model_only_pass_median_s": round(inf["pass_total_s"]["median"], 4),
            "infer_model_only_per_wsi_median_ms": round(inf["per_slide_ms"]["median"], 3),
            "infer_model_only_per_wsi_iqr_ms": round(inf["per_slide_ms"]["iqr"], 3),
            "infer_model_only_per_wsi_mean_ms": round(inf["per_slide_ms"]["mean"], 3),
            "infer_model_only_per_wsi_std_ms": round(inf["per_slide_ms"]["std"], 3),
            "infer_model_only_per_wsi_p90_ms": round(inf["per_slide_ms"]["p90"], 3),
            "infer_model_only_per_wsi_max_ms": round(inf["per_slide_ms"]["max"], 3),
            "infer_peak_alloc_mib": round(inf["peak_alloc_mb"], 2),
            "infer_peak_reserved_mib": round(inf["peak_reserved_mb"], 2),
            "infer_io_h2d_pass_median_s": round(io["pass_total_s"]["median"], 3),
            "infer_io_h2d_pass_min_s": round(io["pass_total_s"]["min"], 3),
            "infer_io_h2d_pass_max_s": round(io["pass_total_s"]["max"], 3),
            "infer_io_h2d_per_wsi_median_ms": round(io["per_slide_ms"]["median"], 2),
            "split_sha256": sp["split_sha256"],
            "python_version": env["python"],
            "torch_version": env["torch"],
            "cuda_version": env["cuda"],
            "gpu_name": env["gpu_name"],
        })

    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {OUT_CSV} ({len(rows)} rows)")
    print()
    print("| Method | Scales | Params (Total / Train) | Epochs | Train Comp Med (s/ep) | Train Ep Med (s/ep) | Train Wall (s) | Train VRAM Alloc/Res (MiB) | Infer 107 WSIs (s) | Infer Med [IQR] (ms/WSI) | Infer VRAM Alloc/Res (MiB) | Warm I/O+H2D 107 WSIs (s) |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        print(
            f"| {r['method']} | {r['scales']} | "
            f"{r['params_total']:,} / {r['params_trainable']:,} | "
            f"{r['configured_epochs']} | "
            f"{r['train_epoch_compute_median_s']:.2f} | "
            f"{r['train_epoch_total_median_s']:.2f} | "
            f"{r['train_total_wall_s']:.1f} | "
            f"{r['train_peak_alloc_mib']:.1f} / {r['train_peak_reserved_mib']:.0f} | "
            f"{r['infer_model_only_pass_mean_s']:.3f} ± {r['infer_model_only_pass_std_s']:.3f} | "
            f"{r['infer_model_only_per_wsi_median_ms']:.2f} [{r['infer_model_only_per_wsi_iqr_ms']:.2f}] | "
            f"{r['infer_peak_alloc_mib']:.1f} / {r['infer_peak_reserved_mib']:.0f} | "
            f"{r['infer_io_h2d_pass_median_s']:.3f} |"
        )


if __name__ == "__main__":
    main()

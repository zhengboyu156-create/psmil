#!/usr/bin/env python
"""Compute 5-fold paired statistical tests (paired t-test, 95% t-CI, exact Wilcoxon)
comparing PSM-MIL against all 15 Table 1 baselines across all 4 datasets x 2 encoders x 3 metrics (360 pairs).
"""
from __future__ import annotations

import itertools
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, t as t_dist, ttest_rel

REB = Path(r"C:\Users\Administrator\Documents\Codex\2026-12-24\bspc-codex-threads-01a268f7-5ebc-72a0-2\work\psmil-benchmark\rebuttal")
AUDIT_CSV = Path(r"C:\Users\Administrator\Desktop\实验结果汇总\paper_table_mean_std_audit.csv")
VILA_CONCH_3 = Path(r"D:\psmil\tmp\vila_conch_bracs_brca4_metrics_audit.json")
OUT_DIR = REB / "paired_t_analysis_sdmil_style"

DATASETS = ("BRACS7", "BRACS3", "BRCA4", "TCGA-Lung")
BACKBONES = ("CONCH", "PLIP")
METRICS = ("AUC", "BACC", "F1m")
BASELINES_ORDER = (
    "Max-pooling", "Mean-pooling", "CLAM-SB", "DSMIL", "TransMIL",
    "ACMIL", "MHIM-MIL", "AttriMIL", "PTCMIL", "RRT-MIL",
    "DTFD-MIL", "CoD-MIL", "MAP-MIL", "ViLa-MIL", "MGPATH",
)

NAME_MAP = {
    "Max-pooling": "Max-pooling",
    "Mean-pooling": "Mean-pooling",
    "CLAM-SB": "CLAM-SB",
    "DSMIL": "DSMIL",
    "TransMIL": "TransMIL",
    "ACMIL": "ACMIL",
    "MHIM-MIL": "MHIM-MIL",
    "AttriMIL": "AttriMIL",
    "PTCMIL": "PTCMIL",
    "RRT-MIL": "RRT-MIL",
    "DTFD-MIL": "DTFD-MIL",
    "CoD-MIL": "CoD-MIL",
    "MAP-MIL": "MAP-MIL",
}


def parse_folds(text: str, metric: str) -> list[float]:
    m = re.search(rf"{re.escape(metric)}_folds=([^|]+)", str(text))
    if not m:
        raise ValueError(f"Missing {metric}_folds in {text}")
    return [float(x.strip()) for x in m.group(1).split(";")]


def exact_wilcoxon(diffs: list[float]) -> tuple[float, float]:
    nonzero = [float(d) for d in diffs if not math.isclose(d, 0.0, abs_tol=1e-12)]
    n = len(nonzero)
    if n == 0:
        return 0.0, 1.0
    ranks = rankdata([abs(d) for d in nonzero], method="average")
    w_pos = float(sum(r for d, r in zip(nonzero, ranks) if d > 0))
    w_neg = float(sum(r for d, r in zip(nonzero, ranks) if d < 0))
    w_obs = min(w_pos, w_neg)
    extreme = 0
    total = 1 << n
    for signs in itertools.product((-1, 1), repeat=n):
        wp = sum(r for s, r in zip(signs, ranks) if s > 0)
        wn = sum(r for s, r in zip(signs, ranks) if s < 0)
        if min(wp, wn) <= w_obs + 1e-12:
            extreme += 1
    return w_obs, extreme / total


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, max(prev, pvals[idx] * (m - rank)))
        adj[idx] = val
        prev = val
    return adj


def load_all_fold_data() -> dict[tuple[str, str, str], dict[str, list[float]]]:
    """Return dict[(dataset, backbone, method)] -> {'AUC': [5], 'BACC': [5], 'F1m': [5]} in percent."""
    data: dict[tuple[str, str, str], dict[str, list[float]]] = {}

    # 1. Load 13 original baselines + PSM-MIL from audit CSV
    audit = pd.read_csv(AUDIT_CSV, encoding="utf-8-sig")
    main = audit[audit["table"] == "main_results"].copy()
    for _, row in main.iterrows():
        ds, bb, rk = str(row["dataset"]), str(row["backbone"]), str(row["row_key"])
        method = "PSM-MIL" if "ours" in rk.lower() else NAME_MAP.get(rk, rk)
        data[(ds, bb, method)] = {m: parse_folds(row["fold_values_pct"], m) for m in METRICS}

    # Apply exact BRACS3/PLIP override from reviewer5_comment2_analysis/table1_fold_differences.csv
    fd = pd.read_csv(REB / "reviewer5_comment2_analysis" / "table1_fold_differences.csv", encoding="utf-8-sig")
    sub = fd[(fd["dataset"] == "BRACS3") & (fd["backbone"] == "PLIP")]
    for m in METRICS:
        sm = sub[sub["metric"] == m].sort_values("split_id")
        if len(sm) == 5:
            data[("BRACS3", "PLIP", "PSM-MIL")][m] = [float(x) for x in sm["psm_mil_pct"].tolist()]
            data[("BRACS3", "PLIP", "MAP-MIL")][m] = [float(x) for x in sm["baseline_pct"].tolist()]

    # 2. Load MGPATH (all 8 settings, 30ep)
    mg_conch_map = {
        "BRACS7": (REB / "mgpath_conch_bracs7_30ep_seed2023/metrics_per_fold.csv", "auc_ovr_macro", "bacc", "f1_macro"),
        "BRACS3": (REB / "mgpath_conch_bracs3_30ep_seed2023/metrics_per_fold.csv", "auc_ovr_macro", "bacc", "f1_macro"),
        "BRCA4": (REB / "mgpath_conch_brca4_30ep_seed2023/metrics_per_fold.csv", "auc_ovr_macro", "bacc", "f1_macro"),
        "TCGA-Lung": (REB / "mgpath_conch_tcga_lung_5fold_30ep/per_fold_metrics_fixed30.csv", "AUC", "BACC", "Macro-F1"),
    }
    for ds, (p, ca, cb, cf) in mg_conch_map.items():
        df = pd.read_csv(p).sort_values("fold")
        scale = 100.0 if df[ca].max() <= 1.0 else 1.0
        data[(ds, "CONCH", "MGPATH")] = {
            "AUC": (df[ca].astype(float) * scale).tolist(),
            "BACC": (df[cb].astype(float) * scale).tolist(),
            "F1m": (df[cf].astype(float) * scale).tolist(),
        }

    df_mg_plip = pd.read_csv(REB / "mgpath_bracs_brca4_plip_5fold_30ep_20261223/metrics_per_fold.csv")
    for ds in ("BRACS7", "BRACS3", "BRCA4"):
        sub = df_mg_plip[df_mg_plip["dataset"] == ds].sort_values("fold")
        scale = 100.0 if sub["AUC_macro_ovr"].max() <= 1.0 else 1.0
        data[(ds, "PLIP", "MGPATH")] = {
            "AUC": (sub["AUC_macro_ovr"].astype(float) * scale).tolist(),
            "BACC": (sub["BACC"].astype(float) * scale).tolist(),
            "F1m": (sub["Macro_F1"].astype(float) * scale).tolist(),
        }
    df_mg_lung_plip = pd.read_csv(REB / "mgpath_tcga_lung_plip_5fold_30ep_seed2023/metrics_per_fold.csv").sort_values("fold")
    scale = 100.0 if df_mg_lung_plip["AUC"].max() <= 1.0 else 1.0
    data[("TCGA-Lung", "PLIP", "MGPATH")] = {
        "AUC": (df_mg_lung_plip["AUC"].astype(float) * scale).tolist(),
        "BACC": (df_mg_lung_plip["BACC"].astype(float) * scale).tolist(),
        "F1m": (df_mg_lung_plip["Macro_F1"].astype(float) * scale).tolist(),
    }

    # 3. Load ViLa-MIL (all 8 settings, 30ep)
    vc3 = json.loads(VILA_CONCH_3.read_text(encoding="utf-8"))
    for ds, key in (("BRACS7", "bracs7"), ("BRACS3", "bracs3"), ("BRCA4", "brca4")):
        folds = sorted(vc3[key]["conch"]["folds"], key=lambda r: r["fold"])
        data[(ds, "CONCH", "ViLa-MIL")] = {
            "AUC": [float(r["auc"]) * 100.0 for r in folds],
            "BACC": [float(r["bacc"]) * 100.0 for r in folds],
            "F1m": [float(r["f1"]) * 100.0 for r in folds],
        }
    vl_conch = json.loads((REB / "vila_mil_tcga_lung_conch_5fold_30ep/metrics_recomputed.json").read_text(encoding="utf-8"))
    folds = sorted(vl_conch["fold_metrics"], key=lambda r: r["fold"])
    def _pick(r, *keys):
        for k in keys:
            if k in r:
                v = float(r[k])
                return v * 100.0 if v <= 1.0 else v
        raise KeyError(f"None of {keys} in {list(r.keys())}")
    data[("TCGA-Lung", "CONCH", "ViLa-MIL")] = {
        "AUC": [_pick(r, "auc", "AUC", "auc_macro", "test_auc") for r in folds],
        "BACC": [_pick(r, "bacc", "BACC", "balanced_accuracy", "test_bacc") for r in folds],
        "F1m": [_pick(r, "macro_f1", "f1_macro", "F1m", "f1", "test_macro_f1") for r in folds],
    }

    vp4 = json.loads((REB / "vila_plip_four_datasets_5fold_30ep/metrics_recomputed.json").read_text(encoding="utf-8"))
    for ds, key in (("BRACS7", "bracs7"), ("BRACS3", "bracs3"), ("BRCA4", "brca4"), ("TCGA-Lung", "lung")):
        folds = sorted(vp4[key]["folds"], key=lambda r: r["fold"])
        data[(ds, "PLIP", "ViLa-MIL")] = {
            "AUC": [float(r["auc"]) * 100.0 for r in folds],
            "BACC": [float(r["bacc"]) * 100.0 for r in folds],
            "F1m": [float(r["macro_f1"]) * 100.0 for r in folds],
        }

    return data


def main() -> None:
    data = load_all_fold_data()
    rows = []
    for ds in DATASETS:
        for bb in BACKBONES:
            psm = data[(ds, bb, "PSM-MIL")]
            for metric in METRICS:
                y_psm = psm[metric]
                # Identify strongest baseline by 5-fold mean
                best_base = max(BASELINES_ORDER, key=lambda b: float(np.mean(data[(ds, bb, b)][metric])))
                block = []
                for base in BASELINES_ORDER:
                    y_base = data[(ds, bb, base)][metric]
                    diffs = [a - b for a, b in zip(y_psm, y_base)]
                    arr = np.asarray(diffs, dtype=float)
                    mean_d = float(arr.mean())
                    sd_d = float(arr.std(ddof=1))
                    se_d = sd_d / math.sqrt(5)
                    if se_d == 0.0:
                        t_stat = float("inf") if mean_d > 0 else (float("-inf") if mean_d < 0 else 0.0)
                        p_two = 0.0 if mean_d != 0 else 1.0
                        p_one = 0.0 if mean_d > 0 else (1.0 if mean_d < 0 else 0.5)
                    else:
                        t_stat, p_two = ttest_rel(y_psm, y_base)
                        t_stat, p_two = float(t_stat), float(p_two)
                        p_one = float(t_dist.sf(t_stat, df=4))
                    ci_half = float(t_dist.ppf(0.975, df=4) * se_d)
                    w_stat, p_wil = exact_wilcoxon(diffs)
                    block.append({
                        "dataset": ds,
                        "backbone": bb,
                        "metric": metric,
                        "baseline": base,
                        "is_strongest_baseline": base == best_base,
                        "n_pairs": 5,
                        "df": 4,
                        "psm_mean_pct": float(np.mean(y_psm)),
                        "baseline_mean_pct": float(np.mean(y_base)),
                        "mean_diff_pp": mean_d,
                        "sd_diff_pp": sd_d,
                        "ci95_low_pp": mean_d - ci_half,
                        "ci95_high_pp": mean_d + ci_half,
                        "t_stat": t_stat,
                        "p_two_sided": p_two,
                        "p_one_sided_greater_exploratory": p_one,
                        "wilcoxon_W": w_stat,
                        "wilcoxon_p_two_sided": p_wil,
                        "folds_won": int(sum(d > 0 for d in diffs)),
                    })
                # Within-(dataset, backbone, metric) Holm across 15 baselines
                adj_15 = holm_adjust([r["p_two_sided"] for r in block])
                for r, a in zip(block, adj_15):
                    r["p_holm_within_15"] = a
                rows.extend(block)

    # Global Holm across all 360 pairs
    adj_360 = holm_adjust([r["p_two_sided"] for r in rows])
    for r, a in zip(rows, adj_360):
        r["p_holm_global_360"] = a

    df = pd.DataFrame(rows)
    out_csv = OUT_DIR / "table1_all15_baselines_paired_t.csv"
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    print(f"Saved {len(df)} rows -> {out_csv}\n")
    for ds in DATASETS:
        for bb in BACKBONES:
            line = [f"{ds:9s} {bb:5s}"]
            for metric in METRICS:
                sub = df[(df["dataset"] == ds) & (df["backbone"] == bb) & (df["metric"] == metric)]
                pos = int((sub["mean_diff_pp"] > 0).sum())
                s05 = int(((sub["mean_diff_pp"] > 0) & (sub["p_two_sided"] < 0.05)).sum())
                s01 = int(((sub["mean_diff_pp"] > 0) & (sub["p_two_sided"] < 0.01)).sum())
                neg = int(((sub["mean_diff_pp"] < 0) & (sub["p_two_sided"] < 0.05)).sum())
                line.append(f"{metric}: {s05:2d}/15 (p<.01:{s01:2d}, win:{pos:2d}, neg:{neg})")
            print(" | ".join(line))

    pos_all = int((df["mean_diff_pp"] > 0).sum())
    s05_all = int(((df["mean_diff_pp"] > 0) & (df["p_two_sided"] < 0.05)).sum())
    s01_all = int(((df["mean_diff_pp"] > 0) & (df["p_two_sided"] < 0.01)).sum())
    neg_all = int(((df["mean_diff_pp"] < 0) & (df["p_two_sided"] < 0.05)).sum())
    print(f"\nTOTAL (360 pairs): win={pos_all}/360 ({pos_all/3.6:.1f}%), sig+(p<0.05)={s05_all}/360 ({s05_all/3.6:.1f}%), sig+(p<0.01)={s01_all}/360 ({s01_all/3.6:.1f}%), sig-(p<0.05)={neg_all}/360")

    print("\n=== ViLa-MIL & MGPATH vs PSM-MIL (CONCH + PLIP) ===")
    for base in ("ViLa-MIL", "MGPATH"):
        sub = df[df["baseline"] == base]
        pos = int((sub["mean_diff_pp"] > 0).sum())
        s05 = int(((sub["mean_diff_pp"] > 0) & (sub["p_two_sided"] < 0.05)).sum())
        s01 = int(((sub["mean_diff_pp"] > 0) & (sub["p_two_sided"] < 0.01)).sum())
        neg = int(((sub["mean_diff_pp"] < 0) & (sub["p_two_sided"] < 0.05)).sum())
        print(f"  vs {base:8s}: win={pos}/24, sig+(p<0.05)={s05}/24, sig+(p<0.01)={s01}/24, sig-={neg}/24")


if __name__ == "__main__":
    main()

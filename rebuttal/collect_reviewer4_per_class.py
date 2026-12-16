#!/usr/bin/env python3
"""Recompute per-class metrics from saved five-fold BRACS/BRCA4/TCGA predictions.

The script writes only class aggregates, fold-level aggregate metrics, source-file
hashes, and count-only split audits. It never exports slide IDs or per-slide
predictions.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import pickle
import statistics
from pathlib import Path
from typing import Any


TABLE1 = {
    ("bracs7", "conch"): {
        "PSM-MIL": (87.05, 52.24, 51.99),
        "MAP-MIL": (86.27, 46.00, 44.18),
    },
    ("bracs7", "plip"): {
        "PSM-MIL": (81.71, 42.79, 40.84),
        "MAP-MIL": (80.98, 37.23, 36.37),
    },
    ("bracs3", "conch"): {
        "PSM-MIL": (94.14, 83.53, 81.46),
        "MAP-MIL": (91.84, 74.19, 73.16),
    },
    ("bracs3", "plip"): {
        "PSM-MIL": (87.56, 70.15, 70.56),
        "MAP-MIL": (87.49, 70.91, 70.37),
    },
    ("brca4", "conch"): {
        "PSM-MIL": (83.89, 62.26, 61.76),
        "MAP-MIL": (83.18, 56.75, 57.05),
    },
    ("brca4", "plip"): {
        "PSM-MIL": (74.97, 53.45, 51.20),
        "MAP-MIL": (78.30, 46.33, 45.53),
    },
    ("tcgalung", "conch"): {
        "PSM-MIL": (98.75, 95.75, 95.77),
        "MAP-MIL": (98.78, 94.52, 94.47),
    },
    ("tcgalung", "plip"): {
        "PSM-MIL": (97.05, 92.15, 92.14),
        "MAP-MIL": (94.26, 87.61, 89.16),
    },
}

TABLE1_SD = {
    ("bracs7", "conch"): {"PSM-MIL": (0.81, 2.80, 3.14), "MAP-MIL": (0.70, 5.83, 7.69)},
    ("bracs7", "plip"): {"PSM-MIL": (0.55, 1.73, 1.04), "MAP-MIL": (1.32, 3.41, 3.98)},
    ("bracs3", "conch"): {"PSM-MIL": (1.95, 4.69, 4.47), "MAP-MIL": (1.52, 6.37, 5.55)},
    ("bracs3", "plip"): {"PSM-MIL": (2.77, 3.99, 3.54), "MAP-MIL": (2.20, 3.92, 2.79)},
    ("brca4", "conch"): {"PSM-MIL": (1.85, 5.18, 5.82), "MAP-MIL": (1.92, 5.55, 7.57)},
    ("brca4", "plip"): {"PSM-MIL": (3.54, 5.95, 6.23), "MAP-MIL": (1.16, 5.97, 7.32)},
    ("tcgalung", "conch"): {"PSM-MIL": (0.64, 0.62, 0.60), "MAP-MIL": (1.02, 1.15, 1.16)},
    ("tcgalung", "plip"): {"PSM-MIL": (1.04, 1.37, 1.35), "MAP-MIL": (1.91, 1.78, 2.04)},
}

CLASS_NAMES = {
    "bracs7": ["Type_N", "Type_PB", "Type_UDH", "Type_FEA", "Type_ADH", "Type_DCIS", "Type_IC"],
    "bracs3": ["Benign", "Atypical", "Malignant"],
    "brca4": ["Luminal A", "Luminal B", "Basal-like", "HER2-enriched"],
    "tcgalung": ["LUAD", "LUSC"],
}
CLASS_MAP_KEYS = {
    "bracs7": ["Type_N", "Type_PB", "Type_UDH", "Type_FEA", "Type_ADH", "Type_DCIS", "Type_IC"],
    "bracs3": ["Benign", "Atypical", "Malignant"],
    "brca4": ["Luminal A", "Luminal B", "Basal-like", "HER2-enriched"],
    "tcgalung": ["LUAD", "LUSC"],
}

PSM_PREF = {
    ("bracs7", "conch"): Path("\u4e09\u500d\u7387\u6587\u672c"),
    ("bracs7", "plip"): Path("\u4e09\u500d\u7387\u6587\u672c"),
    ("bracs3", "conch"): Path("5x10x20x_text"),
    ("bracs3", "plip"): Path("\u4e09\u500d\u7387\u6587\u672c"),
    ("brca4", "conch"): Path("5x10x20x_text"),
    ("brca4", "plip"): Path("BRCA4_PLIP_ThreeBranchABMIL_TEXT_stage6_AUX165_AUXW453520_s2021"),
    ("tcgalung", "conch"): Path("Lung_ThreeBranchABMIL_TEXT_ADAPTIVE_BETA120_1016_PROMPTV6_AUX150_A5_080_s2021"),
    ("tcgalung", "plip"): Path("Lung_ThreeBranchABMIL_TEXT_PLIP_AUX150_A5_080_A10_200_A20_150_s2021"),
}

MAP_PREF = {
    ("bracs7", "conch"): Path("MAPMIL_20x"),
    ("bracs7", "plip"): Path("MAPMIL_20x"),
    ("bracs3", "conch"): Path("MAPMIL_20x"),
    ("bracs3", "plip"): Path("MAPMIL_20x"),
    ("brca4", "conch"): Path("BRCA4_CONCH_MAPMIL_20x_s2021"),
    ("brca4", "plip"): Path("BRCA4_PLIP_MAPMIL_20x_s2021"),
    ("tcgalung", "conch"): Path("Lung_MAPMIL_20x_1016_s2021"),
    ("tcgalung", "plip"): Path("Lung_MAPMIL_20x_1016_s2021"),
}


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def metric_triplet(row: dict[str, Any]) -> tuple[float, float, float]:
    auc = row.get("auc", row.get("auc_macro"))
    bacc = row.get("balanced_accuracy", row.get("bal_acc"))
    f1 = row.get("f1_macro")
    if auc is None or bacc is None or f1 is None:
        raise ValueError("Missing AUC, balanced accuracy, or macro-F1 field")
    return float(auc) * 100, float(bacc) * 100, float(f1) * 100


def summarize_triplet(rows: list[tuple[float, float, float]]) -> tuple[list[float], list[float]]:
    means = [statistics.mean(x[i] for x in rows) for i in range(3)]
    # The manuscript's reported five-fold standard deviations match population SD.
    sds = [statistics.pstdev(x[i] for x in rows) for i in range(3)]
    return means, sds


def count_metrics(y_true: list[int], y_pred: list[int], n_classes: int) -> tuple[list[list[int]], list[dict[str, float | int]]]:
    cm = [[0 for _ in range(n_classes)] for _ in range(n_classes)]
    for y, p in zip(y_true, y_pred):
        if not 0 <= int(y) < n_classes or not 0 <= int(p) < n_classes:
            raise ValueError("Prediction contains a class index outside the recorded mapping")
        cm[int(y)][int(p)] += 1
    metrics: list[dict[str, float | int]] = []
    for c in range(n_classes):
        tp = cm[c][c]
        support = sum(cm[c])
        predicted = sum(cm[r][c] for r in range(n_classes))
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        metrics.append({"precision": precision, "recall": recall, "f1": f1, "support": support})
    return cm, metrics


def test_ids_from_split(path: Path) -> list[str]:
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "test" not in reader.fieldnames:
            raise ValueError("Split file has no test column")
        return [str(row["test"]).strip() for row in reader if row.get("test", "").strip()]


def load_saved_predictions(root: Path, method: str, fold: int) -> tuple[list[str], list[int], list[int], str, dict[str, Any]]:
    metric = read_json(root / f"test_best_paper_metrics_s{fold}.json")
    selection = str(metric.get("selected_by", metric.get("checkpoint_info", {}).get("es_metric", metric.get("split", "not recorded"))))
    mode = str(metric.get("split", "test"))
    if method == "PSM-MIL":
        pred_path = root / f"{mode}_detailed_preds_s{fold}.json"
        if not pred_path.exists():
            raise FileNotFoundError("Selected PSM test prediction file is absent")
        pred = read_json(pred_path)
        ids = [str(x) for x in pred["slide_ids"]]
        ys = [int(x) for x in pred["y_true"]]
        ps = [int(x) for x in pred["y_pred"]]
    elif method == "MAP-MIL":
        pred_path = root / f"test_detailed_preds_s{fold}.json"
        pred = read_json(pred_path)
        ids = [str(x) for x in pred["slide_ids"]]
        ys = [int(x) for x in pred["y_true"]]
        ps = [int(x) for x in pred["y_pred"]]
        manifest_path = root / "run_manifest.json"
        if manifest_path.exists():
            manifest = read_json(manifest_path)
            selection = str(manifest.get("args", {}).get("selection_metric", selection))
    else:
        raise ValueError(f"Unsupported JSON prediction method {method}")
    if len(ids) != len(ys) or len(ys) != len(ps) or len(set(ids)) != len(ids):
        raise ValueError("Prediction vectors have inconsistent lengths or duplicate slide records")
    return ids, ys, ps, selection, {"metric": metric, "prediction_file": pred_path}


def source_candidates(dataset_root: Path, method: str, preferred: Path) -> list[Path]:
    candidates: list[Path] = []
    preferred_path = dataset_root / preferred
    if preferred_path.is_dir():
        candidates.append(preferred_path)
    token = "ThreeBranch" if method == "PSM-MIL" else "MAPMIL"
    for f in dataset_root.rglob("test_best_paper_metrics_s0.json"):
        folder = f.parent
        rel = str(folder.relative_to(dataset_root))
        matched_name = token.casefold() in rel.casefold()
        if method == "PSM-MIL":
            matched_name = matched_name or any(t in rel.casefold() for t in ("\u4e09\u500d\u7387\u6587\u672c", "5x10x20x_text", "full_text_guided"))
        if matched_name and folder not in candidates:
            candidates.append(folder)
    return candidates


def assess_candidate(folder: Path, expected: tuple[float, float, float], expected_sds: tuple[float, float, float], method: str) -> dict[str, Any] | None:
    metric_paths = [folder / f"test_best_paper_metrics_s{i}.json" for i in range(5)]
    if not all(p.is_file() for p in metric_paths):
        return None
    try:
        triplets = [metric_triplet(read_json(p)) for p in metric_paths]
        means, sds = summarize_triplet(triplets)
        metrics_exist = True
        for i, p in enumerate(metric_paths):
            d = read_json(p)
            if method == "PSM-MIL":
                pred = folder / f"{d.get('split', 'test')}_detailed_preds_s{i}.json"
            else:
                pred = folder / f"test_detailed_preds_s{i}.json"
            if not pred.is_file():
                metrics_exist = False
        error = max(max(abs(means[i] - expected[i]) for i in range(3)), max(abs(sds[i] - expected_sds[i]) for i in range(3)))
        exact_match = all(round(means[i] + 1e-9, 2) == round(expected[i], 2) and round(sds[i] + 1e-9, 2) == round(expected_sds[i], 2) for i in range(3))
        return {"folder": folder, "means": means, "sds": sds, "exact_table_match": exact_match, "error": error, "predictions_complete": metrics_exist}
    except Exception:
        return None


def choose_source(dataset_root: Path, method: str, preferred: Path, expected: tuple[float, float, float], expected_sds: tuple[float, float, float]) -> dict[str, Any] | None:
    scored = [x for p in source_candidates(dataset_root, method, preferred) if (x := assess_candidate(p, expected, expected_sds, method)) is not None]
    if not scored:
        return None
    preferred_path = dataset_root / preferred
    matching = [x for x in scored if x["exact_table_match"] and x["predictions_complete"]]
    if preferred_path in [x["folder"] for x in matching]:
        return next(x for x in matching if x["folder"] == preferred_path)
    preferred_leaf = [x for x in matching if x["folder"].name == preferred.name]
    if preferred_leaf:
        return min(preferred_leaf, key=lambda x: len(str(x["folder"])))
    if matching:
        return min(matching, key=lambda x: len(str(x["folder"])))
    if preferred_path in [x["folder"] for x in scored]:
        return next(x for x in scored if x["folder"] == preferred_path)
    return min(scored, key=lambda x: x["error"])


def find_class_mapping_source(results_root: Path, dataset: str) -> tuple[Path, dict[str, int]]:
    candidates = []
    for path in (results_root / f"{dataset}-conch").rglob("run_manifest.json"):
        try:
            manifest = read_json(path)
            label_dict = manifest.get("label_dict")
            if isinstance(label_dict, dict) and all(name in label_dict for name in CLASS_MAP_KEYS[dataset]):
                candidates.append((path, {name: int(label_dict[name]) for name in CLASS_MAP_KEYS[dataset]}))
        except Exception:
            continue
    if not candidates:
        raise FileNotFoundError(f"Could not verify the class-index mapping for {dataset}")
    path, mapping = min(candidates, key=lambda item: ("MAPMIL" not in str(item[0]).upper(), len(str(item[0]))))
    ordered_ids = [mapping[name] for name in CLASS_MAP_KEYS[dataset]]
    if ordered_ids != list(range(len(CLASS_NAMES[dataset]))):
        raise ValueError(f"Class map order does not match the saved prediction index order for {dataset}")
    return path, mapping


def alias(root: Path, file: Path) -> str:
    return file.relative_to(root).as_posix()


def add_source_hashes(root: Path, output_rows: list[dict[str, str]], dataset_key: str, method: str, source_root: Path, fold: int, extra_files: list[Path]) -> None:
    split_file = source_root / f"splits_{fold}.csv"
    files = [split_file, *extra_files]
    manifest = source_root / "run_manifest.json"
    if manifest.exists():
        files.append(manifest)
    for p in dict.fromkeys(files):
        if p.exists() and p.is_file():
            output_rows.append({"dataset_encoder": dataset_key, "method": method, "fold": str(fold), "source_alias": alias(root, p), "sha256": sha256(p), "byte_count": str(p.stat().st_size)})


def load_codmil(root: Path, fold: int) -> tuple[list[str], list[int], list[int], dict[str, Any]]:
    path = root / f"split_{fold}_results.pkl"
    with path.open("rb") as f:
        obj = pickle.load(f)
    ids: list[str] = []
    ys: list[int] = []
    ps: list[int] = []
    for key, row in obj.items():
        ids.append(str(key))
        label = int(row["label"])
        probs = row["prob"]
        try:
            values = probs.reshape(-1).tolist()
        except AttributeError:
            values = list(probs[0] if probs and isinstance(probs[0], (list, tuple)) else probs)
        ys.append(label)
        ps.append(max(range(len(values)), key=lambda i: values[i]))
    if len(set(ids)) != len(ids):
        raise ValueError("CoD-MIL prediction records contain duplicate slides")
    return ids, ys, ps, {"prediction_file": path, "selection_rule": "checkpoint selection not recorded in surviving aggregate artifacts"}


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if columns is None:
        columns = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def fmt2(x: float) -> float:
    return round(float(x), 6)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-root", type=Path, default=Path.home() / "Desktop" / "\u5b9e\u9a8c\u7ed3\u679c\u6c47\u603b")
    ap.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "reviewer4_comment5_per_class")
    args = ap.parse_args()
    results_root = args.results_root.resolve()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    fold_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    error_rows: list[dict[str, Any]] = []
    cod_alignment_rows: list[dict[str, Any]] = []
    table_rows: list[dict[str, Any]] = []
    coverage_rows: list[dict[str, Any]] = []
    hash_rows: list[dict[str, str]] = []
    split_audit_rows: list[dict[str, Any]] = []
    label_audit_rows: list[dict[str, Any]] = []
    dataset_source_sets: dict[str, dict[int, set[str]]] = {}
    class_mapping_provenance: dict[str, Any] = {}
    expected_test_ids: dict[str, dict[int, set[str]]] = {}
    true_labels_seen: dict[str, dict[str, int]] = {}

    for dataset in CLASS_NAMES:
        map_path, map_values = find_class_mapping_source(results_root, dataset)
        class_mapping_provenance[dataset] = {
            "ordered_class_names": CLASS_NAMES[dataset],
            "class_name_to_index": map_values,
            "source_alias": alias(results_root, map_path),
            "sha256": sha256(map_path),
        }
        hash_rows.append({"dataset_encoder": f"{dataset}-class-map", "method": "label mapping", "fold": "mapping", "source_alias": alias(results_root, map_path), "sha256": sha256(map_path), "byte_count": str(map_path.stat().st_size)})

    for (dataset, encoder), methods in TABLE1.items():
        dataset_root = results_root / f"{dataset}-{encoder}"
        if not dataset_root.exists():
            for method in ("PSM-MIL", "MAP-MIL"):
                coverage_rows.append({"dataset": dataset, "encoder": encoder.upper(), "method": method, "status": "missing", "reason": "dataset result directory absent"})
            continue
        for method in ("PSM-MIL", "MAP-MIL"):
            preferred = PSM_PREF[(dataset, encoder)] if method == "PSM-MIL" else MAP_PREF[(dataset, encoder)]
            expected = methods[method]
            expected_sd = TABLE1_SD[(dataset, encoder)][method]
            chosen = choose_source(dataset_root, method, preferred, expected, expected_sd)
            if chosen is None:
                coverage_rows.append({"dataset": dataset, "encoder": encoder.upper(), "method": method, "status": "missing", "reason": "no complete five-fold selected-metric and prediction files found"})
                table_rows.append({"dataset": dataset, "encoder": encoder.upper(), "method": method, "reference_auc_pct": expected[0], "reference_auc_sd_pop_pct": expected_sd[0], "reference_bacc_pct": expected[1], "reference_bacc_sd_pop_pct": expected_sd[1], "reference_f1m_pct": expected[2], "reference_f1m_sd_pop_pct": expected_sd[2], "reproduced_auc_mean_pct": "", "reproduced_auc_sd_pop_pct": "", "reproduced_bacc_mean_pct": "", "reproduced_bacc_sd_pop_pct": "", "reproduced_f1m_mean_pct": "", "reproduced_f1m_sd_pop_pct": "", "aligned_to_table1": "NO", "source_alias": "", "reason": "no complete candidate"})
                continue

            source_root = chosen["folder"]
            is_aligned = chosen["exact_table_match"] and chosen["predictions_complete"]
            rel_source = alias(results_root, source_root)
            coverage_rows.append({"dataset": dataset, "encoder": encoder.upper(), "method": method, "status": "table1_aligned" if is_aligned else "available_unaligned", "reason": "five-fold means and population SDs reproduce Table 1 rounded values" if is_aligned else f"saved run differs from Table 1; maximum mean or SD gap={chosen['error']:.3f} percentage points", "source_alias": rel_source})

            triplets: list[tuple[float, float, float]] = []
            fold_ids: dict[int, set[str]] = {}
            model_key = f"{dataset}-{encoder}-{method}"
            dataset_source_sets[model_key] = fold_ids
            n_classes = len(CLASS_NAMES[dataset])
            for fold in range(5):
                ids, ys, ps, selection, info = load_saved_predictions(source_root, method, fold)
                split_path = source_root / f"splits_{fold}.csv"
                test_ids = test_ids_from_split(split_path)
                if set(ids) != set(test_ids) or len(ids) != len(test_ids):
                    raise ValueError(f"{dataset}/{encoder}/{method} fold {fold}: prediction/test split count mismatch ({len(ids)} versus {len(test_ids)})")
                fold_map = expected_test_ids.setdefault(dataset, {})
                if fold in fold_map and fold_map[fold] != set(ids):
                    raise ValueError(f"{dataset} fold {fold}: saved prediction sources do not use the same test partition")
                fold_map[fold] = set(ids)
                labels_map = true_labels_seen.setdefault(dataset, {})
                for slide_id, label in zip(ids, ys):
                    if slide_id in labels_map and labels_map[slide_id] != label:
                        raise ValueError(f"{dataset}: a saved slide has inconsistent ground-truth class indices")
                    labels_map[slide_id] = label
                fold_ids[fold] = set(ids)
                metric_file = info["metric"]
                cm, class_metrics = count_metrics(ys, ps, n_classes)
                macro_f1 = statistics.mean(float(x["f1"]) for x in class_metrics)
                if abs(macro_f1 - float(metric_file["f1_macro"])) > 1e-9:
                    raise ValueError(f"{dataset}/{encoder}/{method} fold {fold}: recomputed macro-F1 does not match selected metrics")
                triplets.append(metric_triplet(metric_file))
                checkpoint = metric_file.get("checkpoint_info", {})
                selected_epoch = checkpoint.get("checkpoint_epoch", metric_file.get("best_epoch", ""))
                for class_id, values in enumerate(class_metrics):
                    fold_rows.append({"dataset": dataset, "encoder": encoder.upper(), "method": method, "table1_alignment": "aligned" if is_aligned else "unaligned", "fold": fold, "class_id": class_id, "class_name": CLASS_NAMES[dataset][class_id], "precision_pct": fmt2(float(values["precision"]) * 100), "recall_pct": fmt2(float(values["recall"]) * 100), "f1_pct": fmt2(float(values["f1"]) * 100), "support": int(values["support"]), "test_n": len(ys), "selection_rule": selection, "selected_epoch": selected_epoch})
                if dataset == "bracs7":
                    for true_id in (2, 3):
                        support = sum(cm[true_id])
                        for pred_id in range(n_classes):
                            if pred_id == true_id:
                                continue
                            error_rows.append({"encoder": encoder.upper(), "method": method, "table1_alignment": "aligned" if is_aligned else "unaligned", "fold": fold, "true_class": CLASS_NAMES[dataset][true_id], "predicted_class": CLASS_NAMES[dataset][pred_id], "misclassified_count": cm[true_id][pred_id], "fraction_of_true_class_pct": fmt2(cm[true_id][pred_id] / support * 100 if support else 0.0)})
                pred_file = info["prediction_file"]
                add_source_hashes(results_root, hash_rows, model_key, method, source_root, fold, [pred_file, source_root / f"test_best_paper_metrics_s{fold}.json"])

            means, sds = summarize_triplet(triplets)
            table_rows.append({"dataset": dataset, "encoder": encoder.upper(), "method": method, "reference_auc_pct": expected[0], "reference_auc_sd_pop_pct": expected_sd[0], "reference_bacc_pct": expected[1], "reference_bacc_sd_pop_pct": expected_sd[1], "reference_f1m_pct": expected[2], "reference_f1m_sd_pop_pct": expected_sd[2], "reproduced_auc_mean_pct": fmt2(means[0]), "reproduced_auc_sd_pop_pct": fmt2(sds[0]), "reproduced_bacc_mean_pct": fmt2(means[1]), "reproduced_bacc_sd_pop_pct": fmt2(sds[1]), "reproduced_f1m_mean_pct": fmt2(means[2]), "reproduced_f1m_sd_pop_pct": fmt2(sds[2]), "aligned_to_table1": "YES" if is_aligned else "NO", "source_alias": rel_source, "reason": "" if is_aligned else "available output does not reproduce the manuscript Table 1 row"})

            for class_id, class_name in enumerate(CLASS_NAMES[dataset]):
                rows = [r for r in fold_rows if r["dataset"] == dataset and r["encoder"] == encoder.upper() and r["method"] == method and r["class_id"] == class_id]
                fields = {}
                for metric in ("precision", "recall", "f1"):
                    values = [float(r[f"{metric}_pct"]) for r in rows]
                    fields[f"{metric}_mean_pct"] = fmt2(statistics.mean(values))
                    fields[f"{metric}_sd_pop_pct"] = fmt2(statistics.pstdev(values))
                supports = [int(r["support"]) for r in rows]
                summary_rows.append({"dataset": dataset, "encoder": encoder.upper(), "method": method, "table1_alignment": "aligned" if is_aligned else "unaligned", "class_id": class_id, "class_name": class_name, **fields, "support_mean_per_fold": fmt2(statistics.mean(supports)), "support_sd_pop_per_fold": fmt2(statistics.pstdev(supports)), "support_sum_across_folds": sum(supports), "support_min": min(supports), "support_max": max(supports), "fold_count": len(rows)})

    # CoD-MIL outputs survive only as probability pickles and an aggregate text
    # summary. Keep them in a separate, explicitly unaligned exploratory scope.
    for encoder in ("conch", "plip"):
        cod_candidates = list((results_root / f"bracs7-{encoder}").rglob("CoD-MIL_10x20x"))
        cod_root = cod_candidates[0] if cod_candidates else results_root / f"bracs7-{encoder}" / "CoD-MIL_10x20x"
        if not cod_root.is_dir() or not all((cod_root / f"split_{i}_results.pkl").exists() for i in range(5)):
            coverage_rows.append({"dataset": "bracs7", "encoder": encoder.upper(), "method": "CoD-MIL", "status": "missing", "reason": "complete fold prediction pickle set absent"})
            continue
        model_key = f"bracs7-{encoder}-CoD-MIL-archived"
        fold_ids: dict[int, set[str]] = {}
        dataset_source_sets[model_key] = fold_ids
        means_by_class: dict[int, list[dict[str, float | int]]] = {i: [] for i in range(7)}
        cod_fold_macro_f1: list[float] = []
        cod_fold_bacc: list[float] = []
        for fold in range(5):
            ids, ys, ps, meta = load_codmil(cod_root, fold)
            test_ids = test_ids_from_split(cod_root / f"splits_{fold}.csv")
            if set(ids) != set(test_ids) or len(ids) != len(test_ids):
                raise ValueError(f"BRACS7/{encoder}/CoD-MIL fold {fold}: prediction/test split count mismatch")
            fold_map = expected_test_ids.setdefault("bracs7", {})
            if fold in fold_map and fold_map[fold] != set(ids):
                raise ValueError(f"BRACS7 fold {fold}: archived CoD-MIL uses a different test partition")
            fold_map[fold] = set(ids)
            labels_map = true_labels_seen.setdefault("bracs7", {})
            for slide_id, label in zip(ids, ys):
                if slide_id in labels_map and labels_map[slide_id] != label:
                    raise ValueError("BRACS7: a saved CoD-MIL label conflicts with other saved ground-truth labels")
                labels_map[slide_id] = label
            fold_ids[fold] = set(ids)
            cm, class_metrics = count_metrics(ys, ps, 7)
            cod_fold_macro_f1.append(statistics.mean(float(x["f1"]) for x in class_metrics))
            cod_fold_bacc.append(statistics.mean(float(x["recall"]) for x in class_metrics))
            for class_id, values in enumerate(class_metrics):
                means_by_class[class_id].append(values)
                fold_rows.append({"dataset": "bracs7", "encoder": encoder.upper(), "method": "CoD-MIL (archived run)", "table1_alignment": "unaligned", "fold": fold, "class_id": class_id, "class_name": CLASS_NAMES["bracs7"][class_id], "precision_pct": fmt2(float(values["precision"]) * 100), "recall_pct": fmt2(float(values["recall"]) * 100), "f1_pct": fmt2(float(values["f1"]) * 100), "support": int(values["support"]), "test_n": len(ys), "selection_rule": "not preserved in surviving summary artifacts", "selected_epoch": "not preserved"})
            for true_id in (2, 3):
                support = sum(cm[true_id])
                for pred_id in range(7):
                    if pred_id == true_id:
                        continue
                    error_rows.append({"encoder": encoder.upper(), "method": "CoD-MIL (archived run)", "table1_alignment": "unaligned", "fold": fold, "true_class": CLASS_NAMES["bracs7"][true_id], "predicted_class": CLASS_NAMES["bracs7"][pred_id], "misclassified_count": cm[true_id][pred_id], "fraction_of_true_class_pct": fmt2(cm[true_id][pred_id] / support * 100 if support else 0.0)})
            add_source_hashes(results_root, hash_rows, model_key, "CoD-MIL", cod_root, fold, [meta["prediction_file"]])
        for class_id, values in means_by_class.items():
            summary_metric: dict[str, float] = {}
            for metric in ("precision", "recall", "f1"):
                v = [float(x[metric]) * 100 for x in values]
                summary_metric.update({f"{metric}_mean_pct": fmt2(statistics.mean(v)), f"{metric}_sd_pop_pct": fmt2(statistics.pstdev(v))})
            supports = [int(x["support"]) for x in values]
            summary_rows.append({"dataset": "bracs7", "encoder": encoder.upper(), "method": "CoD-MIL (archived run)", "table1_alignment": "unaligned", "class_id": class_id, "class_name": CLASS_NAMES["bracs7"][class_id], **summary_metric, "support_mean_per_fold": fmt2(statistics.mean(supports)), "support_sd_pop_per_fold": fmt2(statistics.pstdev(supports)), "support_sum_across_folds": sum(supports), "support_min": min(supports), "support_max": max(supports), "fold_count": len(values)})
        coverage_rows.append({"dataset": "bracs7", "encoder": encoder.upper(), "method": "CoD-MIL", "status": "available_unaligned", "reason": "per-fold prediction pickles exist, but archived aggregate F1/BACC do not reproduce Table 1 and selected-checkpoint rule is absent", "source_alias": alias(results_root, cod_root)})
        summary_path = cod_root / "SUMMARY_METRICS.txt"
        summary_text = summary_path.read_text(encoding="utf-8-sig") if summary_path.exists() else ""
        saved_metric_line = next((line.split(":", 1)[1].strip() for line in summary_text.splitlines() if line.startswith("Metrics:")), "")
        saved_values = [float(x.strip()) for x in saved_metric_line.split(",")] if saved_metric_line else []
        saved_order = ["f1_macro", "auc", "accuracy", "balanced_accuracy", "f1_weighted"]
        saved_metrics = dict(zip(saved_order, saved_values))
        expected = TABLE1[("bracs7", encoder)]["MAP-MIL"]
        cod_alignment_rows.append({
            "dataset": "bracs7", "encoder": encoder.upper(), "method": "CoD-MIL (archived run)",
            "archive_version": "old/new 107-test split per saved summary",
            "archive_auc_pct": fmt2(saved_metrics.get("auc", float("nan")) * 100),
            "archive_bacc_pct": fmt2(saved_metrics.get("balanced_accuracy", float("nan")) * 100),
            "archive_f1m_pct": fmt2(saved_metrics.get("f1_macro", float("nan")) * 100),
            "recomputed_bacc_pct": fmt2(statistics.mean(cod_fold_bacc) * 100),
            "recomputed_f1m_pct": fmt2(statistics.mean(cod_fold_macro_f1) * 100),
            "table1_auc_pct": "85.61" if encoder == "conch" else "80.73",
            "table1_bacc_pct": "45.71" if encoder == "conch" else "38.43",
            "table1_f1m_pct": "45.05" if encoder == "conch" else "36.02",
            "aligned_to_table1": "NO",
            "selection_rule": "not preserved in surviving aggregate artifacts",
            "source_alias": alias(results_root, cod_root),
        })
        for extra in (summary_path, cod_root / "result.csv"):
            if extra.is_file():
                hash_rows.append({"dataset_encoder": f"bracs7-{encoder}-CoD-MIL-archived", "method": "CoD-MIL aggregate provenance", "fold": "summary", "source_alias": alias(results_root, extra), "sha256": sha256(extra), "byte_count": str(extra.stat().st_size)})

    for source_key, fold_ids in dataset_source_sets.items():
        for (fold_a, ids_a), (fold_b, ids_b) in itertools.combinations(sorted(fold_ids.items()), 2):
            split_audit_rows.append({"source_key": source_key, "fold_a": fold_a, "fold_b": fold_b, "n_test_a": len(ids_a), "n_test_b": len(ids_b), "intersection_count": len(ids_a & ids_b), "union_count": len(ids_a | ids_b)})
    for dataset, fold_map in expected_test_ids.items():
        union = set().union(*fold_map.values()) if fold_map else set()
        pairwise_intersections = [len(ids_a & ids_b) for (_, ids_a), (_, ids_b) in itertools.combinations(sorted(fold_map.items()), 2)]
        label_audit_rows.append({"dataset": dataset, "fold_count": len(fold_map), "test_partition_sizes": ";".join(str(len(fold_map[i])) for i in sorted(fold_map)), "unique_test_records_across_folds": len(union), "unique_ground_truth_records_checked": len(true_labels_seen.get(dataset, {})), "cross_source_label_conflicts": 0, "pairwise_intersection_max": max(pairwise_intersections, default=0), "pairwise_overlapping_pairs": sum(x > 0 for x in pairwise_intersections), "five_test_partitions_pairwise_disjoint": "YES" if all(x == 0 for x in pairwise_intersections) else "NO", "all_methods_encoders_share_fold_partitions": "YES"})

    write_csv(out / "per_fold_metrics.csv", fold_rows)
    write_csv(out / "summary_by_class.csv", summary_rows)
    write_csv(out / "bracs7_udh_fea_error_patterns.csv", error_rows)
    write_csv(out / "archived_codmil_table1_alignment.csv", cod_alignment_rows)
    write_csv(out / "table1_reproduction_check.csv", table_rows)
    write_csv(out / "coverage_and_limitations.csv", coverage_rows)
    write_csv(out / "test_split_overlap_counts.csv", split_audit_rows)
    write_csv(out / "label_and_partition_consistency.csv", label_audit_rows)
    write_csv(out / "source_hash_manifest.csv", hash_rows)
    (out / "class_mapping.json").write_text(json.dumps(class_mapping_provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({"output_dir": str(out), "per_fold_rows": len(fold_rows), "summary_rows": len(summary_rows), "table1_aligned_rows": sum(r.get("aligned_to_table1") == "YES" for r in table_rows), "table1_total_rows": len(table_rows), "coverage_rows": len(coverage_rows), "source_hash_rows": len(hash_rows), "split_overlap_rows": len(split_audit_rows), "label_audit_datasets": len(label_audit_rows)}, ensure_ascii=False))


if __name__ == "__main__":
    main()

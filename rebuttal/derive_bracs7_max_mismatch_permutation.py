#!/usr/bin/env python3
"""Derive a BRACS7 text-prototype permutation from split-0 training data only."""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path

import torch
import torch.nn.functional as F

CLASS_ORDER = ["Type_N", "Type_PB", "Type_UDH", "Type_FEA", "Type_ADH", "Type_DCIS", "Type_IC"]
SCALES = ("5x", "10x", "20x")
OLD_PERMUTATION = (3, 4, 5, 6, 0, 1, 2)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_train_ids(path: Path) -> list[str]:
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not {"train", "val", "test"}.issubset(reader.fieldnames or []):
            raise ValueError(f"Unexpected split columns in {path}")
        ids = [(row.get("train") or "").strip() for row in reader]
    ids = [slide_id for slide_id in ids if slide_id]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate training slide IDs in split file")
    return ids


def read_training_labels(path: Path, train_ids: set[str]) -> dict[str, str]:
    labels: dict[str, str] = {}
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not {"slide_id", "type"}.issubset(reader.fieldnames or []):
            raise ValueError(f"Unexpected label columns in {path}")
        for row in reader:
            slide_id = (row.get("slide_id") or "").strip()
            if slide_id in train_ids:
                labels[slide_id] = (row.get("type") or "").strip()
    missing = train_ids.difference(labels)
    if missing:
        raise ValueError(f"Training labels missing for {len(missing)} slides")
    unknown = set(labels.values()).difference(CLASS_ORDER)
    if unknown:
        raise ValueError(f"Unexpected training classes: {sorted(unknown)}")
    if set(labels.values()) != set(CLASS_ORDER):
        raise ValueError("Training split does not contain all seven classes")
    return labels


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-csv", required=True, type=Path)
    parser.add_argument("--master-csv", required=True, type=Path)
    parser.add_argument("--feature-root", required=True, type=Path)
    parser.add_argument("--text-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    train_ids = read_train_ids(args.split_csv)
    labels = read_training_labels(args.master_csv, set(train_ids))
    per_scale_cosines: dict[str, torch.Tensor] = {}
    missing_features: list[str] = []

    for scale in SCALES:
        sums = {class_name: torch.zeros(512, dtype=torch.float64) for class_name in CLASS_ORDER}
        counts = {class_name: 0 for class_name in CLASS_ORDER}
        feature_dir = args.feature_root / f"pt_files_{scale}"
        text_path = args.text_root / f"bracs7_conch_text_features_{scale}.pt"
        text = torch.load(text_path, map_location="cpu", weights_only=True).float()
        if text.shape != (len(CLASS_ORDER), 512):
            raise ValueError(f"Unexpected text feature shape for {scale}: {tuple(text.shape)}")
        for slide_id in train_ids:
            feature_path = feature_dir / f"{slide_id}.pt"
            if not feature_path.is_file():
                missing_features.append(str(feature_path))
                continue
            features = torch.load(feature_path, map_location="cpu", weights_only=True).float()
            if features.ndim != 2 or features.shape[1] != 512 or features.shape[0] == 0:
                raise ValueError(f"Unexpected visual feature shape in {feature_path}: {tuple(features.shape)}")
            # Give each training slide equal weight, independent of its patch count.
            slide_embedding = F.normalize(F.normalize(features, dim=1).mean(dim=0), dim=0)
            class_name = labels[slide_id]
            sums[class_name] += slide_embedding.double()
            counts[class_name] += 1
        if missing_features:
            raise FileNotFoundError(f"Missing {len(missing_features)} training feature files")
        if any(count == 0 for count in counts.values()):
            raise ValueError(f"A training class has no slides at {scale}: {counts}")
        image_centroids = torch.stack(
            [F.normalize((sums[name] / counts[name]).float(), dim=0) for name in CLASS_ORDER]
        )
        text = F.normalize(text, dim=1)
        per_scale_cosines[scale] = image_centroids @ text.T

    average_cosine = torch.stack(list(per_scale_cosines.values())).mean(dim=0)
    # Keep the established far-severity constraint: no class maps to itself or
    # either adjacent ordinal class. Optimize the total cross-modal mismatch.
    allowed = [
        permutation
        for permutation in itertools.permutations(range(len(CLASS_ORDER)))
        if all(abs(index - source) > 1 for index, source in enumerate(permutation))
    ]
    scored = [
        (float(sum(1.0 - average_cosine[i, permutation[i]].item() for i in range(7))), permutation)
        for permutation in allowed
    ]
    objective, permutation = sorted(scored, key=lambda item: (-item[0], item[1]))[0]
    old_objective = float(sum(1.0 - average_cosine[i, OLD_PERMUTATION[i]].item() for i in range(7)))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for scale, matrix in per_scale_cosines.items():
        with (args.output_dir / f"cosine_similarity_{scale}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["visual_train_class", *CLASS_ORDER])
            for class_name, row in zip(CLASS_ORDER, matrix.tolist()):
                writer.writerow([class_name, *[f"{value:.9f}" for value in row]])
    with (args.output_dir / "cosine_similarity_mean.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["visual_train_class", *CLASS_ORDER])
        for class_name, row in zip(CLASS_ORDER, average_cosine.tolist()):
            writer.writerow([class_name, *[f"{value:.9f}" for value in row]])
    mapping = {
        "visual_train_class": CLASS_ORDER,
        "source_text_prototype_class": [CLASS_ORDER[index] for index in permutation],
        "permutation": list(permutation),
        "output_row_i_receives_source_text_row_permutation_i": True,
    }
    payload = {
        "design": "maximize summed cosine distance between split-0 training visual class centroids and permuted text prototypes",
        "data_used": "training slide labels and CONCH visual features from split 0 only, plus matching CONCH text prototypes at 5x, 10x, and 20x",
        "test_labels_or_test_features_used": False,
        "class_order": CLASS_ORDER,
        "training_slide_count": len(train_ids),
        "training_slide_counts_by_class": {name: sum(label == name for label in labels.values()) for name in CLASS_ORDER},
        "per_slide_weighting": "L2-normalize each patch vector, average within slide and normalize, then average slide vectors equally within class and normalize",
        "distance": "1 minus cosine similarity; average cosine similarity across the three magnifications",
        "permutation_constraint": "for class index i, source text row j must satisfy abs(i-j)>1",
        "selected_mapping": mapping,
        "selected_total_cosine_distance": objective,
        "historical_permutation": list(OLD_PERMUTATION),
        "historical_total_cosine_distance": old_objective,
        "sha256": {
            "split_csv": sha256(args.split_csv),
            "master_csv": sha256(args.master_csv),
            "text_features": {scale: sha256(args.text_root / f"bracs7_conch_text_features_{scale}.pt") for scale in SCALES},
        },
    }
    (args.output_dir / "permutation_design.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"selected_mapping": mapping, "selected_total_cosine_distance": objective, "historical_total_cosine_distance": old_objective, "training_slide_counts_by_class": payload["training_slide_counts_by_class"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Generate deterministic random-semantic and class-shuffled controls for matched BRACS seeds."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

DATASETS = {
    "BRACS7": {
        "code": 7,
        "class_order": ["Type_N", "Type_PB", "Type_UDH", "Type_FEA", "Type_ADH", "Type_DCIS", "Type_IC"],
    },
    "BRACS3": {
        "code": 3,
        "class_order": ["Type_N/PB/UDH", "Type_ADH/FEA", "Type_DCIS/IC"],
    },
}
SCALES = ("5x", "10x", "20x")
MODEL_SEEDS = (2022, 2023)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def allowed_permutations(dataset: str) -> list[tuple[int, ...]]:
    n = len(DATASETS[dataset]["class_order"])
    result = []
    for perm in itertools.permutations(range(n)):
        if dataset == "BRACS7":
            # Preserve the historical distant-severity mismatch design: no class
            # maps to itself or an adjacent severity row.
            if any(abs(i - perm[i]) <= 1 for i in range(n)):
                continue
        elif any(i == perm[i] for i in range(n)):
            continue
        result.append(perm)
    if not result:
        raise RuntimeError(f"No admissible class permutation for {dataset}")
    return result


def load_tensor(path: Path) -> torch.Tensor:
    value = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"Expected a tensor in {path}, got {type(value)!r}")
    value = value.float()
    if value.ndim != 2 or value.shape[1] != 512:
        raise ValueError(f"Expected [classes, 512] prompt features in {path}, got {tuple(value.shape)}")
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root-bracs7", required=True, type=Path)
    parser.add_argument("--source-root-bracs3", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    all_records: list[dict[str, Any]] = []
    for dataset in ("BRACS7", "BRACS3"):
        source_root = getattr(args, f"source_root_{dataset.lower()}").resolve()
        classes = DATASETS[dataset]["class_order"]
        n_classes = len(classes)
        admissible = allowed_permutations(dataset)
        used_permutations: set[tuple[int, ...]] = set()
        for model_seed in MODEL_SEEDS:
            random_seed = 2026140000 + DATASETS[dataset]["code"] * 1000 + (model_seed - 2022) * 100
            shuffle_seed = random_seed + 50
            random_generator = torch.Generator(device="cpu").manual_seed(random_seed)
            shuffle_generator = torch.Generator(device="cpu").manual_seed(shuffle_seed)
            perm_index = int(torch.randint(len(admissible), (1,), generator=shuffle_generator).item())
            while admissible[perm_index] in used_permutations and len(used_permutations) < len(admissible):
                perm_index = (perm_index + 1) % len(admissible)
            permutation = list(admissible[perm_index])
            used_permutations.add(tuple(permutation))
            seed_dir = args.output_root / "controls" / dataset / f"seed_{model_seed}"
            random_dir = seed_dir / "random_semantic"
            shuffled_dir = seed_dir / "class_shuffled_semantic"
            for directory in (random_dir, shuffled_dir):
                if directory.exists() and any(directory.iterdir()) and not args.overwrite:
                    raise FileExistsError(f"Refusing to overwrite existing control files in {directory}")
                directory.mkdir(parents=True, exist_ok=True)

            seed_records: list[dict[str, Any]] = []
            for scale in SCALES:
                source_path = source_root / f"{dataset.lower()}_conch_text_features_{scale}.pt"
                if not source_path.is_file():
                    raise FileNotFoundError(source_path)
                source = load_tensor(source_path)
                if source.shape[0] != n_classes:
                    raise ValueError(f"{dataset} {scale}: expected {n_classes} prompt rows, got {tuple(source.shape)}")
                random_features = F.normalize(torch.randn(source.shape, generator=random_generator), dim=-1)
                shuffled_features = source[torch.tensor(permutation, dtype=torch.long)].contiguous()
                random_path = random_dir / f"{dataset.lower()}_conch_text_features_{scale}.pt"
                shuffled_path = shuffled_dir / f"{dataset.lower()}_conch_text_features_{scale}.pt"
                torch.save(random_features, random_path)
                torch.save(shuffled_features, shuffled_path)
                record = {
                    "scale": scale,
                    "source_path": str(source_path),
                    "source_bytes": source_path.stat().st_size,
                    "source_sha256": sha256(source_path),
                    "shape": list(source.shape),
                    "random_path": str(random_path.resolve()),
                    "random_bytes": random_path.stat().st_size,
                    "random_sha256": sha256(random_path),
                    "random_mean_row_norm": float(random_features.norm(dim=-1).mean().item()),
                    "class_shuffled_path": str(shuffled_path.resolve()),
                    "class_shuffled_bytes": shuffled_path.stat().st_size,
                    "class_shuffled_sha256": sha256(shuffled_path),
                    "class_shuffled_mean_row_norm": float(shuffled_features.norm(dim=-1).mean().item()),
                }
                seed_records.append(record)
                all_records.append({"dataset": dataset, "model_seed": model_seed, **record})

            metadata = {
                "dataset": dataset,
                "class_order": classes,
                "model_seed": model_seed,
                "control_seeds": {"random_semantic": random_seed, "class_shuffled_semantic": shuffle_seed},
                "random_generation": "torch.randn([n_classes,512], CPU generator seeded per dataset/model seed), row-wise L2 normalization; generator advanced sequentially over 5x,10x,20x",
                "class_shuffle_generation": "one deterministic permutation shared by all three scales and all five splits; repeated permutations across the two matched model seeds are avoided when possible; output row i receives source prototype row permutation[i]",
                "class_shuffle_constraints": "BRACS7: no class keeps its row or an adjacent severity row; BRACS3: a derangement of all three ordered class groups",
                "class_shuffle_permutation": permutation,
                "class_shuffle_mapping": {classes[i]: classes[permutation[i]] for i in range(n_classes)},
                "source_root": str(source_root),
                "files": seed_records,
            }
            metadata_path = seed_dir / "control_metadata.json"
            metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(json.dumps({"dataset": dataset, "model_seed": model_seed, "control_seeds": metadata["control_seeds"], "permutation": permutation, "metadata": str(metadata_path)}, ensure_ascii=False))

    manifest = args.output_root / "controls" / "control_input_manifest.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps({"model_seeds": MODEL_SEEDS, "datasets": DATASETS, "files": all_records}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"manifest={manifest}")


if __name__ == "__main__":
    main()

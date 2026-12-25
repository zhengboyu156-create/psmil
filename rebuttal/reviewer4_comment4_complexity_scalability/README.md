# Reviewer 4 Comment 4 benchmark: preparation in progress

Execution handoff for the next model: see [MODEL_HANDOFF.md](MODEL_HANDOFF.md) for full task scope, precise local file locations, benchmark protocol, blockers, and completion gates.

**Status: incomplete. No training time, inference latency, or benchmark GPU memory measurement has been collected.** On 2026-12-25 after the user paused MIST-HER2 training, `nvidia-smi` showed RTX 5070 Ti at 9% utilization and 1.86 GiB used; the MIST training process was absent. This is an observation at one instant, not proof that every other GPU workload is idle.

## Proposed common task

BRCA4, PLIP features, fixed fold 0: 357 training, 53 validation, 107 test slides. `brca4_plip_fold0_test_patch_counts.json` summarizes all 107 test slides using original cached tensors; no slide IDs or feature values are included. Reproduce with `count_brca4_patches.py --splits <fixed-splits-0.csv> --features <BRCA4-PLIP-feature-root> --output <summary.json>`. This only reads tensor metadata on CPU; it is not a performance benchmark. Patch counts describe original tensors, not necessarily per-model counts after caps or sampling.

## Source and input audit (preliminary)

| Method | Recorded input | Evidence and open work |
|---|---|---|
| PSM-MIL | PLIP 5x, 10x, 20x | Original BRCA4 run `BRCA4_PLIP_ThreeBranchABMIL_TEXT_stage6_AUX165_AUXW453520_s2021`, `debug_logs/run_config.json`: 20 epochs, Adam, seed 2021. The live local source has changed after this historical run; resolve and record exact benchmark version. |
| MAP-MIL | PLIP 20x | Original `BRCA4_PLIP_MAPMIL_20x_s2021/run_manifest.json`: 20 epochs, 512D, 4 groups, input LayerNorm, macro-F1 selection. Local runner `D:/bracs7/TTTT/TPPR-MIL11/scripts/run_bracs3_mapmil_conch_31063.py`; inspect its source and paper-run version before profiling. |
| CoD-MIL | PLIP 10x/20x | Original `BRCA4_PLIP_CoD_MIL_10x20x_s2021/experiment_BRCA4_PLIP_CoD_MIL_10x20x.txt`: 20 epochs, `CoT_bracs`, Adam. Confirm actual adapter and text/coordinate handling. |
| MGPATH | PLIP 10x/5x plus precomputed graphs | Local `D:/psmil/runs/mgpath_plip_bracs_brca4_30ep_local_20261222/brca4_input_manifest.json` and `run_dataset.py`; 30 epochs, GAT graphs. Nodes and directed edges differ from simple dense patch inputs; graph construction must be timed separately. |
| ViLa-MIL | PLIP 10x/20x and coordinates | `rebuttal/vila_plip_four_datasets_5fold_30ep/manifests/brca4.json`: 30 epochs, seed 2023; local adapter is not the unmodified original model/encoder. Verify code snapshot and checkpoint before profiling. |

Thus the methods can use cached PLIP representations of the same underlying slides, but branch selection and graph/coordinate/text inputs are not identical. Do not label the comparison as identical input.

## Remaining work

Recover the exact missing implementation and artifact snapshots; verify all five methods and fold membership; inspect exact source operators and hash the code/config actually benchmarked; measure configured training or explicitly labelled multi-epoch estimates, and synchronized repeated model-only test inference and peak allocated GPU memory. Include separate I/O/transfer and feature-extraction timings if measured. Complete source-linked complexity derivations and reviewer response only when substantiated. The 20-epoch and 30-epoch historical protocols differ and must be reported rather than silently standardized.

## Execution audit update (2026-12-25)

The training pause removed the previously observed MIST-HER2 process. The following source/artifact blockers were found before timing, so no model latency or memory numbers are claimed:

- MGPATH BRCA4 fold 0 did not complete. Its saved log ends with a `ValueError` from Transformers image loading: a breast-cancer text prompt was passed as an image source. The run directory contains no fold-0 checkpoint. This prevents reporting a trained-checkpoint measurement or a completed training duration for this run.
- The MAP-MIL runner at `D:/bracs7/TTTT/TPPR-MIL11/scripts/run_bracs3_mapmil_conch_31063.py` imports `architecture.transformer.AttnMIL6`, but the referenced module is absent from the available local source tree. A MAP-MIL run checkpoint exists, but the exact implementation cannot currently be instantiated and tied to it.
- The ViLa-MIL manifest records the pinned upstream source and the completed protocol, but the available local benchmark checkout contains no fold-0 checkpoint or result artifact. A trained-checkpoint inference measurement cannot be reproduced from this checkout.
- PSM-MIL and CoD-MIL historical fold-0 checkpoints are present. They remain eligible only after their exact input loaders and source versions are tied to the checkpoints. The PSM run config identifies PyTorch 2.11.0+cu128, while the available general environment tested here is PyTorch 2.7.1+cu128; do not mix timings across those environments as if they were matched.

These are blockers found by inspection, not estimates. Do not substitute random-initialized forward passes for the requested trained-model measurements. Next steps are to recover the exact missing implementation/artifact snapshots from the existing run archives, then benchmark all eligible methods under one environment; if recovery fails, report method-specific unavailability and only publish supported measurements.


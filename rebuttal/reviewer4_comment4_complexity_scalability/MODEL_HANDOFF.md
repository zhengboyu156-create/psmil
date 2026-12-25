# Reviewer 4 Comment 4 benchmark: handoff to the next model

This is an execution handoff for the next Codex/model. Continue the benchmark; do not treat this document as a completed result. The user has paused the separate MIST-HER2 training so benchmark work can proceed. The benchmark has not yet collected valid timing or memory results.

## 1. Goal

Complete the local systems benchmark requested in `LOCAL_CODEX_RESOURCE_BENCHMARK_TASK.md`: compare the PSM-MIL paper model against MAP-MIL, CoD-MIL, MGPATH, and ViLa-MIL on BRCA4, PLIP cached features, fold 0. Report MIL-classifier training time, model-only inference latency, peak GPU memory, patch-count distributions, source-based computational/memory complexity, actual input differences, and reproducible provenance. This is a systems comparison, not a significance test.

Do not benchmark ABMIL as an additional baseline. Do not claim the inputs are fully identical: methods use different magnification branches and some require graphs, coordinates, prompts, or different feature preparation. Keep feature extraction outside classifier timings and list it separately if measured. Do not upload patient identifiers, WSI data, image/feature arrays, checkpoints, or predictions.

## 2. Workspace and Git locations

- Current Windows checkout/worktree: `C:\Users\Administrator\Documents\Codex\2026-12-24\bspc-codex-threads-01a268f7-5ebc-72a0-2\work\psmil-benchmark`
- Git remote: `https://github.com/zhengboyu156-create/psmil.git`
- Branch to update: `main`
- Last verified remote commit at handoff: `71d1b66c540163b4a916f8ac0a5aebd1e9390624`
- All public benchmark deliverables belong under this repository directory: `rebuttal/reviewer4_comment4_complexity_scalability/`
- Primary task specification: `rebuttal/reviewer4_comment4_complexity_scalability/LOCAL_CODEX_RESOURCE_BENCHMARK_TASK.md`
- Current status and known blockers: `rebuttal/reviewer4_comment4_complexity_scalability/README.md`
- Preliminary complexity draft (must be checked against exact benchmark code): `rebuttal/reviewer4_comment4_complexity_scalability/complexity_derivation_draft.md`
- Fixed test patch count summary: `rebuttal/reviewer4_comment4_complexity_scalability/brca4_plip_fold0_test_patch_counts.json`
- Script that creates that count summary: `rebuttal/reviewer4_comment4_complexity_scalability/count_brca4_patches.py`

Write the final CSV, raw/minimal timing logs, summarizer, checked complexity derivation, and concise reviewer response in the same report directory. Update the README to describe exactly what did and did not run. Commit and push only these report/evidence files; check the staged file list to ensure no data, identifiers, checkpoints, or predictions are included. Verify the remote `main` hash after push.

## 3. Local code, data, and artifact paths

### Shared source workspace

- Main research code: `D:\bracs7\TTTT\TPPR-MIL11`
- PSM-MIL attention/text module: `D:\bracs7\TTTT\TPPR-MIL11\models\abmil_text.py`
- PSM-MIL three-scale wrapper: `D:\bracs7\TTTT\TPPR-MIL11\models\three_branch_abmil_text.py` (`ThreeBranchABMIL_TEXT.forward` is around line 361 in the inspected copy)
- CoD-MIL implementation: `D:\bracs7\TTTT\TPPR-MIL11\models\cod\model_CoT.py`; remote BRACS adapter copies also exist at `D:\bracs7\TTTT\TPPR-MIL11\scripts\codmil_model_CoT_bracs_remote.py`, with training/eval in `scripts\codmil_main_remote.py`, `scripts\codmil_core_utils_remote.py`, and `scripts\codmil_dataset_generic_remote.py`.
- MAP-MIL runner: `D:\bracs7\TTTT\TPPR-MIL11\scripts\run_bracs3_mapmil_conch_31063.py`. It imports `architecture.transformer.AttnMIL6`; that module was not present in the inspected local source tree. Find the exact archived source/version before using this runner. Do not recreate an architecture from the checkpoint and call that the original implementation.

### BRCA4 PLIP features and split

- PLIP patch feature cache: `E:\1\BRCA-Molecular\plip_features\pt_files_5x`, `pt_files_10x`, and `pt_files_20x`.
- Multi-scale coordinates/maps used by methods that need them: `E:\1\BRCA-Molecular\plip_features\multi_zoom_map`.
- PSM-specific feature tree: `C:\Users\Administrator\Desktop\实验结果汇总\brca4-plip\图像特征\pt_files_5x`, `pt_files_10x`, and `pt_files_20x`.
- PSM text prompts: `C:\Users\Administrator\Desktop\实验结果汇总\brca4-plip\文本特征\brca_molecular_plip_text_features_5x.pt`, `_10x.pt`, and `_20x.pt`.
- BRCA4 split files: `C:\Users\Administrator\Desktop\实验结果汇总\brca4-plip\数据划分\splits_0.csv` through `splits_4.csv`; fixed fold 0 is 357 train, 53 validation, 107 test.
- Existing fold 0 test patch count distribution (5x median 772, p90 1361.2, max 2064; 10x median 2988, p90 5255, max 8140; 20x median 11679, p90 20557.2, max 32125): see the JSON file in the deliverables directory. Those counts are pre-model counts and may differ after a method's sampling/cap logic.

### Historical result/checkpoint directories

Common parent: `C:\Users\Administrator\Desktop\实验结果汇总\brca4-plip\对比实验`

- PSM-MIL: `BRCA4_PLIP_ThreeBranchABMIL_TEXT_stage6_AUX165_AUXW453520_s2021`; config at `debug_logs\run_config.json`; fold checkpoints include `s_0_checkpoint_*.pt` and `s_0_resume.pt`. The config says 20 epochs, seed 2021, batch size 1, float32 (`amp=false`), 5x/10x/20x. The currently live source has changed since this historical run; establish exact source/checkpoint compatibility before timing.
- MAP-MIL: `BRCA4_PLIP_MAPMIL_20x_s2021`; config/manifest `run_manifest.json`; fold checkpoint `checkpoint-best-0-auc.pth`, split `splits_0.csv`, log `train_log_s0.csv`. Config says 20 epochs, seed 2021, 20x only, input 512, `D_inner=256`, `attn_dim=128`, 4 groups, topk 0.05, LayerNorm, macro-F1 checkpoint selection.
- CoD-MIL: `BRCA4_PLIP_CoD_MIL_10x20x_s2021`; `experiment_BRCA4_PLIP_CoD_MIL_10x20x.txt` records 20 epochs, seed 2021, `CoT_bracs`, Adam, batch details to be verified in entrypoint. Fold 0 checkpoint is `s_0_checkpoint.pt`; split is `splits_0.csv`.
- No verified BRCA4 ViLa fold 0 checkpoint was found in the current benchmark checkout. Search existing archives/remote run manifests for the exact BRCA4 5-fold ViLa run before concluding unavailable.

### MGPATH run and cached graph inputs

- Run root: `D:\psmil\runs\mgpath_plip_bracs_brca4_30ep_local_20261222`
- Entry/adapter: `run_dataset.py`, `run_mgpath_plip_adapter.py`, `main_mgpath_tasks.py`
- Pinned upstream source: `third_party\MGPATH\src\models\mgpath.py`
- Run inputs: `input\brca4_mgpath\features_s_1024`, `features_l_2048`, `graphs_s_1024`, and `graphs_l_2048`; each feature directory was checked to contain 517 slide files.
- Input/run manifests: `brca4_input_manifest.json`, `run_manifest.json`, `results\BRCA4\BRCA4_MGPATH_PLIP_30EP_LOCAL_s2023_s2023\experiment_BRCA4_MGPATH_PLIP_30EP_LOCAL_s2023.txt`
- Fold 0 log: `logs\brca4_fold0.log`. It failed during model initialization: the pinned MGPATH code calls `CLIPProcessor` with positional text prompts, and installed Transformers treated them as images. No fold 0 model checkpoint exists. The source exposes a likely compatibility fix: in the adapter, route that positional string list to `text=...` or apply a narrowly scoped `CLIPProcessor.__call__` compatibility shim; do not change MGPATH forward/model math. Verify tokenizer outputs and document the shim/source hashes. Then launch a fresh, independently named run (do not overwrite failed logs) with its configured 30 epochs, seed 2023, batch size 1, 10x and 5x features plus precomputed graph edges. The README says the run's 5-fold protocol is 30 epochs, no early stopping.
- Important: the log error says the processor tried to decode the first LumA breast-cancer prompt as an image; this is a dependency API compatibility issue, not a GPU failure.

### ViLa-MIL code/artifacts

- Run manifest: `rebuttal\vila_plip_four_datasets_5fold_30ep\manifests\brca4.json` within the worktree.
- Manifest records upstream commit `68a11cf0d5cf092dd980f0da1cb38ccac8747a82`, adapted PLIP image/text features at 10x and 20x plus coordinates, prototype count 16, fold sizes 357/53/107 for fold 0, seed 2023, AdamW, 30 epochs, batch size 1, no early stopping.
- Search this worktree and existing local archives for the exact pinned `third_party\ViLa-MIL\models\model_ViLa_MIL.py`, fold 0 checkpoint, and run logs. The inspected current checkout contains the manifest/status but no fold 0 checkpoint/result under the ViLa benchmark directory. Do not time an untrained random model as the requested trained-checkpoint inference.

## 4. Exact benchmark protocol required

1. Use BRCA4 fixed fold 0, same 107 test slides, and preserve the paper split. Record split hash and slide count, but never publish slide IDs.
2. Before any timer, report each method's actual feature scales, graph/coordinate/text requirements, input dimension, patch cap/sampling, precision, batch size, checkpoint selection, code commit or SHA-256, config hash, Python/PyTorch/CUDA/Transformers versions, and GPU model. Keep dissimilar inputs explicit.
3. Training: report the configured full run if completed (historical configs are PSM 20 epochs, MAP 20, CoD 20, MGPATH 30, ViLa 30). Use fresh independent output directories and preserve raw logs. If full training is infeasible, first measure several representative epochs after warm-up; give measured mean/median epoch cost and clearly mark full-run duration as an extrapolation with limitations. Capture peak allocated and peak reserved memory separately; reset peak stats at the relevant measurement boundary. State that training is batch size 1 if verified from the actual entrypoint.
4. Inference: use the selected trained checkpoint in `.eval()`; batch handling is one WSI per batch as configured. Load/prepare the full batch on the target device before timing. Warm up, call `torch.cuda.synchronize()` immediately before and after every timed region, repeat at least 3 complete passes over the same 107 slides. Report total test-set time and per-WSI median plus spread (at least IQR or standard deviation). Save raw per-slide durations without slide IDs (or use stable row indices only in local logs; upload aggregate-only logs).
5. Keep MIL-forward timing separate from file I/O, CPU/GPU copies, graph construction, WSI decoding, and encoder feature extraction. Either exclude input I/O/transfers for all methods and state model-only, or measure/report those costs separately for every method.
6. Report peak CUDA allocated and reserved memory for training and inference separately. Include device baseline/other GPU activity observed during run. Recheck GPU before each run; MIST is paused, but prior observation was only a snapshot (RTX 5070 Ti, 9% utilization, 1.86 GiB used).
7. Complexity derivation must cite exact files/functions and actual operators. Define `N_s`, `d`, `S`, hidden widths, `K`, graph edge counts, and token caps. Include PSM text similarity, modulation, pooling, fusion; MAP grouping/pseudobag paths; CoD top-k and exact selected-patch attention; MGPATH GAT edge/node operations plus prompt/OT terms; ViLa prototype/text cross-attention and coordinate use. Never assume full patch self-attention unless source proves it. Distinguish inference from training/backprop and report activation-memory scaling.

## 5. Deliverables and completion gates

Required files in `rebuttal/reviewer4_comment4_complexity_scalability/`:

- `README.md`: protocol, fixed split, inputs, environment, commands, blockers, limitations, and interpretation.
- Machine-readable timing/memory CSV with one method per row or a clearly documented long format; unavailable methods must have explicit status/reason and blank metric cells, never fabricated zeros.
- Checked complexity derivation linked to exact source paths and hashes.
- Raw/minimal timing logs and a small summarizer script; exclude private IDs and all arrays, images, predictions, checkpoints.
- Concise Reviewer 4 Comment 4 response supported by measured evidence only.
- This handoff can remain as internal task instructions, or be kept out of the final scientific response if it adds no value.

Do not mark complete until metrics are collected and source/config/protocol are checked. If any method remains blocked after archive recovery attempts, report the method-specific reason and avoid a misleading five-way numeric comparison. Push the cleaned deliverables to `psmil/main`, verify the remote commit and paths, then report actual results and artifact links to the user.

## 6. Current verified status

- User confirmed the unrelated MIST training is paused.
- Current GPU snapshot after pause: RTX 5070 Ti, 9% utilization, 1.86 GiB used; no matching MIST training process was found at that check.
- No valid training time, inference latency, or benchmark peak memory has been recorded yet.
- MGPATH BRCA4 fold 0 failed at tokenizer initialization; cached features and graph files exist, but there is no trained checkpoint.
- MAP-MIL runner's imported `architecture.transformer.AttnMIL6` source is missing from the inspected tree.
- ViLa BRCA4 fold 0 trained checkpoint was not found in the inspected checkout; continue archive search.
- PSM/CoD historical checkpoints exist, but exact source and run environment provenance still need resolution before comparable timings.
- Do not count a failed run's wall time as training duration. Do not count random initialization as inference of a trained model.

# Reviewer 4, Comment 4: Local Codex resource benchmark task

## Reviewer comment addressed

> Computational complexity and scalability: Processing multiple magnification branches introduces additional computational requirements. This issue is particularly relevant for large WSIs, where the number of extracted patches can be substantial. The authors should report training and inference time, GPU memory consumption, and computational complexity, and compare these aspects with representative baseline methods.

This task concerns the MIL classifier stage that consumes pre-extracted patch features. Do not include WSI decoding or vision-encoder feature extraction in classifier timing. If encoder time is collected, report it separately and never add it to MIL timing.

## Scope

Benchmark PSM-MIL against representative methods already used or discussed in this paper:

- MAP-MIL (strong baseline in Table 1)
- CoD-MIL (vision-language MIL baseline in Table 1)
- MGPATH (multi-magnification representative in Table 1)
- ViLa-MIL (relevant vision-language comparison discussed in the rebuttal)

Do not add ABMIL: it is not one of the paper's Table 1 comparison methods. Do not benchmark every Table 1 method unless a practical issue makes the representative set impossible; report any omitted method and the reason.

## Step 1: inspect the actual implementations before timing

1. Identify each method's exact training and inference entry points, feature inputs, magnification branches, patch-count handling, precision, batch size, and checkpoint selection.
2. Determine whether the methods can consume the same cached patch features. Use the same features, split, WSI list, and preprocessing wherever the implementation supports it.
3. If a method requires a different feature extractor or feature representation, do not silently substitute features or mix encoder cost with MIL cost. Benchmark its MIL stage using its required cached features and clearly label the input difference. State that the timing comparison is not strictly input-identical for that method.
4. Record repository commit/source hashes, environment versions, GPU model, CUDA/PyTorch versions, and benchmark command/configuration. Do not modify the manuscript's model implementation just to make timing easier.

## Step 2: measure classifier training and inference

Use one fixed task and split with the paper's existing train/validation/test definition, and a fixed hardware/software environment. Select a task with substantial patch counts if available, and report the patch-count distribution (median, 90th percentile, maximum) for each magnification.

For each model:

- Measure the MIL training stage using the paper's configured training protocol for that method. Report total training time and mean/median epoch time. Keep feature extraction outside the timer.
- Measure test inference over the same fixed WSI set. Warm up first, synchronize CUDA immediately before and after timed regions, and repeat timing at least three times. Report per-WSI latency (median and spread) and total test-set inference time.
- Reset and record peak allocated GPU memory for training and inference separately. State whether the reported value is allocated or reserved memory.
- Keep evaluation mode, batch handling, precision, and device placement explicit. Do not count data-loading time for one method while excluding it for another; either measure model-only latency after the batch is resident on GPU, or report CPU/GPU transfer and I/O separately for all methods.
- Do not use a single training seed as evidence of statistical performance. This is a systems benchmark, not an accuracy significance test. Do not select or omit runs based on speed or accuracy.

If a full configured training run is prohibitively expensive, do not quietly replace it with a short smoke test. First profile several representative epochs after warmup, report the measured epoch cost, and label full-training duration as an estimate with the extrapolation method and limitations. Preserve the exact benchmark logs.

## Step 3: derive complexity from source code

Derive per-forward computational and memory complexity from actual operators in each implementation. Define symbols, including patch counts per scale N_s, feature dimension d, number of scales S, and any actual prototype/token count K or hidden dimension. Include the cost of semantic similarity, feature gating/modulation, attention pooling, and learned scale-logit fusion where present.

Do not assume full patch self-attention unless the implementation actually computes it. If it does, derive that term from code. If it uses a small fixed number of prototypes, derive the corresponding term from the actual interaction. State which parameters are fixed and which grow with WSI patch count. Separate training complexity from inference complexity if backward passes or counterfactual paths change the cost.

## Deliverables

Create a reproducible report under rebuttal/reviewer4_comment4_complexity_scalability/ containing:

- README.md: protocol, dataset/split, feature inputs, hardware/software, commands, limitations, and interpretation.
- A machine-readable CSV with per-method timing and memory values.
- A complexity derivation linked to exact source files/functions.
- Raw or minimally processed timing logs and a small script/notebook used to summarize them, excluding private patient identifiers and all feature arrays, images, predictions, and checkpoints.
- A concise draft response to Reviewer 4 Comment 4, with no unsupported claims.

Update the task status accurately. Do not claim the benchmark is complete until measured files and the source-based complexity derivation are checked. Commit and push the report/results to the existing psmil GitHub repository and verify the remote commit and file paths. Never upload WSI data, patient identifiers, features, model weights, or per-slide predictions.

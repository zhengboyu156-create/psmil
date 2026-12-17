# Reviewer 5 reproducibility materials

This archive accompanies the revised manuscript and records the local evidence used to clarify the Figure 3 analysis and dataset partitions.

## Files

- `Manuscript_BSPC_before_revision_20261217.tex` is an unchanged backup of the repository manuscript immediately before this revision.
- `dataset_splits/` contains the exact 25 split-membership CSVs identified in the local experiment manifest as the PSM-MIL splits used for the reported results.
- `split_manifest.csv` records each CSV's dataset, encoder scope, split number, train/validation/test counts, SHA-256, and source entry in the local experiment manifest.
- `response_draft.md` contains a draft response to Reviewer 5's combined reproducibility and Figure 3 concerns.

The source manuscript after revision is [Manuscript_BSPC.tex](../../Manuscript_BSPC.tex). The repository also contains the eight archived description JSON files in [`pathology_text_construction/actual_run_prompts`](../pathology_text_construction/actual_run_prompts), a separately labeled reconstructed generation instruction, and a recovered code snapshot in [`source/PSM-MIL`](../../source/PSM-MIL).

## Split construction and audit

The partitions were constructed for this study and are not the official BRACS partitions. The CSVs are copied byte-for-byte from files whose SHA-256 hashes match the PSM-MIL split records in the local input manifest. BRACS3, BRACS7, and BRCA4 have identical split membership for CONCH and PLIP, so those CSVs are stored once in `shared-CONCH-PLIP`. TCGA-Lung uses separate CONCH and PLIP partitions.

| Dataset | Test sizes across the five partitions | Unique test slides across partitions | Overlap |
| --- | --- | ---: | --- |
| BRACS7 | 107, 107, 107, 107, 107 | 535 | None |
| BRACS3 | 54, 54, 54, 54, 54 | 218 | Yes |
| BRCA4 | 107, 103, 105, 102, 100 | 517 | None |
| TCGA-Lung | 204, 192, 208, 206, 206 | 1,016 | None within each encoder |

The BRACS7 confusion matrices in Figure 3 pool the five disjoint test partitions, yielding one test prediction for each of the 535 slides. BRACS3 has overlapping test partitions and should not be described as conventional mutually exclusive five-fold cross-validation. Available patient metadata showed no train/validation/test role leakage within a split for BRACS3, BRCA4, or TCGA-Lung. Patient identifiers could not be mapped for BRACS7, so its patient-level separation could not be independently verified.

The archive contains split-membership CSVs only. It does not contain slide images, patches, feature tensors, or model weights.

## Figure 3 score interpretation

For a BRACS7 slide with index `i`, the normalized expected ordinal score is the class-probability-weighted rank `s_i = (1/6) * sum_{c=1}^7 r_c * p_{ic}`. Ranks 0 through 6 correspond to N, PB, UDH, FEA, ADH, DCIS, and IC. The score is a descriptive summary of the classifier probability vector. It is not independently annotated or clinically validated. Spearman correlation assesses whether the predicted score tends to increase with the ordered histological category without treating the category spacing as an interval scale. Because the score is derived from the classifier's own probabilities, this is an internal consistency analysis rather than an independent severity endpoint. The reported correlations are descriptive, and no inferential comparison between methods was performed.

## Provenance limitations

The original GPT conversation-level generation instructions and the original Figure 3 plotting script were not recovered. The eight JSON files preserve the retained descriptions used as text inputs, and the repository labels its workflow-based reconstruction rather than presenting it as a verbatim prompt. The confusion-matrix total and score calculation were checked against available split and prediction-output records, but the original plotting command cannot be re-executed from its source. The recovered source snapshot is the closest available implementation, but the archived historical records do not verify byte-for-byte correspondence to every reported training run.

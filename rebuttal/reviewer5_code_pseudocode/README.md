# Reviewer 5 implementation materials

## Contents

- [algorithm_psm_mil.tex](algorithm_psm_mil.tex) contains the LaTeX pseudocode now included as Algorithm 1 in the manuscript. The manuscript preamble loads `algorithm` and `algpseudocode`.
- [response_draft.md](response_draft.md) contains the implementation-code response in English and Chinese.
- [The revised manuscript](../../Manuscript_BSPC.tex) contains the method description, Algorithm 1, and the added code and supplementary-materials statement.
- [The reproducibility archive](../reviewer5_final_reproducibility/README.md) documents the split CSVs, hashes, Figure 3 pooling, and response to the remaining reproducibility requests.

## Method alignment

Each magnification branch processes its own patch features and fixed pre-encoded text features. The semantic weights depend on the current slide. The fusion weights are learned task-level parameters shared across slides. The auxiliary loss is the sum of branch cross-entropies. The algorithm omits implementation details such as optional dropout and optimizer settings. Its cosine similarities use the epsilon-stabilized normalization defined in the manuscript.

At inference, the same branch and fusion forward pass produces fused logits. Softmax converts these logits to class probabilities, and the highest-probability class is selected as described by the equations following Algorithm 1.

## Provenance limitation

A recovered source snapshot is available under `source/PSM-MIL`. The historical records do not establish byte-for-byte correspondence between that snapshot and every reported training run. The response therefore describes the snapshot as the recovered available implementation and does not claim exact run-level identity.

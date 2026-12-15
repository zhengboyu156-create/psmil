# Legacy Table 2 text-control artifacts

This directory archives the text-control inputs used by the legacy five-split Table 2 ablations. It is separate from the later two-seed, 80-run package in `../matched_seed_analysis/`.

## BRACS7

- The preserved generator is `bracs7/source/make_text_controls.py`; its SHA-256 is recorded in `SHA256SUMS.txt`.
- It reads CONCH class-prototype tensors with shape `[7, 512]` at 5x, 10x, and 20x.
- Random semantic controls are generated with `torch.randn` using generator seed `20260723`, then normalized row-wise with L2 normalization. The generator advances sequentially across the three magnifications.
- Class-shuffled controls use `perm = [3, 4, 5, 6, 0, 1, 2]` on every magnification. For class order `N, PB, UDH, FEA, ADH, DCIS, IC`, the rows receive prototypes from `FEA, ADH, DCIS, IC, N, PB, UDH`.
- The experiment's training seed is `2021`; it is distinct from the text-control generator seed.
- `source/text_control_meta.original.json` is the original metadata file. It preserves the original local path strings.

## BRACS3

- The exact random and class-shuffled tensors loaded by the legacy runs are included under `bracs3/`.
- The source class order is `0_Benign, 1_Atypia, 2_Malignant`.
- Bitwise row comparison against the source prototypes confirms the same class-shuffle permutation `[1, 2, 0]` at 5x, 10x, and 20x. The mapping is Benign <- Atypia, Atypia <- Malignant, Malignant <- Benign.
- The legacy BRACS3 random-control generator and its seed were not found in the local records. This is recorded as unknown in `bracs3/legacy_control_audit.json`; the included tensors are the exact run inputs, and their SHA-256 values are in `SHA256SUMS.txt`.

## Interpretation note

The class-shuffled control retains the original prototype vectors and their geometry; random semantic replaces them with random vectors. In the model, text intent is a softmax-weighted sum over all prototype rows. A consistent row permutation can leave this intent unchanged at fixed parameters while changing the classifier's row-to-label association and training gradients. Treat this as a class-label permutation control, not a clean isolation of the modulation pathway's semantic alignment.

Only small text-feature tensors, generator source, and provenance are included. No model checkpoints, slide images, or patient-level data are included.

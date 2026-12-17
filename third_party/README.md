# External baselines for Reviewer 3

The two upstream repositories are pinned as Git submodules. Their source files remain in the upstream repositories and are fetched when the submodules are initialized.

| Method | Upstream | Pinned commit |
|---|---|---|
| ViLa-MIL | https://github.com/Jiangbo-Shi/ViLa-MIL | 68a11cf0d5cf092dd980f0da1cb38ccac8747a82 |
| MGPATH | https://github.com/HauschildLab/MGPATH | ed703fd6e1ae200b4821d611ec895dd75ecf8219 |

## Local setup

From the psmil repository root, run

```bash
git submodule update --init --recursive
git submodule status
```

For a fresh clone use `git clone --recurse-submodules https://github.com/zhengboyu156-create/psmil.git`.

See the upstream READMEs for installation, feature extraction, training and evaluation instructions. The upstream repositories did not contain an explicitly named license file in the inspected revision. Check terms with the authors before redistributing or modifying their code.

## Comparison scope

This archive addresses Reviewer 3's request to include ViLa-MIL and MGPATH in the main comparisons. No baseline training or evaluation has been run as part of adding these references. Adapt the data loaders to the original PSM-MIL splits and labels, and document any differences in encoder, magnifications, training protocol and feature extraction. ViLa-MIL uses a dual-scale pipeline; MGPATH documents its own embedding and alignment requirements. Do not assume the existing CONCH/PLIP caches are directly interchangeable with the native inputs.

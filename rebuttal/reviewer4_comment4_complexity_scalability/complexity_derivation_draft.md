# Source-based complexity derivation (draft; hardware measurements pending)

Let (N_s) be the patch count at scale (s), (d) the input/embedding width (512 in this BRCA4 setup), (h) a model hidden width, (C) the class count, (S) the number of scales, and (K) the number of fixed prototypes/tokens. Dense linear projection cost is shown explicitly where it depends on patch count. Batch size is one WSI in the audited training configurations.

## PSM-MIL, ThreeBranchABMIL_TEXT

Source: `D:/bracs7/TTTT/TPPR-MIL11/models/abmil_text.py`, `AttentionGated.forward`, `ABMIL_TEXT._compute_text_intent`, `ABMIL_TEXT.forward`; `models/three_branch_abmil_text.py`, `ThreeBranchABMIL_TEXT.forward`.

At each of the three scales the patch projection and gated-attention projections cost (O(N_s d h)). Channelwise text modulation and attention-weighted pooling cost (O(N_s d)); text-to-bag cosine classification costs (O(Cd)). The class-text intent uses a fixed-size class bank, so its added cost is (O(Cd)), independent of patch count. Learned scale-logit fusion is (O(SC)), with (S=3). Inference therefore scales as (O(\sum_s N_s d h + SC)), plus fixed projection/classifier terms. Training has the same forward order plus a constant-factor backward pass; the currently selected configuration has auxiliary loss active, while MapLite mask/pseudo branches are disabled. If enabled, those extra branch forwards must be counted separately.

Activation memory is (O(\sum_s N_s(d+h))) for saved projections/attention under training and (O(\sum_s N_s(d+h))) peak working state for the simple implementation; inference can release scale intermediates sequentially, so actual peak depends on `ThreeBranchABMIL_TEXT.forward` retaining all three branch outputs. No (N_s^2) patch self-attention is used in these branch forwards.

## MAP-MIL

The audited BRCA4 manifest specifies only 20x input, 512D, `D_inner=256`, `attn_dim=128`, four groups and `topk=0.05`. Exact local MAP-MIL runner source must be inspected before fixing the expression: expected terms include linear projection (O(N_{20} d D_{inner})), attention/pooling linear in (N_{20}), and group/pseudo-bag losses whose extra forward count is determined by the implemented `numGroup` path. Do not claim this complete derivation until the runner and grouping implementation are tied to the exact benchmark hash.

## CoD-MIL

The BRCA4 run config is two scales (10x/20x) and the local `models/cod/model_CoT.py` includes a fixed (K)-head gated attention block, top-k patch selection, and `MultiheadAttention`. If self-attention is applied to selected high-scale patches (Q=\min(N_{20},16)), its pairwise term is (O(Q^2d)), not (O(N_{20}^2d)); the low-scale attention and linear layers remain (O((N_{10}+N_{20})dh)). Confirm all constants and exact path from `CoT.forward` before finalizing.

## MGPATH

The adapter uses 5x/10x feature bags plus sparse graph edges. `models/mgpath.py` `graph_adapter`/GATConv applies message passing over (E_s) directed edges, costing (O(E_s d_g + N_s d_g^2)) per layer at graph width (d_g). The prompt alignment includes image/text similarities over image rows and class prompts, (O(N_s C d)), and Sinkhorn transport over fixed prompt/patch prototype dimensions (M\times N\), with iterative cost (O(TMN)). Record each graph scale's actual (N_s,E_s) and exact effective layers from the run config; graph construction is outside classifier timing when cached graphs are the input.

## ViLa-MIL

Source: pinned `third_party/ViLa-MIL/models/model_ViLa_MIL.py`, `models/model_utils.py`. Prototype-guided aggregation has patch-to-prototype interaction (O((N_{10}+N_{20})Kd)) for fixed `prototype_number=16`. Context-guided text uses two cross-attention blocks; with fixed class-text token count (C), its patch-context interaction is linear in patch count, (O((N_{10}+N_{20})Cd)), plus projections. No full patch-to-patch attention is implied by these modules. Training adds backward cost and prototype updates. The local PLIP adaptation and 10x/20x feature path differ from the original paper's displayed 5x/10x setup and native CLIP encoder, so state the adaptation explicitly.

## Finalization requirements

Replace all tentative statements with line/function references and source hashes from the exact timed code. Verify whether positional coordinate features change arithmetic or only data movement in the ViLa adaptation. Attach measured patch/edge counts, precision, and actual caps. This draft is not a completed reviewer response.

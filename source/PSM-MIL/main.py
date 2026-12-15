from __future__ import print_function

import argparse
import glob
import os
import re
import sys

# Add project root to path so utils/, datasets/, models/, etc. are discoverable
_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# internal imports
from utils.file_utils import save_pkl
from utils.utils import *
from core_utils import train
from datasets.dataset_generic import Generic_WSI_Classification_Dataset, Generic_MIL_Dataset, MultiResolutionDataset
from model_MultiRes import HighRes_CoT, get_multi_res_config

# pytorch imports
import torch

import pandas as pd
import numpy as np
import json
from datetime import datetime

# Generic training settings
parser = argparse.ArgumentParser(description='Configurations for WSI Training')
parser.add_argument('--data_root_dir', type=str, default=None,
                    help='data directory')
parser.add_argument('--data_folder_s', type=str, default=None, help='dir under data directory' )
parser.add_argument('--data_folder_l', type=str, default=None, help='dir under data directory' )
parser.add_argument('--data_folder_xl', type=str, default=None, help='dir under data directory (40x resolution)' )
parser.add_argument('--max_epochs', type=int, default=200,
                    help='maximum number of epochs to train (default: 200)')
parser.add_argument('--lr', type=float, default=1e-3,
                    help='learning rate (default: 0.001). '
                         'For HighRes_CoT, 1e-4 recommended for stability.')
parser.add_argument('--label_frac', type=float, default=1.0,
                    help='fraction of training labels (default: 1.0)')
parser.add_argument('--reg', type=float, default=1e-5,
                    help='weight decay (default: 1e-5)')
parser.add_argument('--zoom_lambda', type=float, default=0.005,
                    help='稀疏正则权重：惩罚 Zoom Policy 过度放大 (default: 0.005)')
parser.add_argument('--seed', type=int, default=1,
                    help='random seed for reproducible experiment (default: 1)')
parser.add_argument('--k', type=int, default=10, help='number of folds (default: 10)')
parser.add_argument('--k_start', type=int, default=-1, help='start fold (default: -1, last fold)')
parser.add_argument('--k_end', type=int, default=-1, help='end fold (default: -1, first fold)')
parser.add_argument('--results_dir', default='./results', help='results directory (default: ./results)')
parser.add_argument('--split_dir', type=str, default=None,
                    help='manually specify the set of splits to use, instead of infering from the task and label_frac argument (default: None)')
parser.add_argument('--log_data', action='store_true', default=False, help='log data using tensorboard')
parser.add_argument('--testing', action='store_true', default=False, help='debugging tool')
parser.set_defaults(early_stopping=True)
parser.add_argument('--early_stopping', action='store_true', dest='early_stopping',
                    help='enable early stopping (default: on)')
parser.add_argument('--no_early_stopping', action='store_false', dest='early_stopping',
                    help='disable early stopping; always run full --max_epochs')
parser.add_argument('--opt', type=str, choices = ['adam', 'sgd'], default='adam')
parser.add_argument('--drop_out', action='store_true', default=False, help='enabel dropout (p=0.25)')
parser.add_argument('--bag_loss', type=str, choices=['svm', 'ce', 'focal'], default='ce',
                    help='slide-level classification loss function (default: ce)')
parser.add_argument('--focal_gamma', type=float, default=0.0,
                    help='focal loss gamma for E10 (0.0=standard CE, 2.0 recommended for focal)')
parser.add_argument('--model_type', type=str, choices=['ThreeBranchABMIL_TEXT'], default='ThreeBranchABMIL_TEXT',
                    help='PSM-MIL three-branch text-guided model.')
parser.add_argument('--mode', type=str, choices=['clam', 'graph', 'transformer', 'multi_res'], default='clam', help='Specifies which modalities to use / collate function in dataloader.')
parser.add_argument('--exp_code', type=str, help='experiment code for saving results')
parser.add_argument('--weighted_sample', action='store_true', default=False, help='enable weighted sampling')
parser.add_argument('--model_size', type=str, choices=['small', 'big'], default='small', help='size of model, does not affect mil')
parser.add_argument('--task', type=str)
parser.add_argument('--csv_path', type=str, default=None,
                    help='Master slide CSV (e.g. dataset_csv/TCGA_Lung_TCGA_DATA_full.csv)')
parser.add_argument('--multires_preset', type=str, default='5_10_20',
                    choices=['5_10_20', '10_20_40'],
                    help='5_10_20: pt_files_5x/10x/20x + maps 5x_to_10x,10x_to_20x (CLAM 提取); '
                         '10_20_40: 经典三档目录名')
parser.add_argument('--feat_dim', type=int, default=512,
                    help='Per-patch feature dim (CONCH=512, ResNet trunc=1024)')
parser.add_argument('--text_feat_dim', type=int, default=512,
                    help='Text embedding dim in --text_prompt_feature_path (CONCH encode_text=512)')
parser.add_argument('--aux_lambda', type=float, default=0.1,
                    help='Weight for 5x/10x auxiliary CE loss (E3/E4, default: 0.1)')
parser.add_argument('--pseudo_lambda', type=float, default=0.05,
                    help='Weight for pseudo bag CE loss (E4_PMIL only, default: 0.05)')
parser.add_argument('--M_pseudo', type=int, default=5,
                    help='Number of pseudo bags (E4_PMIL only, default: 5)')
parser.add_argument('--M_init', type=int, default=2,
                    help='Initial number of pseudo bags (E5_PMILv2 only, default: 2)')
parser.add_argument('--M_step', type=int, default=2,
                    help='Pseudo bag increment per round (E5_PMILv2 only, default: 2)')
parser.add_argument('--M_max', type=int, default=8,
                    help='Maximum number of pseudo bags (E5_PMILv2 only, default: 8)')
parser.add_argument('--round_interval', type=int, default=5,
                    help='Epochs per progressive M round (E5_PMILv2 only, default: 5)')

### CLAM specific options
parser.add_argument('--no_inst_cluster', action='store_true', default=False,
                    help='disable instance-level clustering')
parser.add_argument('--inst_loss', type=str, choices=['svm', 'ce', None], default=None,
                    help='instance-level clustering loss function (default: None)')
parser.add_argument('--subtyping', action='store_true', default=False,
                    help='subtyping problem')
parser.add_argument('--bag_weight', type=float, default=0.7,
                    help='clam: weight coefficient for bag-level loss (default: 0.7)')
parser.add_argument('--B', type=int, default=1, help='numbr of positive/negative patches to sample for clam')

### patch_gcn specific options
parser.add_argument('--num_gcn_layers',  type=int, default=4, help = '# of GCN layers to use.')
parser.add_argument('--edge_agg',        type=str, default='spatial', help="What edge relationship to use for aggregation.")
parser.add_argument('--resample',        type=float, default=0.00, help='Dropping out random patches.')

### transFG options
parser.add_argument("--img_size", default=3000, type=int,
                    help="5x:1950, 10x:7478, 20x:29235")
parser.add_argument('--select_ratio', type=float, default=0.1,
                    help="part attention select ratio")
parser.add_argument('--layer_num', type=int, default=12,
                    help="vit layer numer")
parser.add_argument('--head_num', type=int, default=3,
                    help="vit head numer")
parser.add_argument('--smoothing_value', type=float, default=0.0,
                    help="Label smoothing value\n")
parser.add_argument("--pretrained_dir", type=str, default=None,
                    help="pretrained path")

parser.add_argument("--text_prompt_feature_path", type=str, default=None,
                    help="pretrained path")
parser.add_argument('--use_scale', type=str, default='20x',
                    choices=['5x', '10x', '20x'],
                    help='ABMIL_TEXT: which scale of image features to use (default: 20x)')
parser.add_argument("--text_prompt_5x_path", type=str, default=None,
                    help="ThreeBranchABMIL_TEXT: 5x text feature .pt path")
parser.add_argument("--text_prompt_10x_path", type=str, default=None,
                    help="ThreeBranchABMIL_TEXT: 10x text feature .pt path")
parser.add_argument("--text_prompt_20x_path", type=str, default=None,
                    help="ThreeBranchABMIL_TEXT: 20x text feature .pt path")
parser.add_argument('--branch_aux_lambda', type=float, default=0.35,
                    help='ThreeBranchABMIL_TEXT: branch auxiliary loss weight (default: 0.35)')
parser.add_argument('--init_alpha_5', type=float, default=1.0,
                    help='ThreeBranchABMIL_TEXT: initial fusion weight for 5x branch (default: 1.0)')
parser.add_argument('--init_alpha_10', type=float, default=1.0,
                    help='ThreeBranchABMIL_TEXT: initial fusion weight for 10x branch (default: 1.0)')
parser.add_argument('--init_alpha_20', type=float, default=1.0,
                    help='ThreeBranchABMIL_TEXT: initial fusion weight for 20x branch (default: 1.0)')
parser.add_argument('--fix_alpha', action='store_true', default=False,
                    help='ThreeBranchABMIL_TEXT: fix alpha to init values (no learning)')
parser.add_argument("--map_5x_10x_dir", type=str, default="map_5x_10x_files",
                    help="CoT: per-slide *.pt mapping low-res patch index -> high-res index (-1 if none); see scripts/prepare_tcga_lung_cot_assets.py")

### HighRes_CoT memory/perf options
parser.add_argument('--amp', action='store_true', default=False,
                    help='enable torch.cuda.amp mixed precision (reduces GPU memory)')
parser.add_argument('--torch-compile', action='store_true', default=False, dest='compile',
                    help='enable torch.compile (first epoch slower, subsequent epochs 20-40%% faster)')
parser.add_argument('--max_5x_patches', type=int, default=4096,
                    help='cap number of 5x patches sent to GPU (default: 4096)')
parser.add_argument('--max_10x_patches', type=int, default=2048,
                    help='cap number of 10x patches sent to GPU (default: 2048)')
parser.add_argument('--max_20x_patches', type=int, default=2048,
                    help='cap number of 20x patches sent to GPU (default: 2048)')
parser.add_argument('--topk_5x', type=int, default=16,
                    help='top-k 5x patches used to expand to 10x，自适应模式下作为下限 (default: 16)')
parser.add_argument('--topk_10x', type=int, default=8,
                    help='top-k 10x patches used to expand to 20x，自适应模式下作为下限 (default: 8)')
parser.add_argument('--topk_ratio_5x', type=float, default=0.15,
                    help='按比例选 5x patch：实际 topk = max(topk_5x, N*ratio)，0=禁用比例 (default: 0.15)')
parser.add_argument('--topk_ratio_10x', type=float, default=0.15,
                    help='按比例选 10x patch：实际 topk = max(topk_10x, M*ratio)，0=禁用比例 (default: 0.15)')
parser.add_argument('--pg_lambda', type=float, default=0.0,
                    help='思路A: Policy Gradient 权重。0=禁用（默认），推荐试 0.01~0.1')
parser.add_argument('--ema_decay', type=float, default=0.99,
                    help='思路A: ABS baseline 的 EMA 衰减率 (default: 0.99)')
parser.add_argument('--use_dynamic_fusion', action='store_true', default=False,
                    help='思路B: 用学习型动态融合权重替代硬编码 0.2/0.3/0.5')
parser.add_argument('--log_every', type=int, default=1,
                    help='HighRes_CoT: print train/val batch log every N batches (1=every batch, real-time)')
parser.add_argument('--drop_out_rate', type=float, default=0.1,
                    help='HighRes_CoT: dropout rate for fc_feat/fc_text (default: 0.1)')
parser.add_argument('--attn_entropy_lambda', type=float, default=0.01,
                    help='HighRes_CoT: attention entropy regularization weight (default: 0.01)')
parser.add_argument('--instance_drop_rate', type=float, default=0.0,
                    help='HighRes_CoT: random instance dropping rate during training (default: 0.0, disabled)')
parser.add_argument('--grad_clip', type=float, default=1.0,
                    help='HighRes_CoT: gradient clipping max norm (default: 1.0, 0=disable)')
parser.add_argument('--clip_epsilon', type=float, default=0.2,
                    help='Actor-Critic: advantage clipping range [-eps, eps] (default: 0.2)')
parser.add_argument('--entropy_beta', type=float, default=0.02,
                    help='Actor-Critic: policy entropy regularization weight (default: 0.02)')
parser.add_argument('--intent_drop_rate', type=float, default=0.3,
                    help='HighRes_CoT: dropout rate for text_intent (default: 0.3)')
parser.add_argument('--es_metric', type=str, default='auc',
                    help='checkpoint selection metric. '
                         '"auc" (default, recommended), "loss" (backward compatible), '
                         '"composite" (alpha*val_auc - (1-alpha)*val_loss)')
parser.add_argument('--K_clusters', type=int, default=4,
                    help='E10/E11/E12/E13: number of soft cluster centroids per scale (default: 4)')
parser.add_argument('--quality_bias', type=int, default=1,
                    help='E13: enable cascade quality bias in soft_assign (0=off, 1=on, default: 1)')
parser.add_argument('--ortho_lambda', type=float, default=0.1,
                    help='E13: cluster orthogonality regularization weight '
                         '(default: 0.1). E11 used 0.2.')
parser.add_argument('--entropy_lambda', type=float, default=0.05,
                    help='E13: cluster entropy regularization weight (default: 0.05)')
parser.add_argument('--logit_adj_tau', type=float, default=1.0,
                    help='E13/E14: logit adjustment temperature (default: 1.0)')
parser.add_argument('--use_class_weights', type=int, default=1,
                    help='E13: use inverse-frequency class weights in CE loss (0=off, 1=on, default: 1)')
parser.add_argument('--use_loss_5x', type=int, default=1,
                    help='E11: include CE(logits_5) in total loss (0=off, 1=on, default: 1)')
parser.add_argument('--use_loss_10x', type=int, default=1,
                    help='E11: include CE(logits_10) in total loss (0=off, 1=on, default: 1)')
parser.add_argument('--use_cluster_ce', type=int, default=1,
                    help='E11: include cluster_ce in total loss (0=off, 1=on, default: 1)')
parser.add_argument('--taskres_alpha', type=float, default=0.25,
                    help='E14: TaskRes residual strength. 0=off (E13 behaviour), 0.25=default (default: 0.25)')
parser.add_argument('--cross_gate_lambda', type=float, default=0.5,
                    help='E14: cross-scale soft gate weight. 0=off, 0.5=default (v2: 0.5)')
parser.add_argument('--label_aware_weight', type=int, default=0,
                    help='E14 v2: DEPRECATED (ignored). v1 label_aware_weight caused train-eval inconsistency.')
parser.add_argument('--bg_contrast_lambda', type=float, default=0.10,
                    help='E14: background contrast hinge loss weight. 0=off, 0.10=default (v2: 0.10)')
parser.add_argument('--patch_dropout', type=float, default=0.10,
                    help='E14 v2: patch-level Dropout1d rate during training. 0=off, 0.10=default (default: 0.10)')
parser.add_argument('--single_scale', type=int, default=0,
                    help='E13_ABMIL: use only 20x scale (single_scale_only). 0=three scales, 1=20x only (default: 0)')
parser.add_argument('--text_per_scale', type=int, default=0,
                    help='E13/E14: use per-scale text features (5x/10x/20x) instead of unified. 0=unified, 1=per-scale (default: 0)')
parser.add_argument('--es_composite_alpha', type=float, default=0.5,
                    help='Weight for composite score (default: 0.5). '
                         'composite_score = alpha*val_auc - (1-alpha)*val_loss, '
                         'higher is better')

### --[Threshold Policy]--------------------------------------------------------
# IMPORTANT: All threshold decisions are made on the VALIDATION set ONLY.
# The TEST set is NEVER used for threshold selection.
# Protocol-cleanest option is 'default' (t=0.5, no tuning).
parser.add_argument('--threshold_policy', type=str, default='default',
                    choices=['default', 'val_optimal', 'conservative'],
                    help='Threshold policy for binary classification (default: default). '
                         '  default      : use fixed threshold=0.5 (argmax). Protocol-clean. '
                         '  val_optimal  : scan val set for best Macro-F1, apply to test. '
                         '  conservative : val-optimal with safety constraints (see min_delta, max_shift). '
                         'NOTE: Only applies to n_classes==2 (HighRes_CoT with TPPR-HMIL). '
                         '      Multi-class always uses argmax.')
parser.add_argument('--threshold_eval_metric', type=str, default='macro_f1',
                    choices=['macro_f1', 'balanced_acc', 'youden'],
                    help='Metric to optimize when scanning thresholds on validation set '
                         '(default: macro_f1). Only used when threshold_policy != default.')
parser.add_argument('--threshold_min_delta', type=float, default=0.015,
                    help='Conservative policy: require at least this much F1 improvement '
                         'over default (t=0.5) on val to adopt tuned threshold (default: 0.015).')
parser.add_argument('--threshold_max_shift', type=float, default=0.20,
                    help='Conservative policy: maximum allowed |threshold - 0.5|. '
                         'Prevents adopting extreme thresholds that overfit to val '
                         '(default: 0.20).')
parser.add_argument('--threshold_scan_min', type=float, default=0.01,
                    help='Minimum threshold value in scan range (default: 0.01).')
parser.add_argument('--threshold_scan_max', type=float, default=0.99,
                    help='Maximum threshold value in scan range (default: 0.99).')
parser.add_argument('--threshold_scan_step', type=float, default=0.005,
                    help='Step size for threshold scan (default: 0.005).')

### --[hierarchical uncertainty gating]--
parser.add_argument('--use_uncertainty_hier', type=int, default=0,
                    help='HighRes_CoT: enable hierarchical uncertainty gating (0=off, 1=on, default: 0)')
parser.add_argument('--u20_threshold', type=float, default=0.18,
                    help='HighRes_CoT: entropy threshold to trigger 10x branch (default: 0.18)')
parser.add_argument('--u2010_threshold', type=float, default=0.10,
                    help='HighRes_CoT: combined entropy threshold to trigger 5x branch (default: 0.10)')
parser.add_argument('--gate_temperature', type=float, default=0.05,
                    help='HighRes_CoT: soft gate temperature (default: 0.05)')
parser.add_argument('--hard_route_eval', type=int, default=1,
                    help='HighRes_CoT: use hard routing at eval time (1=hard, 0=soft, default: 1)')
parser.add_argument('--roi_topk_10x', type=int, default=8,
                    help='HighRes_CoT: top-k patches for ROI-text alignment (default: 8)')
parser.add_argument('--local_align_lambda', type=float, default=0.2,
                    help='HighRes_CoT: weight for ROI-text alignment loss (default: 0.2)')
parser.add_argument('--stage_aux_lambda', type=float, default=0.3,
                    help='HighRes_CoT: weight for multi-stage auxiliary loss (default: 0.3)')
parser.add_argument('--route_cost_lambda', type=float, default=0.02,
                    help='HighRes_CoT: regularization cost for routing to coarser scales (default: 0.02)')
parser.add_argument('--route_cost_5x_weight', type=float, default=2.0,
                    help='HighRes_CoT: 5x routing cost multiplier vs 10x (default: 2.0)')

### --[TPPR-MIL prototype routing]--
parser.add_argument('--use_proto_routing', type=int, default=0,
                    help='HighRes_CoT: enable TPPR-MIL prototype routing (0=off, 1=on, default: 0)')
parser.add_argument('--num_proto_20x', type=int, default=4,
                    help='HighRes_CoT: number of prototypes for 20x scale (default: 4)')
parser.add_argument('--num_proto_10x', type=int, default=3,
                    help='HighRes_CoT: number of prototypes for 10x scale (default: 3)')
parser.add_argument('--num_proto_5x', type=int, default=2,
                    help='HighRes_CoT: number of prototypes for 5x scale (default: 2)')
parser.add_argument('--proto_text_lambda', type=float, default=0.15,
                    help='HighRes_CoT: weight for prototype-text alignment loss (default: 0.15)')
parser.add_argument('--proto_consistency_lambda', type=float, default=0.10,
                    help='HighRes_CoT: weight for prototype consistency loss (default: 0.10)')
parser.add_argument('--proto_diversity_lambda', type=float, default=0.02,
                    help='HighRes_CoT: weight for prototype diversity loss (default: 0.02)')
parser.add_argument('--proto_match_alpha', type=float, default=0.6,
                    help='HighRes_CoT: visual similarity weight in proto matcher (default: 0.6)')
parser.add_argument('--proto_match_beta', type=float, default=0.4,
                    help='HighRes_CoT: text semantic weight in proto matcher (default: 0.4)')

### --[TPPR-v2-lite]--
parser.add_argument('--use_tppr_v2', type=int, default=0,
                    help='HighRes_CoT: enable TPPR-v2-lite prototype residual routing (0=off, 1=on, default: 0)')
parser.add_argument('--proto_residual_init', type=float, default=-5.0,
                    help='Initial logit for prototype residual strength sigmoid, default -5.0')
parser.add_argument('--proto_residual_max', type=float, default=0.10,
                    help='Maximum scale for prototype residual logits, default 0.10')
parser.add_argument('--tppr_hard_min_weight', type=float, default=0.05,
                    help='Minimum hard-case weight for TPPR losses, default 0.05')

### --[TPPR-HMIL: Hard-case MIL prototype-text alignment]--
parser.add_argument('--use_tppr_hmil', type=int, default=0,
                    help='HighRes_CoT: enable TPPR-HMIL loss (0=off, 1=on, default: 0)')
parser.add_argument('--tppr_hmil_tau', type=float, default=0.2,
                    help='HighRes_CoT: HMIL temperature for logsumexp (default: 0.2)')
parser.add_argument('--tppr_hmil_margin', type=float, default=0.2,
                    help='HighRes_CoT: HMIL margin for ranking loss (default: 0.2)')
parser.add_argument('--tppr_hmil_hard_min_weight', type=float, default=0.05,
                    help='HighRes_CoT: minimum weight for hard samples (default: 0.05)')
parser.add_argument('--tppr_hmil_topk', type=int, default=2,
                    help='HighRes_CoT: top-k prototypes for HMIL aggregation (default: 2)')
parser.add_argument('--tppr_hmil_use_5x', type=int, default=0,
                    help='HighRes_CoT: include 5x in HMIL loss (0=off, 1=on, default: 0)')
parser.add_argument('--tppr_hmil_uncertainty_threshold', type=float, default=0.4,
                    help='HighRes_CoT: uncertainty threshold for selective HMIL hard weight (default: 0.4)')
parser.add_argument('--tppr_hmil_uncertainty_width', type=float, default=0.3,
                    help='HighRes_CoT: width of sigmoid window for HMIL hard weight (default: 0.3)')
parser.add_argument('--tppr_hmil_group_dropout', type=float, default=0.25,
                    help='HighRes_CoT: dropout probability per semantic group during training (default: 0.25)')

### EviMIL debug options
parser.add_argument('--use_evimil_debug', type=int, default=0,
                    help='EviMIL: enable quadrant evidence scoring debug (0=off, 1=on, default: 0)')
parser.add_argument('--evimil_evidence_threshold', type=float, default=0.15,
                    help='EviMIL: similarity threshold to count as evidence (default: 0.15)')
parser.add_argument('--evimil_ambiguity_threshold', type=float, default=0.05,
                    help='EviMIL: margin below which is marked ambiguous (default: 0.05)')
parser.add_argument('--use_evimil_sparse_debug', type=int, default=0,
                    help='EviMIL: enable sparse selection debug (0=off, 1=on, default: 0)')
parser.add_argument('--evimil_sparse_keep_ambiguous', type=float, default=0.0,
                    help='EviMIL: keep ratio for ambiguous prototypes in sparse selection (0.0=drop, 1.0=keep all, 0.0-1.0=partial, default: 0.0)')
parser.add_argument('--evimil_sparse_min_keep', type=int, default=1,
                    help='EviMIL: minimum prototypes to keep per scale (default: 1)')
parser.add_argument('--evimil_sparse_topk_ratio', type=float, default=0.5,
                    help='EviMIL: ratio of top prototypes to keep (default: 0.5)')
parser.add_argument('--use_evimil_sparse_aggregation', type=int, default=0,
                    help='EviMIL: enable sparse aggregation (0=off, 1=on, default: 0)')
parser.add_argument('--evimil_sparse_alpha', type=float, default=0.3,
                    help='EviMIL: weight for sparse logits in final blend (default: 0.3)')
parser.add_argument('--evimil_enable_eval_sparse_aggregation', type=int, default=0,
                    help='EviMIL: enable sparse aggregation during val/test inference replay '
                         'without changing TPPR-v2 residual logic (default: 0)')
parser.add_argument('--use_evimil_morphology_typing', type=int, default=0,
                    help='EviMIL: morphology-aware evidence typing v1 (0=off, 1=on, default: 0)')
parser.add_argument('--evimil_morph_keep_ambiguous', type=int, default=1,
                    help='EviMIL: keep ambiguous evidence in sparse selection (default: 1)')
parser.add_argument('--evimil_morph_conflict_to_ambiguous', type=int, default=1,
                    help='EviMIL: mark HMIL-conflicting evidence as ambiguous (default: 1)')
parser.add_argument('--evimil_morph_conflict_margin', type=float, default=0.05,
                    help='EviMIL: HMIL conflict margin threshold (default: 0.05)')
parser.add_argument('--evimil_morph_non_diagnostic_groups', type=str, default='vesicular_nuclei',
                    help='EviMIL: non-diagnostic groups that should not count as diagnostic evidence (default: vesicular_nuclei)')
parser.add_argument('--evimil_morph_debug', type=int, default=1,
                    help='EviMIL: enable morphology typing debug output (default: 1)')

### EviMIL sparse gate
parser.add_argument('--evimil_use_ratio_cap', type=int, default=0,
                    help='EviMIL: enable ratio cap gate (Version A, 0=off, 1=on, default: 0)')
parser.add_argument('--evimil_ratio_cap_tau', type=float, default=8.0,
                    help='EviMIL: tau_ratio for ratio cap gate (default: 8.0)')
parser.add_argument('--evimil_use_delta_cap', type=int, default=0,
                    help='EviMIL: enable delta cap gate (Version B, 0=off, 1=on, default: 0)')
parser.add_argument('--evimil_delta_cap', type=float, default=0.08,
                    help='EviMIL: delta_cap value for delta cap gate (default: 0.08)')
parser.add_argument('--evimil_use_proto_missing_gate', type=int, default=0,
                    help='EviMIL: enable proto5x missing gate (Version C, 0=off, 1=on, default: 0)')
parser.add_argument('--evimil_proto_missing_scale', type=float, default=0.5,
                    help='EviMIL: scale factor when proto5x missing (default: 0.5)')
parser.add_argument('--evimil_use_uncertainty_gate', type=int, default=0,
                    help='EviMIL: enable uncertainty gate (Version D, 0=off, 1=on, default: 0)')

### Debug logging options
parser.add_argument('--debug_log_enable', type=int, default=1,
                    help='Enable debug logging (1=on, 0=off, default: 1)')
parser.add_argument('--debug_log_interval', type=int, default=20,
                    help='Log detailed batch info every N batches (default: 20)')
parser.add_argument('--debug_log_max_slides_per_epoch', type=int, default=20,
                    help='Max detailed slide logs per epoch (default: 20)')
parser.add_argument('--debug_max_train_batches', type=int, default=0,
                    help='Debug: limit train batches per epoch (0=unlimited, default: 0)')
parser.add_argument('--debug_max_val_batches', type=int, default=0,
                    help='Debug: limit val batches per epoch (0=unlimited, default: 0)')
parser.add_argument('--debug_save_logits', type=int, default=1,
                    help='Save logits/prob stats in debug logs (1=yes, 0=no, default: 1)')
parser.add_argument('--debug_save_repr_stats', type=int, default=1,
                    help='Save representation norm/stats in debug logs (1=yes, 0=no, default: 1)')

### my defined options
parser.add_argument('--cluster_loss', action='store_true', default=False)

### MambaMIL options
parser.add_argument('--mamba_layer', type=int, default=2, help='Number of Mamba/SSM layers (default: 2)')
parser.add_argument('--mamba_rate', type=int, default=5, help='Mamba rate parameter (default: 5)')
parser.add_argument('--mamba_type', type=str, default='SRMamba', choices=['Mamba', 'BiMamba', 'SRMamba'],
                    help='Mamba variant (default: SRMamba)')

### 阶段1：多视野参数
parser.add_argument('--multi_zoom_map_path', type=str, default=None,
                    help='path to pre-generated multi_zoom_map.pkl for stage1')
parser.add_argument('--use_zoom_level', type=str, default='small', choices=['small', 'medium', 'large'],
                    help='which zoom level to use in stage1 (default: small)')

args = parser.parse_args()
if args.model_type == 'MambaMIL':
    if args.task not in ('BRACS_conch',):
        raise SystemExit(f'MambaMIL 必须与 --task BRACS_conch 一起使用。')
    args.mode = 'multi_res'
    print(f'[MambaMIL] mode 已强制设置为 multi_res')

if args.model_type == 'CoT':
    if args.mode != 'transformer':
        raise SystemExit('CoT 必须与 --mode transformer 一起使用。')
    if not args.text_prompt_feature_path:
        raise SystemExit('CoT 需要 --text_prompt_feature_path。LUAD/LUSC 可运行: python scripts/prepare_tcga_lung_cot_assets.py ...')
elif args.model_type in ('HighRes_CoT', 'ABMIL_TEXT', 'D2_ABMIL_TEXT', 'ThreeBranchABMIL_TEXT', 'E1_CSAG', 'E2_SOFT_GATE', 'E3_AUX_LOSS', 'E4_PMIL', 'E5_PMILv2', 'E6', 'E7', 'E8', 'E9', 'E10', 'E11', 'E12', 'E13', 'E14', 'E13_ABMIL'):
    if args.task not in ('task_tcga_lung_multi_res', 'task_bracs_multires_7class', 'task_bracs_multires_3class'):
        raise SystemExit(f'{args.model_type} 必须与 --task task_tcga_lung_multi_res / task_bracs_multires_7class / task_bracs_multires_3class 一起使用。')
    if args.model_type == 'ThreeBranchABMIL_TEXT':
        required_text_paths = (args.text_prompt_5x_path, args.text_prompt_10x_path, args.text_prompt_20x_path)
        if not all(required_text_paths):
            raise SystemExit('ThreeBranchABMIL_TEXT requires --text_prompt_5x_path, --text_prompt_10x_path, and --text_prompt_20x_path.')
    elif not args.text_prompt_feature_path:
        if args.model_type == 'E10':
            # E10 默认: per-scale 文本 (21 prompt = 7 类 × 3 倍率)
            args.text_prompt_feature_path = None
        elif args.model_type == 'E11':
            # E11 默认: 统一文本 (7 prompt, 原始 E10 配置)
            args.text_prompt_feature_path = None
        elif args.model_type == 'E12':
            # E12 默认: 统一文本 (7 prompt, E11 减 cluster_ce)
            args.text_prompt_feature_path = None
        elif args.model_type == 'E13':
            # E13 默认: 统一文本 (7 prompt, E12 + quality bias + ortho + entropy + class weights)
            args.text_prompt_feature_path = None
        elif args.model_type == 'E14':
            # E14 默认: 统一文本 (E13_fixed + TaskRes + 跨倍率门控 + 类别感知聚合 + 背景对比)
            args.text_prompt_feature_path = None
        elif args.model_type == 'E13_ABMIL':
            # E13_ABMIL 默认: 统一文本 (E13 + ABMIL gated attention 取代 K-cluster)
            args.text_prompt_feature_path = None
        else:
            raise SystemExit(f'{args.model_type} 需要 --text_prompt_feature_path。')
    args.mode = 'multi_res'
    # 文本格式检测：支持 v3 / legacy 所有格式 (ThreeBranchABMIL_TEXT 使用 per-scale 路径，跳过此检测)
    if args.model_type != 'ThreeBranchABMIL_TEXT':
        if getattr(args, 'multires_preset', None) == '5_10_20' and args.text_prompt_feature_path and os.path.isfile(args.text_prompt_feature_path):
            _tp_blob = torch.load(args.text_prompt_feature_path, map_location='cpu')
            _top_keys = list(_tp_blob.keys()) if isinstance(_tp_blob, dict) else []
            _pass = False
            _err_detail = None

            if not isinstance(_tp_blob, dict):
                pass
            elif '5x' in _tp_blob or '10x' in _tp_blob:
                _pass = True
            else:
                _mag_keys_required = {'5x', '10x', '20x'}
                for _field in ('prototype', 'legacy_prototype', 'class_prototype', 'raw_legacy', 'semantic_prototype'):
                    if _field in _tp_blob and isinstance(_tp_blob[_field], dict):
                        _inner_keys = set(_tp_blob[_field].keys())
                        if _mag_keys_required & _inner_keys:
                            _pass = True
                            break
                        _err_detail = f'{_field} 内 keys: {list(_tp_blob[_field].keys())}'
                if not _pass:
                    raise SystemExit(
                        f'HighRes_CoT + multires_preset=5_10_20 时，文本特征文件格式不兼容。\n'
                        f'  当前文件顶层 keys: {_top_keys}\n'
                        f'  {_err_detail or "未找到 5x/10x/20x 键"}\n'
                        f'  支持格式：顶层旧格式 / prototype / legacy_prototype / class_prototype / raw_legacy / semantic_prototype\n'
                        f'  当前文件: {args.text_prompt_feature_path}'
                    )
if not os.path.isabs(args.map_5x_10x_dir):
    args.map_5x_10x_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), args.map_5x_10x_dir)
device=torch.device("cuda" if torch.cuda.is_available() else "cpu")

def seed_torch(seed=7):
    import random
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed) # if you are using multi-GPU.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

seed_torch(args.seed)


def _split_indices_available(split_dir):
    """Indices i for which splits_i.csv exists under split_dir (may be a subset of 0..k-1)."""
    out = []
    for p in glob.glob(os.path.join(split_dir, 'splits_*.csv')):
        m = re.search(r'splits_(\d+)\.csv$', os.path.basename(p))
        if m:
            out.append(int(m.group(1)))
    return sorted(set(out))


encoding_size = 1024
settings = {'num_splits': args.k,
            'k_start': args.k_start,
            'k_end': args.k_end,
            'task': args.task,
            'max_epochs': args.max_epochs,
            'results_dir': args.results_dir,
            'lr': args.lr,
            'experiment': args.exp_code,
            'reg': args.reg,
            'label_frac': args.label_frac,
            'bag_loss': args.bag_loss,
            'seed': args.seed,
            'model_type': args.model_type,
            'mode': args.mode,
            'model_size': args.model_size,
            "use_drop_out": args.drop_out,
            'weighted_sample': args.weighted_sample,
            'opt': args.opt,
            'use_zoom_level': args.use_zoom_level,
            'csv_path': getattr(args, 'csv_path', None),
            'multires_preset': getattr(args, 'multires_preset', None),
            'feat_dim': getattr(args, 'feat_dim', 512),
            'text_feat_dim': getattr(args, 'text_feat_dim', 512)}

if args.model_type in ['clam_sb', 'clam_mb']:
    settings.update({'bag_weight': args.bag_weight,
                     'inst_loss': args.inst_loss,
                     'B': args.B})

print('\nLoad Dataset')

if args.task == 'task_1_tumor_vs_normal':
    args.n_classes=2
    dataset = Generic_MIL_Dataset(csv_path = 'dataset_csv/tumor_vs_normal_dummy_clean.csv',
                                  mode = args.mode,
                                  data_dir= os.path.join(args.data_root_dir, 'tumor_vs_normal_resnet_features'),
                                  shuffle = False,
                                  seed = args.seed,
                                  print_info = True,
                                  label_dict = {'normal_tissue':0, 'tumor_tissue':1},
                                  patient_strat=False,
                                  ignore=[],
                                  multi_zoom_map_path=args.multi_zoom_map_path,
                                  use_zoom_level=args.use_zoom_level)

elif args.task == 'task_subtyping':
    args.n_classes=3
    dataset = Generic_MIL_Dataset(csv_path = 'dataset_csv/TCGA_RCC_subtyping.csv',
                                  mode = args.mode,
                                  data_dir_s = os.path.join(args.data_root_dir, args.data_folder_s),
                                  data_dir_l = os.path.join(args.data_root_dir, args.data_folder_l),
                                  data_dir_xl = os.path.join(args.data_root_dir, args.data_folder_xl) if args.data_folder_xl else None,
                                  shuffle = False,
                                  print_info = True,
                                  label_dict = {'CCRCC':0, 'PRCC':1, 'CRCC':2},
                                  patient_strat= False,
                                  ignore=[],
                                  multi_zoom_map_path=args.multi_zoom_map_path,
                                  use_zoom_level=args.use_zoom_level)
elif args.task == 'task_tcga_lung_multi_res':
    args.n_classes=2
    lung_csv = args.csv_path or 'dataset_csv/TCGA_Lung_TCGA_DATA_full.csv'
    if args.multires_preset == '5_10_20':
        data_dirs = {
            '5x': os.path.join(args.data_root_dir, 'pt_files_5x'),
            '10x': os.path.join(args.data_root_dir, 'pt_files_10x'),
            '20x': os.path.join(args.data_root_dir, 'pt_files_20x'),
        }
    else:
        data_dirs = {
            '10x': os.path.join(args.data_root_dir, 'pt_files_10x'),
            '20x': os.path.join(args.data_root_dir, 'pt_files_20x'),
            '40x': os.path.join(args.data_root_dir, 'pt_files_40x'),
        }
    dataset = MultiResolutionDataset(
        csv_path=lung_csv,
        data_dirs=data_dirs,
        map_dir=os.path.join(args.data_root_dir, 'multi_zoom_map'),
        label_dict={'LUAD': 0, 'LUSC': 1},
        multires_preset=args.multires_preset,
    )

elif args.task == 'task_subtyping_tfah_subtyping':
    args.n_classes=3
    dataset = Generic_MIL_Dataset(csv_path = 'dataset_csv/TFAH_RCC_subtyping.csv',
                                  mode = args.mode,
                                  data_dir_s = os.path.join(args.data_root_dir, args.data_folder_s),
                                  data_dir_l = os.path.join(args.data_root_dir, args.data_folder_l),
                                  data_dir_xl = os.path.join(args.data_root_dir, args.data_folder_xl) if args.data_folder_xl else None,
                                  shuffle = False,
                                  print_info = True,
                                  label_dict = {'CCRCC':0, 'PRCC':1, 'CRCC':2},
                                  patient_strat= False,
                                  ignore=[],
                                  multi_zoom_map_path=args.multi_zoom_map_path,
                                  use_zoom_level=args.use_zoom_level)
elif args.task == 'task_tcga_lung_subtyping':
    args.n_classes=2
    dataset = Generic_MIL_Dataset(csv_path = 'dataset_csv/TCGA_Lung_subtyping.csv',
                                  mode = args.mode,
                                  data_dir_s = os.path.join(args.data_root_dir, args.data_folder_s),
                                  data_dir_l = os.path.join(args.data_root_dir, args.data_folder_l),
                                  data_dir_xl = os.path.join(args.data_root_dir, args.data_folder_xl) if args.data_folder_xl else None,
                                  shuffle = False,
                                  print_info = True,
                                  label_dict = {'LUAD':0, 'LUSC':1},
                                  patient_strat= False,
                                  ignore=[],
                                  multi_zoom_map_path=args.multi_zoom_map_path,
                                  use_zoom_level=args.use_zoom_level)

elif args.task == 'task_tcga_camelyon16':
    args.n_classes=2
    dataset = Generic_MIL_Dataset(csv_path = 'dataset_csv/Camelyon16_subtyping.csv',
                                  mode = args.mode,
                                  data_dir_s = os.path.join(args.data_root_dir, args.data_folder_s),
                                  data_dir_l = os.path.join(args.data_root_dir, args.data_folder_l),
                                  data_dir_xl = os.path.join(args.data_root_dir, args.data_folder_xl) if args.data_folder_xl else None,
                                  shuffle = False,
                                  print_info = True,
                                  label_dict = {'cancer':0, 'normal':1},
                                  patient_strat= False,
                                  ignore=[],
                                  multi_zoom_map_path=args.multi_zoom_map_path,
                                  use_zoom_level=args.use_zoom_level)
elif args.task == 'task_subtyping_brca':
    args.n_classes=2
    dataset = Generic_MIL_Dataset(csv_path = 'dataset_csv/TCGA_BRCA_subtyping.csv',
                                  mode = args.mode,
                                  data_dir_s = os.path.join(args.data_root_dir, args.data_folder_s),
                                  data_dir_l = os.path.join(args.data_root_dir, args.data_folder_l),
                                  data_dir_xl = os.path.join(args.data_root_dir, args.data_folder_xl) if args.data_folder_xl else None,
                                  shuffle = False,
                                  print_info = True,
                                  label_dict = {'BRDC':0, 'BRLC':1},
                                  patient_strat= False,
                                  ignore=[],
                                  multi_zoom_map_path=args.multi_zoom_map_path,
                                  use_zoom_level=args.use_zoom_level)

elif args.task == 'task_BRIGHT_cls3':
    args.n_classes=3
    dataset = Generic_MIL_Dataset(csv_path = 'dataset_csv/BRIGHT_subtyping_three.csv',
                                  mode = args.mode,
                                  data_dir_s = os.path.join(args.data_root_dir, args.data_folder_s),
                                  data_dir_l = os.path.join(args.data_root_dir, args.data_folder_l),
                                  data_dir_xl = os.path.join(args.data_root_dir, args.data_folder_xl) if args.data_folder_xl else None,
                                  shuffle = False,
                                  print_info = True,
                                  label_dict = {'Non-cancerous':0, 'Cancerous':1, 'Pre-cancerous':2},
                                  patient_strat= False,
                                  ignore=[],
                                  multi_zoom_map_path=args.multi_zoom_map_path,
                                  use_zoom_level=args.use_zoom_level)


elif args.task == 'task_BRIGHT_cls6':
    args.n_classes=6
    dataset = Generic_MIL_Dataset(csv_path = 'dataset_csv/BRIGHT_subtyping_six.csv',
                                  mode = args.mode,
                                  data_dir_s = os.path.join(args.data_root_dir, args.data_folder_s),
                                  data_dir_l = os.path.join(args.data_root_dir, args.data_folder_l),
                                  data_dir_xl = os.path.join(args.data_root_dir, args.data_folder_xl) if args.data_folder_xl else None,
                                  shuffle = False,
                                  print_info = True,
                                  label_dict = {'PB':0, 'UDH':1, 'FEA':2, 'ADH':3, 'DCIS':4, 'IC':5},
                                  patient_strat= False,
                                  ignore=[],
                                  multi_zoom_map_path=args.multi_zoom_map_path,
                                  use_zoom_level=args.use_zoom_level)

elif args.task == 'task_bracs_multires_7class':
    # BRACS 7-class: Normal(N) + 6 precancerous/cancerous lesions
    # B-line EviMIL: 5x/10x/20x triple-scale + multi_zoom_map, multires_preset='5_10_20'
    args.n_classes = 7
    bracs_csv = args.csv_path  # Split CSV supplied via --csv_path.
    data_dirs = {
        '5x': os.path.join(args.data_root_dir, 'pt_files_5x'),
        '10x': os.path.join(args.data_root_dir, 'pt_files_10x'),
        '20x': os.path.join(args.data_root_dir, 'pt_files_20x'),
    }
    dataset = MultiResolutionDataset(
        csv_path=bracs_csv,
        data_dirs=data_dirs,
        map_dir=os.path.join(args.data_root_dir, 'multi_zoom_map'),
        label_dict={
            'Type_N': 0,
            'Type_PB': 1,
            'Type_UDH': 2,
            'Type_FEA': 3,
            'Type_ADH': 4,
            'Type_DCIS': 5,
            'Type_IC': 6,
        },
        label_col='type',
        multires_preset='5_10_20',
    )

elif args.task == 'task_bracs_multires_3class':
    # BRACS 3-class: Benign / Atypical / Malignant
    # label 来源: label_3class (0=Benign, 1=Atypical, 2=Malignant)
    args.n_classes = 3
    args.class_names = ['Benign', 'Atypical', 'Malignant']
    bracs_csv = args.csv_path
    data_dirs = {
        '5x': os.path.join(args.data_root_dir, 'pt_files_5x'),
        '10x': os.path.join(args.data_root_dir, 'pt_files_10x'),
        '20x': os.path.join(args.data_root_dir, 'pt_files_20x'),
    }
    dataset = MultiResolutionDataset(
        csv_path=bracs_csv,
        data_dirs=data_dirs,
        map_dir=os.path.join(args.data_root_dir, 'multi_zoom_map'),
        label_dict={0: 0, 1: 1, 2: 2},
        label_col='label_3class',
        multires_preset='5_10_20',
    )

elif args.task == 'BRACS_conch':
    # BRACS 7-class: MambaMIL (single-scale 20x / multi-res loading, only uses x_20)
    # 标签映射: PB=0, IC=1, DCIS=2, N=3, ADH=4, FEA=5, UDH=6
    args.n_classes = 7
    conch_csv = args.csv_path or 'dataset_csv/BRACS_conch.csv'
    data_dirs = {
        '5x': os.path.join(args.data_root_dir, 'pt_files_5x'),
        '10x': os.path.join(args.data_root_dir, 'pt_files_10x'),
        '20x': os.path.join(args.data_root_dir, 'pt_files_20x'),
    }
    dataset = MultiResolutionDataset(
        csv_path=conch_csv,
        data_dirs=data_dirs,
        map_dir=os.path.join(args.data_root_dir, 'multi_zoom_map'),
        label_dict={'PB': 0, 'IC': 1, 'DCIS': 2, 'N': 3, 'ADH': 4, 'FEA': 5, 'UDH': 6},
        label_col='label',
        multires_preset='5_10_20',
    )

else:
    raise NotImplementedError

# create results directory if necessary
if not os.path.exists(args.results_dir):
    os.makedirs(args.results_dir)

args.results_dir = os.path.join(args.results_dir, str(args.exp_code) + '_s{}'.format(args.seed))
if not os.path.exists(args.results_dir):
    os.makedirs(args.results_dir)

if args.split_dir is None:
    args.split_dir = os.path.join('splits', args.task+'_{}'.format(int(args.label_frac*100)))
elif os.path.isabs(args.split_dir):
    pass  # Absolute split paths are accepted.
else:
    args.split_dir = os.path.join('splits', args.split_dir)

print('split_dir: ', args.split_dir)
assert os.path.isdir(args.split_dir)

settings.update({'split_dir': args.split_dir})


with open(args.results_dir + '/experiment_{}.txt'.format(args.exp_code), 'w') as f:
    print(settings, file=f)
f.close()

print("################# Settings ###################")
for key, val in settings.items():
    print("{}:  {}".format(key, val))


def main(args):
    if args.k_start == -1:
        start = 0
    else:
        start = args.k_start
    if args.k_end == -1:
        end = args.k
    else:
        end = args.k_end

    requested = list(range(start, end))
    have = _split_indices_available(args.split_dir)
    if not have:
        raise SystemExit(
            'No splits_*.csv found in split_dir: {}\n'
            'Expected files like splits_0.csv, splits_1.csv, ...'.format(args.split_dir)
        )
    folds_list = [i for i in requested if i in have]
    missing = [i for i in requested if i not in have]
    if missing:
        print(
            '[split_dir] WARNING: no CSV for fold(s) {} — only running folds present on disk: {} '
            '(found: {}). Use --k / --k_end to match prepared splits, or add splits_*.csv files.'.format(
                missing, folds_list, have
            )
        )
    if not folds_list:
        raise SystemExit(
            'Requested fold range [{}, {}) has no matching splits_*.csv in {}. '
            'Available indices: {}'.format(start, end, args.split_dir, have)
        )

    all_test_auc = []
    all_val_auc = []
    all_test_acc = []
    all_val_acc = []
    all_cls0_acc = []
    all_cls1_acc = []
    all_cls2_acc = []
    all_test_f1 = []
    all_test_patch_acc = []
    all_test_patch_f1 = []
    folds = np.array(folds_list, dtype=int)
    for i in folds:
        seed_torch(args.seed)
        train_dataset, val_dataset, test_dataset = dataset.return_splits(from_id=False,
                                                                         csv_path='{}/splits_{}.csv'.format(args.split_dir, i))  # 利用生成的dataset划分，训练，测试和验证集。

        datasets = (train_dataset, val_dataset, test_dataset)
        results, test_auc, val_auc, test_acc, val_acc, each_class_acc, test_f1, test_patch_acc, test_patch_f1, A = train(datasets, i, args)
        all_test_auc.append(test_auc)
        all_val_auc.append(val_auc)
        all_test_f1.append(test_f1)
        all_test_acc.append(test_acc)
        all_val_acc.append(val_acc)
        all_test_patch_acc.append(test_patch_acc)
        all_test_patch_f1.append(test_patch_f1)
        # all_cls0_acc.append(each_class_acc[0])
        # all_cls1_acc.append(each_class_acc[1])
        # all_cls2_acc.append(each_class_acc[2])
        # write results to pkl
        filename = os.path.join(args.results_dir, 'split_{}_results.pkl'.format(i))
        save_pkl(filename, results)

        # torch.save(A, args.results_dir+'/'+'attention_'+str(i)+'.pt')


    final_df = pd.DataFrame({'folds': folds, 'test_auc': all_test_auc, 'test_acc': all_test_acc, 'test_f1': all_test_f1, 'test_patch_acc': all_test_patch_acc, 'test_patch_f1': all_test_patch_f1})
    result_df = pd.DataFrame({'metric': ['mean', 'var'],
                              'test_auc': [np.mean(all_test_auc), np.std(all_test_auc)],
                              'test_f1': [np.mean(all_test_f1), np.std(all_test_f1)],
                              'test_acc': [np.mean(all_test_acc), np.std(all_test_acc)],
                              'test_patch_f1': [np.mean(all_test_patch_f1), np.std(all_test_patch_f1)],
                              'test_patch_acc': [np.mean(all_test_patch_acc), np.std(all_test_patch_acc)]
                              # 'test_acc_0': [np.mean(all_cls0_acc), np.std(all_cls0_acc)],
                              # 'test_acc_1': [np.mean(all_cls1_acc), np.std(all_cls1_acc)],
                              # 'test_acc_2': [np.mean(all_cls2_acc), np.std(all_cls2_acc)]
                              })

    if len(folds) != args.k:
        save_name = 'summary_partial_{}_{}.csv'.format(folds[0], folds[-1])
        result_name = 'result_partial_{}_{}.csv'.format(folds[0], folds[-1])
    else:
        save_name = 'summary.csv'
        result_name = 'result.csv'

    result_df.to_csv(os.path.join(args.results_dir, result_name), index=False)
    final_df.to_csv(os.path.join(args.results_dir, save_name))

    # ── N折汇总（所有模型类型，ccD 格式）──────────────────────────────
    if len(all_test_auc) > 0:
        # 尝试从 best_checkpoint paper_metrics JSON 读取更详细指标
        pm_metrics = {'acc': [], 'bal_acc': [], 'f1_macro': [], 'f1_weighted': [], 'auc': []}
        use_pm = False
        for i in folds:
            pm_path = os.path.join(args.results_dir, 'test_best_paper_metrics_s{}.json'.format(i))
            try:
                with open(pm_path) as f:
                    pm = json.load(f)
                pm_metrics['acc'].append(float(pm['accuracy']))
                pm_metrics['bal_acc'].append(float(pm.get('balanced_accuracy', np.nan)))
                pm_metrics['f1_macro'].append(float(pm['f1_macro']))
                pm_metrics['f1_weighted'].append(float(pm.get('f1_weighted', np.nan)))
                pm_metrics['auc'].append(float(pm['auc']))
                use_pm = True
            except Exception:
                use_pm = False
                break

        if use_pm:
            metrics = pm_metrics
            keys = ['acc', 'bal_acc', 'f1_macro', 'f1_weighted', 'auc']
            labels_map = {'acc': 'acc', 'bal_acc': 'bal_acc', 'f1_macro': 'f1_macro',
                          'f1_weighted': 'f1_weighted', 'auc': 'auc_macro'}
        else:
            metrics = {'acc': all_test_acc, 'f1_macro': all_test_f1, 'auc': all_test_auc}
            keys = ['acc', 'f1_macro', 'auc']
            labels_map = {'acc': 'acc', 'f1_macro': 'f1_macro', 'auc': 'auc_macro'}

        now = datetime.now().strftime('%H:%M:%S')
        print('\n{} | {}'.format(now, '=' * 70))
        print('{} | {}折汇总'.format(now, len(folds)))
        print('{} | {}'.format(now, '=' * 70))
        for k in keys:
            vals = metrics[k]
            label = labels_map.get(k, k)
            print('{} |   {:12s}: {:.4f} ± {:.4f}  ({})'.format(
                now, label, np.mean(vals), np.std(vals),
                ', '.join('{:.4f}'.format(v) for v in vals)))
        print('{} | '.format(now))
        print('{} | 结果已保存到 {}'.format(now, args.results_dir))


if __name__ == "__main__":
    results = main(args)
    print("finished!")
    print("end script")



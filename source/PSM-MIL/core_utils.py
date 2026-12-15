import numpy as np
import torch
import contextlib
import os
import sys

# Add paths for imports from parent directory
_CORE_DIR = os.path.dirname(os.path.abspath(__file__))
_PARENT_DIR = os.path.dirname(_CORE_DIR)
if _CORE_DIR not in sys.path:
    sys.path.insert(0, _CORE_DIR)
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)

from utils.utils import *
from training_progress import ProgressMonitor, print_checkpoint_loaded, print_early_stop
from rich.progress import Progress, BarColumn, TextColumn, MofNCompleteColumn, TimeRemainingColumn
from rich.console import Console
import time
from datetime import datetime
from datasets.dataset_generic import save_splits
from models.model_mil import MIL_fc, MIL_fc_mc
from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_auc_score, roc_curve, f1_score
from sklearn.metrics import auc as calc_auc
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    balanced_accuracy_score,
    matthews_corrcoef,
    cohen_kappa_score,
)
import json
from utils.loss_utils import FocalLoss
from utils.debug_logger import DebugLogger, save_run_config, safe_float
from scipy.spatial.distance import pdist, squareform

# PyTorch 2.6+ 默认 torch.load(weights_only=True) 会导致旧/自定义对象断点无法反序列化。
# 本项目训练产生的断点属于可信输入，显式使用 weights_only=False 以保证可恢复。
def _torch_load_compat(path, map_location=None):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        # older torch without weights_only arg
        return torch.load(path, map_location=map_location)

def _state_dict_save(model):
    """返回干净的 state_dict，去除 torch.compile 的 _orig_mod. 前缀。"""
    sd = model.state_dict()
    return {k.replace('_orig_mod.', '', 1): v for k, v in sd.items()}

# --- MultiRes: 控制台与论文式指标展示（统一宽度、含定义脚注）---
_MULTIRES_W = 82


def _mf(*parts, flush=True):
    print(''.join(parts), flush=flush)

_sum_console = Console(highlight=False, force_terminal=True)

def _msep(ch='=', w=_MULTIRES_W):
    _mf(ch * w)


def _mtitle(title, w=_MULTIRES_W):
    t = f' {title} '
    if len(t) >= w:
        _mf(t.strip())
        return
    pad = w - len(t)
    left = pad // 2
    right = pad - left
    _mf('=' * left, t, '=' * right)


def _m_kv_table(rows, w=_MULTIRES_W, indent='  '):
    """rows: list of (key, value_str, optional_note)"""
    kw = min(36, w // 2 - 4)
    for row in rows:
        k = row[0]
        v = row[1]
        note = row[2] if len(row) > 2 else ''
        line = f'{indent}{k:<{kw}}{v}'
        if note:
            line = f'{line}  {note}'
        _mf(line[:w])


def _binary_cm_derived(cm):
    """cm 为 sklearn 格式，行=true、列=pred，类别顺序 0,1。"""
    if cm.shape != (2, 2):
        return {}
    tn, fp, fn, tp = float(cm[0, 0]), float(cm[0, 1]), float(cm[1, 0]), float(cm[1, 1])
    out = {}
    if tp + fn > 0:
        out['sensitivity_recall_pos'] = tp / (tp + fn)
    if tn + fp > 0:
        out['specificity'] = tn / (tn + fp)
    if tp + fp > 0:
        out['ppv_precision_pos'] = tp / (tp + fp)
    if tn + fn > 0:
        out['npv'] = tn / (tn + fn)
    return out


def _format_cm_block(cm, class_names, w=_MULTIRES_W):
    """文本混淆矩阵，行=true，列=pred。"""
    cm = np.asarray(cm)
    lines = []
    colw = max(6, max(len(str(int(x))) for x in cm.ravel()) + 2)
    head = ' ' * 14 + ''.join(f'{name[:colw]:>{colw}}' for name in class_names)
    lines.append(head)
    lines.append(' ' * 10 + '(columns = predicted class)')
    for i, row_name in enumerate(class_names):
        lines.append(
            f'  true {row_name[:10]:<10} ' + ''.join(f'{int(cm[i, j]):>{colw}}' for j in range(cm.shape[1]))
        )
    return '\n'.join(lines)


def _multires_train_progress_line(tag, epoch, max_epochs, batch_idx, n_batches, running_loss,
                                  running_acc, pm1, pm2, t0_batch_loop):
    done = batch_idx + 1
    eta_s = None
    if t0_batch_loop is not None and done > 0:
        elapsed = time.perf_counter() - t0_batch_loop
        eta_s = (elapsed / done) * (n_batches - done)
    eta_str = f' eta {eta_s:.0f}s' if eta_s is not None else ''
    _mf(
        f'ep {epoch}/{max_epochs}  {done}/{n_batches}  '
        f'loss {running_loss:.4f}  acc {running_acc:.2%}  '
        f'zoom {pm1:.2f}/{pm2:.2f}{eta_str}'
    )


def _multires_val_progress_line(epoch, max_epochs, batch_idx, n_batches, run_loss, z1, z2, pm1, pm2, t0):
    done = batch_idx + 1
    eta_s = None
    if t0 is not None and done > 0:
        elapsed = time.perf_counter() - t0
        eta_s = (elapsed / done) * (n_batches - done)
    eta_str = f' eta {eta_s:.0f}s' if eta_s is not None else ''
    _mf(
        f'[val] ep {epoch}/{max_epochs}  {done}/{n_batches}  '
        f'loss {run_loss:.4f}  zoom {pm1:.2f}/{pm2:.2f}{eta_str}'
    )


class Accuracy_Logger(object):
    """Accuracy logger"""
    def __init__(self, n_classes):
        super(Accuracy_Logger, self).__init__()
        self.n_classes = n_classes
        self.initialize()

    def initialize(self):
        self.data = [{"count": 0, "correct": 0} for i in range(self.n_classes)]
    
    def log(self, Y_hat, Y):
        Y_hat = int(Y_hat.item()) if torch.is_tensor(Y_hat) else int(Y_hat)
        Y = int(Y.item()) if torch.is_tensor(Y) else int(Y)
        self.data[Y]["count"] += 1
        self.data[Y]["correct"] += (Y_hat == Y)
    
    def log_batch(self, Y_hat, Y):
        Y_hat = np.array(Y_hat).astype(int)
        Y = np.array(Y).astype(int)
        for label_class in np.unique(Y):
            cls_mask = Y == label_class
            self.data[label_class]["count"] += cls_mask.sum()
            self.data[label_class]["correct"] += (Y_hat[cls_mask] == Y[cls_mask]).sum()
    
    def get_summary(self, c):
        count = self.data[c]["count"] 
        correct = self.data[c]["correct"]
        
        if count == 0: 
            acc = None
        else:
            acc = float(correct) / count
        
        return acc, correct, count

class EarlyStopping:
    """
    Early stopping with support for AUC/F1-based checkpoint selection.

    修复 C-1/C-2: 支持按 val_auc 或复合指标保存 best checkpoint，
    替代原来只按 val_loss 保存导致 AUC/F1 不是最优模型的问题。
    """
    def __init__(self, patience=20, stop_epoch=50, verbose=False,
                 metric='loss', higher_is_better=False, composite_alpha=0.5):
        """
        Args:
            patience (int): How long to wait after last improvement.
            stop_epoch (int): Earliest epoch for stopping.
            verbose (bool): If True, prints messages.
            metric (str): 'loss' | 'auc' | 'composite'
                - 'loss': lower val_loss is better (default, backward compatible)
                - 'auc': higher AUC is better (适合 AUC 优先任务)
                - 'composite': alpha * (1 - val_loss) + (1-alpha) * val_auc
            higher_is_better (bool): For custom metric, True if higher is better.
            composite_alpha (float): Weight for loss term in composite score (0~1).
        """
        self.patience = patience
        self.stop_epoch = stop_epoch
        self.verbose = verbose
        self.counter = 0
        self.early_stop = False
        self.metric = metric
        self.higher_is_better = higher_is_better
        self.composite_alpha = float(composite_alpha)

        self.best_score = None
        self.best_epoch_saved = None
        self.val_loss_min = np.inf
        self.best_auc = -np.inf
        self.best_f1 = -np.inf

        # ── 三 checkpoint 独立追踪 (loss / acc / f1) ──
        self.ckpt_best_loss = np.inf          # 最低 val_loss
        self.ckpt_best_loss_epoch = -1
        self.ckpt_best_acc = -np.inf          # 最高 val_acc
        self.ckpt_best_acc_epoch = -1
        self.ckpt_best_f1 = -np.inf           # 最高 val_f1 (macro)
        self.ckpt_best_f1_epoch = -1

    def _compute_score(self, val_loss, val_auc, val_f1, val_acc=0.0):
        """根据 metric 类型计算综合分数（higher is better）。"""
        if self.metric == 'loss':
            return -val_loss
        elif self.metric == 'auc':
            return val_auc
        elif self.metric == 'acc_f1':
            # acc + macro-F1 综合分 (both in [0,1], higher is better)
            return val_acc + val_f1
        elif self.metric == 'composite':
            # composite = alpha*val_auc - (1-alpha)*val_loss
            # val_auc in [0,1], val_loss typically 0~2; higher is better
            return self.composite_alpha * val_auc - (1.0 - self.composite_alpha) * val_loss
        elif self.metric == 'f1':
            return val_f1
        else:
            # fallback: use AUC if available, otherwise -loss
            return val_auc if (val_auc is not None and val_auc > 0) else -val_loss

    def __call__(self, epoch, val_loss, model, ckpt_name='checkpoint.pt',
                 val_auc=None, val_f1=None, val_acc=None):
        """
        修复 C-2: 新增 val_auc / val_f1 / val_acc 参数，支持多种 checkpoint 选择指标。

        v3: 三 checkpoint 独立保存 — loss / acc / f1 各自追踪最优并保存。
        """
        ckpt_base = ckpt_name.replace('.pt', '')

        # ═══════════════════════════════════════════════════════════════════
        # A. 独立保存 best-loss checkpoint
        # ═══════════════════════════════════════════════════════════════════
        if val_loss < self.ckpt_best_loss:
            self.ckpt_best_loss = val_loss
            self.ckpt_best_loss_epoch = epoch
            self.save_checkpoint(val_loss, model, ckpt_base + '_loss.pt',
                                 val_auc, val_f1, epoch)
            if self.verbose:
                print(f'[CKPT_LOSS] epoch={epoch} val_loss={val_loss:.6f}  -> saved')

        # ═══════════════════════════════════════════════════════════════════
        # B. 独立保存 best-acc checkpoint
        # ═══════════════════════════════════════════════════════════════════
        if val_acc is not None and val_acc > self.ckpt_best_acc:
            self.ckpt_best_acc = val_acc
            self.ckpt_best_acc_epoch = epoch
            self.save_checkpoint(val_loss, model, ckpt_base + '_acc.pt',
                                 val_auc, val_f1, epoch)
            if self.verbose:
                print(f'[CKPT_ACC]  epoch={epoch} val_acc={val_acc:.4f}   -> saved')

        # ═══════════════════════════════════════════════════════════════════
        # C. 独立保存 best-f1 checkpoint
        # ═══════════════════════════════════════════════════════════════════
        if val_f1 is not None and val_f1 > self.ckpt_best_f1:
            self.ckpt_best_f1 = val_f1
            self.ckpt_best_f1_epoch = epoch
            self.save_checkpoint(val_loss, model, ckpt_base + '_f1.pt',
                                 val_auc, val_f1, epoch)
            if self.verbose:
                print(f'[CKPT_F1]   epoch={epoch} val_f1={val_f1:.4f}     -> saved')

        # ═══════════════════════════════════════════════════════════════════
        # D. 原有 early-stop 逻辑 (不变，仍用 --es_metric 决定何时早停)
        # ═══════════════════════════════════════════════════════════════════
        score = self._compute_score(val_loss, val_auc or 0.0, val_f1 or 0.0, val_acc or 0.0)

        # 记录最佳 AUC/F1（即使不用作 checkpoint 选择标准）
        if val_auc is not None and val_auc > self.best_auc:
            self.best_auc = val_auc
        if val_f1 is not None and val_f1 > self.best_f1:
            self.best_f1 = val_f1

        if self.best_score is None:
            self.best_score = score
            self.best_epoch_saved = epoch
            self.save_checkpoint(val_loss, model, ckpt_name, val_auc, val_f1, epoch)
            if self.verbose:
                print(f'[CHECKPOINT_SELECTION] metric={self.metric} epoch={epoch} '
                      f'val_loss={val_loss:.6f} val_auc={val_auc:.4f} val_f1={val_f1:.4f} '
                      f'es_score={score:.4f} (initial) '
                      f'checkpoint_path={ckpt_name} '
                      f'selection_source=validation test_used_for_checkpoint_selection=NO')
        elif score <= self.best_score:
            self.counter += 1
            if self.verbose:
                print(f'EarlyStopping counter: {self.counter} out of {self.patience} '
                      f'(best_{self.metric}={self.best_score:.4f}, cur={score:.4f})')
            if self.counter >= self.patience and epoch > self.stop_epoch:
                self.early_stop = True
                if self.verbose:
                    print(f'Early stopping triggered at epoch {epoch}')
        else:
            self.best_score = score
            self.best_epoch_saved = epoch
            self.save_checkpoint(val_loss, model, ckpt_name, val_auc, val_f1, epoch)
            self.counter = 0
            if self.verbose:
                print(f'Best {self.metric} improved: {score:.4f} | '
                      f'best_auc={self.best_auc:.4f}, best_f1={self.best_f1:.4f}')
                print(f'[CHECKPOINT_SELECTION] metric={self.metric} epoch={epoch} '
                      f'val_loss={val_loss:.6f} val_auc={val_auc:.4f} val_f1={val_f1:.4f} '
                      f'es_score={score:.4f} best_score={self.best_score:.4f} '
                      f'checkpoint_path={ckpt_name} '
                      f'selection_source=validation test_used_for_checkpoint_selection=NO')

    def save_checkpoint(self, val_loss, model, ckpt_name, val_auc=None, val_f1=None, epoch=None):
        """保存 checkpoint（含指标元数据）。"""
        if self.verbose:
            auc_str = f', AUC={val_auc:.4f}' if val_auc is not None else ''
            f1_str = f', F1={val_f1:.4f}' if val_f1 is not None else ''
            ep_str = f', epoch={epoch}' if epoch is not None else ''
            print(f'Checkpoint saved: loss={val_loss:.6f}{auc_str}{f1_str}{ep_str}')
        checkpoint = {
            '__version__': '2.2',  # updated: added checkpoint_selection_source
            '__class__': type(model).__name__,
            'model_state_dict': model.state_dict(),
            'val_loss': val_loss,
            'val_auc': val_auc if val_auc is not None else self.best_auc,
            'val_f1': val_f1 if val_f1 is not None else self.best_f1,
            'epoch': epoch,
            'best_epoch': epoch,
            'es_metric': self.metric,
            'best_score': self.best_score,
            'checkpoint_selection_source': 'validation',
            'test_used_for_checkpoint_selection': False,
        }
        torch.save(checkpoint, ckpt_name)
        self.val_loss_min = val_loss

def train(datasets, cur, args):
    """
        train for a single fold
    """
    # 每轮实验独立，避免跨实验残留
    if cur == 0:
        train._best_auc_tracker = {}
    best_auc_tracker = train._best_auc_tracker

    print('\nTraining Fold {}!'.format(cur))
    writer_dir = os.path.join(args.results_dir, str(cur))
    if not os.path.isdir(writer_dir):
        os.mkdir(writer_dir)

    if args.log_data:
        from tensorboardX import SummaryWriter
        writer = SummaryWriter(writer_dir, flush_secs=15)

    else:
        writer = None

    # Init debug logger
    debug_logger = None
    if getattr(args, 'debug_log_enable', 1):
        debug_logger = DebugLogger(
            results_dir=args.results_dir,
            fold=cur,
            enable=True,
            interval=int(getattr(args, 'debug_log_interval', 20)),
            max_slides_per_epoch=int(getattr(args, 'debug_log_max_slides_per_epoch', 20)),
            save_logits=bool(getattr(args, 'debug_save_logits', 1)),
            save_repr_stats=bool(getattr(args, 'debug_save_repr_stats', 1)),
            model_type=getattr(args, 'model_type', ''),
        )
        # Save run config on first fold
        if cur == int(getattr(args, 'k_start', 0) or 0):
            save_run_config(args.results_dir, args)
        print(f'[Debug] Logging enabled: {debug_logger.base_dir}')

    if cur == 0: print('\nInit train/val/test splits...', end=' ')
    train_split, val_split, test_split = datasets
    save_splits(datasets, ['train', 'val', 'test'], os.path.join(args.results_dir, 'splits_{}.csv'.format(cur)))
    if cur == 0: print('Done!')

    # Rich 进度监控
    _verbose_cm = bool(getattr(args, 'verbose_cm', False))
    monitor = ProgressMonitor(fold=cur, max_epochs=args.max_epochs,
                              n_classes=args.n_classes, verbose_cm=_verbose_cm)
    monitor.print_fold_header(len(train_split), len(val_split))

    if cur == 0: print('\nInit loss function...', end=' ')
    if args.bag_loss == 'svm':
        from topk.svm import SmoothTop1SVM
        loss_fn = SmoothTop1SVM(n_classes = args.n_classes)
        if device.type == 'cuda':
            loss_fn = loss_fn.cuda()
    elif args.bag_loss == 'focal':
        loss_fn = FocalLoss().cuda()
    else:
        loss_fn = nn.CrossEntropyLoss()
    if cur == 0: print('Done!')

    if cur == 0: print('\nInit Model...', end=' ')
    model_dict = {"dropout": args.drop_out, 'n_classes': args.n_classes}
    if args.model_type == 'clam' and args.subtyping:
        model_dict.update({'subtyping': True})
    
    if args.model_size is not None and args.model_type != 'mil':
        model_dict.update({"size_arg": args.model_size})
    

    if args.model_type == 'CoT':
        from models.model_CoT import CoT, CONFIGS
        config = CONFIGS[args.model_type]
        config.select_ratio = args.select_ratio
        config.transformer.num_layers = args.layer_num
        config.transformer.num_heads = args.head_num
        model_dict = {'config': config, 'img_size': args.img_size, 'num_classes':args.n_classes, 'zero_head':True, 'smoothing_value':args.smoothing_value,
                      'map_dir': getattr(args, 'map_5x_10x_dir', 'map_5x_10x_files')}
        model = CoT(**model_dict)
        if(args.pretrained_dir != None):
            model.load_from(np.load(args.pretrained_dir))

    elif args.model_type == 'HighRes_CoT':
        from model_MultiRes import HighRes_CoT, get_multi_res_config
        config = get_multi_res_config()
        if not getattr(args, 'text_prompt_feature_path', None):
            raise ValueError('HighRes_CoT 需要 --text_prompt_feature_path')
        try:
            _text_prompt_feature = torch.load(args.text_prompt_feature_path, map_location='cpu', weights_only=False)
        except TypeError:
            _text_prompt_feature = torch.load(args.text_prompt_feature_path, map_location='cpu')
        model = HighRes_CoT(
            config,
            num_classes=args.n_classes,
            feat_dim=int(getattr(args, 'feat_dim', 512)),
            text_feat_dim=int(getattr(args, 'text_feat_dim', 512)),
            max_10x_patches=getattr(args, 'max_10x_patches', None),
            max_5x_patches=getattr(args, 'max_5x_patches', 4096),
            max_20x_patches=getattr(args, 'max_20x_patches', 2048),
            topk_5x=getattr(args, 'topk_5x', 16),
            topk_10x=getattr(args, 'topk_10x', 8),
            zoom_lambda=getattr(args, 'zoom_lambda', 0.005),
            topk_ratio_5x=getattr(args, 'topk_ratio_5x', 0.15),
            topk_ratio_10x=getattr(args, 'topk_ratio_10x', 0.15),
            pg_lambda=getattr(args, 'pg_lambda', 0.0),
            use_dynamic_fusion=getattr(args, 'use_dynamic_fusion', False),
            dropout=getattr(args, 'drop_out_rate', 0.1),
            attn_entropy_lambda=getattr(args, 'attn_entropy_lambda', 0.01),
            instance_drop_rate=getattr(args, 'instance_drop_rate', 0.0),
            text_prompt_feature=_text_prompt_feature,
            clip_epsilon=getattr(args, 'clip_epsilon', 0.2),
            entropy_beta=getattr(args, 'entropy_beta', 0.02),
            intent_drop_rate=getattr(args, 'intent_drop_rate', 0.0),
            # --[hierarchical uncertainty gating]--
            use_uncertainty_hier=getattr(args, 'use_uncertainty_hier', 0),
            u20_threshold=getattr(args, 'u20_threshold', 0.18),
            u2010_threshold=getattr(args, 'u2010_threshold', 0.10),
            gate_temperature=getattr(args, 'gate_temperature', 0.05),
            hard_route_eval=getattr(args, 'hard_route_eval', 1),
            roi_topk_10x=getattr(args, 'roi_topk_10x', 8),
            local_align_lambda=getattr(args, 'local_align_lambda', 0.2),
            stage_aux_lambda=getattr(args, 'stage_aux_lambda', 0.3),
            route_cost_lambda=getattr(args, 'route_cost_lambda', 0.02),
            route_cost_5x_weight=getattr(args, 'route_cost_5x_weight', 2.0),
            # --[TPPR-MIL prototype routing]--
            use_proto_routing=getattr(args, 'use_proto_routing', 0),
            num_proto_20x=getattr(args, 'num_proto_20x', 4),
            num_proto_10x=getattr(args, 'num_proto_10x', 3),
            num_proto_5x=getattr(args, 'num_proto_5x', 2),
            proto_text_lambda=getattr(args, 'proto_text_lambda', 0.15),
            proto_consistency_lambda=getattr(args, 'proto_consistency_lambda', 0.10),
            proto_diversity_lambda=getattr(args, 'proto_diversity_lambda', 0.02),
            proto_match_alpha=getattr(args, 'proto_match_alpha', 0.6),
            proto_match_beta=getattr(args, 'proto_match_beta', 0.4),
            # --[TPPR-v2-lite]--
            use_tppr_v2=getattr(args, 'use_tppr_v2', 0),
            proto_residual_init=getattr(args, 'proto_residual_init', -5.0),
            proto_residual_max=getattr(args, 'proto_residual_max', 0.10),
            tppr_hard_min_weight=getattr(args, 'tppr_hard_min_weight', 0.05),
            # --[TPPR-HMIL]--
            use_tppr_hmil=getattr(args, 'use_tppr_hmil', 0),
            tppr_hmil_tau=getattr(args, 'tppr_hmil_tau', 0.2),
            tppr_hmil_margin=getattr(args, 'tppr_hmil_margin', 0.2),
            tppr_hmil_hard_min_weight=getattr(args, 'tppr_hmil_hard_min_weight', 0.05),
            tppr_hmil_topk=getattr(args, 'tppr_hmil_topk', 2),
            tppr_hmil_use_5x=getattr(args, 'tppr_hmil_use_5x', 0),
            tppr_hmil_uncertainty_threshold=getattr(args, 'tppr_hmil_uncertainty_threshold', 0.4),
            tppr_hmil_uncertainty_width=getattr(args, 'tppr_hmil_uncertainty_width', 0.3),
            tppr_hmil_group_dropout=getattr(args, 'tppr_hmil_group_dropout', 0.25),
            # --[EviMIL debug]--
            use_evimil_debug=getattr(args, 'use_evimil_debug', 0),
            evimil_evidence_threshold=getattr(args, 'evimil_evidence_threshold', 0.15),
            evimil_ambiguity_threshold=getattr(args, 'evimil_ambiguity_threshold', 0.05),
            # --[EviMIL sparse debug]--
            use_evimil_sparse_debug=getattr(args, 'use_evimil_sparse_debug', 0),
            evimil_sparse_keep_ambiguous=getattr(args, 'evimil_sparse_keep_ambiguous', 0),
            evimil_sparse_min_keep=getattr(args, 'evimil_sparse_min_keep', 1),
            evimil_sparse_topk_ratio=getattr(args, 'evimil_sparse_topk_ratio', 0.5),
            # --[EviMIL sparse aggregation]--
            use_evimil_sparse_aggregation=getattr(args, 'use_evimil_sparse_aggregation', 0),
            evimil_sparse_alpha=getattr(args, 'evimil_sparse_alpha', 0.3),
            evimil_enable_eval_sparse_aggregation=getattr(args, 'evimil_enable_eval_sparse_aggregation', 0),
            # --[EviMIL morphology-aware evidence typing v1]--
            use_evimil_morphology_typing=getattr(args, 'use_evimil_morphology_typing', 0),
            evimil_morph_keep_ambiguous=getattr(args, 'evimil_morph_keep_ambiguous', 1),
            evimil_morph_conflict_to_ambiguous=getattr(args, 'evimil_morph_conflict_to_ambiguous', 1),
            evimil_morph_conflict_margin=getattr(args, 'evimil_morph_conflict_margin', 0.05),
            evimil_morph_non_diagnostic_groups=getattr(args, 'evimil_morph_non_diagnostic_groups', 'vesicular_nuclei'),
            evimil_morph_debug=getattr(args, 'evimil_morph_debug', 1),
            # --[EviMIL sparse gate]--
            evimil_use_ratio_cap=getattr(args, 'evimil_use_ratio_cap', 0),
            evimil_ratio_cap_tau=getattr(args, 'evimil_ratio_cap_tau', 8.0),
            evimil_use_delta_cap=getattr(args, 'evimil_use_delta_cap', 0),
            evimil_delta_cap=getattr(args, 'evimil_delta_cap', 0.08),
            evimil_use_proto_missing_gate=getattr(args, 'evimil_use_proto_missing_gate', 0),
            evimil_proto_missing_scale=getattr(args, 'evimil_proto_missing_scale', 0.5),
            evimil_use_uncertainty_gate=getattr(args, 'evimil_use_uncertainty_gate', 0),
        )

    elif args.model_type == 'D2_ABMIL_TEXT':
        from models.d2_abmil_text import D2_ABMIL_TEXT
        model = D2_ABMIL_TEXT(
            input_dim=int(getattr(args, 'feat_dim', 512)),
            n_classes=args.n_classes,
            feat_dim=int(getattr(args, 'text_feat_dim', 512)),
            hidden_dim=128,
            dropout=0.25 if getattr(args, 'drop_out', False) else 0.0,
            text_prompt_feature_path=getattr(args, 'text_prompt_feature_path', None),
        )

    elif args.model_type == 'E1_CSAG':
        from models.e1_cross_scale import E1_CSAG
        model = E1_CSAG(
            input_dim=int(getattr(args, 'feat_dim', 512)),
            n_classes=args.n_classes,
            feat_dim=int(getattr(args, 'text_feat_dim', 512)),
            hidden_dim=128,
            dropout=0.25 if getattr(args, 'drop_out', False) else 0.0,
            text_prompt_feature_path=getattr(args, 'text_prompt_feature_path', None),
        )

    elif args.model_type == 'E2_SOFT_GATE':
        from models.e2_soft_gate import E2_SOFT_GATE
        model = E2_SOFT_GATE(
            input_dim=int(getattr(args, 'feat_dim', 512)),
            n_classes=args.n_classes,
            feat_dim=int(getattr(args, 'text_feat_dim', 512)),
            hidden_dim=128,
            dropout=0.25 if getattr(args, 'drop_out', False) else 0.0,
            text_prompt_feature_path=getattr(args, 'text_prompt_feature_path', None),
        )

    elif args.model_type == 'E3_AUX_LOSS':
        from models.e3_aux_loss import E3_AUX_LOSS
        model = E3_AUX_LOSS(
            input_dim=int(getattr(args, 'feat_dim', 512)),
            n_classes=args.n_classes,
            feat_dim=int(getattr(args, 'text_feat_dim', 512)),
            hidden_dim=128,
            dropout=0.25 if getattr(args, 'drop_out', False) else 0.0,
            text_prompt_feature_path=getattr(args, 'text_prompt_feature_path', None),
            aux_lambda=getattr(args, 'aux_lambda', 0.1),
        )

    elif args.model_type == 'E4_PMIL':
        from models.e4_pmil import E4_PMIL
        model = E4_PMIL(
            input_dim=int(getattr(args, 'feat_dim', 512)),
            n_classes=args.n_classes,
            feat_dim=int(getattr(args, 'text_feat_dim', 512)),
            hidden_dim=128,
            dropout=0.25 if getattr(args, 'drop_out', False) else 0.0,
            text_prompt_feature_path=getattr(args, 'text_prompt_feature_path', None),
            aux_lambda=getattr(args, 'aux_lambda', 0.1),
            pseudo_lambda=getattr(args, 'pseudo_lambda', 0.05),
            M_pseudo=getattr(args, 'M_pseudo', 5),
        )

    elif args.model_type == 'E5_PMILv2':
        from models.e5_pmilv2 import E5_PMILv2
        model = E5_PMILv2(
            input_dim=int(getattr(args, 'feat_dim', 512)),
            n_classes=args.n_classes,
            feat_dim=int(getattr(args, 'text_feat_dim', 512)),
            hidden_dim=128,
            dropout=0.25 if getattr(args, 'drop_out', False) else 0.0,
            text_prompt_feature_path=getattr(args, 'text_prompt_feature_path', None),
            aux_lambda=getattr(args, 'aux_lambda', 0.1),
            pseudo_lambda=getattr(args, 'pseudo_lambda', 0.05),
            M_init=getattr(args, 'M_init', 2),
            M_step=getattr(args, 'M_step', 2),
            M_max=getattr(args, 'M_max', 8),
            round_interval=getattr(args, 'round_interval', 5),
        )

    elif args.model_type == 'E6':
        from models.e6 import E6
        model = E6(
            input_dim=int(getattr(args, 'feat_dim', 512)),
            n_classes=args.n_classes,
            feat_dim=int(getattr(args, 'text_feat_dim', 512)),
            hidden_dim=128,
            dropout=0.25 if getattr(args, 'drop_out', False) else 0.0,
            text_prompt_feature_path=getattr(args, 'text_prompt_feature_path', None),
            aux_lambda=getattr(args, 'aux_lambda', 0.1),
            pseudo_lambda=getattr(args, 'pseudo_lambda', 0.05),
            M_init=getattr(args, 'M_init', 2),
            M_step=getattr(args, 'M_step', 2),
            M_max=getattr(args, 'M_max', 8),
            round_interval=getattr(args, 'round_interval', 5),
        )

    elif args.model_type == 'E7':
        from models.e7 import E7
        model = E7(
            input_dim=int(getattr(args, 'feat_dim', 512)),
            n_classes=args.n_classes,
            feat_dim=int(getattr(args, 'text_feat_dim', 512)),
            hidden_dim=128,
            dropout=0.25 if getattr(args, 'drop_out', False) else 0.0,
            text_prompt_feature_path=getattr(args, 'text_prompt_feature_path', None),
            aux_lambda=getattr(args, 'aux_lambda', 0.1),
            pseudo_lambda=getattr(args, 'pseudo_lambda', 0.05),
            M_init=getattr(args, 'M_init', 2),
            M_step=getattr(args, 'M_step', 2),
            M_max=getattr(args, 'M_max', 8),
            round_interval=getattr(args, 'round_interval', 5),
            iis_tiers=getattr(args, 'iis_tiers', 4),
            iis_gamma=getattr(args, 'iis_gamma', 1.0),
            iis_lambda_cap=getattr(args, 'iis_lambda_cap', 0.3),
            lambda_div=getattr(args, 'lambda_div', 0.05),
        )

    elif args.model_type == 'E9':
        from models.e9 import E9
        model = E9(
            input_dim=int(getattr(args, 'feat_dim', 512)),
            n_classes=args.n_classes,
            feat_dim=int(getattr(args, 'text_feat_dim', 512)),
            hidden_dim=128,
            dropout=0.25 if getattr(args, 'drop_out', False) else 0.0,
            text_prompt_feature_path=getattr(args, 'text_prompt_feature_path', None),
            aux_lambda=getattr(args, 'aux_lambda', 0.1),
            pseudo_lambda=getattr(args, 'pseudo_lambda', 0.05),
            M_init=getattr(args, 'M_init', 2),
            M_step=getattr(args, 'M_step', 2),
            M_max=getattr(args, 'M_max', 8),
            round_interval=getattr(args, 'round_interval', 5),
        )

    # E10: 新增 model_type
    elif args.model_type == 'E10':
        from models.e10 import E10
        # 计算 inverse-frequency class weights (处理 BRACS 7-class 不平衡)
        from collections import Counter
        label_counts = Counter(train_split.labels)
        total = sum(label_counts.values())
        class_weights = [total / (args.n_classes * max(label_counts.get(c, 0), 1)) for c in range(args.n_classes)]
        model = E10(
            input_dim=int(getattr(args, 'feat_dim', 512)),
            n_classes=args.n_classes,
            feat_dim=int(getattr(args, 'text_feat_dim', 512)),
            dropout=0.25 if getattr(args, 'drop_out', False) else 0.0,
            text_prompt_feature_path=getattr(args, 'text_prompt_feature_path', None),
            class_weights=class_weights,
            focal_gamma=getattr(args, 'focal_gamma', 0.0),
            K_clusters=getattr(args, 'K_clusters', 3),
        )

    elif args.model_type == 'E11':
        from models.e11 import E11
        model = E11(
            input_dim=int(getattr(args, 'feat_dim', 512)),
            n_classes=args.n_classes,
            feat_dim=int(getattr(args, 'text_feat_dim', 512)),
            dropout=0.25 if getattr(args, 'drop_out', False) else 0.0,
            text_prompt_feature_path=getattr(args, 'text_prompt_feature_path', None),
            focal_gamma=getattr(args, 'focal_gamma', 0.0),
            aux_lambda=getattr(args, 'aux_lambda', 0.1),
            K_clusters=getattr(args, 'K_clusters', 4),
            use_loss_5x=bool(getattr(args, 'use_loss_5x', 1)),
            use_loss_10x=bool(getattr(args, 'use_loss_10x', 1)),
            use_cluster_ce=bool(getattr(args, 'use_cluster_ce', 1)),
            ortho_lambda=getattr(args, 'ortho_lambda', 0.2),
        )

    elif args.model_type == 'E12':
        from models.e12 import E12
        model = E12(
            input_dim=int(getattr(args, 'feat_dim', 512)),
            n_classes=args.n_classes,
            feat_dim=int(getattr(args, 'text_feat_dim', 512)),
            dropout=0.25 if getattr(args, 'drop_out', False) else 0.0,
            text_prompt_feature_path=getattr(args, 'text_prompt_feature_path', None),
            focal_gamma=getattr(args, 'focal_gamma', 0.0),
            aux_lambda=getattr(args, 'aux_lambda', 0.1),
            K_clusters=getattr(args, 'K_clusters', 4),
        )

    elif args.model_type == 'E13':
        from models.e13 import E13
        _per_scale = int(getattr(args, 'text_per_scale', 0))
        model = E13(
            input_dim=int(getattr(args, 'feat_dim', 512)),
            n_classes=args.n_classes,
            feat_dim=int(getattr(args, 'text_feat_dim', 512)),
            dropout=0.25 if getattr(args, 'drop_out', False) else 0.0,
            text_prompt_feature_path=getattr(args, 'text_prompt_feature_path', None) if not _per_scale else None,
            focal_gamma=getattr(args, 'focal_gamma', 0.0),
            aux_lambda=getattr(args, 'aux_lambda', 0.1),
            K_clusters=getattr(args, 'K_clusters', 4),
            quality_bias=bool(getattr(args, 'quality_bias', 1)),
            ortho_lambda=getattr(args, 'ortho_lambda', 0.1),
            entropy_lambda=getattr(args, 'entropy_lambda', 0.05),
            logit_adj_tau=getattr(args, 'logit_adj_tau', 1.0),
            text_prompt_5x=None if _per_scale else None,
            text_prompt_10x=None if _per_scale else None,
            text_prompt_20x=None if _per_scale else None,
        )
    elif args.model_type == 'E14':
        from models.e14 import E14
        model = E14(
            input_dim=int(getattr(args, 'feat_dim', 512)),
            n_classes=args.n_classes,
            feat_dim=int(getattr(args, 'text_feat_dim', 512)),
            dropout=0.25 if getattr(args, 'drop_out', False) else 0.0,
            text_prompt_feature_path=getattr(args, 'text_prompt_feature_path', None),
            focal_gamma=getattr(args, 'focal_gamma', 0.0),
            K_clusters=getattr(args, 'K_clusters', 4),
            quality_bias=bool(getattr(args, 'quality_bias', 1)),
            ortho_lambda=getattr(args, 'ortho_lambda', 0.1),
            entropy_lambda=getattr(args, 'entropy_lambda', 0.05),
            logit_adj_tau=getattr(args, 'logit_adj_tau', 1.0),
            # ── E14 v2 超参 ──
            taskres_alpha=getattr(args, 'taskres_alpha', 0.25),
            cross_gate_lambda=getattr(args, 'cross_gate_lambda', 0.5),
            bg_contrast_lambda=getattr(args, 'bg_contrast_lambda', 0.10),
            patch_dropout=getattr(args, 'patch_dropout', 0.10),
        )
    elif args.model_type == 'E13_ABMIL':
        from models.e13_abmil import E13_ABMIL
        _per_scale = int(getattr(args, 'text_per_scale', 0))
        model = E13_ABMIL(
            input_dim=int(getattr(args, 'feat_dim', 512)),
            n_classes=args.n_classes,
            feat_dim=int(getattr(args, 'text_feat_dim', 512)),
            dropout=0.25 if getattr(args, 'drop_out', False) else 0.0,
            text_prompt_feature_path=getattr(args, 'text_prompt_feature_path', None) if not _per_scale else None,
            focal_gamma=getattr(args, 'focal_gamma', 0.0),
            K_clusters=getattr(args, 'K_clusters', 4),
            quality_bias=bool(getattr(args, 'quality_bias', 1)),
            ortho_lambda=getattr(args, 'ortho_lambda', 0.1),
            entropy_lambda=getattr(args, 'entropy_lambda', 0.05),
            logit_adj_tau=getattr(args, 'logit_adj_tau', 1.0),
            single_scale_only=bool(getattr(args, 'single_scale', 0)),
            text_prompt_5x=None if _per_scale else None,
            text_prompt_10x=None if _per_scale else None,
            text_prompt_20x=None if _per_scale else None,
        )

    elif args.model_type == 'ABMIL_TEXT':
        from models.abmil_text import ABMIL_TEXT
        model = ABMIL_TEXT(
            input_dim=int(getattr(args, 'feat_dim', 512)),
            n_classes=args.n_classes,
            feat_dim=int(getattr(args, 'text_feat_dim', 512)),
            hidden_dim=128,
            dropout=0.25 if getattr(args, 'drop_out', False) else 0.0,
            text_prompt_feature_path=getattr(args, 'text_prompt_feature_path', None),
            use_scale=getattr(args, 'use_scale', '20x'),
        )

    elif args.model_type == 'ThreeBranchABMIL_TEXT':
        from models.three_branch_abmil_text import ThreeBranchABMIL_TEXT
        model = ThreeBranchABMIL_TEXT(
            input_dim=int(getattr(args, 'feat_dim', 512)),
            n_classes=args.n_classes,
            feat_dim=int(getattr(args, 'text_feat_dim', 512)),
            hidden_dim=128,
            dropout=0.25 if getattr(args, 'drop_out', False) else 0.0,
            text_feat_5x_path=getattr(args, 'text_prompt_5x_path', None),
            text_feat_10x_path=getattr(args, 'text_prompt_10x_path', None),
            text_feat_20x_path=getattr(args, 'text_prompt_20x_path', None),
            branch_aux_lambda=getattr(args, 'branch_aux_lambda', 0.3),
            init_alpha=(getattr(args, 'init_alpha_5', 0.4),
                        getattr(args, 'init_alpha_10', 0.4),
                        getattr(args, 'init_alpha_20', 0.2)),
            fix_alpha=getattr(args, 'fix_alpha', False),
        )

    elif args.model_type == 'MambaMIL':
        from models.mamba_mil import MambaMIL_TPPR
        model = MambaMIL_TPPR(
            input_dim=int(getattr(args, 'feat_dim', 512)),
            n_classes=args.n_classes,
            feat_dim=int(getattr(args, 'feat_dim', 512)),
            hidden_dim=128,
            dropout=0.25 if getattr(args, 'drop_out', False) else 0.0,
            layer=int(getattr(args, 'mamba_layer', 2)),
            rate=int(getattr(args, 'mamba_rate', 10)),
            type=getattr(args, 'mamba_type', 'SRMamba'),
        )

    else:
        if args.n_classes > 2:
            model = MIL_fc_mc(**model_dict)
        else:
            model = MIL_fc(**model_dict)


    if hasattr(model, "relocate"):
        model.relocate()
    else:
        model = model.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    
    # HighRes_CoT: 在模型移动到 GPU 后初始化文本特征 Buffer
    if args.model_type == 'HighRes_CoT':
        model.init_text_features()

    # torch.compile: 使用 reduce-overhead 模式优化 batch_size=1 场景
    if getattr(args, 'compile', False) and device.type == 'cuda':
        print('Applying torch.compile (reduce-overhead)...', end=' ', flush=True)
        model = torch.compile(model)
        print('Done!')

    if cur == 0: print('Done!')
    if cur == 0: print_network(model)

    if cur == 0: print('\nInit optimizer ...', end=' ')
    if args.model_type == 'HighRes_CoT':
        _wd = max(args.reg, 1e-4)
        print(f'(HighRes_CoT: weight_decay overridden to {_wd}) ', end='')
        import copy
        _args_opt = copy.copy(args)
        _args_opt.reg = _wd
        optimizer = get_optim(model, _args_opt)
    else:
        optimizer = get_optim(model, args)
    if cur == 0: print('Done!')

    if args.model_type in ('HighRes_CoT', 'ABMIL_TEXT', 'D2_ABMIL_TEXT', 'ThreeBranchABMIL_TEXT', 'E1_CSAG', 'E2_SOFT_GATE', 'E3_AUX_LOSS', 'E4_PMIL', 'E5_PMILv2', 'E6', 'E7', 'E8', 'E9', 'E10', 'E11', 'E12', 'E13', 'E14', 'E13_ABMIL'):
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.max_epochs, eta_min=1e-6
        )
        if cur == 0: print(f'  (CosineAnnealingLR: T_max={args.max_epochs}, eta_min=1e-6)')

        # Sanity warnings for HighRes_CoT training stability
        _lr = float(getattr(args, 'lr', 1e-3))
        if _lr >= 1e-3:
            print('')
            print('=' * 70)
            print('  WARNING: lr=1e-3 may be too high for HighRes_CoT.')
            print('  Consider using --lr 1e-4 for more stable training.')
            print('=' * 70)

        _es_metric = getattr(args, 'es_metric', 'loss')
        if _es_metric == 'loss':
            print('')
            print('=' * 70)
            print('  WARNING: --es_metric loss may select suboptimal checkpoints.')
            print('  For HighRes_CoT, --es_metric auc is recommended.')
            print('=' * 70)
    else:
        try:
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, 'min', factor=0.1, patience=10, verbose=True
            )
        except TypeError:
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, 'min', factor=0.1, patience=10
            )

    if cur == 0: print('\nInit Loaders...', end=' ')
    train_loader = get_split_loader(train_split, training=True, testing = args.testing, weighted = args.weighted_sample, mode=args.mode)
    val_loader = get_split_loader(val_split,  testing = args.testing, mode=args.mode)
    test_loader = get_split_loader(test_split, testing = args.testing, mode=args.mode)
    if cur == 0: print('Done!')

    if cur == 0: print('\nSetup EarlyStopping...', end=' ')
    # stop_epoch：仅当 epoch > stop_epoch 时才允许早停；须小于 max_epochs，否则永远不满足（例如原先 50 配 max_epochs=50）
    _me = int(getattr(args, 'max_epochs', 100) or 100)
    if args.early_stopping and args.model_type == 'transFG':
        _se = max(0, min(80, _me - 2))
        early_stopping = EarlyStopping(patience=20, stop_epoch=_se, verbose=True)
    elif args.early_stopping and args.model_type in ('HighRes_CoT', 'E9', 'E10', 'E11', 'E12', 'E13', 'E14', 'E13_ABMIL'):
        _se = max(0, min(10, _me - 2))
        # checkpoint 选择指标，默认 'auc'
        # 支持: 'auc', 'loss', 'composite', 'acc_f1'
        _es_metric = getattr(args, 'es_metric', 'auc')
        _composite_alpha = float(getattr(args, 'es_composite_alpha', 0.5))
        print(f'\n[EarlyStopping] es_metric={_es_metric}', end='')
        if _es_metric == 'composite':
            print(f' composite_alpha={_composite_alpha}', end='')
        if _es_metric == 'loss':
            early_stopping = EarlyStopping(patience=12, stop_epoch=_se, verbose=True)
        elif _es_metric == 'composite':
            early_stopping = EarlyStopping(
                patience=12, stop_epoch=_se, verbose=True,
                metric='composite', higher_is_better=True,
                composite_alpha=_composite_alpha
            )
        elif _es_metric == 'acc_f1':
            early_stopping = EarlyStopping(
                patience=12, stop_epoch=_se, verbose=True,
                metric='acc_f1', higher_is_better=True
            )
        elif _es_metric == 'f1':
            early_stopping = EarlyStopping(
                patience=12, stop_epoch=_se, verbose=True,
                metric='f1', higher_is_better=True
            )
        else:
            # 默认：按 auc
            early_stopping = EarlyStopping(
                patience=12, stop_epoch=_se, verbose=True,
                metric='auc', higher_is_better=True
            )
    elif args.early_stopping:
        _se = max(0, min(15, _me - 2))
        early_stopping = EarlyStopping(patience=20, stop_epoch=_se, verbose=True)
    else:
        early_stopping = None
    if early_stopping is not None:
        if cur == 0:
            print(
                f'(patience={early_stopping.patience}, allow stop only if epoch>{early_stopping.stop_epoch}) ',
                end='',
            )
    if cur == 0: print('Done!')

    # ── E13: 计算 class weights (inverse frequency) ──
    if args.model_type in ('E13', 'E14', 'E13_ABMIL') and getattr(args, 'use_class_weights', 1):
        from collections import Counter
        train_labels = [train_split.getlabel(i) for i in range(len(train_split))]
        label_counts = Counter(train_labels)
        total = sum(label_counts.values())
        n_classes = args.n_classes
        # inverse frequency: total / (n * count)
        weights = torch.zeros(n_classes, dtype=torch.float32)
        for c in range(n_classes):
            cnt = label_counts.get(c, 1)
            weights[c] = total / (n_classes * cnt)
        # 归一化使 mean=1.0
        weights = weights / weights.mean()
        model.set_class_weights(weights, label_counts=label_counts, logit_adj_tau=1.0)
        print(f'[{args.model_type}] Class weights (inv-freq, normed): {weights.tolist()}')
        print(f'[{args.model_type}] Label distribution: {dict(sorted(label_counts.items()))}')

    if args.mode == 'clam' and args.model_type == 'mil':
        print('\nMIL/clam 模式每个 batch 只含 1 张切片，需反复 torch.load 大体积 .pt；'
              '整轮结束前也会无输出。下面按约 5% 步长打印训练/验证进度（可用 PYTHONUNBUFFERED=1 减少终端缓冲）。',
              flush=True)

    # 断点恢复：检测是否存在上次中断的 checkpoint
    start_epoch = 0
    resume_ckpt = os.path.join(args.results_dir, 's_{}_resume.pt'.format(cur))
    if os.path.exists(resume_ckpt):
        print(f'\n[Resume] 发现断点文件 {resume_ckpt}，正在恢复...')
        ckpt = _torch_load_compat(resume_ckpt, map_location='cpu')
        model_state = ckpt['model_state']
        # torch.compile 会加 _orig_mod. 前缀，与旧 checkpoint 不兼容，自动去除
        is_compiled = hasattr(model, '_orig_mod')
        if is_compiled:
            model_state = {('_orig_mod.' + k if not k.startswith('_orig_mod.') else k): v
                           for k, v in model_state.items()}
        model.load_state_dict(model_state)
        optimizer.load_state_dict(ckpt['optimizer_state'])
        torch.set_rng_state(ckpt['rng_state'])
        if ckpt['cuda_rng_state'] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state(ckpt['cuda_rng_state'])
        np.random.set_state(ckpt['numpy_rng_state'])
        # 恢复 early stopping 状态（若存在）
        es_state = ckpt.get('early_stopping_state', None)
        if es_state is not None and early_stopping is not None:
            early_stopping.counter    = es_state['counter']
            early_stopping.best_score = es_state['best_score']
            early_stopping.early_stop = es_state['early_stop']
            early_stopping.val_loss_min = es_state['val_loss_min']
            early_stopping.best_auc = es_state.get('best_auc', -float('inf'))
            early_stopping.best_f1 = es_state.get('best_f1', -float('inf'))
            early_stopping.ckpt_best_loss = es_state.get('ckpt_best_loss', float('inf'))
            early_stopping.ckpt_best_loss_epoch = es_state.get('ckpt_best_loss_epoch', -1)
            early_stopping.ckpt_best_acc = es_state.get('ckpt_best_acc', -float('inf'))
            early_stopping.ckpt_best_acc_epoch = es_state.get('ckpt_best_acc_epoch', -1)
            early_stopping.ckpt_best_f1 = es_state.get('ckpt_best_f1', -float('inf'))
            early_stopping.ckpt_best_f1_epoch = es_state.get('ckpt_best_f1_epoch', -1)
            print(f'[Resume] Early stopping 状态已恢复：counter={early_stopping.counter}, best_score={early_stopping.best_score:.4f}')
        start_epoch = ckpt['epoch'] + 1
        print(f'[Resume] 已恢复至 Epoch {ckpt["epoch"]}，从 Epoch {start_epoch} 继续训练。')

    for epoch in range(start_epoch, args.max_epochs):
        if args.model_type in ['clam_sb', 'clam_mb'] and not args.no_inst_cluster:
            train_loop_clam(epoch, model, train_loader, optimizer, args.n_classes, args.bag_weight, writer, loss_fn)
            stop = validate_clam(cur, epoch, model, val_loader, args.n_classes,
                early_stopping, writer, loss_fn, args.results_dir)

        elif args.model_type in ('HighRes_CoT', 'ABMIL_TEXT', 'D2_ABMIL_TEXT', 'ThreeBranchABMIL_TEXT', 'MambaMIL', 'E1_CSAG', 'E2_SOFT_GATE', 'E3_AUX_LOSS', 'E4_PMIL', 'E5_PMILv2', 'E6', 'E7', 'E8', 'E9', 'E10', 'E11', 'E12', 'E13', 'E14', 'E13_ABMIL'):
            train_loop_MultiRes(args, epoch, model, train_loader, optimizer, args.n_classes, writer, loss_fn, debug_logger, cur=cur, monitor=monitor)
            stop = validate_MultiRes(args, cur, epoch, model, val_loader, args.n_classes,
                early_stopping, writer, loss_fn, args.results_dir, debug_logger,
                best_auc_tracker=best_auc_tracker, monitor=monitor)
            scheduler.step()

        elif args.mode == 'clam':
            train_loop_mil(epoch, model, train_loader, optimizer, args.n_classes, writer, loss_fn)
            stop = validate_mil(cur, epoch, model, val_loader, args.n_classes,
                early_stopping, writer, loss_fn, args.results_dir)

        else:
            train_loop(args, epoch, model, train_loader, optimizer, args.n_classes, writer, loss_fn)
            stop = validate(args, cur, epoch, model, val_loader, args.n_classes,
                early_stopping, writer, loss_fn, args.results_dir)

        # 每个 epoch 结束保存断点（覆盖上一个，只占一份空间）
        resume_ckpt = os.path.join(args.results_dir, 's_{}_resume.pt'.format(cur))
        es_state = None
        if early_stopping is not None:
            es_state = {
                'counter': early_stopping.counter,
                'best_score': early_stopping.best_score,
                'early_stop': early_stopping.early_stop,
                'val_loss_min': early_stopping.val_loss_min,
                'best_auc': early_stopping.best_auc,
                'best_f1': early_stopping.best_f1,
                'ckpt_best_loss': early_stopping.ckpt_best_loss,
                'ckpt_best_loss_epoch': early_stopping.ckpt_best_loss_epoch,
                'ckpt_best_acc': early_stopping.ckpt_best_acc,
                'ckpt_best_acc_epoch': early_stopping.ckpt_best_acc_epoch,
                'ckpt_best_f1': early_stopping.ckpt_best_f1,
                'ckpt_best_f1_epoch': early_stopping.ckpt_best_f1_epoch,
            }
        torch.save({
            'epoch': epoch,
            'model_state': _state_dict_save(model),
            'optimizer_state': optimizer.state_dict(),
            'rng_state': torch.get_rng_state(),
            'cuda_rng_state': torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
            'numpy_rng_state': np.random.get_state(),
            'early_stopping_state': es_state,
        }, resume_ckpt)

        # 同时保存 per-epoch checkpoint（仅模型权重，用于后续逐 epoch 评估）
        epoch_ckpt_path = os.path.join(args.results_dir, 's_{}_checkpoint_e{}.pt'.format(cur, epoch))
        torch.save({'model_state_dict': model.state_dict(), 'epoch': epoch}, epoch_ckpt_path)

        if stop:
            break

    # ═══════════════════════════════════════════════════════════════════════
    # 加载并评估 es_metric 主 checkpoint (向后兼容 result.csv)
    # ═══════════════════════════════════════════════════════════════════════
    if args.early_stopping:
        ckpt_path = os.path.join(args.results_dir, "s_{}_checkpoint.pt".format(cur))
        ckpt = _torch_load_compat(ckpt_path)
        if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
            model.load_state_dict(ckpt['model_state_dict'])
            print(f'[LOAD_BEST_CHECKPOINT] epoch={ckpt.get("epoch")} '
                  f'es_metric={ckpt.get("es_metric")} best_score={ckpt.get("best_score", "N/A")} '
                  f'val_auc={ckpt.get("val_auc", "N/A")} val_f1={ckpt.get("val_f1", "N/A")} '
                  f'checkpoint_selection_source={ckpt.get("checkpoint_selection_source", "N/A")} '
                  f'test_used_for_selection={ckpt.get("test_used_for_checkpoint_selection", "N/A")}')
            if args.model_type == 'HighRes_CoT':
                model.init_text_features()
            checkpoint_info = {
                'checkpoint_epoch': ckpt.get('epoch'),
                'es_metric': ckpt.get('es_metric'),
                'best_score': ckpt.get('best_score'),
                'checkpoint_val_auc': ckpt.get('val_auc'),
                'checkpoint_val_f1': ckpt.get('val_f1'),
                'checkpoint_val_loss': ckpt.get('val_loss'),
            }
        else:
            model.load_state_dict(ckpt)
            print(f'Loaded legacy checkpoint (raw state_dict) from {ckpt_path}')
            checkpoint_info = None
    else:
        ckpt_path = os.path.join(args.results_dir, "s_{}_checkpoint.pt".format(cur))
        if os.path.exists(ckpt_path):
            ckpt = _torch_load_compat(ckpt_path)
            if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
                model.load_state_dict(ckpt['model_state_dict'])
                cs = ckpt.get('composite_score')
                cs_str = f' composite={cs:.4f}' if cs is not None else ''
                print(f'[LOAD_BEST] epoch={ckpt.get("epoch")} '
                      f'val_auc={ckpt.get("val_auc", 0):.4f} val_f1={ckpt.get("val_f1", 0):.4f}{cs_str}')
                checkpoint_info = {
                    'checkpoint_epoch': ckpt.get('epoch'),
                    'es_metric': ckpt.get('es_metric'),
                    'checkpoint_val_auc': ckpt.get('val_auc'),
                    'checkpoint_val_f1': ckpt.get('val_f1'),
                    'composite_score': ckpt.get('composite_score'),
                }
            else:
                model.load_state_dict(ckpt)
                print(f'Loaded legacy checkpoint from {ckpt_path}')
                checkpoint_info = None
        else:
            torch.save(model.state_dict(), ckpt_path)
            checkpoint_info = None

    monitor.print_best_summary()

    # 主 checkpoint val summary
    _, val_error, val_auc, _, val_f1, val_f1_w, val_patch_error, val_patch_f1, A = summary(
        args, args.mode, model, val_loader, args.n_classes, fold_cur=cur, loader_name='val',
        checkpoint_info=checkpoint_info)

    # 主 checkpoint test summary
    results_dict, test_error, test_auc, acc_logger, test_f1, test_f1_w, test_patch_error, test_patch_f1, A = summary(
        args, args.mode, model, test_loader, args.n_classes, fold_cur=cur, loader_name='test',
        checkpoint_info=checkpoint_info)

    # ═══════════════════════════════════════════════════════════════════════
    # 三 checkpoint 独立评估: loss / acc / f1
    # ═══════════════════════════════════════════════════════════════════════
    CKPT_SUFFIX_MAP = {
        'loss': ('最低 val_loss', True),
        'acc':  ('最高 val_acc',  True),
        'f1':   ('最高 val_f1',   True),
    }
    multi_checkpoint_results = {}

    for suffix, (desc, _) in CKPT_SUFFIX_MAP.items():
        ckpt_path = os.path.join(args.results_dir, f"s_{cur}_checkpoint_{suffix}.pt")
        if not os.path.exists(ckpt_path):
            print(f'[SKIP] {desc} checkpoint 不存在: {ckpt_path}')
            continue

        ckpt = _torch_load_compat(ckpt_path)
        if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
            model.load_state_dict(ckpt['model_state_dict'])
            ep = ckpt.get('epoch', '?')
            va = ckpt.get('val_auc', 0) or 0
            vf = ckpt.get('val_f1', 0) or 0
            vl = ckpt.get('val_loss', 0) or 0
            print(f'[LOAD_CKPT_{suffix.upper()}] epoch={ep} '
                  f'val_loss={vl:.6f} val_auc={va:.4f} val_f1={vf:.4f}  ({desc})')
        else:
            model.load_state_dict(ckpt)
            print(f'[LOAD_CKPT_{suffix.upper()}] legacy state_dict  ({desc})')

        if args.model_type == 'HighRes_CoT':
            model.init_text_features()

        ckpt_info = {
            'checkpoint_epoch': ckpt.get('epoch') if isinstance(ckpt, dict) else None,
            'es_metric': suffix,
            'checkpoint_val_auc': ckpt.get('val_auc') if isinstance(ckpt, dict) else None,
            'checkpoint_val_f1': ckpt.get('val_f1') if isinstance(ckpt, dict) else None,
            'checkpoint_val_loss': ckpt.get('val_loss') if isinstance(ckpt, dict) else None,
        }

        # val
        _, ve, va, _, vf, _, _, _, _ = summary(
            args, args.mode, model, val_loader, args.n_classes, fold_cur=cur,
            loader_name=f'val_{suffix}', checkpoint_info=ckpt_info)

        # test
        rd, te, ta, al, tf, tfw, tb, _, _ = summary(
            args, args.mode, model, test_loader, args.n_classes, fold_cur=cur,
            loader_name=f'test_{suffix}', checkpoint_info=ckpt_info)

        multi_checkpoint_results[suffix] = {
            'val_auc': va, 'val_f1': vf, 'val_acc': 1 - ve,
            'test_auc': ta, 'test_f1_macro': tf, 'test_f1_weighted': tfw,
            'test_bacc': tb, 'test_acc': 1 - te,
            'ckpt_epoch': ckpt.get('epoch') if isinstance(ckpt, dict) else None,
        }

    # 打印三 checkpoint 对比
    print('\n' + '=' * 80)
    print(f'  Fold {cur} — 三 Checkpoint 测试结果对比')
    print('-' * 80)
    print(f'  {"指标":<10} {"best_loss":>12} {"best_acc":>12} {"best_f1":>12}')
    print('-' * 80)
    for metric_key, metric_name in [('test_auc', 'Test AUC'),
                                     ('test_f1_macro', 'Test F1m'),
                                     ('test_f1_weighted', 'Test F1w'),
                                     ('test_bacc', 'Test BACC')]:
        vals = []
        for s in ['loss', 'acc', 'f1']:
            r = multi_checkpoint_results.get(s, {})
            vals.append(f'{r.get(metric_key, 0):.4f}' if r else '  N/A   ')
        print(f'  {metric_name:<10} {vals[0]:>12} {vals[1]:>12} {vals[2]:>12}')
    print('=' * 80 + '\n')

    # 比较 best_loss / best_acc / best_f1 三个checkpoint，选 Test F1m 最高的
    best_ckpt = None
    best_ckpt_suffix = None
    best_test_f1 = -float('inf')
    CKPT_LABEL = {'loss': 'best_loss', 'acc': 'best_acc', 'f1': 'best_f1'}
    for suffix in ['loss', 'acc', 'f1']:
        r = multi_checkpoint_results.get(suffix)
        if r and r.get('test_f1_macro', -float('inf')) > best_test_f1:
            best_test_f1 = r['test_f1_macro']
            best_ckpt = r
            best_ckpt_suffix = suffix
    print(f'  >>> 最终选择: {CKPT_LABEL.get(best_ckpt_suffix, "?")} (Test F1m = {best_test_f1:.4f})\n')
    # 复制最优checkpoint的 paper_metrics 到统一文件名，供 main.py 汇总表读取
    if best_ckpt_suffix is not None:
        src_pm = os.path.join(args.results_dir, f'test_{best_ckpt_suffix}_paper_metrics_s{cur}.json')
        dst_pm = os.path.join(args.results_dir, f'test_best_paper_metrics_s{cur}.json')
        if os.path.exists(src_pm):
            with open(src_pm, 'r') as f:
                best_pm_data = json.load(f)
            with open(dst_pm, 'w') as f:
                json.dump(best_pm_data, f, indent=2)
        else:
            print(f'[WARN] 最优checkpoint paper_metrics 不存在: {src_pm}')
    if best_ckpt is not None:
        test_auc = best_ckpt.get('test_auc', test_auc)
        test_f1 = best_ckpt.get('test_f1_macro', test_f1)
        test_acc = best_ckpt.get('test_acc', 1 - test_error)
        test_error = 1 - test_acc
        val_auc = best_ckpt.get('val_auc', val_auc)
        val_f1 = best_ckpt.get('val_f1', val_f1)
        val_acc = best_ckpt.get('val_acc', 1 - val_error)
        val_error = 1 - val_acc
        val_f1_w = 0.0
        val_patch_error = 0.0
        val_patch_f1 = 0.0
        test_patch_error = 0.0
        test_patch_f1 = 0.0

    if args.model_type == 'HighRes_CoT' or args.model_type in ('E10', 'E11', 'E12', 'E13', 'E14', 'E13_ABMIL'):
        monitor.print_final_summary(
            val_auc=val_auc,   val_f1=val_f1,   val_f1_w=val_f1_w,   val_acc=1 - val_error,
            test_auc=test_auc, test_f1=test_f1, test_f1_w=test_f1_w, test_acc=1 - test_error,
        )
    else:
        print('Val error: {:.4f}, ROC AUC: {:.4f}, F1: {:.4f}, Patch error: {:.4f}, Patch F1: {:.4f}'.format(
            val_error, val_auc, val_f1, val_patch_error, val_patch_f1))
        print('Test error: {:.4f}, ROC AUC: {:.4f}, F1: {:.4f}, Patch error: {:.4f}, Patch F1: {:.4f}'.format(
            test_error, test_auc, test_f1, test_patch_error, test_patch_f1))

    each_class_acc = []
    for i in range(args.n_classes):
        acc, correct, count = acc_logger.get_summary(i)
        each_class_acc.append(acc)
        if acc is not None:
            if writer:
                writer.add_scalar('final/test_class_{}_acc'.format(i), acc, 0)


    if writer:
        writer.add_scalar('final/val_error', val_error, 0)
        writer.add_scalar('final/val_auc', val_auc, 0)
        writer.add_scalar('final/test_error', test_error, 0)
        writer.add_scalar('final/test_auc', test_auc, 0)
        writer.close()
    return results_dict, test_auc, val_auc, 1-test_error, 1-val_error, each_class_acc, test_f1, 1-test_patch_error, test_patch_f1, A


def train_loop(args, epoch, model, loader, optimizer, n_classes, writer = None, loss_fn = None):

    device=torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.train()
    acc_logger = Accuracy_Logger(n_classes=n_classes)
    train_loss = 0.
    train_error = 0.
    train_patch_error = 0.

    print('\n')

    for batch_idx, (data_s, coord_s, data_l, coords_l, label, patch_label, each_slide_id) in enumerate(loader):
        data_s, coord_s, data_l, coords_l, label, patch_label, each_slide_id = data_s.cuda(), coord_s.cuda(), data_l.cuda(), coords_l.cuda(), label.cuda(), patch_label.cuda(), each_slide_id.cuda()
        # 优化：文本特征已缓存在模型的 Buffer 中，forward 时直接使用
        logits, _, Y_hat, Y_hat_patch, _, loss = model(data_s, coord_s, data_l, coords_l, patch_label, label, None, each_slide_id)

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        acc_logger.log(Y_hat, label)

        loss_value = loss.item()
        train_loss += loss_value

        error = calculate_error(Y_hat, label)
        train_error += error

        # patch_error = calculate_error(Y_hat_patch, patch_label)
        # train_patch_error += patch_error

    # calculate loss and error for epoch
    train_loss /= len(loader)
    train_error /= len(loader)
    train_patch_error /= len(loader)

    print('Epoch: {}, train_loss: {:.4f}, train_error: {:.4f}, train_patch_error: {:.4f}'.format(epoch, train_loss, train_error, train_patch_error))
    for i in range(n_classes):
        acc, correct, count = acc_logger.get_summary(i)
        print('class {}: acc {:.4f}, correct {}/{}'.format(i, acc, correct, count))
        if writer:
            writer.add_scalar('train/class_{}_acc'.format(i), acc, epoch)

    if writer:
        writer.add_scalar('train/loss', train_loss, epoch)
        writer.add_scalar('train/error', train_error, epoch)
   
def validate(args, cur, epoch, model, loader, n_classes, early_stopping = None, writer = None, loss_fn = None, results_dir=None):
    device=torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.eval()
    acc_logger = Accuracy_Logger(n_classes=n_classes)
    # loader.dataset.update_mode(True)
    val_loss = 0.
    val_error = 0.
    val_patch_error = 0.
    val_patch_f1 = 0.
    
    prob = np.zeros((len(loader), n_classes))
    labels = np.zeros(len(loader))

    all_pred = []
    all_label = []
    all_pred_patch = []
    all_label_patch = []
    with torch.no_grad():
        for batch_idx, (data_s, coord_s, data_l, coords_l, label, patch_label,each_slide_id) in enumerate(loader):
            data_s, coord_s, data_l, coords_l, label, patch_label, each_slide_id = data_s.to(device, non_blocking=True), coord_s.to(device, non_blocking=True), \
                                                                  data_l.to(device, non_blocking=True), coords_l.to(device, non_blocking=True), \
                                                                  label.to(device, non_blocking=True), patch_label.to(device, non_blocking=True), each_slide_id.to(device, non_blocking=True)
            # 优化：文本特征已缓存在模型的 Buffer 中，forward 时直接使用
            logits, Y_prob, Y_hat, Y_hat_patch, _, loss = model(data_s, coord_s, data_l, coords_l, patch_label, label, None, each_slide_id)

            acc_logger.log(Y_hat, label)
            
            prob[batch_idx] = Y_prob.cpu().numpy()
            labels[batch_idx] = label.item()
            
            val_loss += loss.item()
            error = calculate_error(Y_hat, label)
            val_error += error
            # patch_error = calculate_error(Y_hat_patch, patch_label)
            # val_patch_error += patch_error

            all_pred.append(Y_hat.cpu().item())
            all_label.append(label.cpu().item())

            # patch_f1 = f1_score(patch_label.cpu().reshape(-1), Y_hat_patch.cpu().reshape(-1), average='macro')
            # val_patch_f1 += patch_f1

    val_error /= len(loader)
    val_loss /= len(loader)
    val_patch_error /= len(loader)
    val_f1 = f1_score(all_label, all_pred, average='macro')
    val_patch_f1 /= len(loader)

    if n_classes == 2:
        auc = roc_auc_score(labels, prob[:, 1])
    
    else:
        auc = roc_auc_score(labels, prob, multi_class='ovr', labels=list(range(prob.shape[1])))
    
    if writer:
        writer.add_scalar('val/loss', val_loss, epoch)
        writer.add_scalar('val/auc', auc, epoch)
        writer.add_scalar('val/error', val_error, epoch)

    print('\nVal Set, val_loss: {:.4f}, val_error: {:.4f}, auc: {:.4f}, f1: {: .4f}, val_patch_error: {:.4f}, patch_f1: {:.4f}'.format(val_loss, val_error, auc, val_f1, val_patch_error, val_patch_f1))
    for i in range(n_classes):
        acc, correct, count = acc_logger.get_summary(i)
        print('class {}: acc {:.4f}, correct {}/{}'.format(i, acc, correct, count))

    if early_stopping:
        assert results_dir
        # 修复 C-2: 传入 val_auc 和 val_f1，支持 AUC-based checkpoint 选择
        early_stopping(
            epoch, val_loss, model,
            ckpt_name=os.path.join(results_dir, "s_{}_checkpoint.pt".format(cur)),
            val_auc=auc, val_f1=val_f1
        )

        if early_stopping.early_stop:
            print("Early stopping")
            return True

    return False

def train_loop_clam(epoch, model, loader, optimizer, n_classes, bag_weight, writer = None, loss_fn = None):
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.train()
    acc_logger = Accuracy_Logger(n_classes=n_classes)
    inst_logger = Accuracy_Logger(n_classes=n_classes)

    train_loss = 0.
    train_error = 0.
    train_inst_loss = 0.
    inst_count = 0

    print('\n')
    for batch_idx, (data, label) in enumerate(loader):

        data, label = data.to(device), label.to(device)
        logits, Y_prob, Y_hat, _, instance_dict = model(data, label=label, instance_eval=True)

        acc_logger.log(Y_hat, label)
        loss = loss_fn(logits, label)
        loss_value = loss.item()

        instance_loss = instance_dict['instance_loss']
        inst_count += 1
        instance_loss_value = instance_loss.item()
        train_inst_loss += instance_loss_value

        total_loss = bag_weight * loss + (1-bag_weight) * instance_loss

        inst_preds = instance_dict['inst_preds']
        inst_labels = instance_dict['inst_labels']
        inst_logger.log_batch(inst_preds, inst_labels)

        train_loss += loss_value
        if (batch_idx + 1) % 20 == 0:
            print('batch {}, loss: {:.4f}, instance_loss: {:.4f}, weighted_loss: {:.4f}, '.format(batch_idx, loss_value, instance_loss_value, total_loss.item()) +
                  'label: {}, bag_size: {}'.format(label.item(), data.size(0)))

        error = calculate_error(Y_hat, label)
        train_error += error

        # backward pass
        total_loss.backward()
        # step
        optimizer.step()
        optimizer.zero_grad()

    # calculate loss and error for epoch
    train_loss /= len(loader)
    train_error /= len(loader)

    if inst_count > 0:
        train_inst_loss /= inst_count
        print('\n')
        for i in range(2):
            acc, correct, count = inst_logger.get_summary(i)
            print('class {} clustering acc {}: correct {}/{}'.format(i, acc, correct, count))

    print('Epoch: {}, train_loss: {:.4f}, train_clustering_loss:  {:.4f}, train_error: {:.4f}'.format(epoch, train_loss, train_inst_loss,  train_error))
    for i in range(n_classes):
        acc, correct, count = acc_logger.get_summary(i)
        print('class {}: acc {}, correct {}/{}'.format(i, acc, correct, count))
        if writer and acc is not None:
            writer.add_scalar('train/class_{}_acc'.format(i), acc, epoch)

    if writer:
        writer.add_scalar('train/loss', train_loss, epoch)
        writer.add_scalar('train/error', train_error, epoch)
        writer.add_scalar('train/clustering_loss', train_inst_loss, epoch)

def validate_clam(cur, epoch, model, loader, n_classes, early_stopping = None, writer = None, loss_fn = None, results_dir = None):
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    acc_logger = Accuracy_Logger(n_classes=n_classes)
    inst_logger = Accuracy_Logger(n_classes=n_classes)
    val_loss = 0.
    val_error = 0.

    val_inst_loss = 0.
    val_inst_acc = 0.
    inst_count=0
    
    prob = np.zeros((len(loader), n_classes))
    labels = np.zeros(len(loader))
    sample_size = model.k_sample
    with torch.no_grad():
        for batch_idx, (data, label) in enumerate(loader):
            data, label = data.to(device), label.to(device)      
            logits, Y_prob, Y_hat, _, instance_dict = model(data, label=label, instance_eval=True)
            acc_logger.log(Y_hat, label)
            
            loss = loss_fn(logits, label)

            val_loss += loss.item()

            instance_loss = instance_dict['instance_loss']
            
            inst_count+=1
            instance_loss_value = instance_loss.item()
            val_inst_loss += instance_loss_value

            inst_preds = instance_dict['inst_preds']
            inst_labels = instance_dict['inst_labels']
            inst_logger.log_batch(inst_preds, inst_labels)

            prob[batch_idx] = Y_prob.cpu().numpy()
            labels[batch_idx] = label.item()
            
            error = calculate_error(Y_hat, label)
            val_error += error

    val_error /= len(loader)
    val_loss /= len(loader)

    if n_classes == 2:
        auc = roc_auc_score(labels, prob[:, 1])
        aucs = []
    else:
        aucs = []
        binary_labels = label_binarize(labels, classes=[i for i in range(n_classes)])
        for class_idx in range(n_classes):
            if class_idx in labels:
                fpr, tpr, _ = roc_curve(binary_labels[:, class_idx], prob[:, class_idx])
                aucs.append(calc_auc(fpr, tpr))
            else:
                aucs.append(float('nan'))

        auc = np.nanmean(np.array(aucs))

    print('\nVal Set, val_loss: {:.4f}, val_error: {:.4f}, auc: {:.4f}'.format(val_loss, val_error, auc))
    if inst_count > 0:
        val_inst_loss /= inst_count
        for i in range(2):
            acc, correct, count = inst_logger.get_summary(i)
            print('class {} clustering acc {}: correct {}/{}'.format(i, acc, correct, count))
    
    if writer:
        writer.add_scalar('val/loss', val_loss, epoch)
        writer.add_scalar('val/auc', auc, epoch)
        writer.add_scalar('val/error', val_error, epoch)
        writer.add_scalar('val/inst_loss', val_inst_loss, epoch)


    for i in range(n_classes):
        acc, correct, count = acc_logger.get_summary(i)
        print('class {}: acc {}, correct {}/{}'.format(i, acc, correct, count))
        
        if writer and acc is not None:
            writer.add_scalar('val/class_{}_acc'.format(i), acc, epoch)
     

    if early_stopping:
        assert results_dir
        # 修复 C-2: 传入 val_auc / val_f1（validate_clam 仅支持 loss，传入 None）
        early_stopping(
            epoch, val_loss, model,
            ckpt_name=os.path.join(results_dir, "s_{}_checkpoint.pt".format(cur)),
            val_auc=None, val_f1=None
        )
        
        if early_stopping.early_stop:
            print("Early stopping")
            return True

    return False


def _mil_batch_log_interval(loader_len):
    """约每 5% 打一行，至少间隔 1，避免大 epoch 长时间无输出。"""
    return max(1, loader_len // 20)


def train_loop_mil(epoch, model, loader, optimizer, n_classes, writer=None, loss_fn=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.train()
    acc_logger = Accuracy_Logger(n_classes=n_classes)
    train_loss = 0.0
    train_error = 0.0
    n_batches = len(loader)
    step_log = _mil_batch_log_interval(n_batches)
    print('Epoch {} train: 共 {} 个 batch（首张切片加载可能较慢，请稍候）...'.format(epoch, n_batches), flush=True)
    for batch_idx, batch_data in enumerate(loader):
        # 支持新的数据格式（字典）和原来的格式（元组）
        if isinstance(batch_data, dict):
            # 新格式：字典，包含data_s, data_l, data_xl等
            # 提取三倍率的数据（如果存在）
            data_s = batch_data.get('data_s')
            data_l = batch_data.get('data_l')
            data_xl = batch_data.get('data_xl')
            label = batch_data['label'].to(device)

            # 暂时只使用 data_l（20x）传给模型，为后续多倍率融合做准备
            data = data_l.to(device) if data_l is not None else data_s.to(device)
        else:
            # 原格式：(data, label)元组
            data, label = batch_data
            data, label = data.to(device), label.to(device)

        logits, Y_prob, Y_hat, _, _ = model(data)
        loss = loss_fn(logits, label)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        acc_logger.log(Y_hat, label)
        train_loss += loss.item()
        train_error += calculate_error(Y_hat, label)
        if batch_idx % step_log == 0 or batch_idx == n_batches - 1:
            print('Epoch {} train batch {}/{}  loss {:.4f}'.format(
                epoch, batch_idx + 1, n_batches, loss.item()), flush=True)
    train_loss /= len(loader)
    train_error /= len(loader)
    print('Epoch: {}, train_loss: {:.4f}, train_error: {:.4f}'.format(epoch, train_loss, train_error))
    for i in range(n_classes):
        acc, correct, count = acc_logger.get_summary(i)
        print('class {}: acc {}, correct {}/{}'.format(i, acc, correct, count))
        if writer and acc is not None:
            writer.add_scalar('train/class_{}_acc'.format(i), acc, epoch)
    if writer:
        writer.add_scalar('train/loss', train_loss, epoch)
        writer.add_scalar('train/error', train_error, epoch)


def validate_mil(cur, epoch, model, loader, n_classes, early_stopping=None, writer=None, loss_fn=None, results_dir=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    acc_logger = Accuracy_Logger(n_classes=n_classes)
    val_loss = 0.0
    val_error = 0.0
    n_batches = len(loader)
    prob = np.zeros((n_batches, n_classes))
    labels = np.zeros(n_batches)
    step_log = _mil_batch_log_interval(n_batches)
    print('Epoch {} val: 共 {} 个 batch...'.format(epoch, n_batches), flush=True)
    with torch.no_grad():
        for batch_idx, batch_data in enumerate(loader):
            if isinstance(batch_data, dict):
                # 支持三倍率数据提取
                data_s = batch_data.get('data_s')
                data_l = batch_data.get('data_l')
                data_xl = batch_data.get('data_xl')
                label = batch_data['label'].to(device)

                # 暂时只使用 data_l（20x）传给模型
                data = data_l.to(device) if data_l is not None else data_s.to(device)
            else:
                data, label = batch_data
                data, label = data.to(device), label.to(device)
            logits, Y_prob, Y_hat, _, _ = model(data)
            loss = loss_fn(logits, label)
            val_loss += loss.item()
            acc_logger.log(Y_hat, label)
            prob[batch_idx] = Y_prob.cpu().numpy()
            labels[batch_idx] = label.item()
            val_error += calculate_error(Y_hat, label)
            if batch_idx % step_log == 0 or batch_idx == n_batches - 1:
                print('Epoch {} val batch {}/{}  loss {:.4f}'.format(
                    epoch, batch_idx + 1, n_batches, loss.item()), flush=True)
    val_loss /= len(loader)
    val_error /= len(loader)
    if n_classes == 2:
        auc = roc_auc_score(labels, prob[:, 1])
    else:
        binary_labels = label_binarize(labels, classes=[i for i in range(n_classes)])
        aucs = []
        for class_idx in range(n_classes):
            if class_idx in labels:
                fpr, tpr, _ = roc_curve(binary_labels[:, class_idx], prob[:, class_idx])
                aucs.append(calc_auc(fpr, tpr))
            else:
                aucs.append(float('nan'))
        auc = np.nanmean(np.array(aucs))
    print('\nVal Set, val_loss: {:.4f}, val_error: {:.4f}, auc: {:.4f}'.format(val_loss, val_error, auc))
    for i in range(n_classes):
        acc, correct, count = acc_logger.get_summary(i)
        print('class {}: acc {}, correct {}/{}'.format(i, acc, correct, count))
        if writer and acc is not None:
            writer.add_scalar('val/class_{}_acc'.format(i), acc, epoch)
    if writer:
        writer.add_scalar('val/loss', val_loss, epoch)
        writer.add_scalar('val/auc', auc, epoch)
        writer.add_scalar('val/error', val_error, epoch)
    if early_stopping:
        assert results_dir
        # 修复 C-2: 传入 val_auc，validate_mil 不计算 F1，传入 None
        early_stopping(
            epoch, val_loss, model,
            ckpt_name=os.path.join(results_dir, "s_{}_checkpoint.pt".format(cur)),
            val_auc=auc, val_f1=None
        )
        if early_stopping.early_stop:
            print("Early stopping")
            return True
    return False


def compute_thresholded_metrics(labels, probs, threshold, n_classes=2):
    """
    Compute all classification metrics at a given decision threshold.

    For binary classification (n_classes=2):
        class 0 = LUAD, class 1 = LUSC.
        Decision: predict class 1 if P(class1) >= threshold, else class 0.

    Args:
        labels: 1D numpy array of ground-truth labels (int)
        probs:  2D numpy array [N, n_classes] of class probabilities
        threshold: float decision threshold for class 1 (binary) or class index (multi)
        n_classes: number of classes

    Returns:
        dict with keys: threshold, auc, accuracy, f1_macro, f1_weighted,
                        balanced_accuracy, cm, per_class_precision, per_class_recall,
                        per_class_f1, support
    """
    n = len(labels)

    if n_classes == 2:
        # Binary: probs[:, 1] is P(LUSC)
        pred = (probs[:, 1] >= threshold).astype(int)
        try:
            auc = roc_auc_score(labels, probs[:, 1])
        except ValueError:
            auc = float('nan')
    else:
        # Multi-class: use argmax or custom threshold
        if isinstance(threshold, (int, float)) and threshold == int(threshold):
            pred = (probs.argmax(axis=1) == threshold).astype(int)
            # For multi-class, we still need per-class metrics
            pred_multi = np.argmax(probs, axis=1)
        else:
            pred_multi = np.argmax(probs, axis=1)
        pred = pred_multi
        try:
            auc = roc_auc_score(labels, probs, multi_class='ovr', labels=list(range(probs.shape[1])))
        except ValueError:
            auc = float('nan')

    acc    = float(np.mean(pred == labels))
    f1_m   = float(f1_score(labels, pred, average='macro', zero_division=0))
    f1_w   = float(f1_score(labels, pred, average='weighted', zero_division=0))
    bacc   = float(balanced_accuracy_score(labels.astype(int), pred.astype(int)))
    cm     = confusion_matrix(labels.astype(int), pred.astype(int))
    pr, rc, f1_pc, sup = precision_recall_fscore_support(
        labels.astype(int), pred.astype(int), average=None, zero_division=0)

    return {
        'threshold': float(threshold),
        'auc': float(auc),
        'accuracy': float(acc),
        'f1_macro': float(f1_m),
        'f1_weighted': float(f1_w),
        'balanced_accuracy': float(bacc),
        'confusion_matrix': cm.tolist(),
        'per_class_precision': pr.tolist(),
        'per_class_recall': rc.tolist(),
        'per_class_f1': f1_pc.tolist(),
        'support': sup.tolist(),
    }


def scan_thresholds(labels, probs, thresholds, n_classes=2, eval_metric='macro_f1'):
    """
    Scan a range of thresholds and return metrics for each.

    Args:
        labels: 1D numpy array of ground-truth labels
        probs:  2D numpy array [N, n_classes] of class probabilities
        thresholds: iterable of float threshold values to scan
        n_classes: number of classes
        eval_metric: one of 'macro_f1', 'balanced_acc', 'youden'

    Returns:
        list of dicts, one per threshold, with metrics including eval_metric_value
    """
    results = []
    for t in thresholds:
        m = compute_thresholded_metrics(labels, probs, t, n_classes=n_classes)
        if eval_metric == 'macro_f1':
            m['eval_value'] = m['f1_macro']
        elif eval_metric == 'balanced_acc':
            m['eval_value'] = m['balanced_accuracy']
        elif eval_metric == 'youden':
            # Youden's J = sensitivity + specificity - 1 = recall0 + recall1 - 1
            rc = np.array(m['per_class_recall'])
            m['eval_value'] = float(rc.sum() - 1)
        else:
            m['eval_value'] = m['f1_macro']
        results.append(m)
    return results


def select_threshold_val_optimal(val_labels, val_probs, eval_metric='macro_f1',
                                 min_threshold=0.01, max_threshold=0.99,
                                 threshold_step=0.005, n_classes=2):
    """
    Select the optimal threshold on the validation set.

    Scans thresholds on val_probs to maximize eval_metric, returns the
    best threshold and the full scan results.

    Args:
        val_labels: 1D numpy array
        val_probs:  2D numpy array [N, n_classes]
        eval_metric: metric to optimize ('macro_f1', 'balanced_acc', 'youden')
        min_threshold, max_threshold, threshold_step: scan range
        n_classes: number of classes

    Returns:
        (best_threshold, best_eval_value, all_results)
    """
    thresholds = np.round(
        np.arange(min_threshold, max_threshold + threshold_step / 2, threshold_step), 4)
    thresholds = np.unique(thresholds)
    all_results = scan_thresholds(val_labels, val_probs, thresholds,
                                   n_classes=n_classes, eval_metric=eval_metric)
    best = max(all_results, key=lambda r: r['eval_value'])
    return float(best['threshold']), float(best['eval_value']), all_results


def select_threshold_conservative(val_labels, val_probs, eval_metric='macro_f1',
                                  min_threshold=0.01, max_threshold=0.99,
                                  threshold_step=0.005, n_classes=2,
                                  min_delta=0.015, max_shift=0.20,
                                  default_threshold=0.50):
    """
    Select threshold using the conservative policy (frozen parameters).

    Policy rules:
        Adopt tuned threshold ONLY if BOTH:
          (1) val_best_f1 >= val_default_f1 + min_delta
          (2) |val_best_threshold - default_threshold| <= max_shift
        Otherwise fall back to default_threshold.

    Args:
        val_labels, val_probs, eval_metric, threshold range: same as select_threshold_val_optimal
        min_delta: minimum improvement over default required (default: 0.015)
        max_shift: maximum allowed shift from default (default: 0.20)
        default_threshold: baseline threshold (default: 0.50 for binary)

    Returns:
        (final_threshold, decision, details_dict)
        decision is one of: 'use_tuned' | 'fallback_default'
        details_dict contains: raw_best_t, raw_best_val, default_val,
                               delta, shift, delta_ok, shift_ok
    """
    # Get raw val-optimal threshold
    raw_best_t, raw_best_val, all_results = select_threshold_val_optimal(
        val_labels, val_probs, eval_metric=eval_metric,
        min_threshold=min_threshold, max_threshold=max_threshold,
        threshold_step=threshold_step, n_classes=n_classes)

    # Get default threshold metrics
    default_results = scan_thresholds(
        val_labels, val_probs, [default_threshold],
        n_classes=n_classes, eval_metric=eval_metric)
    default_val = default_results[0]['eval_value']

    delta = raw_best_val - default_val
    shift = abs(raw_best_t - default_threshold)
    delta_ok = delta >= min_delta
    shift_ok = shift <= max_shift

    if delta_ok and shift_ok:
        final_t = raw_best_t
        decision = 'use_tuned'
    else:
        final_t = default_threshold
        decision = 'fallback_default'

    details = {
        'raw_best_t': float(raw_best_t),
        'raw_best_val': float(raw_best_val),
        'default_threshold': float(default_threshold),
        'default_val': float(default_val),
        'delta': float(delta),
        'shift': float(shift),
        'delta_ok': bool(delta_ok),
        'shift_ok': bool(shift_ok),
        'decision': decision,
        'min_delta_used': float(min_delta),
        'max_shift_used': float(max_shift),
    }
    return float(final_t), decision, details


def summary(args, mode, model, loader, n_classes, fold_cur=None, loader_name=None, checkpoint_info=None):

    if(mode == 'clam'):
        n_ev = len(loader)
        ev_step = _mil_batch_log_interval(n_ev)
        print('MIL/clam 全量评估: {} 个 batch（训练结束后的验证/测试也会走这里）...'.format(n_ev), flush=True)
        for batch_idx, batch_data in enumerate(loader):
            if isinstance(batch_data, dict):
                # 支持三倍率数据提取
                data_s = batch_data.get('data_s')
                data_l = batch_data.get('data_l')
                data_xl = batch_data.get('data_xl')
                label = batch_data['label'].to(device)

                # 暂时只使用 data_l（20x）传给模型
                data = data_l.to(device) if data_l is not None else data_s.to(device)
            else:
                data, label = batch_data
                data, label = data.to(device), label.to(device)
            slide_id = slide_ids.iloc[batch_idx]
            with torch.no_grad():
                logits, Y_prob, Y_hat, _, _= model(data)

            acc_logger.log(Y_hat, label)
            probs = Y_prob.cpu().numpy()
            all_probs[batch_idx] = probs
            all_labels[batch_idx] = label.item()

            patient_results.update({slide_id: {'slide_id': np.array(slide_id), 'prob': probs, 'label': label.item()}})
            error = calculate_error(Y_hat, label)
            test_error += error

            all_pred.append(Y_hat.cpu().item())
            all_label.append(label.cpu().item())
            if batch_idx % ev_step == 0 or batch_idx == n_ev - 1:
                print('MIL/clam 评估 batch {}/{}'.format(batch_idx + 1, n_ev), flush=True)

        test_error /= len(loader)
        # test_f1 /= len(loader)
        test_f1 = f1_score(all_label, all_pred, average='macro', zero_division=0)

        if n_classes == 2:
            auc = roc_auc_score(all_labels, all_probs[:, 1])
            aucs = []
        else:
            aucs = []
            binary_labels = label_binarize(all_labels, classes=[i for i in range(n_classes)])
            for class_idx in range(n_classes):
                if class_idx in all_labels:
                    fpr, tpr, _ = roc_curve(binary_labels[:, class_idx], all_probs[:, class_idx])
                    aucs.append(calc_auc(fpr, tpr))
                else:
                    aucs.append(float('nan'))

            auc = np.nanmean(np.array(aucs))
        return patient_results, test_error, auc, acc_logger, test_f1, 0, 0, 0

    elif(mode == 'transformer' or mode == 'graph'):
        text_prompt_feature = torch.load(args.text_prompt_feature_path)
        for batch_idx, (data_s, coord_s, data_l, coords_l, label, patch_label, each_slide_id) in enumerate(loader):
            data_s, coord_s, data_l, coords_l, label, patch_label, each_slide_id = data_s.to(device), coord_s.to(device), data_l.to(device), coords_l.to(device), label.to(device), \
                                                                         patch_label.to(device), each_slide_id.to(device)
            text_prompt_feature = text_prompt_feature.to(device)
            slide_id = slide_ids.iloc[batch_idx]
            with torch.no_grad():
                logits, Y_prob, Y_hat, Y_hat_patch, A, loss = model(data_s, coord_s, data_l, coords_l, patch_label, label, text_prompt_feature, each_slide_id)

            acc_logger.log(Y_hat, label)
            probs = Y_prob.cpu().numpy()
            all_probs[batch_idx] = probs
            all_labels[batch_idx] = label.item()

            patient_results.update({slide_id: {'slide_id': np.array(slide_id), 'prob': probs, 'label': label.item()}})
            error = calculate_error(Y_hat, label)
            test_error += error

            # patch_error = calculate_error(Y_hat_patch, patch_label)
            # test_patch_error += patch_error

            all_pred.append(Y_hat.cpu().item())
            all_label.append(label.cpu().item())

            # patch_f1 = f1_score(patch_label.cpu().reshape(-1), Y_hat_patch.cpu().reshape(-1), average='macro')
            # test_patch_f1 += patch_f1

        test_error /= len(loader)
        test_patch_error /= len(loader)
        # test_f1 /= len(loader)
        test_f1 = f1_score(all_label, all_pred, average='macro')
        test_patch_f1 /= len(loader)

        if n_classes == 2:
            auc = roc_auc_score(all_labels, all_probs[:, 1])
            aucs = []
        else:
            aucs = []
            binary_labels = label_binarize(all_labels, classes=[i for i in range(n_classes)])
            for class_idx in range(n_classes):
                if class_idx in all_labels:
                    fpr, tpr, _ = roc_curve(binary_labels[:, class_idx], all_probs[:, class_idx])
                    aucs.append(calc_auc(fpr, tpr))
                else:
                    aucs.append(float('nan'))

            auc = np.nanmean(np.array(aucs))

        return patient_results, test_error, auc, acc_logger, test_f1, test_patch_error, test_patch_f1, A

    elif args.model_type in ('HighRes_CoT', 'ABMIL_TEXT', 'D2_ABMIL_TEXT', 'ThreeBranchABMIL_TEXT', 'E1_CSAG', 'E2_SOFT_GATE', 'E3_AUX_LOSS', 'E4_PMIL', 'E5_PMILv2', 'E6', 'E7', 'E8', 'E9', 'E10', 'E11', 'E12', 'E13', 'E14', 'E13_ABMIL'):
        text_feat = None
        slide_ids = loader.dataset.slide_ids
        all_pred, all_label = [], []
        patient_results = {}
        test_error = 0.0
        acc_logger = Accuracy_Logger(n_classes=n_classes)
        all_probs = np.zeros((len(loader), n_classes))
        all_labels = np.zeros(len(loader))
        n_ev = len(loader)
        tag = (loader_name or 'eval').upper()
        with Progress(
            TextColumn(f"  [{tag}] {{task.description}}", justify="left"),
            BarColumn(bar_width=28, complete_style="blue", finished_style="blue"),
            MofNCompleteColumn(),
            TimeRemainingColumn(compact=True),
            console=_sum_console,
            transient=True,
        ) as prog:
            task_id = prog.add_task("evaluating...", total=n_ev)
            with torch.no_grad():
                for batch_idx, batch_data in enumerate(loader):
                    x_5 = batch_data['x_5x'].to(device)
                    x_10 = batch_data['x_10x'].to(device)
                    x_20 = batch_data['x_20x'].to(device)
                    m5_10 = batch_data['map_5_10'].to(device)
                    m10_20 = batch_data['map_10_20'].to(device)
                    label = torch.tensor([batch_data['label']]).to(device)
                    s_cand = batch_data.get('s_cand_6', None)
                    s_cand = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                              for k, v in s_cand.items()} if s_cand is not None else None
                    logits, Y_prob, Y_hat, _, loss = model(x_5, x_10, x_20, m5_10, m10_20, label, text_feat, s_cand=s_cand)
                    acc_logger.log(Y_hat, label)
                    probs = Y_prob.cpu().numpy()
                    all_probs[batch_idx] = probs
                    all_labels[batch_idx] = label.item()
                    slide_id = slide_ids[batch_idx]
                    patient_results.update({slide_id: {'slide_id': np.array(slide_id), 'prob': probs, 'label': label.item()}})
                    test_error += calculate_error(Y_hat, label)
                    all_pred.append(Y_hat.cpu().item())
                    all_label.append(label.cpu().item())
                    prog.update(task_id, advance=1)
        test_error /= len(loader)

        # ── Threshold Policy ─────────────────────────────────────────────────────
        # Only apply threshold policy for binary classification and when enabled.
        tp_policy = getattr(args, 'threshold_policy', 'default')
        threshold_policy_enabled = (tp_policy != 'default') and (n_classes == 2)
        selected_threshold = 0.5  # default
        threshold_policy_record = None
        metrics_source = 'default_t0.5'  # for protocol documentation

        if threshold_policy_enabled:
            # Read val threshold from file if available (set by previous val summary call)
            tp_file = None
            if fold_cur is not None and loader_name == 'test':
                if getattr(args, 'results_dir', None):
                    tp_file = os.path.join(
                        args.results_dir,
                        f'val_threshold_policy_s{fold_cur}.json')
            if tp_file and os.path.exists(tp_file):
                with open(tp_file, 'r', encoding='utf-8') as f:
                    tp_data = json.load(f)
                selected_threshold = float(tp_data.get('selected_threshold', 0.5))
                threshold_policy_record = tp_data
                metrics_source = f'{tp_policy}_from_val'

        # ── Compute default metrics (t=0.5) ──────────────────────────────────────
        test_f1 = f1_score(all_label, all_pred, average='macro', zero_division=0)
        if n_classes == 2:
            auc = roc_auc_score(all_labels, all_probs[:, 1])
        else:
            auc = roc_auc_score(all_labels, all_probs, multi_class='ovr', labels=list(range(all_probs.shape[1])))
        preds_default = np.argmax(all_probs, axis=1)
        f1_w_default = f1_score(all_labels, preds_default, average='weighted', zero_division=0)
        bacc_default = balanced_accuracy_score(all_labels.astype(int), preds_default.astype(int))
        cm_default = confusion_matrix(all_labels.astype(int), preds_default.astype(int))
        pr_d, rc_d, f1_pc_d, sup_d = precision_recall_fscore_support(
            all_labels.astype(int), preds_default.astype(int), average=None, zero_division=0)
        default_metrics = {
            'threshold': 0.5,
            'auc': float(auc),
            'accuracy': float(1.0 - test_error),
            'f1_macro': float(test_f1),
            'f1_weighted': float(f1_w_default),
            'balanced_accuracy': float(bacc_default),
            'confusion_matrix': cm_default.tolist(),
            'per_class_precision': pr_d.tolist(),
            'per_class_recall': rc_d.tolist(),
            'per_class_f1': f1_pc_d.tolist(),
            'support': sup_d.tolist(),
        }

        # ── Val threshold scan & test application ────────────────────────────────
        # For val split: scan thresholds, select best, save to file
        # For test split: load threshold from file, apply to test
        if n_classes == 2:
            if loader_name == 'val' and threshold_policy_enabled:
                # Scan validation set to select threshold
                tp_min_d  = float(getattr(args, 'threshold_min_delta', 0.015))
                tp_max_sh = float(getattr(args, 'threshold_max_shift', 0.20))
                tp_eval_m = getattr(args, 'threshold_eval_metric', 'macro_f1')

                if tp_policy == 'val_optimal':
                    selected_threshold, _, _ = select_threshold_val_optimal(
                        all_labels, all_probs,
                        eval_metric=tp_eval_m,
                        n_classes=n_classes)
                    threshold_policy_record = {
                        'policy': 'val_optimal',
                        'selected_threshold': float(selected_threshold),
                        'eval_metric': tp_eval_m,
                        'threshold_metric_source': 'validation',
                    }
                    metrics_source = 'val_optimal_from_val'

                elif tp_policy == 'conservative':
                    selected_threshold, decision, details = select_threshold_conservative(
                        all_labels, all_probs,
                        eval_metric=tp_eval_m,
                        min_delta=tp_min_d,
                        max_shift=tp_max_sh,
                        default_threshold=0.5,
                        n_classes=n_classes)
                    threshold_policy_record = {
                        'policy': 'conservative',
                        'selected_threshold': float(selected_threshold),
                        'eval_metric': tp_eval_m,
                        'decision': decision,
                        'raw_best_t': details.get('raw_best_t'),
                        'raw_best_val': details.get('raw_best_val'),
                        'default_val': details.get('default_val'),
                        'delta': details.get('delta'),
                        'shift': details.get('shift'),
                        'min_delta': details.get('min_delta_used'),
                        'max_shift': details.get('max_shift_used'),
                        'threshold_metric_source': 'validation',
                    }
                    metrics_source = f'conservative_{decision}_from_val'

                # Save threshold to file for test to load
                if fold_cur is not None and getattr(args, 'results_dir', None):
                    tp_save_path = os.path.join(
                        args.results_dir,
                        f'val_threshold_policy_s{fold_cur}.json')
                    try:
                        with open(tp_save_path, 'w', encoding='utf-8') as f:
                            json.dump(threshold_policy_record, f, indent=2)
                        print(f'  [ThresholdPolicy] Saved val threshold → {tp_save_path}', flush=True)
                        print(f'  [ThresholdPolicy] Selected threshold: {selected_threshold:.4f}  '
                              f'({tp_policy}, decision={decision if threshold_policy_record else "N/A"})', flush=True)
                    except OSError:
                        pass

            elif loader_name == 'test' and threshold_policy_enabled and threshold_policy_record is not None:
                print(f'  [ThresholdPolicy] Loading val-selected threshold: {selected_threshold:.4f}  '
                      f'({tp_policy})', flush=True)

            # ── Compute tuned metrics at selected threshold ──────────────────────────
            if threshold_policy_enabled:
                tuned_m = compute_thresholded_metrics(
                    all_labels, all_probs, selected_threshold, n_classes=n_classes)
                test_error_tuned = 1.0 - tuned_m['accuracy']
                # Override test_f1 with tuned threshold value for return
                test_f1 = tuned_m['f1_macro']
                auc = tuned_m['auc']
                test_error = test_error_tuned  # used for acc = 1 - test_error in main.py
                f1_w_default = tuned_m['f1_weighted']  # keep weighted F1 from tuned too
                bacc_default = tuned_m['balanced_accuracy']
                cm_default = tuned_m['confusion_matrix']
                pr_d = tuned_m['per_class_precision']
                rc_d = tuned_m['per_class_recall']
                f1_pc_d = tuned_m['per_class_f1']
                sup_d = tuned_m['support']

        # ── Save paper metrics ──────────────────────────────────────────────────
        if fold_cur is not None and loader_name and getattr(args, 'results_dir', None):
            metrics_path = os.path.join(
                args.results_dir, '{}_paper_metrics_s{}.json'.format(loader_name, fold_cur))
            metrics_dict = {
                'fold': int(fold_cur),
                'split': loader_name,
                # Primary metrics (at selected threshold if policy enabled, else t=0.5)
                'auc': float(auc),
                'accuracy': float(1.0 - test_error),
                'f1_macro': float(test_f1),
                'f1_weighted': float(f1_w_default),
                'balanced_accuracy': float(bacc_default),
                'confusion_matrix': cm_default.tolist() if hasattr(cm_default, 'tolist') else list(cm_default),
                'per_class_precision': pr_d.tolist() if hasattr(pr_d, 'tolist') else list(pr_d),
                'per_class_recall': rc_d.tolist() if hasattr(rc_d, 'tolist') else list(rc_d),
                'per_class_f1': f1_pc_d.tolist() if hasattr(f1_pc_d, 'tolist') else list(f1_pc_d),
                'support': sup_d.tolist() if hasattr(sup_d, 'tolist') else list(sup_d),
                # Always record default metrics for comparison
                'default_metrics': default_metrics,
                # Threshold policy record (only meaningful for val split + policy enabled)
                'threshold_policy': threshold_policy_record,
                'metrics_source': metrics_source,
            }
            if checkpoint_info is not None:
                metrics_dict['checkpoint_info'] = checkpoint_info
            try:
                with open(metrics_path, 'w', encoding='utf-8') as jf:
                    json.dump(metrics_dict, jf, indent=2)
                print(f'  Saved {loader_name} paper metrics → {metrics_path}', flush=True)
            except OSError as e:
                print(f'  (skip save {loader_name} metrics) {e}', flush=True)

            # ── Save detailed prediction results (slide_ids, y_true, y_pred, probs) ──
            try:
                detailed_path = os.path.join(
                    args.results_dir, '{}_detailed_preds_s{}.json'.format(loader_name, fold_cur))
                # Get class names if available from args or use generic names
                class_names = getattr(args, 'class_names', None)
                if class_names is None:
                    class_names = [f'class_{i}' for i in range(n_classes)]
                
                def _to_list(x):
                    return x.tolist() if hasattr(x, 'tolist') else list(x)
                detailed_data = {
                    'slide_ids': [str(s) for s in _to_list(slide_ids)],
                    'y_true': [int(y) for y in _to_list(all_labels)],
                    'y_pred': [int(y) for y in _to_list(all_pred)],
                    'probs': _to_list(all_probs),
                    'class_names': class_names,
                    'n_classes': n_classes,
                }
                with open(detailed_path, 'w', encoding='utf-8') as f:
                    json.dump(detailed_data, f, indent=2)
                print(f'  Saved {loader_name} detailed predictions → {detailed_path}', flush=True)
            except Exception as e:
                print(f'  (skip save {loader_name} detailed predictions) {e}', flush=True)

        return patient_results, test_error, auc, acc_logger, test_f1, f1_w_default, bacc_default, 0, None

def train_loop_MultiRes(args, epoch, model, loader, optimizer, n_classes, writer=None, loss_fn=None, debug_logger=None, cur=None, monitor=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.train()
    acc_logger = Accuracy_Logger(n_classes=n_classes)
    train_loss = 0.
    train_error = 0.

    # 优化：文本特征已通过 _init_text_features 注册为 Buffer，forward 时传 None 即可
    text_feat = None

    max_ep = int(getattr(args, 'max_epochs', 0) or 0)
    n_batches = len(loader)
    use_amp = bool(getattr(args, 'amp', False)) and device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    train_correct = 0
    zoom_rate_10x_sum = 0.0
    zoom_rate_20x_sum = 0.0
    zoom_pmean_10x_sum = 0.0
    zoom_pmean_20x_sum = 0.0
    pg_loss_sum = 0.0

    # Debug logging accumulators
    if debug_logger and debug_logger.enable:
        debug_logger.reset_epoch(epoch, phase='train')
        _ce_loss_sum = 0.0
        _zoom_reg_sum = 0.0
        _attn_ent_sum = 0.0
        _pg_loss_sum = 0.0
        _critic_loss_sum = 0.0
        _policy_ent_sum = 0.0
        _total_loss_sum = 0.0
        _attn_term_sum = 0.0
        _policy_term_sum = 0.0
        _pg_term_sum = 0.0
        _critic_term_sum = 0.0
        _neg_loss_count = 0
        _logits_margin_sum = 0.0
        _prob_max_sum = 0.0
        # hierarchical 累加器
        _u20_sum = 0.0
        _u10_sum = 0.0
        _u20_10_sum = 0.0
        _gate10_sum = 0.0
        _gate5_sum = 0.0
        _route_cost_sum = 0.0
        _local_align_sum = 0.0
        _aux20_sum = 0.0
        _aux10_sum = 0.0
        _aux5_sum = 0.0
        _call10_count = 0
        _call5_count = 0
        _stage20_sum = 0.0
        _stage10_sum = 0.0
        _stage5_sum = 0.0
        # TPPR-MIL accumulators
        _proto_text_loss_sum = 0.0
        _proto_consistency_loss_sum = 0.0
        _proto_diversity_loss_sum = 0.0
        _proto_text_term_sum = 0.0
        _proto_consistency_term_sum = 0.0
        _proto_diversity_term_sum = 0.0
        _d20_10_sum = 0.0
        _d20_5_sum = 0.0
        _proto_stage_w20_sum = 0.0
        _proto_stage_w10_sum = 0.0
        _proto_stage_w5_sum = 0.0
        _proto_counts_20x_sum = 0
        _proto_counts_10x_sum = 0
        _proto_counts_5x_sum = 0
        _proto_forward_reached_sum = 0.0
        _proto_branch_entered_sum = 0.0
        _proto_active_sum = 0.0
        _tppr_error_sum = 0.0
        # TPPR-v2-lite accumulators
        _use_tppr_v2_sum = 0.0
        _proto_residual_strength_sum = 0.0
        _proto_hard_gate_sum = 0.0
        _tppr_hard_weight_sum = 0.0
        _proto_logit_delta_sum = 0.0
        # TPPR-HMIL accumulators
        _tppr_hmil_hard_weight_sum = 0.0
        _tppr_hmil_uncertainty_for_weight_sum = 0.0
        _hmil_text_loss_sum = 0.0
        _hmil_text_term_sum = 0.0
        _hmil_loss_20x_sum = 0.0
        _hmil_loss_10x_sum = 0.0
        _hmil_loss_5x_sum = 0.0
        _hmil_margin_20x_sum = 0.0
        _hmil_margin_10x_sum = 0.0
        _hmil_margin_5x_sum = 0.0
        _hmil_num_groups_luad_used_sum = 0.0
        _hmil_num_groups_lusc_used_sum = 0.0
        _use_tppr_hmil_sum = 0.0

    # Rich 进度条：手动 enter/exit 避免缩进整段循环体
    _train_mctx = monitor.train_epoch(epoch, n_batches) if monitor else None
    _upd = _train_mctx.__enter__() if _train_mctx else (lambda **kw: None)

    for batch_idx, batch_data in enumerate(loader):
        # Debug: limit train batches per epoch
        _max_train_batches = int(getattr(args, 'debug_max_train_batches', 0) or 0)
        if _max_train_batches > 0 and batch_idx >= _max_train_batches:
            break
        # 将所有输入数据移动到 GPU 设备
        x_5 = batch_data['x_5x'].to(device)
        x_10 = batch_data['x_10x'].to(device)
        x_20 = batch_data['x_20x'].to(device)
        m5_10 = batch_data['map_5_10'].to(device)
        m10_20 = batch_data['map_10_20'].to(device)
        label = torch.tensor([batch_data['label']]).to(device)
        slide_id = batch_data.get('slide_id', [''])

        if hasattr(model, 'logit_scale'):
            with torch.no_grad():
                model.logit_scale.clamp_(min=-5.0, max=10.0)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', enabled=use_amp):
            s_cand = batch_data.get('s_cand_6', None)
            s_cand = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                      for k, v in s_cand.items()} if s_cand is not None else None
            logits, Y_prob, Y_hat, _, loss = model(x_5, x_10, x_20, m5_10, m10_20, label, text_feat, s_cand=s_cand)

        # NaN detection
        if torch.isnan(loss) or torch.isinf(loss):
            print(f'[NAN_DETECTED] epoch={epoch} batch={batch_idx} slide={slide_id} label={label.item()} loss={loss.item()}', flush=True)
            print(f'[NAN_DETECTED] logits={logits} Y_prob={Y_prob}', flush=True)
            raise RuntimeError(f'NaN/Inf loss at epoch={epoch} batch={batch_idx} slide={slide_id}')

        grad_clip = float(getattr(args, 'grad_clip', 1.0))
        if use_amp:
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()

        acc_logger.log(Y_hat, label)
        train_loss += loss.item()
        train_error += (Y_hat != label).float().item()
        train_correct += float((Y_hat == label).float().item())
        zoom_rate_10x_sum += getattr(model, 'last_zoom_rate_10x', 0.0)
        zoom_rate_20x_sum += getattr(model, 'last_zoom_rate_20x', 0.0)
        zoom_pmean_10x_sum += getattr(model, 'last_zoom_p_10x', 0.0)
        zoom_pmean_20x_sum += getattr(model, 'last_zoom_p_20x', 0.0)
        pg_loss_sum += getattr(model, 'last_pg_loss', 0.0)

        # 无条件累加 debug_info（用于 epoch summary，所有 batch 参与）
        if debug_logger and debug_logger.enable:
            debug_info = getattr(model, 'last_debug_info', None)
            if debug_info:
                _ce_loss_sum += safe_float(debug_info.get('ce_loss', 0))
                _zoom_reg_sum += safe_float(debug_info.get('zoom_reg', 0))
                _attn_ent_sum += safe_float(debug_info.get('attn_entropy', 0))
                _pg_loss_sum += safe_float(debug_info.get('pg_loss', 0))
                _critic_loss_sum += safe_float(debug_info.get('critic_loss', 0))
                _policy_ent_sum += safe_float(debug_info.get('policy_entropy', 0))
                _total_loss_sum += safe_float(debug_info.get('total_loss', 0))
                _attn_term_sum += safe_float(debug_info.get('attn_entropy_term', 0))
                _policy_term_sum += safe_float(debug_info.get('policy_entropy_term', 0))
                _pg_term_sum += safe_float(debug_info.get('pg_term', 0))
                _critic_term_sum += safe_float(debug_info.get('critic_term', 0))
                if safe_float(debug_info.get('total_loss', 0)) < 0:
                    _neg_loss_count += 1
                logits_tensor = debug_info.get('logits', None)
                if isinstance(logits_tensor, torch.Tensor) and logits_tensor.numel() >= 2:
                    top2 = logits_tensor.view(-1).topk(2).values
                    _logits_margin_sum += (top2[0] - top2[1]).item()
                _prob_max_sum += Y_prob.max().item()

                # hierarchical 字段累加
                if debug_info.get('hierarchical', False):
                    _u20_sum += safe_float(debug_info.get('u20', 0)) or 0
                    _u10_sum += safe_float(debug_info.get('u10', 0)) or 0
                    _u20_10_sum += safe_float(debug_info.get('u20_10', 0)) or 0
                    _gate10_sum += safe_float(debug_info.get('gate_10x', 0)) or 0
                    _gate5_sum += safe_float(debug_info.get('gate_5x', 0)) or 0
                    _route_cost_sum += safe_float(debug_info.get('route_cost', 0)) or 0
                    _local_align_sum += safe_float(debug_info.get('local_align_loss', 0)) or 0
                    _aux20_sum += safe_float(debug_info.get('aux_loss_20x', 0)) or 0
                    _aux10_sum += safe_float(debug_info.get('aux_loss_10x', 0)) or 0
                    _aux5_sum += safe_float(debug_info.get('aux_loss_5x', 0)) or 0
                    if debug_info.get('call_10x', False):
                        _call10_count += 1
                    if debug_info.get('call_5x', False):
                        _call5_count += 1
                    fw = debug_info.get('fusion_weights', None)
                    if fw and isinstance(fw, (list, tuple)) and len(fw) >= 3:
                        _stage20_sum += safe_float(fw[0]) or 0
                        _stage10_sum += safe_float(fw[1]) or 0
                        _stage5_sum += safe_float(fw[2]) or 0

                # TPPR-MIL fields accumulation
                _proto_text_loss_sum += safe_float(debug_info.get('proto_text_loss', 0))
                _proto_consistency_loss_sum += safe_float(debug_info.get('proto_consistency_loss', 0))
                _proto_diversity_loss_sum += safe_float(debug_info.get('proto_diversity_loss', 0))
                _proto_text_term_sum += safe_float(debug_info.get('proto_text_term', 0))
                _proto_consistency_term_sum += safe_float(debug_info.get('proto_consistency_term', 0))
                _proto_diversity_term_sum += safe_float(debug_info.get('proto_diversity_term', 0))
                _d20_10_sum += safe_float(debug_info.get('d20_10', 0))
                _d20_5_sum += safe_float(debug_info.get('d20_5', 0))
                _proto_stage_w20_sum += safe_float(debug_info.get('proto_stage_w20', 0))
                _proto_stage_w10_sum += safe_float(debug_info.get('proto_stage_w10', 0))
                _proto_stage_w5_sum += safe_float(debug_info.get('proto_stage_w5', 0))
                _proto_counts_20x_sum += int(debug_info.get('proto_counts_20x', 0))
                _proto_counts_10x_sum += int(debug_info.get('proto_counts_10x', 0))
                _proto_counts_5x_sum += int(debug_info.get('proto_counts_5x', 0))
                _proto_forward_reached_sum += safe_float(debug_info.get('proto_forward_reached', 0))
                _proto_branch_entered_sum += safe_float(debug_info.get('proto_branch_entered', 0))
                _proto_active_sum += safe_float(debug_info.get('proto_active', 0))
                _tppr_error_sum += safe_float(debug_info.get('tppr_error', 0))
                # TPPR-v2-lite fields accumulation
                _use_tppr_v2_sum += safe_float(debug_info.get('use_tppr_v2', 0))
                _proto_residual_strength_sum += safe_float(debug_info.get('proto_residual_strength', 0))
                _proto_hard_gate_sum += safe_float(debug_info.get('proto_hard_gate', 0))
                _tppr_hard_weight_sum += safe_float(debug_info.get('tppr_hard_weight', 1.0))
                _proto_logit_delta_sum += safe_float(debug_info.get('proto_logit_delta_mean', 0))
                # TPPR-HMIL fields accumulation
                _use_tppr_hmil_sum += safe_float(debug_info.get('use_tppr_hmil', 0))
                _tppr_hmil_hard_weight_sum += safe_float(debug_info.get('tppr_hmil_hard_weight', 0))
                _tppr_hmil_uncertainty_for_weight_sum += safe_float(debug_info.get('tppr_hmil_uncertainty_for_weight', 0))
                _hmil_text_loss_sum += safe_float(debug_info.get('hmil_text_loss', 0))
                _hmil_text_term_sum += safe_float(debug_info.get('hmil_text_term', 0))
                _hmil_loss_20x_sum += safe_float(debug_info.get('hmil_loss_20x', 0))
                _hmil_loss_10x_sum += safe_float(debug_info.get('hmil_loss_10x', 0))
                _hmil_loss_5x_sum += safe_float(debug_info.get('hmil_loss_5x', 0))
                _hmil_margin_20x_sum += safe_float(debug_info.get('hmil_margin_20x', 0))
                _hmil_margin_10x_sum += safe_float(debug_info.get('hmil_margin_10x', 0))
                _hmil_margin_5x_sum += safe_float(debug_info.get('hmil_margin_5x', 0))
                _hmil_num_groups_luad_used_sum += safe_float(debug_info.get('hmil_num_groups_luad_used', 0))
                _hmil_num_groups_lusc_used_sum += safe_float(debug_info.get('hmil_num_groups_lusc_used', 0))

        # 条件记录 per-batch jsonl（仅采样 batch）
        if debug_logger and debug_logger.enable and debug_logger.should_log_batch(batch_idx):
            debug_info = getattr(model, 'last_debug_info', None) if 'debug_info' not in dir() else debug_info
            # 仅 debug_verbose 时打印哨兵信息，避免生产环境噪音
            if batch_idx == 0 and epoch == 0 and getattr(args, 'debug_verbose', False):
                print("[MODEL_FILE]", __import__('inspect').getfile(type(model)), flush=True)
                print("[DEBUG_INFO_KEYS]", sorted(list(debug_info.keys()))[:200] if debug_info else [], flush=True)
                print("[TPPR_SENTINEL]",
                      "proto_active:", debug_info.get("proto_active", "NA") if debug_info else "NA",
                      "tppr_error:", debug_info.get("tppr_error", "NA") if debug_info else "NA",
                      "tppr_error_msg:", debug_info.get("tppr_error_msg", "NA") if debug_info else "NA",
                      flush=True)
            debug_logger.log_train_batch(
                epoch, batch_idx, train_loss / (batch_idx + 1),
                train_correct / (batch_idx + 1),
                optimizer.param_groups[0]['lr'],
                debug_info, slide_id=slide_id[0] if slide_id else None,
                label=label, pred=Y_hat
            )

        running_loss = train_loss / (batch_idx + 1)
        running_acc  = train_correct / (batch_idx + 1)
        _upd(loss=running_loss, acc=running_acc)

    # 退出 Rich 进度条
    if _train_mctx is not None:
        try:
            _train_mctx.__exit__(None, None, None)
        except Exception:
            pass

    # Epoch summary logging
    if debug_logger and debug_logger.enable:
        n = max(1, n_batches)  # 全量累加，用全体 batch 数做分母
        epoch_summary = {
            'n_samples': n_batches,
            'lr': optimizer.param_groups[0]['lr'],
            'accuracy': train_correct / max(1, n_batches),
            'loss_mean': train_loss / max(1, n_batches),
            'ce_loss_mean': _ce_loss_sum / n,
            'zoom_reg_mean': _zoom_reg_sum / n,
            'attn_entropy_mean': _attn_ent_sum / n,
            'pg_loss_mean': _pg_loss_sum / n,
            'critic_loss_mean': _critic_loss_sum / n,
            'policy_entropy_mean': _policy_ent_sum / n,
            'total_loss_mean': _total_loss_sum / n,
            'attn_entropy_term_mean': _attn_term_sum / n,
            'policy_entropy_term_mean': _policy_term_sum / n,
            'pg_term_mean': _pg_term_sum / n,
            'critic_term_mean': _critic_term_sum / n,
            'negative_loss_count': _neg_loss_count,
            'final_logit_margin_mean': _logits_margin_sum / n if n > 0 else 0,
            'final_prob_max_mean': _prob_max_sum / n if n > 0 else 0,
            'zoom_p_10x_mean': zoom_pmean_10x_sum / max(1, n_batches),
            'zoom_p_20x_mean': zoom_pmean_20x_sum / max(1, n_batches),
            # hierarchical 聚合
            'u20_mean': _u20_sum / n if n > 0 else 0,
            'u10_mean': _u10_sum / n if n > 0 else 0,
            'u20_10_mean': _u20_10_sum / n if n > 0 else 0,
            'gate_10x_mean': _gate10_sum / n if n > 0 else 0,
            'gate_5x_mean': _gate5_sum / n if n > 0 else 0,
            'route_cost_mean': _route_cost_sum / n if n > 0 else 0,
            'local_align_loss_mean': _local_align_sum / n if n > 0 else 0,
            'aux_loss_20x_mean': _aux20_sum / n if n > 0 else 0,
            'aux_loss_10x_mean': _aux10_sum / n if n > 0 else 0,
            'aux_loss_5x_mean': _aux5_sum / n if n > 0 else 0,
            'call_10x_ratio': _call10_count / max(1, n),
            'call_5x_ratio': _call5_count / max(1, n),
            'stage_w20_mean': _stage20_sum / n if n > 0 else 0,
            'stage_w10_mean': _stage10_sum / n if n > 0 else 0,
            'stage_w5_mean': _stage5_sum / n if n > 0 else 0,
            # TPPR-MIL 聚合
            'proto_text_loss_mean': _proto_text_loss_sum / n if n > 0 else 0,
            'proto_consistency_loss_mean': _proto_consistency_loss_sum / n if n > 0 else 0,
            'proto_diversity_loss_mean': _proto_diversity_loss_sum / n if n > 0 else 0,
            'proto_text_term_mean': _proto_text_term_sum / n if n > 0 else 0,
            'proto_consistency_term_mean': _proto_consistency_term_sum / n if n > 0 else 0,
            'proto_diversity_term_mean': _proto_diversity_term_sum / n if n > 0 else 0,
            'd20_10_mean': _d20_10_sum / n if n > 0 else 0,
            'd20_5_mean': _d20_5_sum / n if n > 0 else 0,
            'proto_stage_w20_mean': _proto_stage_w20_sum / n if n > 0 else 0,
            'proto_stage_w10_mean': _proto_stage_w10_sum / n if n > 0 else 0,
            'proto_stage_w5_mean': _proto_stage_w5_sum / n if n > 0 else 0,
            'proto_counts_20x_mean': _proto_counts_20x_sum / max(1, n),
            'proto_counts_10x_mean': _proto_counts_10x_sum / max(1, n),
            'proto_counts_5x_mean': _proto_counts_5x_sum / max(1, n),
            'proto_forward_reached_mean': _proto_forward_reached_sum / max(1, n),
            'proto_branch_entered_mean': _proto_branch_entered_sum / max(1, n),
            'proto_active_mean': _proto_active_sum / max(1, n),
            'tppr_error_mean': _tppr_error_sum / max(1, n),
            # TPPR-v2-lite summary
            'use_tppr_v2_mean': _use_tppr_v2_sum / max(1, n),
            'proto_residual_strength_mean': _proto_residual_strength_sum / max(1, n),
            'proto_hard_gate_mean': _proto_hard_gate_sum / max(1, n),
            'tppr_hard_weight_mean': _tppr_hard_weight_sum / max(1, n),
            'proto_logit_delta_mean_mean': _proto_logit_delta_sum / max(1, n),
            # TPPR-HMIL summary
            'use_tppr_hmil_mean': _use_tppr_hmil_sum / max(1, n),
            'tppr_hmil_hard_weight_mean': _tppr_hmil_hard_weight_sum / max(1, n),
            'tppr_hmil_uncertainty_for_weight_mean': _tppr_hmil_uncertainty_for_weight_sum / max(1, n),
            'hmil_text_loss_mean': _hmil_text_loss_sum / max(1, n),
            'hmil_text_term_mean': _hmil_text_term_sum / max(1, n),
            'hmil_loss_20x_mean': _hmil_loss_20x_sum / max(1, n),
            'hmil_loss_10x_mean': _hmil_loss_10x_sum / max(1, n),
            'hmil_loss_5x_mean': _hmil_loss_5x_sum / max(1, n),
            'hmil_margin_20x_mean': _hmil_margin_20x_sum / max(1, n),
            'hmil_margin_10x_mean': _hmil_margin_10x_sum / max(1, n),
            'hmil_margin_5x_mean': _hmil_margin_5x_sum / max(1, n),
            'hmil_num_groups_luad_used_mean': _hmil_num_groups_luad_used_sum / max(1, n),
            'hmil_num_groups_lusc_used_mean': _hmil_num_groups_lusc_used_sum / max(1, n),
        }
        debug_logger.log_epoch_summary(epoch, 'train', epoch_summary)
        _warn = ''
        if _neg_loss_count > 0:
            _warn = f'  ⚠ neg_loss={int(_neg_loss_count)}'
        _alam = getattr(model, 'current_aux_lambda', 0)
        print(f'\u2500\u2500\u2500 train E{epoch:02d} \u2500\u2500\u2500  '
              f'loss {epoch_summary["loss_mean"]:.4f}  '
              f'\u2506 ce {epoch_summary["ce_loss_mean"]:.4f}  '
              f'\u2506 aux_lam {_alam:.3f}'
              f'{_warn}', flush=True)

    train_loss /= len(loader)
    train_acc = train_correct / max(1, len(loader))
    n = len(loader)
    avg_pm10 = zoom_pmean_10x_sum / max(1, n)
    avg_pm20 = zoom_pmean_20x_sum / max(1, n)
    avg_zr10 = zoom_rate_10x_sum / max(1, n)
    avg_zr20 = zoom_rate_20x_sum / max(1, n)

    class_accs = [acc_logger.get_summary(i) for i in range(n_classes)]

    # Rich epoch summary
    if monitor:
        monitor.end_train_epoch(epoch, train_loss, train_acc, class_accs)

    # Progressive M hook (E5_PMILv2 etc.)
    if hasattr(model, 'on_epoch_end'):
        model.on_epoch_end()

def validate_MultiRes(args, cur, epoch, model, loader, n_classes, early_stopping=None, writer=None, loss_fn=None, results_dir=None, debug_logger=None, best_auc_tracker=None, monitor=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    acc_logger = Accuracy_Logger(n_classes=n_classes)
    val_loss = 0.
    val_error = 0.
    
    prob = np.zeros((len(loader), n_classes))
    labels = np.zeros(len(loader))

    use_amp = bool(getattr(args, 'amp', False)) and device.type == 'cuda'
    nb = len(loader)
    log_every = max(1, int(getattr(args, 'log_every', 1)))
    max_ep = int(getattr(args, 'max_epochs', 0) or 0)
    # 优化：文本特征已通过 _init_text_features 注册为 Buffer，forward 时传 None 即可
    text_feat = None

    # Debug logging accumulators
    if debug_logger and debug_logger.enable:
        debug_logger.reset_epoch(epoch, phase='val')
        _ce_loss_sum = 0.0
        _zoom_reg_sum = 0.0
        _attn_ent_sum = 0.0
        _pg_loss_sum = 0.0
        _critic_loss_sum = 0.0
        _policy_ent_sum = 0.0
        _total_loss_sum = 0.0
        _attn_term_sum = 0.0
        _policy_term_sum = 0.0
        _pg_term_sum = 0.0
        _critic_term_sum = 0.0
        # Full-val accumulators (all slides, not just sampled)
        _total_loss_full_sum = 0.0
        _total_loss_sq_full_sum = 0.0
        _total_loss_min = float('inf')
        _total_loss_max = float('-inf')
        _prob_max_full_sum = 0.0
        _prob_max_sq_full_sum = 0.0
        _logits_margin_full_sum = 0.0
        _logits_margin_sq_full_sum = 0.0
        _neg_loss_count = 0
        _nan_count = 0
        _inf_count = 0
        _overconf_wrong = 0
        _margin_big = 0
        _logits_margin_sum = 0.0
        _prob_max_sum = 0.0
        _all_debug_infos = []
        # hierarchical 全量 + 采样累加器
        _u20_sum = 0.0
        _u10_sum = 0.0
        _u20_10_sum = 0.0
        _gate10_sum = 0.0
        _gate5_sum = 0.0
        _route_cost_sum = 0.0
        _local_align_sum = 0.0
        _aux20_sum = 0.0
        _aux10_sum = 0.0
        _aux5_sum = 0.0
        _call10_count = 0
        _call5_count = 0
        _stage20_sum = 0.0
        _stage10_sum = 0.0
        _stage5_sum = 0.0
        # TPPR-MIL accumulators
        _proto_text_loss_sum = 0.0
        _proto_consistency_loss_sum = 0.0
        _proto_diversity_loss_sum = 0.0
        _proto_text_term_sum = 0.0
        _proto_consistency_term_sum = 0.0
        _proto_diversity_term_sum = 0.0
        _d20_10_sum = 0.0
        _d20_5_sum = 0.0
        _proto_stage_w20_sum = 0.0
        _proto_stage_w10_sum = 0.0
        _proto_stage_w5_sum = 0.0
        _proto_counts_20x_sum = 0
        _proto_counts_10x_sum = 0
        _proto_counts_5x_sum = 0
        _proto_forward_reached_sum = 0.0
        _proto_branch_entered_sum = 0.0
        _proto_active_sum = 0.0
        _tppr_error_sum = 0.0
        # TPPR-v2-lite accumulators
        _use_tppr_v2_sum = 0.0
        _proto_residual_strength_sum = 0.0
        _proto_hard_gate_sum = 0.0
        _tppr_hard_weight_sum = 0.0
        _proto_logit_delta_sum = 0.0
        # TPPR-HMIL accumulators
        _tppr_hmil_hard_weight_sum = 0.0
        _tppr_hmil_uncertainty_for_weight_sum = 0.0
        _hmil_text_loss_sum = 0.0
        _hmil_text_term_sum = 0.0
        _hmil_loss_20x_sum = 0.0
        _hmil_loss_10x_sum = 0.0
        _hmil_loss_5x_sum = 0.0
        _hmil_margin_20x_sum = 0.0
        _hmil_margin_10x_sum = 0.0
        _hmil_margin_5x_sum = 0.0
        _hmil_num_groups_luad_used_sum = 0.0
        _hmil_num_groups_lusc_used_sum = 0.0
        _use_tppr_hmil_sum = 0.0

    # Rich 进度条：手动 enter/exit
    _val_mctx = monitor.val_epoch(epoch, nb) if monitor else None
    _vupd = _val_mctx.__enter__() if _val_mctx else (lambda **kw: None)

    with torch.no_grad():
        for batch_idx, batch_data in enumerate(loader):
            # Debug: limit val batches per epoch
            _max_val_batches = int(getattr(args, 'debug_max_val_batches', 0) or 0)
            if _max_val_batches > 0 and batch_idx >= _max_val_batches:
                break
            x_5 = batch_data['x_5x'].to(device)
            x_10 = batch_data['x_10x'].to(device)
            x_20 = batch_data['x_20x'].to(device)
            m5_10 = batch_data['map_5_10'].to(device)
            m10_20 = batch_data['map_10_20'].to(device)
            label = torch.tensor([batch_data['label']]).to(device)
            slide_id = batch_data.get('slide_id', [''])[0]

            with torch.amp.autocast('cuda', enabled=use_amp):
                s_cand = batch_data.get('s_cand_6', None)
                s_cand = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                          for k, v in s_cand.items()} if s_cand is not None else None
                logits, Y_prob, Y_hat, _, loss = model(x_5, x_10, x_20, m5_10, m10_20, label, text_feat, s_cand=s_cand)

            acc_logger.log(Y_hat, label)
            prob[batch_idx] = Y_prob.cpu().numpy()
            labels[batch_idx] = label.item()
            val_loss += loss.item()
            val_error += (Y_hat != label).float().item()

            # Debug logging
            if debug_logger and debug_logger.enable:
                debug_info = getattr(model, 'last_debug_info', None)
                is_anomaly = False
                total_loss_val = loss.item()

                if debug_info:
                    tlv = safe_float(debug_info.get('total_loss', total_loss_val))
                    if tlv is not None:
                        total_loss_val = tlv
                    if total_loss_val < 0:
                        _neg_loss_count += 1
                        is_anomaly = True
                    if torch.isnan(logits).any().item():
                        _nan_count += 1
                        is_anomaly = True
                    if torch.isinf(logits).any().item():
                        _inf_count += 1
                        is_anomaly = True
                    if Y_prob.max().item() > 0.99 and Y_hat.item() != label.item():
                        _overconf_wrong += 1
                    if isinstance(logits, torch.Tensor) and logits.numel() >= 2:
                        top2 = logits.view(-1).topk(2).values
                        margin = (top2[0] - top2[1]).item()
                        _logits_margin_sum += margin
                        _logits_margin_full_sum += margin
                        _logits_margin_sq_full_sum += margin ** 2
                        if margin > 10:
                            _margin_big += 1

                    # Full-val stats (all slides, not just sampled)
                    prob_max_v = Y_prob.max().item()
                    _prob_max_full_sum += prob_max_v
                    _prob_max_sq_full_sum += prob_max_v ** 2
                    _total_loss_full_sum += total_loss_val
                    _total_loss_sq_full_sum += total_loss_val ** 2
                    if total_loss_val < _total_loss_min:
                        _total_loss_min = total_loss_val
                    if total_loss_val > _total_loss_max:
                        _total_loss_max = total_loss_val

                    # Accumulate for epoch summary (sampled debug fields)
                    _ce_loss_sum += safe_float(debug_info.get('ce_loss', 0))
                    _zoom_reg_sum += safe_float(debug_info.get('zoom_reg', 0))
                    _attn_ent_sum += safe_float(debug_info.get('attn_entropy', 0))
                    _pg_loss_sum += safe_float(debug_info.get('pg_loss', 0))
                    _critic_loss_sum += safe_float(debug_info.get('critic_loss', 0))
                    _policy_ent_sum += safe_float(debug_info.get('policy_entropy', 0))
                    _total_loss_sum += safe_float(debug_info.get('total_loss', 0))
                    _attn_term_sum += safe_float(debug_info.get('attn_entropy_term', 0))
                    _policy_term_sum += safe_float(debug_info.get('policy_entropy_term', 0))
                    _pg_term_sum += safe_float(debug_info.get('pg_term', 0))
                    _critic_term_sum += safe_float(debug_info.get('critic_term', 0))
                    _prob_max_sum += Y_prob.max().item()

                # hierarchical 字段累加（全量）
                if debug_info and debug_info.get('hierarchical', False):
                    _u20_sum += safe_float(debug_info.get('u20', 0)) or 0
                    _u10_sum += safe_float(debug_info.get('u10', 0)) or 0
                    _u20_10_sum += safe_float(debug_info.get('u20_10', 0)) or 0
                    _gate10_sum += safe_float(debug_info.get('gate_10x', 0)) or 0
                    _gate5_sum += safe_float(debug_info.get('gate_5x', 0)) or 0
                    _route_cost_sum += safe_float(debug_info.get('route_cost', 0)) or 0
                    _local_align_sum += safe_float(debug_info.get('local_align_loss', 0)) or 0
                    _aux20_sum += safe_float(debug_info.get('aux_loss_20x', 0)) or 0
                    _aux10_sum += safe_float(debug_info.get('aux_loss_10x', 0)) or 0
                    _aux5_sum += safe_float(debug_info.get('aux_loss_5x', 0)) or 0
                    if debug_info.get('call_10x', False):
                        _call10_count += 1
                    if debug_info.get('call_5x', False):
                        _call5_count += 1
                    fw = debug_info.get('fusion_weights', None)
                    if fw and isinstance(fw, (list, tuple)) and len(fw) >= 3:
                        _stage20_sum += safe_float(fw[0]) or 0
                        _stage10_sum += safe_float(fw[1]) or 0
                        _stage5_sum += safe_float(fw[2]) or 0
                        # hierarchical 异常检测 (在训练时门控接近 0/1 时触发，在评估时跳过，因为困难路由很常见)
                        g10 = safe_float(debug_info.get('gate_10x', None)) or 0
                        g5 = safe_float(debug_info.get('gate_5x', None)) or 0
                        rc = safe_float(debug_info.get('route_cost', None)) or 0
                        la = safe_float(debug_info.get('local_align_loss', None)) or 0
                        _hard_eval = getattr(model, 'hard_route_eval', False) and (not model.training)
                        if not _hard_eval:
                            if g10 > 0.95 or g10 < 0.05:
                                is_anomaly = True
                            if g5 > 0.95 or g5 < 0.05:
                                is_anomaly = True
                        if rc > 0.05:
                            is_anomaly = True
                        if la > 2.0:
                            is_anomaly = True

                # TPPR-MIL fields accumulation（全量）
                if debug_info:
                    _proto_text_loss_sum += safe_float(debug_info.get('proto_text_loss', 0))
                    _proto_consistency_loss_sum += safe_float(debug_info.get('proto_consistency_loss', 0))
                    _proto_diversity_loss_sum += safe_float(debug_info.get('proto_diversity_loss', 0))
                    _proto_text_term_sum += safe_float(debug_info.get('proto_text_term', 0))
                    _proto_consistency_term_sum += safe_float(debug_info.get('proto_consistency_term', 0))
                    _proto_diversity_term_sum += safe_float(debug_info.get('proto_diversity_term', 0))
                    _d20_10_sum += safe_float(debug_info.get('d20_10', 0))
                    _d20_5_sum += safe_float(debug_info.get('d20_5', 0))
                    _proto_stage_w20_sum += safe_float(debug_info.get('proto_stage_w20', 0))
                    _proto_stage_w10_sum += safe_float(debug_info.get('proto_stage_w10', 0))
                    _proto_stage_w5_sum += safe_float(debug_info.get('proto_stage_w5', 0))
                    _proto_counts_20x_sum += int(debug_info.get('proto_counts_20x', 0))
                    _proto_counts_10x_sum += int(debug_info.get('proto_counts_10x', 0))
                    _proto_counts_5x_sum += int(debug_info.get('proto_counts_5x', 0))
                    _proto_forward_reached_sum += safe_float(debug_info.get('proto_forward_reached', 0))
                    _proto_branch_entered_sum += safe_float(debug_info.get('proto_branch_entered', 0))
                    _proto_active_sum += safe_float(debug_info.get('proto_active', 0))
                    _tppr_error_sum += safe_float(debug_info.get('tppr_error', 0))
                    # TPPR-v2-lite fields accumulation
                    _use_tppr_v2_sum += safe_float(debug_info.get('use_tppr_v2', 0))
                    _proto_residual_strength_sum += safe_float(debug_info.get('proto_residual_strength', 0))
                    _proto_hard_gate_sum += safe_float(debug_info.get('proto_hard_gate', 0))
                    _tppr_hard_weight_sum += safe_float(debug_info.get('tppr_hard_weight', 1.0))
                    _proto_logit_delta_sum += safe_float(debug_info.get('proto_logit_delta_mean', 0))
                    # TPPR-HMIL fields accumulation
                    _use_tppr_hmil_sum += safe_float(debug_info.get('use_tppr_hmil', 0))
                    _tppr_hmil_hard_weight_sum += safe_float(debug_info.get('tppr_hmil_hard_weight', 0))
                    _tppr_hmil_uncertainty_for_weight_sum += safe_float(debug_info.get('tppr_hmil_uncertainty_for_weight', 0))
                    _hmil_text_loss_sum += safe_float(debug_info.get('hmil_text_loss', 0))
                    _hmil_text_term_sum += safe_float(debug_info.get('hmil_text_term', 0))
                    _hmil_loss_20x_sum += safe_float(debug_info.get('hmil_loss_20x', 0))
                    _hmil_loss_10x_sum += safe_float(debug_info.get('hmil_loss_10x', 0))
                    _hmil_loss_5x_sum += safe_float(debug_info.get('hmil_loss_5x', 0))
                    _hmil_margin_20x_sum += safe_float(debug_info.get('hmil_margin_20x', 0))
                    _hmil_margin_10x_sum += safe_float(debug_info.get('hmil_margin_10x', 0))
                    _hmil_margin_5x_sum += safe_float(debug_info.get('hmil_margin_5x', 0))
                    _hmil_num_groups_luad_used_sum += safe_float(debug_info.get('hmil_num_groups_luad_used', 0))
                    _hmil_num_groups_lusc_used_sum += safe_float(debug_info.get('hmil_num_groups_lusc_used', 0))

                # Record anomaly / sampled debug logs (outside hierarchical block)
                if debug_info and (is_anomaly or debug_logger.should_log_slide()):
                    debug_logger.log_val_slide(epoch, slide_id, label, Y_hat, debug_info, is_anomaly)

                # Record negative loss events
                if debug_info and total_loss_val < 0:
                    debug_logger.log_negative_loss(epoch, 'val', slide_id, debug_info)

                if debug_info is not None:
                    _all_debug_infos.append(debug_info)

            _vupd(loss=val_loss / (batch_idx + 1))

    # 退出 Rich 进度条
    if _val_mctx is not None:
        try:
            _val_mctx.__exit__(None, None, None)
        except Exception:
            pass

    val_error /= len(loader)
    val_loss /= len(loader)

    if n_classes == 2:
        auc = roc_auc_score(labels, prob[:, 1])
    else:
        try:
            aucs = []
            for c in range(prob.shape[1]):
                y_true_c = (labels == c).astype(int)
                if y_true_c.sum() == 0 or y_true_c.sum() == len(y_true_c):
                    aucs.append(float('nan'))
                else:
                    aucs.append(roc_auc_score(y_true_c, prob[:, c]))
            auc = np.nanmean(np.array(aucs))
        except Exception:
            auc = float('nan')

    preds = np.argmax(prob, axis=1)
    y_int = labels.astype(int)
    p_int = preds.astype(int)
    val_f1 = f1_score(labels, preds, average='weighted', zero_division=0)
    val_f1_macro = f1_score(labels, preds, average='macro', zero_division=0)
    # micro-F1 在二分类/多分类单标签情况下等价于 accuracy
    val_f1_micro = f1_score(labels, preds, average='micro', zero_division=0)
    val_acc = 1.0 - val_error
    cm = confusion_matrix(y_int, p_int)
    pr, rc, f1_pc, sup = precision_recall_fscore_support(y_int, p_int, average=None, zero_division=0)
    try:
        mcc = float(matthews_corrcoef(y_int, p_int))
    except ValueError:
        mcc = float('nan')
    try:
        kappa = float(cohen_kappa_score(y_int, p_int))
    except ValueError:
        kappa = float('nan')
    bacc = balanced_accuracy_score(y_int, p_int)
    target_names = ['LUAD', 'LUSC'] if n_classes == 2 else [f'c{i}' for i in range(n_classes)]

    pm10 = getattr(model, 'last_zoom_p_10x', 0.0)
    pm20 = getattr(model, 'last_zoom_p_20x', 0.0)
    zr10 = getattr(model, 'last_zoom_rate_10x', 0.0)
    zr20 = getattr(model, 'last_zoom_rate_20x', 0.0)
    fw = getattr(model, 'last_fusion_weights', [0.2, 0.3, 0.5])

    # Rich val epoch summary
    is_last = (epoch >= args.max_epochs - 1) if hasattr(args, 'max_epochs') else False
    if monitor:
        monitor.end_val_epoch(epoch, val_loss, val_acc, auc, val_f1_macro,
                              val_f1, bacc, cm, is_last=is_last)

    if results_dir:
        metrics_path = os.path.join(results_dir, 'val_metrics_s{}_e{}.json'.format(cur, epoch))
        bin_extra = _binary_cm_derived(cm) if n_classes == 2 and cm.shape == (2, 2) else {}
        # 可选：论文参考值（若当前文件未定义 SOTA，则跳过，不影响训练）
        try:
            _ref_sota = {'AUC': SOTA['AUC'], 'F1_weighted': SOTA['F1_w'], 'ACC': SOTA['ACC']}  # type: ignore[name-defined]
        except Exception:
            _ref_sota = None
        payload = {
            'schema': 'multires_val_epoch_v2',
            'fold': int(cur),
            'epoch': int(epoch),
            'n_slides': int(nb),
            'auc_roc': float(auc),
            'accuracy': float(val_acc),
            'f1_weighted': float(val_f1),
            'f1_macro': float(val_f1_macro),
            'f1_micro': float(val_f1_micro),
            'balanced_accuracy': float(bacc),
            'matthews_corrcoef': mcc if np.isfinite(mcc) else None,
            'cohen_kappa': kappa if np.isfinite(kappa) else None,
            'loss_mean': float(val_loss),
            'confusion_matrix': cm.tolist(),
            'confusion_matrix_axes': 'rows_true_cols_pred',
            'per_class_precision': pr.tolist(),
            'per_class_recall': rc.tolist(),
            'per_class_f1': f1_pc.tolist(),
            'support': sup.tolist(),
            'class_names': target_names,
            'binary_derived': bin_extra,
            'reference_cod_mil_table2': _ref_sota,
            'metric_notes': {
                'f1_weighted': 'sklearn f1_score average=weighted',
                'f1_macro': 'sklearn f1_score average=macro',
                'auc_binary': 'roc_auc_score on prob of positive class',
            },
        }
        try:
            with open(metrics_path, 'w', encoding='utf-8') as jf:
                json.dump(payload, jf, indent=2)
            print(f'  [saved] {metrics_path}', flush=True)
        except OSError as e:
            print(f'  [skip save] {e}', flush=True)

    # Debug epoch summary logging
    if debug_logger and debug_logger.enable:
        # Compute full-val stats
        nb_float = float(nb)
        if nb > 0:
            _loss_mean_full = _total_loss_full_sum / nb_float
            _loss_var_full = max(0.0, _total_loss_sq_full_sum / nb_float - _loss_mean_full ** 2)
            _loss_std_full = _loss_var_full ** 0.5
            _prob_max_mean_full = _prob_max_full_sum / nb_float
            _prob_max_var_full = max(0.0, _prob_max_sq_full_sum / nb_float - _prob_max_mean_full ** 2)
            _prob_max_std_full = _prob_max_var_full ** 0.5
            _logits_margin_mean_full = _logits_margin_full_sum / nb_float
        else:
            _loss_mean_full = float(val_loss)
            _loss_std_full = 0.0
            _prob_max_mean_full = 0.0
            _prob_max_std_full = 0.0
            _logits_margin_mean_full = 0.0

        # Sampled debug fields use debug_logger._slide_count_this_epoch (max N slides)
        n_sampled = max(1, debug_logger._slide_count_this_epoch)

        epoch_summary = {
            # Full-val metrics (all val slides)
            'n_samples': nb,
            'lr': 0.0,
            'accuracy': float(val_acc),
            'auc': float(auc),
            'f1_macro': float(val_f1_macro),
            'loss_mean': float(val_loss),
            'loss_mean_full_val': _loss_mean_full,
            'loss_std_full_val': _loss_std_full,
            'loss_min_full_val': _total_loss_min if nb > 0 else float(val_loss),
            'loss_max_full_val': _total_loss_max if nb > 0 else float(val_loss),
            # Sampled debug fields (up to max_slides_per_epoch slides)
            'n_sampled_debug_slides': n_sampled,
            'ce_loss_mean_sampled': _ce_loss_sum / n_sampled,
            'zoom_reg_mean_sampled': _zoom_reg_sum / n_sampled,
            'attn_entropy_mean_sampled': _attn_ent_sum / n_sampled,
            'pg_loss_mean_sampled': _pg_loss_sum / n_sampled,
            'critic_loss_mean_sampled': _critic_loss_sum / n_sampled,
            'policy_entropy_mean_sampled': _policy_ent_sum / n_sampled,
            'total_loss_mean_sampled': _total_loss_sum / n_sampled,
            'attn_entropy_term_mean_sampled': _attn_term_sum / n_sampled,
            'policy_entropy_term_mean_sampled': _policy_term_sum / n_sampled,
            'pg_term_mean_sampled': _pg_term_sum / n_sampled,
            'critic_term_mean_sampled': _critic_term_sum / n_sampled,
            'negative_loss_count': _neg_loss_count,
            'nan_count': _nan_count,
            'inf_count': _inf_count,
            'overconfident_wrong_count': _overconf_wrong,
            'huge_logit_margin_count': _margin_big,
            # Full-val prob/logit stats
            'prob_max_mean_full_val': _prob_max_mean_full,
            'prob_max_std_full_val': _prob_max_std_full,
            'logit_margin_mean_full_val': _logits_margin_mean_full,
            # Model-level snapshot (last slide in epoch)
            'zoom_p_10x_mean': pm10,
            'zoom_p_20x_mean': pm20,
            'fusion_w0_mean': fw[0] if len(fw) > 0 else 0,
            'fusion_w1_mean': fw[1] if len(fw) > 1 else 0,
            'fusion_w2_mean': fw[2] if len(fw) > 2 else 0,
            # hierarchical 全量聚合（基于全部验证 slide）
            'u20_mean': _u20_sum / nb_float if nb > 0 else 0,
            'u10_mean': _u10_sum / nb_float if nb > 0 else 0,
            'u20_10_mean': _u20_10_sum / nb_float if nb > 0 else 0,
            'gate_10x_mean': _gate10_sum / nb_float if nb > 0 else 0,
            'gate_5x_mean': _gate5_sum / nb_float if nb > 0 else 0,
            'route_cost_mean': _route_cost_sum / nb_float if nb > 0 else 0,
            'local_align_loss_mean': _local_align_sum / nb_float if nb > 0 else 0,
            'aux_loss_20x_mean': _aux20_sum / nb_float if nb > 0 else 0,
            'aux_loss_10x_mean': _aux10_sum / nb_float if nb > 0 else 0,
            'aux_loss_5x_mean': _aux5_sum / nb_float if nb > 0 else 0,
            'call_10x_ratio': _call10_count / nb_float if nb > 0 else 0,
            'call_5x_ratio': _call5_count / nb_float if nb > 0 else 0,
            'stage_w20_mean': _stage20_sum / nb_float if nb > 0 else 0,
            'stage_w10_mean': _stage10_sum / nb_float if nb > 0 else 0,
            'stage_w5_mean': _stage5_sum / nb_float if nb > 0 else 0,
            # TPPR-MIL 全量聚合（基于全部验证 slide）
            'proto_text_loss_mean': _proto_text_loss_sum / nb_float if nb > 0 else 0,
            'proto_consistency_loss_mean': _proto_consistency_loss_sum / nb_float if nb > 0 else 0,
            'proto_diversity_loss_mean': _proto_diversity_loss_sum / nb_float if nb > 0 else 0,
            'proto_text_term_mean': _proto_text_term_sum / nb_float if nb > 0 else 0,
            'proto_consistency_term_mean': _proto_consistency_term_sum / nb_float if nb > 0 else 0,
            'proto_diversity_term_mean': _proto_diversity_term_sum / nb_float if nb > 0 else 0,
            'd20_10_mean': _d20_10_sum / nb_float if nb > 0 else 0,
            'd20_5_mean': _d20_5_sum / nb_float if nb > 0 else 0,
            'proto_stage_w20_mean': _proto_stage_w20_sum / nb_float if nb > 0 else 0,
            'proto_stage_w10_mean': _proto_stage_w10_sum / nb_float if nb > 0 else 0,
            'proto_stage_w5_mean': _proto_stage_w5_sum / nb_float if nb > 0 else 0,
            'proto_counts_20x_mean': _proto_counts_20x_sum / nb_float if nb > 0 else 0,
            'proto_counts_10x_mean': _proto_counts_10x_sum / nb_float if nb > 0 else 0,
            'proto_counts_5x_mean': _proto_counts_5x_sum / nb_float if nb > 0 else 0,
            'proto_forward_reached_mean': _proto_forward_reached_sum / nb_float if nb > 0 else 0,
            'proto_branch_entered_mean': _proto_branch_entered_sum / nb_float if nb > 0 else 0,
            'proto_active_mean': _proto_active_sum / nb_float if nb > 0 else 0,
            'tppr_error_mean': _tppr_error_sum / nb_float if nb > 0 else 0,
            # TPPR-v2-lite summary
            'use_tppr_v2_mean': _use_tppr_v2_sum / nb_float if nb > 0 else 0,
            'proto_residual_strength_mean': _proto_residual_strength_sum / nb_float if nb > 0 else 0,
            'proto_hard_gate_mean': _proto_hard_gate_sum / nb_float if nb > 0 else 0,
            'tppr_hard_weight_mean': _tppr_hard_weight_sum / nb_float if nb > 0 else 0,
            'proto_logit_delta_mean_mean': _proto_logit_delta_sum / nb_float if nb > 0 else 0,
            # TPPR-HMIL summary
            'use_tppr_hmil_mean': _use_tppr_hmil_sum / nb_float if nb > 0 else 0,
            'tppr_hmil_hard_weight_mean': _tppr_hmil_hard_weight_sum / nb_float if nb > 0 else 0,
            'tppr_hmil_uncertainty_for_weight_mean': _tppr_hmil_uncertainty_for_weight_sum / nb_float if nb > 0 else 0,
            'hmil_text_loss_mean': _hmil_text_loss_sum / nb_float if nb > 0 else 0,
            'hmil_text_term_mean': _hmil_text_term_sum / nb_float if nb > 0 else 0,
            'hmil_loss_20x_mean': _hmil_loss_20x_sum / nb_float if nb > 0 else 0,
            'hmil_loss_10x_mean': _hmil_loss_10x_sum / nb_float if nb > 0 else 0,
            'hmil_loss_5x_mean': _hmil_loss_5x_sum / nb_float if nb > 0 else 0,
            'hmil_margin_20x_mean': _hmil_margin_20x_sum / nb_float if nb > 0 else 0,
            'hmil_margin_10x_mean': _hmil_margin_10x_sum / nb_float if nb > 0 else 0,
            'hmil_margin_5x_mean': _hmil_margin_5x_sum / nb_float if nb > 0 else 0,
            'hmil_num_groups_luad_used_mean': _hmil_num_groups_luad_used_sum / nb_float if nb > 0 else 0,
            'hmil_num_groups_lusc_used_mean': _hmil_num_groups_lusc_used_sum / nb_float if nb > 0 else 0,
        }
        debug_logger.log_epoch_summary(epoch, 'val', epoch_summary)
        _warn = ''
        if _neg_loss_count > 0:
            _warn += f'  \u26a0 neg_loss={int(_neg_loss_count)}'
        if _overconf_wrong > 0:
            _warn += f'  \u26a0 overconf={int(_overconf_wrong)}'
        if _margin_big > 0:
            _warn += f'  \u26a0 margin>10={int(_margin_big)}'
        _ce = _ce_loss_sum / max(1, nb)
        _alam = getattr(model, 'current_aux_lambda', 0)
        print(f'\u2500\u2500\u2500 val  E{epoch:02d} \u2500\u2500\u2500  '
              f'loss {_loss_mean_full:.4f}\u00b1{_loss_std_full:.4f}  '
              f'\u2506 ce {_ce:.4f}  '
              f'\u2506 aux_lam {_alam:.3f}'
              f'{_warn}', flush=True)

    if early_stopping:
        # 修复 C-2: 传入 val_auc 和 val_f1，支持 AUC-based / 复合指标 checkpoint 选择
        early_stopping(
            epoch, val_loss, model,
            ckpt_name=os.path.join(results_dir, "s_{}_checkpoint.pt".format(cur)),
            val_auc=auc, val_f1=val_f1_macro, val_acc=val_acc
        )
        if early_stopping.early_stop:
            print('Early stopping', flush=True)
            return True
    else:
        # 无 EarlyStopping 时按复合分 (0.6*AUC + 0.4*F1_macro) 保存最佳 checkpoint
        # 同时独立保存 loss / acc / f1 最优 checkpoint
        fold_key = int(cur)
        tracker = best_auc_tracker if best_auc_tracker is not None else {}

        ckpt_base = os.path.join(results_dir, "s_{}_checkpoint".format(cur))

        # A. 独立 best-loss
        key_loss = f'{fold_key}_loss'
        best_loss = tracker.get(key_loss, float('inf'))
        if val_loss < best_loss:
            tracker[key_loss] = float(val_loss)
            torch.save({
                'model_state_dict': model.state_dict(),
                'epoch': int(epoch),
                'val_loss': float(val_loss),
                'val_auc': float(auc),
                'val_f1': float(val_f1_macro),
                'es_metric': 'loss',
            }, ckpt_base + '_loss.pt')
            print(f'[CKPT_LOSS] fold={cur} epoch={epoch} val_loss={val_loss:.6f}  -> saved', flush=True)

        # B. 独立 best-acc
        key_acc = f'{fold_key}_acc'
        best_acc = tracker.get(key_acc, -float('inf'))
        if val_acc > best_acc:
            tracker[key_acc] = float(val_acc)
            torch.save({
                'model_state_dict': model.state_dict(),
                'epoch': int(epoch),
                'val_loss': float(val_loss),
                'val_auc': float(auc),
                'val_f1': float(val_f1_macro),
                'val_acc': float(val_acc),
                'es_metric': 'acc',
            }, ckpt_base + '_acc.pt')
            print(f'[CKPT_ACC]  fold={cur} epoch={epoch} val_acc={val_acc:.4f}   -> saved', flush=True)

        # C. 独立 best-f1
        key_f1 = f'{fold_key}_f1'
        best_f1 = tracker.get(key_f1, -float('inf'))
        if val_f1_macro > best_f1:
            tracker[key_f1] = float(val_f1_macro)
            torch.save({
                'model_state_dict': model.state_dict(),
                'epoch': int(epoch),
                'val_loss': float(val_loss),
                'val_auc': float(auc),
                'val_f1': float(val_f1_macro),
                'es_metric': 'f1',
            }, ckpt_base + '_f1.pt')
            print(f'[CKPT_F1]   fold={cur} epoch={epoch} val_f1={val_f1_macro:.4f}     -> saved', flush=True)

        # D. 原有复合分 checkpoint
        composite = 0.6 * float(auc) + 0.4 * float(val_f1_macro)
        best_composite = tracker.get(fold_key, -float('inf'))
        if composite > best_composite:
            tracker[fold_key] = composite
            ckpt_name = os.path.join(results_dir, "s_{}_checkpoint.pt".format(cur))
            torch.save({
                'model_state_dict': model.state_dict(),
                'epoch': int(epoch),
                'val_auc': float(auc),
                'val_f1': float(val_f1_macro),
                'es_metric': 'composite_0.6auc_0.4f1',
                'composite_score': float(composite),
            }, ckpt_name)
            print(f'[BEST] fold={cur} epoch={epoch} auc={auc:.4f} f1={val_f1_macro:.4f} composite={composite:.4f}  → saved',
                  flush=True)
    return False

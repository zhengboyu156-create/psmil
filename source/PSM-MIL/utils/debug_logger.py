#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
轻量级调试日志工具
提供结构化日志记录功能，不依赖 pandas
"""
from __future__ import print_function

import os
import json
import csv
import torch
import time
from datetime import datetime


def ensure_dir(path):
    """确保目录存在"""
    if path:
        os.makedirs(path, exist_ok=True)
    return path


def safe_float(x, eps=1e-7):
    """安全转换为 float，处理 tensor/number/None"""
    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        if x.numel() == 1:
            return round(float(x.item()), 6)
        return None  # 多元素 tensor 不直接转
    try:
        return round(float(x), 6)
    except (ValueError, TypeError):
        return None


def safe_tensor_stats(x, eps=1e-7):
    """安全获取 tensor 统计量"""
    if x is None:
        return None
    if not isinstance(x, torch.Tensor):
        return None
    if x.numel() == 0:
        return None
    x_flat = x.float().flatten()
    return {
        "mean": round(float(x_flat.mean().item()), 6),
        "std": round(float(x_flat.std().item()), 6),
        "min": round(float(x_flat.min().item()), 6),
        "max": round(float(x_flat.max().item()), 6),
        "norm": round(float(x_flat.norm().item()), 6),
    }


def prob_stats(p, eps=1e-7):
    """对概率张量计算统计量"""
    if p is None:
        return None
    if not isinstance(p, torch.Tensor):
        return None
    p_flat = p.float().flatten()
    return {
        "mean": round(float(p_flat.mean().item()), 6),
        "std": round(float(p_flat.std().item()), 6),
        "min": round(float(p_flat.min().item()), 6),
        "max": round(float(p_flat.max().item()), 6),
        "gt_0_5_ratio": round(float((p_flat > 0.5).float().mean().item()), 6),
        "gt_0_9_ratio": round(float((p_flat > 0.9).float().mean().item()), 6),
        "lt_0_1_ratio": round(float((p_flat < 0.1).float().mean().item()), 6),
    }


def entropy_of_probs(p, eps=1e-7):
    """计算 Bernoulli/多分类概率的熵"""
    if p is None:
        return None
    if not isinstance(p, torch.Tensor):
        return None
    p = p.float().clamp(eps, 1 - eps)
    if p.dim() == 1:
        # Bernoulli entropy: -p*log(p) - (1-p)*log(1-p)
        return round(float((-p * torch.log(p) - (1 - p) * torch.log(1 - p)).mean().item()), 6)
    else:
        # Multinomial entropy
        return round(float((-p * torch.log(p)).sum(dim=-1).mean().item()), 6)


def multinomial_entropy(p, eps=1e-7):
    """计算多分类概率的熵（归一化）"""
    if p is None:
        return None
    if not isinstance(p, torch.Tensor):
        return None
    p = p.float().clamp(eps, 1 - eps)
    n = p.size(-1)
    ent = -(p * torch.log(p)).sum(dim=-1)
    return round(float(ent.mean().item()), 6)


def append_jsonl(path, obj):
    """追加 JSONL 记录"""
    if not path:
        return
    ensure_dir(os.path.dirname(path))
    with open(path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(obj, ensure_ascii=False) + '\n')


def append_csv_row(path, row_dict, header_if_needed=True):
    """追加 CSV 行"""
    if not path:
        return
    ensure_dir(os.path.dirname(path))
    file_exists = os.path.isfile(path)
    with open(path, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(row_dict.keys()))
        if header_if_needed and not file_exists:
            writer.writeheader()
        writer.writerow(row_dict)


class DebugLogger:
    """调试日志记录器"""

    def __init__(self, results_dir, fold, enable=True, interval=20,
                 max_slides_per_epoch=20, save_logits=True, save_repr_stats=True,
                 model_type=''):
        self.enable = enable
        self.model_type = model_type
        self.interval = interval
        self.max_slides_per_epoch = max_slides_per_epoch
        self.save_logits = save_logits
        self.save_repr_stats = save_repr_stats
        self._fold = fold

        if self.enable:
            self.base_dir = os.path.join(results_dir, 'debug_logs', f'fold_{fold}')
            ensure_dir(self.base_dir)

            # 文件路径
            self.train_batch_path = os.path.join(self.base_dir, 'train_batch_debug.jsonl')
            self.val_slide_path = os.path.join(self.base_dir, 'val_slide_debug.jsonl')
            self.test_slide_path = os.path.join(self.base_dir, 'test_slide_debug.jsonl')
            self.train_epoch_path = os.path.join(self.base_dir, 'train_epoch_summary.jsonl')
            self.val_epoch_path = os.path.join(self.base_dir, 'val_epoch_summary.jsonl')
            self.test_epoch_path = os.path.join(self.base_dir, 'test_epoch_summary.jsonl')
            self.lr_path = os.path.join(self.base_dir, 'lr_history.csv')
            self.negative_loss_path = os.path.join(self.base_dir, 'negative_loss_events.jsonl')
            self.anomaly_path = os.path.join(self.base_dir, 'anomaly_events.jsonl')

            # 运行时统计
            self._slide_count_this_epoch = 0
            self._batch_count_this_epoch = 0
            self._current_epoch = 0
            self._current_phase = 'train'
        else:
            self.base_dir = None
            self.train_batch_path = None
            self.val_slide_path = None
            self.test_slide_path = None
            self.train_epoch_path = None
            self.val_epoch_path = None
            self.test_epoch_path = None
            self.lr_path = None
            self.negative_loss_path = None
            self.anomaly_path = None

    def reset_epoch(self, epoch, phase='train'):
        """重置 epoch 计数器"""
        if self.enable:
            self._current_epoch = epoch
            self._current_phase = phase
            self._slide_count_this_epoch = 0
            self._batch_count_this_epoch = 0

    def should_log_batch(self, batch_idx):
        """判断是否记录该 batch"""
        if not self.enable:
            return False
        return batch_idx % self.interval == 0

    def should_log_slide(self):
        """判断是否记录该 slide（限制数量）"""
        if not self.enable:
            return False
        if self._current_phase == 'train':
            return self.should_log_batch(self._batch_count_this_epoch)
        else:
            return self._slide_count_this_epoch < self.max_slides_per_epoch

    def increment_batch(self):
        """batch 计数 +1"""
        if self.enable:
            self._batch_count_this_epoch += 1

    def increment_slide(self):
        """slide 计数 +1"""
        if self.enable:
            self._slide_count_this_epoch += 1

    def _get_timestamp(self):
        return datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]

    def _base_record(self, phase, epoch, batch_idx=None, slide_id=None, label=None, pred=None):
        """基础记录字段"""
        rec = {
            "timestamp": self._get_timestamp(),
            "phase": phase,
            "epoch": epoch,
            "fold": int(self._fold),
        }
        if batch_idx is not None:
            rec["batch_idx"] = batch_idx
        if slide_id is not None:
            rec["slide_id"] = str(slide_id)
        if label is not None:
            rec["label"] = int(label) if isinstance(label, torch.Tensor) else int(label)
        if pred is not None:
            rec["pred"] = int(pred) if isinstance(pred, torch.Tensor) else int(pred)
        return rec

    def log_train_batch(self, epoch, batch_idx, running_loss, running_acc, lr,
                        debug_info, slide_id=None, label=None, pred=None):
        """记录训练 batch"""
        if not self.should_log_batch(batch_idx):
            return

        rec = self._base_record('train', epoch, batch_idx, slide_id, label, pred)
        rec.update({
            "running_loss": safe_float(running_loss),
            "running_acc": safe_float(running_acc),
            "lr": safe_float(lr),
        })

        # 添加 debug_info 核心字段
        self._add_debug_fields(rec, debug_info)

        append_jsonl(self.train_batch_path, rec)
        self.increment_batch()

    def log_val_slide(self, epoch, slide_id, label, pred, debug_info, is_anomaly=False):
        """记录验证 slide"""
        if not self.should_log_slide() and not is_anomaly:
            self.increment_slide()
            return

        rec = self._base_record('val', epoch, slide_id=slide_id, label=label, pred=pred)
        self._add_debug_fields(rec, debug_info)
        rec["is_anomaly"] = is_anomaly

        append_jsonl(self.val_slide_path, rec)
        self.increment_slide()

        # 异常样本也记录到 anomaly 文件
        if is_anomaly:
            append_jsonl(self.anomaly_path, rec)

    def log_test_slide(self, epoch, slide_id, label, pred, debug_info, is_anomaly=False):
        """记录测试 slide"""
        if not self.should_log_slide() and not is_anomaly:
            self.increment_slide()
            return

        rec = self._base_record('test', epoch, slide_id=slide_id, label=label, pred=pred)
        self._add_debug_fields(rec, debug_info)
        rec["is_anomaly"] = is_anomaly

        append_jsonl(self.test_slide_path, rec)
        self.increment_slide()

        if is_anomaly:
            append_jsonl(self.anomaly_path, rec)

    def _add_debug_fields(self, rec, info):
        """从 debug_info 提取字段到记录"""
        if info is None:
            return

        # loss 分解
        for key in ['ce_loss', 'zoom_reg', 'attn_entropy', 'pg_loss', 'critic_loss',
                    'policy_entropy', 'total_loss', 'attn_entropy_term',
                    'policy_entropy_term', 'pg_term', 'critic_term']:
            if key in info:
                rec[key] = safe_float(info[key])

        # logits 统计
        if self.save_logits and 'logits' in info:
            logits = info['logits']
            if isinstance(logits, torch.Tensor) and logits.numel() > 0:
                rec['logits_mean'] = safe_float(logits.mean())
                rec['logits_max'] = safe_float(logits.max())
                rec['logits_min'] = safe_float(logits.min())
                if logits.view(-1).numel() >= 2:
                    top2 = logits.view(-1).topk(2).values
                    rec['logit_margin'] = safe_float(top2[0] - top2[1])

        if 'probs' in info and self.save_logits:
            probs = info['probs']
            if isinstance(probs, torch.Tensor) and probs.numel() > 0:
                rec['prob_max'] = safe_float(probs.max())

        # 阶段 logits 统计 (logits_20x, logits_10x, logits_5x, logits_20_10)
        for name in ['logits_20x', 'logits_10x', 'logits_5x', 'logits_20_10']:
            if name in info and isinstance(info[name], torch.Tensor):
                lx = info[name]
                if lx.numel() > 0:
                    rec[f'{name}_mean'] = safe_float(lx.mean())
                    rec[f'{name}_max'] = safe_float(lx.max())
                    rec[f'{name}_min'] = safe_float(lx.min())
                    if lx.view(-1).numel() >= 2:
                        top2 = lx.view(-1).topk(2).values
                        rec[f'{name}_margin'] = safe_float(top2[0] - top2[1])
                        # prob_max = softmax 后最大概率
                        p = torch.softmax(lx.float(), dim=-1)
                        rec[f'{name}_prob_max'] = safe_float(p.max())
                    # 从 debug_info 取 uncertainty（如果有的话）
                    if name == 'logits_20x' and 'u20' in info:
                        rec[f'{name}_uncertainty'] = safe_float(info.get('u20'))
                    elif name == 'logits_20_10' and 'u20_10' in info:
                        rec[f'{name}_uncertainty'] = safe_float(info.get('u20_10'))

        # hierarchical uncertainty gating 字段
        for key in ['hierarchical', 'u20', 'u10', 'u20_10',
                    'gate_10x', 'gate_5x',
                    'call_10x', 'call_5x']:
            if key in info:
                val = info[key]
                if isinstance(val, bool):
                    rec[key] = val
                else:
                    rec[key] = safe_float(val)

        # local_align_loss / route_cost
        for key in ['local_align_loss', 'route_cost']:
            if key in info:
                rec[key] = safe_float(info[key])

        # stage aux losses
        for key in ['aux_loss_20x', 'aux_loss_10x', 'aux_loss_5x']:
            if key in info:
                rec[key] = safe_float(info[key])

        # zoom policy
        for key in ['zoom_out_p_20x', 'zoom_out_p_10x', 'zoom_p_10x', 'zoom_p_20x']:
            if key in info and isinstance(info[key], torch.Tensor):
                p = info[key]
                rec[f'{key}_mean'] = safe_float(p.mean())
                rec[f'{key}_std'] = safe_float(p.std())
                rec[f'{key}_gt_0.5'] = safe_float((p > 0.5).float().mean())
                rec[f'{key}_gt_0.9'] = safe_float((p > 0.9).float().mean())
                rec[f'{key}_lt_0.1'] = safe_float((p < 0.1).float().mean())

        # fusion weights
        if 'fusion_weights' in info and info['fusion_weights'] is not None:
            fw = info['fusion_weights']
            if isinstance(fw, (list, tuple)) and len(fw) >= 3:
                rec['fusion_w0'] = safe_float(fw[0])
                rec['fusion_w1'] = safe_float(fw[1])
                rec['fusion_w2'] = safe_float(fw[2])

        # hierarchical stage fusion weights (stage_w20/w10/w5)
        if info.get('hierarchical', False):
            if 'fusion_weights' in info and info['fusion_weights'] is not None:
                fw = info['fusion_weights']
                if isinstance(fw, (list, tuple)) and len(fw) >= 3:
                    rec['stage_w20'] = safe_float(fw[0])
                    rec['stage_w10'] = safe_float(fw[1])
                    rec['stage_w5'] = safe_float(fw[2])

        # 表征统计
        if self.save_repr_stats:
            for key in ['M_20x', 'M_10x', 'M_5x', 'M_40x', 'M_10x_repr', 'M_20x_repr', 'M_5x_repr',
                        'text_proj_20x', 'text_proj_10x', 'text_proj_5x',
                        'intent_20x', 'intent_10x', 'intent_5x']:
                if key in info and isinstance(info[key], torch.Tensor):
                    rec[f'{key}_norm'] = safe_float(info[key].norm())
                    rec[f'{key}_mean'] = safe_float(info[key].mean())

        # TPPR-MIL 字段提取
        for key in ['use_proto_routing', 'proto_active', 'proto_forward_reached',
                    'proto_branch_entered', 'tppr_error']:
            if key in info:
                val = info[key]
                if isinstance(val, bool):
                    rec[key] = val
                else:
                    rec[key] = safe_float(val)

        if 'tppr_error_msg' in info:
            rec['tppr_error_msg'] = str(info['tppr_error_msg'])

        for key in ['proto_text_loss', 'proto_consistency_loss', 'proto_diversity_loss',
                    'proto_text_term', 'proto_consistency_term', 'proto_diversity_term',
                    'd20_10', 'd20_5',
                    'proto_stage_w20', 'proto_stage_w10', 'proto_stage_w5',
                    'proto_counts_20x', 'proto_counts_10x', 'proto_counts_5x']:
            if key in info:
                rec[key] = safe_float(info[key])

        for key in ['final_logits_before_proto', 'final_logits_after_proto']:
            if key in info and isinstance(info[key], list):
                val = info[key]
                if len(val) > 0:
                    rec[f'{key}_mean'] = safe_float(sum(val) / len(val))
                    rec[f'{key}_max'] = safe_float(max(val))
                    rec[f'{key}_min'] = safe_float(min(val))
                else:
                    rec[f'{key}_mean'] = 0.0
                    rec[f'{key}_max'] = 0.0
                    rec[f'{key}_min'] = 0.0

        # TPPR-v2-lite scalar fields
        for key in ['use_tppr_v2', 'proto_residual_strength', 'proto_hard_gate',
                    'tppr_hard_weight', 'proto_logit_delta_mean']:
            if key in info:
                rec[key] = safe_float(info[key])

        # TPPR-HMIL fields
        hmil_scalar_keys = [
            'use_tppr_hmil', 'tppr_hmil_tau', 'tppr_hmil_margin', 'tppr_hmil_topk',
            'tppr_hmil_use_5x', 'tppr_hmil_uncertainty_threshold',
            'tppr_hmil_uncertainty_width', 'tppr_hmil_group_dropout',
            'tppr_hmil_hard_weight', 'tppr_hmil_uncertainty_for_weight',
            'hmil_text_loss', 'hmil_text_term',
            'hmil_loss_20x', 'hmil_loss_10x', 'hmil_loss_5x',
            'hmil_margin_20x', 'hmil_margin_10x', 'hmil_margin_5x',
            'hmil_pos_score_20x', 'hmil_neg_score_20x',
            'hmil_pos_score_10x', 'hmil_neg_score_10x',
            'hmil_pos_score_5x', 'hmil_neg_score_5x',
            'hmil_pred_class_20x', 'hmil_pred_class_10x', 'hmil_pred_class_5x',
            'hmil_num_groups_luad_used', 'hmil_num_groups_lusc_used',
        ]
        for key in hmil_scalar_keys:
            if key in info:
                val = info[key]
                if isinstance(val, bool):
                    rec[key] = val
                else:
                    rec[key] = safe_float(val)

        # TPPR-HMIL string fields (top groups)
        hmil_str_keys = [
            'hmil_top_group_pos_20x', 'hmil_top_group_neg_20x',
            'hmil_top_group_pos_10x', 'hmil_top_group_neg_10x',
            'hmil_top_group_pos_5x', 'hmil_top_group_neg_5x',
        ]
        for key in hmil_str_keys:
            if key in info:
                rec[key] = str(info[key])

        # E2C fields
        e2c_scalar_keys = [
            'use_evidence_classifier_consistency', 'e2c_lambda',
            'e2c_margin_threshold', 'e2c_py_threshold', 'e2c_class1_boost',
            'e2c_active', 'e2c_loss', 'e2c_term',
            'e2c_py', 'e2c_evidence_margin',
            'e2c_evidence_pred', 'e2c_label', 'e2c_class1_boost_applied',
        ]
        for key in e2c_scalar_keys:
            if key in info:
                rec[key] = safe_float(info[key])

        # Class1-only E2C Rescue fields (always write, even if value is 0)
        class1_e2c_defaults = {
            'use_class1_e2c_rescue': 0,
            'class1_e2c_active': 0,
            'class1_e2c_loss': 0.0,
            'class1_e2c_term': 0.0,
            'class1_e2c_prob_class1': 0.0,
            'class1_e2c_margin_20x': 0.0,
            'class1_e2c_margin_10x': 0.0,
            'class1_e2c_target_prob': 0.0,
            'class1_e2c_label': -1,
            'class1_e2c_lambda': 0.0,
            'class1_e2c_py_threshold': 0.0,
            'class1_e2c_margin_threshold': 0.0,
        }
        for key, default in class1_e2c_defaults.items():
            val = info.get(key, default)
            if isinstance(val, bool):
                rec[key] = val
            elif isinstance(val, int):
                rec[key] = val
            else:
                rec[key] = safe_float(val)

        # TPPR-v2-lite prototype logits (list fields with summary stats)
        for key in ['proto_logits_20x', 'proto_logits_10x', 'proto_logits_5x', 'proto_logits_fused']:
            if key in info and isinstance(info[key], list):
                val = info[key]
                if len(val) > 0:
                    rec[f'{key}_mean'] = safe_float(sum(val) / len(val))
                    rec[f'{key}_max'] = safe_float(max(val))
                    rec[f'{key}_min'] = safe_float(min(val))
                    # Margin: max - second_max if len >= 2
                    if len(val) >= 2:
                        sorted_val = sorted(val, reverse=True)
                        rec[f'{key}_margin'] = safe_float(sorted_val[0] - sorted_val[1])
                    else:
                        rec[f'{key}_margin'] = 0.0
                else:
                    rec[f'{key}_mean'] = 0.0
                    rec[f'{key}_max'] = 0.0
                    rec[f'{key}_min'] = 0.0
                    rec[f'{key}_margin'] = 0.0

        # EviMIL quadrant evidence scoring
        evimil_scalar_keys = [
            'evimil_gate_active',
            'evimil_debug_active',
            'evimil_quadrant_computed',
            'evimil_bank20_available', 'evimil_bank10_available', 'evimil_bank5_available',
            'evimil_proto20_available', 'evimil_proto10_available', 'evimil_proto5_available',
            'evimil_20x_num_luad_evidence', 'evimil_20x_num_lusc_evidence',
            'evimil_20x_num_irrelevant', 'evimil_20x_num_ambiguous',
            'evimil_20x_mean_strength', 'evimil_20x_mean_margin',
            'evimil_10x_num_luad_evidence', 'evimil_10x_num_lusc_evidence',
            'evimil_10x_num_irrelevant', 'evimil_10x_num_ambiguous',
            'evimil_10x_mean_strength', 'evimil_10x_mean_margin',
            'evimil_5x_num_luad_evidence', 'evimil_5x_num_lusc_evidence',
            'evimil_5x_num_irrelevant', 'evimil_5x_num_ambiguous',
            'evimil_5x_mean_strength', 'evimil_5x_mean_margin',
            # EviMIL sparse selection debug
            'use_evimil_sparse_debug', 'evimil_sparse_keep_ambiguous',
            'evimil_sparse_min_keep', 'evimil_sparse_topk_ratio',
            'evimil_20x_sparse_keep_count', 'evimil_20x_sparse_drop_count', 'evimil_20x_sparse_keep_ratio',
            'evimil_10x_sparse_keep_count', 'evimil_10x_sparse_drop_count', 'evimil_10x_sparse_keep_ratio',
            'evimil_5x_sparse_keep_count', 'evimil_5x_sparse_drop_count', 'evimil_5x_sparse_keep_ratio',
            'evimil_sparse_total_keep_count', 'evimil_sparse_total_drop_count', 'evimil_sparse_total_keep_ratio',
            # EviMIL sparse aggregation
            'use_evimil_sparse_aggregation', 'evimil_sparse_alpha',
            'evimil_sparse_aggregation_used', 'evimil_sparse_num_scales_used',
            'evimil_sparse_logits_norm', 'evimil_dense_logits_norm', 'evimil_final_delta_norm',
            'evimil_sparse_prob_luad', 'evimil_sparse_prob_lusc',
            # EviMIL morphology typing
            'evimil_morph_typing_used',
            'evimil_morph_num_diagnostic_luad', 'evimil_morph_num_diagnostic_lusc',
            'evimil_morph_num_ambiguous', 'evimil_morph_num_context',
            'evimil_morph_num_irrelevant', 'evimil_morph_num_retyped_from_luad',
            'evimil_morph_keep_ambiguous',
        ]
        for key in evimil_scalar_keys:
            if key in info:
                val = info[key]
                if isinstance(val, bool):
                    rec[key] = val
                else:
                    rec[key] = safe_float(val)

        # EviMIL string fields (top_groups, error_msg)
        evimil_str_keys = [
            'evimil_20x_top_groups',
            'evimil_10x_top_groups',
            'evimil_5x_top_groups',
            'evimil_error_msg',
            # EviMIL sparse kept groups
            'evimil_20x_sparse_kept_groups',
            'evimil_10x_sparse_kept_groups',
            'evimil_5x_sparse_kept_groups',
            'evimil_sparse_agg_error_msg',
            # EviMIL morphology typing string fields
            'evimil_morph_non_diag_hits',
            'evimil_morph_conflict_hits',
        ]
        for key in evimil_str_keys:
            if key in info:
                rec[key] = str(info[key])

    def log_epoch_summary(self, epoch, phase, summary_dict):
        """记录 epoch 总结"""
        if not self.enable:
            return

        rec = {
            "timestamp": self._get_timestamp(),
            "phase": phase,
            "epoch": epoch,
        }

        # 基础指标
        for key in ['n_samples', 'lr', 'accuracy', 'auc', 'f1_macro', 'loss_mean',
                    'loss_std', 'loss_min', 'loss_max']:
            if key in summary_dict:
                rec[key] = safe_float(summary_dict[key])

        # loss 分解均值
        for key in ['ce_loss_mean', 'zoom_reg_mean', 'attn_entropy_mean',
                    'pg_loss_mean', 'critic_loss_mean', 'policy_entropy_mean',
                    'total_loss_mean', 'attn_entropy_term_mean',
                    'policy_entropy_term_mean', 'pg_term_mean', 'critic_term_mean',
                    'attn_entropy_20x_mean', 'attn_entropy_10x_mean',
                    'zoom_entropy_20x_mean', 'zoom_entropy_10x_mean']:
            if key in summary_dict:
                rec[key] = safe_float(summary_dict[key])

        # loss 分解极值
        for key in ['total_loss_min', 'total_loss_max', 'ce_loss_min', 'ce_loss_max',
                    'attn_entropy_min', 'attn_entropy_max',
                    'policy_entropy_min', 'policy_entropy_max']:
            if key in summary_dict:
                rec[key] = safe_float(summary_dict[key])

        # logits/prob
        for key in ['final_logit_norm_mean', 'final_logit_margin_mean',
                    'final_logit_margin_max', 'final_prob_max_mean', 'final_prob_max_max']:
            if key in summary_dict:
                rec[key] = safe_float(summary_dict[key])

        # zoom policy
        for key in ['zoom_p_10x_mean', 'zoom_p_10x_std',
                    'zoom_p_10x_gt_0.5_mean', 'zoom_p_10x_gt_0.9_mean',
                    'zoom_p_20x_mean', 'zoom_p_20x_std',
                    'zoom_p_20x_gt_0.5_mean', 'zoom_p_20x_gt_0.9_mean',
                    'zoom_p_20x_lt_0.1_mean']:
            if key in summary_dict:
                rec[key] = safe_float(summary_dict[key])

        # attention
        for key in ['top1_attn_20x_mean', 'top1_attn_10x_mean',
                    'top5_attn_20x_mean', 'top5_attn_10x_mean']:
            if key in summary_dict:
                rec[key] = safe_float(summary_dict[key])

        # fusion
        for key in ['fusion_w0_mean', 'fusion_w1_mean', 'fusion_w2_mean',
                    'dominant_scale_ratio_0', 'dominant_scale_ratio_1', 'dominant_scale_ratio_2']:
            if key in summary_dict:
                rec[key] = safe_float(summary_dict[key])

        # 异常计数
        for key in ['negative_loss_count', 'nan_count', 'inf_count',
                    'overconfident_wrong_count', 'huge_logit_margin_count',
                    'zoom_collapse_high_count', 'zoom_collapse_low_count']:
            if key in summary_dict:
                rec[key] = int(summary_dict[key])

        # 选择数量
        for key in ['n_input_20x', 'n_selected_10x', 'n_selected_5x',
                    'n_input_10x', 'n_selected_20x', 'n_selected_40x']:
            if key in summary_dict:
                rec[key] = int(summary_dict[key])

        # hierarchical 字段
        for key in ['u20_mean', 'u10_mean', 'u20_10_mean',
                    'gate_10x_mean', 'gate_5x_mean',
                    'route_cost_mean', 'local_align_loss_mean',
                    'aux_loss_20x_mean', 'aux_loss_10x_mean', 'aux_loss_5x_mean',
                    'call_10x_ratio', 'call_5x_ratio',
                    'stage_w20_mean', 'stage_w10_mean', 'stage_w5_mean']:
            if key in summary_dict:
                rec[key] = safe_float(summary_dict[key])

        # TPPR-MIL 字段
        for key in ['proto_active_mean', 'proto_forward_reached_mean',
                    'proto_branch_entered_mean', 'tppr_error_mean',
                    'proto_text_loss_mean', 'proto_consistency_loss_mean',
                    'proto_diversity_loss_mean', 'proto_text_term_mean',
                    'proto_consistency_term_mean', 'proto_diversity_term_mean',
                    'd20_10_mean', 'd20_5_mean',
                    'proto_stage_w20_mean', 'proto_stage_w10_mean', 'proto_stage_w5_mean',
                    'proto_counts_20x_mean', 'proto_counts_10x_mean', 'proto_counts_5x_mean',
                    'proto_active_ratio', 'tppr_error_ratio']:
            if key in summary_dict:
                rec[key] = safe_float(summary_dict[key])

        # TPPR-v2-lite 字段
        for key in ['use_tppr_v2_mean', 'proto_residual_strength_mean',
                    'proto_hard_gate_mean', 'tppr_hard_weight_mean',
                    'proto_logit_delta_mean_mean',
                    'proto_logits_20x_mean', 'proto_logits_20x_max', 'proto_logits_20x_min', 'proto_logits_20x_margin',
                    'proto_logits_10x_mean', 'proto_logits_10x_max', 'proto_logits_10x_min', 'proto_logits_10x_margin',
                    'proto_logits_5x_mean', 'proto_logits_5x_max', 'proto_logits_5x_min', 'proto_logits_5x_margin',
                    'proto_logits_fused_mean', 'proto_logits_fused_max', 'proto_logits_fused_min', 'proto_logits_fused_margin',
                    'final_logits_before_proto_mean', 'final_logits_after_proto_mean']:
            if key in summary_dict:
                rec[key] = safe_float(summary_dict[key])

        # TPPR-HMIL 字段
        for key in ['use_tppr_hmil_mean',
                    'tppr_hmil_hard_weight_mean', 'tppr_hmil_uncertainty_for_weight_mean',
                    'hmil_text_loss_mean', 'hmil_text_term_mean',
                    'hmil_loss_20x_mean', 'hmil_loss_10x_mean', 'hmil_loss_5x_mean',
                    'hmil_margin_20x_mean', 'hmil_margin_10x_mean', 'hmil_margin_5x_mean',
                    'hmil_num_groups_luad_used_mean', 'hmil_num_groups_lusc_used_mean']:
            if key in summary_dict:
                rec[key] = safe_float(summary_dict[key])

        # 选择路径
        path = self.val_epoch_path if phase == 'val' else self.test_epoch_path
        if phase == 'train':
            path = self.train_epoch_path
        append_jsonl(path, rec)

    def log_lr(self, epoch, lr_before, lr_after, scheduler_type=None):
        """记录学习率"""
        if not self.enable:
            return
        row = {
            "epoch": epoch,
            "lr_before": safe_float(lr_before),
            "lr_after": safe_float(lr_after),
            "scheduler_type": scheduler_type or "unknown",
        }
        append_csv_row(self.lr_path, row, header_if_needed=True)

    def log_negative_loss(self, epoch, phase, slide_id, debug_info):
        """记录负 loss 事件"""
        if not self.enable:
            return
        rec = {
            "timestamp": self._get_timestamp(),
            "phase": phase,
            "epoch": epoch,
            "slide_id": str(slide_id) if slide_id else None,
        }
        self._add_debug_fields(rec, debug_info)
        append_jsonl(self.negative_loss_path, rec)

    def print_epoch_summary(self, epoch, phase, summary_dict):
        """打印简洁的 epoch 摘要"""
        if not self.enable:
            return

        is_val = (phase == 'val')
        if is_val:
            # Val: loss_* are full-val, debug fields are sampled
            ce = safe_float(summary_dict.get('ce_loss_mean_sampled', 0))
            zoom = safe_float(summary_dict.get('zoom_reg_mean_sampled', 0))
            attn = safe_float(summary_dict.get('attn_entropy_mean_sampled', 0))
            pg = safe_float(summary_dict.get('pg_loss_mean_sampled', 0))
            critic = safe_float(summary_dict.get('critic_term_mean_sampled', 0))
            pol = safe_float(summary_dict.get('policy_entropy_term_mean_sampled', 0))
            total = safe_float(summary_dict.get('loss_mean', 0))
            loss_std = safe_float(summary_dict.get('loss_std_full_val', 0))
            n_sampled = int(summary_dict.get('n_sampled_debug_slides', 0))
        else:
            # Train: all fields are full
            ce = safe_float(summary_dict.get('ce_loss_mean', 0))
            zoom = safe_float(summary_dict.get('zoom_reg_mean', 0))
            attn = safe_float(summary_dict.get('attn_entropy_mean', 0))
            pg = safe_float(summary_dict.get('pg_loss_mean', 0))
            critic = safe_float(summary_dict.get('critic_term_mean', 0))
            pol = safe_float(summary_dict.get('policy_entropy_term_mean', 0))
            total = safe_float(summary_dict.get('loss_mean', 0))
            loss_std = 0.0
            n_sampled = 0

        auc = safe_float(summary_dict.get('auc', 0))
        f1 = safe_float(summary_dict.get('f1_macro', 0))
        acc = safe_float(summary_dict.get('accuracy', 0))

        def _z(d, k):
            v = safe_float(d.get(k, None))
            return v if v is not None else 0.0

        z20_mean = _z(summary_dict, 'zoom_p_20x_mean')
        z20_std = _z(summary_dict, 'zoom_p_20x_std')
        z20_gt9 = _z(summary_dict, 'zoom_p_20x_gt_0.9_mean')
        z20_lt1 = _z(summary_dict, 'zoom_p_20x_lt_0.1_mean')
        z10_mean = _z(summary_dict, 'zoom_p_10x_mean')
        z10_std = _z(summary_dict, 'zoom_p_10x_std')

        def _f(d, k):
            v = safe_float(d.get(k, None))
            if v is None:
                v = safe_float(d.get(k.replace('_mean', ''), None))
            return v if v is not None else 0.0

        fw0 = _f(summary_dict, 'fusion_w0_mean')
        fw1 = _f(summary_dict, 'fusion_w1_mean')
        fw2 = _f(summary_dict, 'fusion_w2_mean')

        dom0 = _f(summary_dict, 'dominant_scale_ratio_0')
        dom1 = _f(summary_dict, 'dominant_scale_ratio_1')
        dom2 = _f(summary_dict, 'dominant_scale_ratio_2')

        neg_cnt = int(summary_dict.get('negative_loss_count', 0))
        overconf = int(summary_dict.get('overconfident_wrong_count', 0))
        margin_big = int(summary_dict.get('huge_logit_margin_count', 0))

        # hierarchical 摘要字段
        hier_u20 = safe_float(summary_dict.get('u20_mean', None)) or 0.0
        hier_u10 = safe_float(summary_dict.get('u10_mean', None)) or 0.0
        hier_u2010 = safe_float(summary_dict.get('u20_10_mean', None)) or 0.0
        hier_gate10 = safe_float(summary_dict.get('gate_10x_mean', None)) or 0.0
        hier_gate5 = safe_float(summary_dict.get('gate_5x_mean', None)) or 0.0
        hier_call10 = safe_float(summary_dict.get('call_10x_ratio', None)) or 0.0
        hier_call5 = safe_float(summary_dict.get('call_5x_ratio', None)) or 0.0
        hier_route = safe_float(summary_dict.get('route_cost_mean', None)) or 0.0
        hier_local = safe_float(summary_dict.get('local_align_loss_mean', None)) or 0.0
        hier_aux20 = safe_float(summary_dict.get('aux_loss_20x_mean', None)) or 0.0
        hier_aux10 = safe_float(summary_dict.get('aux_loss_10x_mean', None)) or 0.0
        hier_aux5 = safe_float(summary_dict.get('aux_loss_5x_mean', None)) or 0.0
        hier_stage20 = safe_float(summary_dict.get('stage_w20_mean', None)) or 0.0
        hier_stage10 = safe_float(summary_dict.get('stage_w10_mean', None)) or 0.0
        hier_stage5 = safe_float(summary_dict.get('stage_w5_mean', None)) or 0.0

        extra_tag = f' n_s={n_sampled}' if is_val else ''

        is_e10 = (self.model_type == 'E10')

        print(f"[debug epoch {epoch} {phase}{extra_tag}]")
        print(f"  loss={total:.4f}±{loss_std:.4f} ce={ce:.4f}"
              + (f" zoom={zoom:.4f} attn_ent={attn:.4f} "
                 f"pg={pg:.4f} critic={critic:.4f} pol_ent={pol:.4f}" if not is_e10 else ""))
        print(f"  auc={auc:.4f} f1={f1:.4f} acc={acc:.4f}")
        if not is_e10:
            print(f"  z20={z20_mean:.3f} z10={z10_mean:.3f} "
                  f"z20>0.9={z20_gt9:.2f} z20<0.1={z20_lt1:.2f}")
            print(f"  fuse=[{fw0:.2f},{fw1:.2f},{fw2:.2f}] dom=[{dom0:.2f},{dom1:.2f},{dom2:.2f}]")
            print(f"  neg_loss={neg_cnt} overconf_wrong={overconf} margin>10={margin_big}")
        # hierarchical 路由诊断行（只要开启 hierarchical 就打印，不要因为值接近0而隐藏）
        if summary_dict.get('hierarchical', False) and not is_e10:
            print(f"  hier: u20={hier_u20:.4f} u20_10={hier_u2010:.4f} "
                  f"gate10={hier_gate10:.3f} gate5={hier_gate5:.3f} "
                  f"call10={hier_call10:.2f} call5={hier_call5:.2f} "
                  f"route={hier_route:.4f} local={hier_local:.4f} "
                  f"aux=[{hier_aux20:.3f},{hier_aux10:.3f},{hier_aux5:.3f}] "
                  f"stage=[{hier_stage20:.2f},{hier_stage10:.2f},{hier_stage5:.2f}]")


def save_run_config(results_dir, args, extra_info=None):
    """保存运行配置到 JSON"""
    import platform
    import sys

    config = {
        "timestamp": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        "python_version": sys.version,
        "pytorch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() and torch.cuda.device_count() > 0 else None,
        "random_seed": getattr(args, 'seed', None),
        "model_type": getattr(args, 'model_type', None),
        "exp_code": getattr(args, 'exp_code', None),
    }

    # 序列化 argparse
    args_dict = {}
    for key in dir(args):
        if not key.startswith('_'):
            val = getattr(args, key)
            if val is None or isinstance(val, (str, int, float, bool)):
                args_dict[key] = val
    config['args'] = args_dict

    if extra_info:
        config.update(extra_info)

    config_path = os.path.join(results_dir, 'debug_logs', 'run_config.json')
    ensure_dir(os.path.dirname(config_path))
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    return config_path

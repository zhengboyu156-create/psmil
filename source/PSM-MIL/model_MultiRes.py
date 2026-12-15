# coding=utf-8
"""
model_MultiRes.py — 多尺度 Zoom Policy 模型（第二轮精修）

修复要点:
  C-1: attention_block 只接收 [1,L] 门控向量，不接收 [2,L]
       → 新增 _make_posterior_weighted_intent()，基于当前 bag 表征动态加权
  C-2: 所有 logits 必须使用 projected text（[2,1024]），不能用 raw [2,512]
  C-3: 删除误导的 _get_text_intent(for_attention=True/False)，统一用新接口
  C-4: raw template bank 真正参与分类：
       → 有 raw 时，用 template ensemble logits
       → 无 raw 时，退化为 prototype logits
  C-5: HighRes_CoT 截断索引：显式维护 local_to_global，消除错位
  C-6: per-parent gating：正确的 child→parent 聚合，消除 parent/child 混淆
  C-7: 统一文本使用规则：attention=posterior-weighted [1,L]，logits=projected [2,L]
  C-8: init_text_features 支持三种格式的 raw/prototype 缓存
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ZoomPolicyHead(nn.Module):
    """学习型缩放策略头：P(zoom) ∈ (0,1)。"""
    def __init__(self, in_dim=1024, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class attention_block(nn.Module):
    """
    单头注意力聚合。

    text_intent 形状必须为 [1, L]（单个门控向量）。
    不再支持 [2, L] 等其他形状。
    """
    def __init__(self, config, intent_drop_rate=0.0, lambda_text=0.1):
        super().__init__()
        self.L = 1024
        self.D = 256
        self.K = 1
        self.attention_V = nn.Sequential(nn.Linear(self.L, self.D), nn.Tanh())
        self.attention_U = nn.Sequential(nn.Linear(self.L, self.D), nn.Sigmoid())
        self.attention_weights = nn.Linear(self.D, self.K)
        self.lambda_text = nn.Parameter(torch.tensor(lambda_text))

    def forward(self, x, text_intent=None):
        H = x.float()  # [N, L]

        if text_intent is not None:
            # text_intent 必须是 [1, L] 或 [L]
            if text_intent.dim() == 2:
                text_intent = text_intent.squeeze(0)  # [L]

        # 不使用 sigmoid 门控修改特征，直接用原始特征
        H_att = H

        A_V = self.attention_V(H_att)
        A_U = self.attention_U(H_att)
        A = self.attention_weights(A_V * A_U)     # [N, 1]
        A = torch.transpose(A, 1, 0)              # [1, N]

        if text_intent is not None:
            # 逐 patch 余弦相似度偏置，加在 attention score 上
            H_norm = F.normalize(H, dim=-1)
            T_norm = F.normalize(text_intent.unsqueeze(0), dim=-1)
            sim = torch.mm(H_norm, T_norm.T)  # [N, 1]
            A = A + self.lambda_text * sim.T  # [1, N]

        A = F.softmax(A, dim=1)
        M = torch.mm(A, H)                       # [1, L]
        return M, A


# ---------------------------------------------------------------------------
# 多尺度模型基类共享方法
# ---------------------------------------------------------------------------
def _dict_tensors_to_device(obj, device):
    """递归将嵌套 dict 中的所有 tensor 移动到指定 device。"""
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    elif isinstance(obj, dict):
        return {k: _dict_tensors_to_device(v, device) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return type(obj)(_dict_tensors_to_device(x, device) for x in obj)
    return obj


def _flatten_grouped_raw_templates(raw_scale_dict):
    """
    将 raw templates 从 grouped 格式或 flat 格式统一展开为 flat 格式。

    输入 (raw_scale_dict) 可能是:
      旧版 flat:
        {"class_name": tensor[T,512], ...}
      新版 grouped:
        {"class_name": {"group1": tensor[T1,512], ...}, ...}

    输出 (固定格式):
        {"class_name": tensor[T_all,512], ...}
        或空 dict {} 如果无法展开
    """
    if raw_scale_dict is None:
        return None

    result = {}
    for cls_name in raw_scale_dict.keys():
        raw_cls = raw_scale_dict[cls_name]

        # 已经是 tensor，直接返回
        if isinstance(raw_cls, torch.Tensor):
            result[cls_name] = raw_cls
            continue

        # 是 dict，按 group 顺序 cat
        if isinstance(raw_cls, dict) and len(raw_cls) > 0:
            tensors = []
            for g_name, g_tensor in raw_cls.items():
                if isinstance(g_tensor, torch.Tensor) and g_tensor.numel() > 0:
                    tensors.append(g_tensor)
            if len(tensors) > 0:
                result[cls_name] = torch.cat(tensors, dim=0)
            else:
                result[cls_name] = None
            continue

        # 无法处理，返回 None
        result[cls_name] = None

    return result


def _select_best_text_sources(text_prompt_feature, device):
    """
    统一决定优先使用哪些字段填充文本缓存。

    返回 dict:
      {
        'raw_templates': {
          '5x': {"LUAD": tensor, "LUSC": tensor} or None,
          '10x': {"LUAD": tensor, "LUSC": tensor} or None,
          '20x': {"LUAD": tensor, "LUSC": tensor} or None,
        },
        'class_prototype': {
          '5x': [2,512] or None,
          '10x': [2,512] or None,
          '20x': [2,512] or None,
        },
        'semantic_prototype': {
          '5x': {"LUAD": {group: [1,512]}, "LUSC": {...}} or None,
          '10x': ...,
          '20x': ...,
        }
      }
    """
    result = {
        'raw_templates': {'5x': None, '10x': None, '20x': None},
        'class_prototype': {'5x': None, '10x': None, '20x': None},
        'semantic_prototype': {'5x': None, '10x': None, '20x': None},
    }

    if not isinstance(text_prompt_feature, dict):
        # 纯 tensor: [6,512] 或 [2,512]
        tf = text_prompt_feature
        if isinstance(tf, torch.Tensor):
            if tf.shape[0] >= 6:
                proto = tf[4:6].clone()
            else:
                proto = tf.clone()
            result['class_prototype']['20x'] = proto
        return result

    # 1. Semantic prototypes (如果存在)
    if 'semantic_prototype' in text_prompt_feature and text_prompt_feature['semantic_prototype'] is not None:
        sem_proto = text_prompt_feature['semantic_prototype']
        for mag in ['5x', '10x', '20x']:
            if mag in sem_proto:
                # 保留原 tensor，后续 to(device) 由调用方处理
                result['semantic_prototype'][mag] = sem_proto[mag]

    # 2. Class prototypes (优先级: class_prototype > prototype > legacy_prototype)
    for mag in ['5x', '10x', '20x']:
        if result['class_prototype'][mag] is not None:
            continue
        # 尝试 class_prototype
        if 'class_prototype' in text_prompt_feature and text_prompt_feature['class_prototype'] is not None:
            cp = text_prompt_feature['class_prototype']
            if isinstance(cp, dict) and mag in cp:
                result['class_prototype'][mag] = cp[mag]
                continue
        # 尝试 prototype
        if 'prototype' in text_prompt_feature and text_prompt_feature['prototype'] is not None:
            proto = text_prompt_feature['prototype']
            if isinstance(proto, dict) and mag in proto:
                result['class_prototype'][mag] = proto[mag]
                continue
        # 尝试 legacy_prototype
        if 'legacy_prototype' in text_prompt_feature and text_prompt_feature['legacy_prototype'] is not None:
            lp = text_prompt_feature['legacy_prototype']
            if isinstance(lp, dict) and mag in lp:
                result['class_prototype'][mag] = lp[mag]
                continue

    # 3. Raw templates (优先级: raw_legacy > raw)
    for mag in ['5x', '10x', '20x']:
        if result['raw_templates'][mag] is not None:
            continue
        # 尝试 raw_legacy
        if 'raw_legacy' in text_prompt_feature and text_prompt_feature['raw_legacy'] is not None:
            rl = text_prompt_feature['raw_legacy']
            if isinstance(rl, dict) and mag in rl:
                result['raw_templates'][mag] = _flatten_grouped_raw_templates(rl[mag])
                continue
        # 尝试 raw
        if 'raw' in text_prompt_feature and text_prompt_feature['raw'] is not None:
            raw = text_prompt_feature['raw']
            if isinstance(raw, dict) and mag in raw:
                result['raw_templates'][mag] = _flatten_grouped_raw_templates(raw[mag])

    # 4. 顶层直接有 5x/10x/20x 键 (兜底)
    for mag in ['5x', '10x', '20x']:
        if result['class_prototype'][mag] is None and mag in text_prompt_feature:
            t = text_prompt_feature[mag]
            if isinstance(t, torch.Tensor) and t.shape[0] >= 2:
                result['class_prototype'][mag] = t

    return result


class _MultiResTextMixin:
    """
    共享文本处理逻辑的 mixin。

    核心设计:
      _project_text(text_raw):          [2,512] → [2,1024]
      _similarity_logits(text_proj, bag_repr):
        → L2 normalize + 可学习温度 logit_scale
        → 返回 logits [1,2]
      _make_posterior_weighted_intent(text_proj, bag_repr):
        → 基于当前 bag 表征动态加权 single intent
      _aggregate_templates(raw_templates, bag_repr):
        → 每条 template 过 fc_text → 与 bag_repr 计算相似度 → 平均 → class logit
    """

    def _similarity_logits(self, text_proj, bag_repr, return_stats=False):
        """
        统一相似度计算：L2 normalize + 可学习温度。

        Args:
          text_proj: [2, L] 或 [T, L] projected text
          bag_repr:  [1, L] 或 [L] bag 表征
          return_stats: 是否返回归一化统计

        Returns:
          logits: [1, 2] 用于分类
          stats: dict (仅当 return_stats=True)
        """
        # 归一化前记录
        tp_norm_before = text_proj.norm(dim=-1).mean().item()
        br_norm_before = bag_repr.squeeze(0).norm().item()

        text_proj = F.normalize(text_proj, dim=-1)
        bag_vec = bag_repr.squeeze(0)
        bag_vec = F.normalize(bag_vec, dim=-1)

        # 归一化后记录
        tp_norm_after = text_proj.norm(dim=-1).mean().item()
        br_norm_after = bag_vec.norm().item()

        logits = torch.matmul(text_proj, bag_vec)  # [2] or [T]
        if hasattr(self, 'logit_scale'):
            logits = self.logit_scale.exp() * logits

        if return_stats:
            stats = {
                'text_proj_norm_before': tp_norm_before,
                'text_proj_norm_after': tp_norm_after,
                'bag_repr_norm_before': br_norm_before,
                'bag_repr_norm_after': br_norm_after,
                'logit_scale': self.logit_scale.item(),
            }
            return logits.unsqueeze(0), stats
        return logits.unsqueeze(0)

    def _project_text(self, text_raw):
        """投影 raw text [2,512] → [2,1024]。fc_text 可训练。"""
        return self.fc_text(text_raw)

    def _make_posterior_weighted_intent(self, text_proj, bag_repr, return_stats=False):
        """
        基于当前 bag 表征构建 posterior-weighted single intent。

        Args:
          text_proj: [K, L] projected text prototypes (K = n_classes)
          bag_repr:  [1, L] 当前 bag 的聚合视觉表征
          return_stats: 是否返回归一化统计

        Returns:
          intent:  [1, L] posterior-weighted intent，用于 attention/policy
          logits:  [1, K] 分类 logits，用于分类和加权
          probs:   [1, K] softmax 后的类别概率
          stats:   dict (仅当 return_stats=True)
        """
        logits, stats = self._similarity_logits(text_proj, bag_repr, return_stats=True)  # [1, K]
        probs = F.softmax(logits, dim=1)
        intent = (probs.unsqueeze(-1) * text_proj.unsqueeze(0)).sum(dim=1)  # [1, L]
        if return_stats:
            return intent, logits, probs, stats
        return intent, logits, probs

    def _aggregate_templates(self, raw_templates, bag_repr, scale_tag='?'):
        """
        Template ensemble: 每个类别的多个 template 分别投影，与 bag_repr 计算相似度后平均。

        有 raw 时:
          对每个类别：
            每条 template → fc_text → [T, L]
            与 bag_repr 计算相似度 → [T]
            对 T 条 template logits 做平均 → 该类别 logit
          返回 logits [1, 2]

        无 raw 时（退化）:
          直接用 prototype projected text 计算 logits

        Args:
          raw_templates: {'LUAD': [T_luad, 512], 'LUSC': [T_lusc, 512]} 或 None
          bag_repr:      [1, L] 当前 bag 的聚合视觉表征
          scale_tag:     调试用标签

        Returns:
          logits: [1, 2]
        """
        if raw_templates is None:
            # 退化：用 prototype projected text
            text_proj = self._project_text(self._cached_prototype_raw)
            return self._similarity_logits(text_proj, bag_repr)

        # 动态检测类名（支持 BRACS 3/7 类等非 LUAD/LUSC 场景）
        cls_order = list(raw_templates.keys())
        # 若所有模板均为 None，退化到 prototype 路径
        all_none = all(v is None for v in raw_templates.values())
        if all_none:
            text_proj = self._project_text(self._cached_prototype_raw)
            return self._similarity_logits(text_proj, bag_repr)

        class_logits = []
        for cls_idx, cls_name in enumerate(cls_order):
            templates = raw_templates.get(cls_name, None)
            if templates is None or templates.numel() == 0:
                class_logits.append(torch.tensor(0.0, device=bag_repr.device))
                continue
            text_proj_t = self.fc_text(templates.to(bag_repr.device))  # [T, L]
            sim_logits = self._similarity_logits(text_proj_t, bag_repr)  # [1, T]
            class_logits.append(sim_logits.mean())
        logits = torch.stack(class_logits, dim=0).unsqueeze(0)  # [1, K]
        return logits

    def _make_prototype_from_raw(self, raw_dict):
        """从 raw 合成 L2-norm prototype: [K, 512]. 支持任意 K 类。"""
        cls_names = list(raw_dict.keys())
        # 安全检查：若所有值为 None，回退到 cached prototype
        if all(v is None for v in raw_dict.values()):
            if hasattr(self, '_cached_prototype_raw') and self._cached_prototype_raw is not None:
                return self._cached_prototype_raw
            # 最后兜底
            return torch.zeros(len(cls_names), 512)
        protos = []
        for cls_name in cls_names:
            feat = raw_dict[cls_name]
            if feat is None:
                protos.append(torch.zeros(1, 512))
                continue
            feat = feat.float()
            proto = feat.mean(dim=0, keepdim=True)
            proto = proto / proto.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            protos.append(proto)
        return torch.cat(protos, dim=0)


class MultiRes_CoT(nn.Module, _MultiResTextMixin):
    """
    [LEGACY] Coarse-to-fine Zoom Policy baseline: 5x → 10x → 20x.

    DEPRECATED: This class is retained for backward compatibility only.
    It is NOT used in the current TPPR-MIL paper's main training pipeline.
    The paper's main model is HighRes_CoT.

    文本使用规则（统一）:
      - attention:   posterior-weighted single intent [1, L]
      - policy:      posterior-weighted single intent [1, L]
      - classification: projected text prototype 或 template ensemble logits

    变量槽位: x_5x(粗5x) / x_10x(中10x) / x_20x(细20x)
    """
    def __init__(self, config, num_classes=2, text_feat_dim=512, feat_dim=2048,
                 max_5x_patches=4096, max_10x_patches=2048, max_20x_patches=2048,
                 topk_5x=16, topk_10x=8, zoom_lambda=0.1,
                 topk_ratio_5x=0.15, topk_ratio_10x=0.15,
                 pg_lambda=0.0, use_dynamic_fusion=False,
                 dropout=0.1, attn_entropy_lambda=0.01, instance_drop_rate=0.0,
                 text_prompt_feature=None,
                 clip_epsilon=0.2, entropy_beta=0.02, intent_drop_rate=0.0):
        super().__init__()
        self.num_classes = num_classes
        self.L = 1024
        self.feat_dim = int(feat_dim)
        self.text_feat_dim = int(text_feat_dim)
        self.max_5x_patches = int(max_5x_patches) if max_5x_patches else None
        self.max_10x_patches = int(max_10x_patches) if max_10x_patches else None
        self.max_20x_patches = int(max_20x_patches) if max_20x_patches else None
        self.topk_5x = int(topk_5x)
        self.topk_10x = int(topk_10x)
        self.topk_ratio_5x = float(topk_ratio_5x)
        self.topk_ratio_10x = float(topk_ratio_10x)
        self.zoom_lambda = float(zoom_lambda)
        self.dropout_rate = float(dropout)
        self.attn_entropy_lambda = float(attn_entropy_lambda)
        self.instance_drop_rate = float(instance_drop_rate)
        self.pg_lambda = float(pg_lambda)
        self.clip_epsilon = float(clip_epsilon)
        self.entropy_beta = float(entropy_beta)
        self.use_dynamic_fusion = bool(use_dynamic_fusion)

        # Critic
        self.critic_net = nn.Sequential(
            nn.Linear(self.L, 128), nn.ReLU(), nn.Linear(128, 1)
        )

        # 视觉/文本投影（两者均可训练）
        self.fc_feat = nn.Sequential(
            nn.Linear(self.feat_dim, self.L), nn.ReLU(), nn.Dropout(self.dropout_rate)
        )
        self.fc_text = nn.Sequential(
            nn.Linear(self.text_feat_dim, self.L), nn.LayerNorm(self.L)
        )

        # 三个尺度的 attention block（均接收 [1,L] intent）
        self.attention_10x = attention_block(config, intent_drop_rate=intent_drop_rate)
        self.attention_20x = attention_block(config, intent_drop_rate=intent_drop_rate)
        self.attention_40x = attention_block(config, intent_drop_rate=intent_drop_rate)

        # Policy heads
        self.policy_10x_ln = nn.LayerNorm(self.L)
        self.policy_20x_ln = nn.LayerNorm(self.L)
        self.policy_10x = ZoomPolicyHead(self.L)
        self.policy_20x = ZoomPolicyHead(self.L)
        self.policy_intent_dropout = nn.Dropout(p=intent_drop_rate) if intent_drop_rate > 0 else None

        # 动态融合
        if self.use_dynamic_fusion:
            self.fusion_net = nn.Sequential(
                nn.Linear(self.L * 3, 128), nn.ReLU(), nn.Linear(128, 3)
            )

        self.loss_ce = nn.CrossEntropyLoss()

        # 可学习温度参数，用于归一化后的相似度 logits
        self.logit_scale = nn.Parameter(torch.tensor(0.0))

        self._pending_text_prompt = text_prompt_feature
        self._text_initialized = False
        # C-4: raw template bank 缓存（用于 forward 中 template ensemble）
        self._raw_templates_10x = None
        self._raw_templates_20x = None
        self._raw_templates_40x = None
        # 缓存 projected prototype（用于退化路径）
        self._cached_prototype_raw = None

    def init_text_features(self, text_prompt_feature=None):
        """
        C-8: 支持四种格式 (flat/grouped raw, class_prototype, semantic_prototype, 纯tensor)。

        缓存:
          _raw_templates_10x/20x/40x:  raw {'LUAD': tensor[T,512], 'LUSC': tensor[T,512]} 或 None
          _cached_prototype_raw:       prototype [2, 512]（用于无 raw 时的退化）
        """
        if text_prompt_feature is None:
            text_prompt_feature = self._pending_text_prompt
        if text_prompt_feature is None:
            return

        device = next(self.parameters()).device
        self._raw_templates_10x = None
        self._raw_templates_20x = None
        self._raw_templates_40x = None
        self._cached_prototype_raw = None

        # 使用统一的辅助函数解析所有文本格式
        sources = _select_best_text_sources(text_prompt_feature, device)

        # MultiRes_CoT 槽位映射: x_5x(粗5x) / x_10x(中10x) / x_20x(细20x)
        # raw_templates 映射: raw['5x'] -> _raw_templates_10x
        #                      raw['10x'] -> _raw_templates_20x
        #                      raw['20x'] -> _raw_templates_40x
        raw_to_cache = [
            ('5x', '_raw_templates_10x'),
            ('10x', '_raw_templates_20x'),
            ('20x', '_raw_templates_40x'),
        ]
        for raw_key, cache_key in raw_to_cache:
            flat_raw = sources['raw_templates'].get(raw_key)
            if flat_raw is not None:
                setattr(self, cache_key, flat_raw)

        # 如果有 flat raw，直接从 raw 合成 prototype
        if sources['raw_templates'].get('20x') is not None:
            flat = sources['raw_templates']['20x']
            if flat.get('LUAD') is not None and flat.get('LUSC') is not None:
                raw_for_proto = {
                    'LUAD': flat['LUAD'].float().to(device),
                    'LUSC': flat['LUSC'].float().to(device)
                }
                self._cached_prototype_raw = self._make_prototype_from_raw(raw_for_proto)
            elif sources['class_prototype'].get('20x') is not None:
                self._cached_prototype_raw = sources['class_prototype']['20x'].float().to(device).detach()
        elif sources['class_prototype'].get('20x') is not None:
            self._cached_prototype_raw = sources['class_prototype']['20x'].float().to(device).detach()
        else:
            # 纯 tensor fallback
            if not isinstance(text_prompt_feature, dict):
                tf = text_prompt_feature
                if isinstance(tf, torch.Tensor):
                    if tf.shape[0] >= 6:
                        self._cached_prototype_raw = tf[4:6].clone().float().to(device).detach()
                    else:
                        self._cached_prototype_raw = tf.float().to(device).detach()

        self._text_initialized = True

    def _instance_drop(self, x, *others):
        if not self.training or self.instance_drop_rate <= 0:
            return (x, *others)
        n = x.shape[0]
        keep_n = max(1, int(n * (1 - self.instance_drop_rate)))
        if keep_n >= n:
            return (x, *others)
        idx = torch.randperm(n, device=x.device)[:keep_n]
        return (x[idx], *(o[idx] for o in others))

    @staticmethod
    def _cap_ids(ids: torch.Tensor, cap):
        if cap is None or ids.numel() <= cap:
            return ids, None
        perm = torch.randperm(ids.numel(), device=ids.device)[:cap]
        return ids[perm], perm

    def forward(self, x_5x, x_10x, x_20x, map_5_10, map_10_20,
                label, text_prompt_feature=None):
        """
        粗→细 Zoom-in 模型。

        修复 C-1/C-2/C-4: 所有 logits 使用 projected text 或 template ensemble。
        """
        device = next(self.parameters()).device
        label = label.long()
        eps = 1e-6

        # 收集归一化统计信息
        norm_stats = {}

        if not getattr(self, '_text_initialized', False):
            if text_prompt_feature is not None:
                self.init_text_features(text_prompt_feature)
            elif getattr(self, '_pending_text_prompt', None) is not None:
                self.init_text_features()

        # ── 0. 记录原始输入数量 ──
        orig_num_10x = x_5x.shape[0]

        # ── 1. 粗档扫描 ──
        if self.max_5x_patches and x_5x.shape[0] > self.max_5x_patches:
            idx = torch.randperm(x_5x.shape[0])[:self.max_5x_patches]
            x_5x = x_5x[idx]
            map_5_10 = map_5_10[idx]

        x_5x, map_5_10 = self._instance_drop(x_5x, map_5_10)
        feat_10x = self.fc_feat(x_5x.float().to(device))  # [N, L]

        # Posterior-weighted intent [1, L] + logits [1, 2]
        text_proj_10x = self._project_text(self._get_raw_for_scale('10x'))
        intent_10x, logits_10x_raw, _, stats_10x = self._make_posterior_weighted_intent(
            text_proj_10x, feat_10x.mean(dim=0, keepdim=True), return_stats=True)
        norm_stats['10x'] = stats_10x

        # Intent dropout for training
        if self.policy_intent_dropout is not None and self.training:
            intent_10x_policy = self.policy_intent_dropout(intent_10x)
        else:
            intent_10x_policy = intent_10x

        # Attention（intent 已是 [1,L]）
        M_10x, A_10x = self.attention_10x(feat_10x, text_intent=intent_10x)

        # Template ensemble 分类（C-4: 若有 raw 则优先使用）
        if self._raw_templates_10x is not None:
            logits_10x = self._aggregate_templates(self._raw_templates_10x, M_10x, '10x')
        else:
            logits_10x = logits_10x_raw

        # Policy
        feat_10x_z = feat_10x * torch.sigmoid(intent_10x_policy)
        feat_10x_z = self.policy_10x_ln(feat_10x_z)
        zoom_p_10x = self.policy_10x(feat_10x_z)
        del feat_10x

        # ── 2. 10x → 20x ──
        n_sel_10x = min(zoom_p_10x.shape[0], max(self.topk_5x, int(zoom_p_10x.shape[0] * self.topk_ratio_5x)))
        _, sel_10x_local = zoom_p_10x.topk(n_sel_10x)

        if self.pg_lambda > 0:
            unsel = torch.ones(zoom_p_10x.shape[0], dtype=torch.bool, device=device)
            unsel[sel_10x_local] = False
            log_prob_10x = (torch.log(zoom_p_10x[sel_10x_local] + eps).sum()
                           + torch.log(1 - zoom_p_10x[unsel] + eps).sum())
        else:
            log_prob_10x = torch.tensor(0.0, device=device)

        sel_10x_local_gpu = sel_10x_local.to(device)
        map_rows_10 = map_5_10[sel_10x_local_gpu]
        if map_rows_10.dim() == 1:
            map_rows_10 = map_rows_10.unsqueeze(1)
        valid_mask = map_rows_10 != -1
        ids_20x = map_rows_10[valid_mask].long().to(device)

        sel_probs_10x = zoom_p_10x[sel_10x_local]
        prob_exp = sel_probs_10x.unsqueeze(1).expand_as(map_rows_10.float())
        prob_per_20x = prob_exp[valid_mask].to(device)

        ids_20x, cap_perm_20x = self._cap_ids(ids_20x, self.max_10x_patches)
        if cap_perm_20x is not None:
            prob_per_20x = prob_per_20x[cap_perm_20x]
        if ids_20x.numel() > 0:
            in_b = (ids_20x >= 0) & (ids_20x < x_10x.shape[0])
            ids_20x = ids_20x[in_b]
            prob_per_20x = prob_per_20x[in_b]

        M_20x_repr = torch.zeros(1, self.L, device=device)
        if ids_20x.numel() > 0:
            feat_20x = self.fc_feat(x_10x[ids_20x].float().to(device))
            feat_20x_g = feat_20x * prob_per_20x.unsqueeze(-1)

            text_proj_20x = self._project_text(self._get_raw_for_scale('20x'))
            intent_20x, logits_20x_raw, _, stats_20x = self._make_posterior_weighted_intent(
                text_proj_20x, feat_20x_g.mean(dim=0, keepdim=True), return_stats=True)
            norm_stats['20x'] = stats_20x
            if self.policy_intent_dropout is not None and self.training:
                intent_20x_policy = self.policy_intent_dropout(intent_20x)
            else:
                intent_20x_policy = intent_20x

            M_20x, A_20x = self.attention_20x(feat_20x_g, text_intent=intent_20x)
            M_20x_repr = M_20x

            if self._raw_templates_20x is not None:
                logits_20x = self._aggregate_templates(self._raw_templates_20x, M_20x, '20x')
            else:
                logits_20x = logits_20x_raw

            feat_20x_z = feat_20x_g * torch.sigmoid(intent_20x_policy)
            feat_20x_z = self.policy_20x_ln(feat_20x_z)
            zoom_p_20x = self.policy_20x(feat_20x_z.detach())
        else:
            logits_20x = torch.zeros(1, self.num_classes, device=device)
            A_20x = None
            zoom_p_20x = torch.zeros(0, device=device)

        # ── 3. 20x → 40x ──
        ids_40x_final = torch.zeros(0, dtype=torch.long, device=device)
        log_prob_20x = torch.tensor(0.0, device=device)

        if A_20x is not None and zoom_p_20x.numel() > 0:
            n_sel_20x = min(zoom_p_20x.shape[0], max(self.topk_10x, int(zoom_p_20x.shape[0] * self.topk_ratio_10x)))
            _, sel_20x_local = zoom_p_20x.topk(n_sel_20x)

            if self.pg_lambda > 0:
                unsel2 = torch.ones(zoom_p_20x.shape[0], dtype=torch.bool, device=device)
                unsel2[sel_20x_local] = False
                log_prob_20x = (torch.log(zoom_p_20x[sel_20x_local] + eps).sum()
                               + torch.log(1 - zoom_p_20x[unsel2] + eps).sum())

            sel_20x_local_gpu = sel_20x_local.to(device)
            parent_ids_20x = ids_20x[sel_20x_local_gpu]
            parent_ids_20x = parent_ids_20x[(parent_ids_20x >= 0) & (parent_ids_20x < map_10_20.shape[0])]

            if parent_ids_20x.numel() > 0:
                map_rows_20 = map_10_20[parent_ids_20x]
                if map_rows_20.dim() == 1:
                    map_rows_20 = map_rows_20.unsqueeze(1)
                valid2 = map_rows_20 != -1
                ids_40x = map_rows_20[valid2].long().to(device)

                sel_probs_20x = zoom_p_20x[sel_20x_local]
                prob_exp2 = sel_probs_20x.unsqueeze(1).expand_as(map_rows_20.float())
                prob_per_40x = prob_exp2[valid2].to(device)

                ids_40x, cap_perm_40x = self._cap_ids(ids_40x, self.max_20x_patches)
                if cap_perm_40x is not None:
                    prob_per_40x = prob_per_40x[cap_perm_40x]
                if ids_40x.numel() > 0:
                    in_b4 = (ids_40x >= 0) & (ids_40x < x_20x.shape[0])
                    ids_40x = ids_40x[in_b4]
                    prob_per_40x = prob_per_40x[in_b4]

                if ids_40x.numel() > 0:
                    feat_40x = self.fc_feat(x_20x[ids_40x].float().to(device))
                    feat_40x_g = feat_40x * prob_per_40x.unsqueeze(-1)

                    text_proj_40x = self._project_text(self._get_raw_for_scale('40x'))
                    intent_40x, logits_40x_raw, _, stats_40x = self._make_posterior_weighted_intent(
                        text_proj_40x, feat_40x_g.mean(dim=0, keepdim=True), return_stats=True)
                    norm_stats['40x'] = stats_40x
                    if self.policy_intent_dropout is not None and self.training:
                        intent_40x_policy = self.policy_intent_dropout(intent_40x)
                    else:
                        intent_40x_policy = intent_40x

                    M_40x, _ = self.attention_40x(feat_40x_g, text_intent=intent_40x)

                    if self._raw_templates_40x is not None:
                        logits_40x = self._aggregate_templates(self._raw_templates_40x, M_40x, '40x')
                    else:
                        logits_40x = logits_40x_raw
                    ids_40x_final = ids_40x
                    M_40x_repr = M_40x
                else:
                    logits_40x = torch.zeros(1, self.num_classes, device=device)
                    M_40x_repr = torch.zeros(1, self.L, device=device)
            else:
                logits_40x = torch.zeros(1, self.num_classes, device=device)
                M_40x_repr = torch.zeros(1, self.L, device=device)
        else:
            logits_40x = torch.zeros(1, self.num_classes, device=device)
            zoom_p_20x = torch.zeros(0, device=device)
            M_40x_repr = torch.zeros(1, self.L, device=device)

        # ── 4. 融合 ──
        if self.use_dynamic_fusion:
            fusion_input = torch.cat([M_10x, M_20x_repr, M_40x_repr if M_40x_repr is not None else torch.zeros(1, self.L, device=device)], dim=-1)
            fusion_w = F.softmax(self.fusion_net(fusion_input), dim=-1)
            logits = (fusion_w[:, 0:1] * logits_10x
                     + fusion_w[:, 1:2] * logits_20x
                     + fusion_w[:, 2:3] * (logits_40x if ids_40x_final.numel() > 0 else torch.zeros(1, 2, device=device)))
            self.last_fusion_weights = fusion_w.detach().cpu().squeeze(0).tolist()
        else:
            logits = 0.2 * logits_10x + 0.3 * logits_20x + 0.5 * logits_40x
            self.last_fusion_weights = [0.2, 0.3, 0.5]

        # ── 5. Loss ──
        ce_loss = self.loss_ce(logits, label)

        # 修改4: zoom 正则改为目标稀疏率约束
        target_zoom = 0.3
        zoom_reg = (zoom_p_10x.mean() - target_zoom).abs()
        if zoom_p_20x.numel() > 0:
            zoom_reg = zoom_reg + (zoom_p_20x.mean() - target_zoom).abs()

        # 修改1: entropy 改为求和/平均，不再相减
        ent10 = -(A_10x * torch.log(A_10x + eps)).sum() / max(A_10x.numel(), 1)
        if A_20x is not None:
            ent20 = -(A_20x * torch.log(A_20x + eps)).sum() / max(A_20x.numel(), 1)
            attn_entropy = 0.5 * (ent10 + ent20)
        else:
            attn_entropy = ent10
        loss = ce_loss + self.zoom_lambda * zoom_reg + self.attn_entropy_lambda * attn_entropy

        # Actor-Critic PG
        V_s = self.critic_net(M_10x.detach()).squeeze()
        pg_loss_val = 0.0
        critic_loss_val = 0.0
        if self.pg_lambda > 0 and self.training:
            with torch.no_grad():
                pred = torch.argmax(logits, dim=1)
                reward = torch.where(pred == label, torch.tensor(1.0, device=device), torch.tensor(-1.0, device=device)).squeeze()
                advantage = (reward - V_s).clamp(-self.clip_epsilon, self.clip_epsilon)
            critic_loss = F.mse_loss(V_s, reward)
            critic_loss_val = critic_loss.item()
            total_lp = (log_prob_10x + log_prob_20x) / max(zoom_p_10x.numel() + zoom_p_20x.numel(), 1)
            pg_loss = -(advantage * total_lp)
            # 修改1: policy entropy 改为求和/平均
            pol10 = -(zoom_p_10x * torch.log(zoom_p_10x + eps) + (1 - zoom_p_10x) * torch.log(1 - zoom_p_10x + eps)).mean()
            if zoom_p_20x.numel() > 0:
                pol20 = -(zoom_p_20x * torch.log(zoom_p_20x + eps) + (1 - zoom_p_20x) * torch.log(1 - zoom_p_20x + eps)).mean()
                policy_entropy = 0.5 * (pol10 + pol20)
            else:
                policy_entropy = pol10
            # 修改2: critic loss 被 pg_lambda 控制
            loss = loss + self.pg_lambda * pg_loss + self.pg_lambda * critic_loss - self.entropy_beta * policy_entropy
            pg_loss_val = pg_loss.item()

        self.last_pg_loss = pg_loss_val
        self.last_critic_loss = critic_loss_val
        self.last_pg_baseline = V_s.item() if not V_s.dim() else V_s.mean().item()
        self.last_zoom_p_10x = zoom_p_10x.mean().item()
        self.last_zoom_rate_10x = (zoom_p_10x > 0.5).float().mean().item()
        self.last_zoom_p_20x = zoom_p_20x.mean().item() if zoom_p_20x.numel() > 0 else 0.0
        self.last_zoom_rate_20x = (zoom_p_20x > 0.5).float().mean().item() if zoom_p_20x.numel() > 0 else 0.0
        self.last_sel_20x = ids_20x.numel()
        self.last_sel_40x = ids_40x_final.numel()

        Y_prob = F.softmax(logits, dim=1)
        Y_hat = torch.argmax(logits, dim=1)

        # === Debug info for logging ===
        attn_entropy_term = self.attn_entropy_lambda * attn_entropy
        policy_entropy_term = -self.entropy_beta * policy_entropy if self.pg_lambda > 0 and self.training else 0.0
        pg_term = self.pg_lambda * pg_loss_val
        critic_term = self.pg_lambda * critic_loss_val if self.pg_lambda > 0 else 0.0

        # Policy entropy (Bernoulli)
        zoom_ent_10 = -(zoom_p_10x * torch.log(zoom_p_10x + eps)
                        + (1 - zoom_p_10x) * torch.log(1 - zoom_p_10x + eps)).mean().item()
        zoom_ent_20 = 0.0
        if zoom_p_20x.numel() > 0:
            zoom_ent_20 = -(zoom_p_20x * torch.log(zoom_p_20x + eps)
                            + (1 - zoom_p_20x) * torch.log(1 - zoom_p_20x + eps)).mean().item()

        self.last_debug_info = {
            # Basic info
            'model_type': 'MultiRes_CoT',
            'batch_label': label.item() if label.numel() == 1 else label.cpu().tolist(),
            'pred_class': Y_hat.item() if Y_hat.numel() == 1 else Y_hat.cpu().tolist(),
            'logits': logits.detach().cpu(),
            'probs': Y_prob.detach().cpu(),

            # Loss decomposition
            'ce_loss': ce_loss.item(),
            'zoom_reg': zoom_reg.item() if hasattr(zoom_reg, 'item') else zoom_reg,
            'attn_entropy': attn_entropy.item() if hasattr(attn_entropy, 'item') else attn_entropy,
            'pg_loss': pg_loss_val,
            'critic_loss': critic_loss_val,
            'policy_entropy': policy_entropy.item() if hasattr(policy_entropy, 'item') else policy_entropy,
            'total_loss': loss.item(),
            'attn_entropy_term': attn_entropy_term,
            'policy_entropy_term': policy_entropy_term,
            'pg_term': pg_term,
            'critic_term': critic_term,

            # Scale logits
            'logits_10x': logits_10x.detach().cpu() if isinstance(logits_10x, torch.Tensor) else None,
            'logits_20x': logits_20x.detach().cpu() if isinstance(logits_20x, torch.Tensor) else None,
            'logits_40x': logits_40x.detach().cpu() if isinstance(logits_40x, torch.Tensor) else None,
            'logits_final': logits.detach().cpu(),

            # Representation stats
            'M_10x': M_10x.detach().cpu() if M_10x.numel() > 0 else None,
            'M_20x': M_20x_repr.detach().cpu() if M_20x_repr.numel() > 0 else None,
            'M_40x': M_40x_repr.detach().cpu() if M_40x_repr is not None and M_40x_repr.numel() > 0 else None,

            # Attention stats
            'A_10x': A_10x.detach().cpu() if A_10x.numel() > 0 else None,
            'A_20x': A_20x.detach().cpu() if A_20x is not None and A_20x.numel() > 0 else None,
            'attn_entropy_10x': ent10.item() if hasattr(ent10, 'item') else ent10,
            'attn_entropy_20x': ent20 if A_20x is not None else 0.0,
            'top1_attn_10x': A_10x.max().item() if A_10x.numel() > 0 else 0.0,
            'top1_attn_20x': A_20x.max().item() if A_20x is not None and A_20x.numel() > 0 else 0.0,

            # Zoom policy stats
            'zoom_p_10x': zoom_p_10x.detach().cpu(),
            'zoom_p_20x': zoom_p_20x.detach().cpu() if zoom_p_20x.numel() > 0 else torch.tensor([]),
            'zoom_entropy_10x': zoom_ent_10,
            'zoom_entropy_20x': zoom_ent_20,

            # Selection counts
            'n_input_10x': orig_num_10x,
            'n_selected_20x': ids_20x.numel(),
            'n_selected_40x': ids_40x_final.numel(),

            # Fusion
            'fusion_weights': self.last_fusion_weights,

            # Nan/Inf checks
            'has_nan_logits': torch.isnan(logits).any().item(),
            'has_inf_logits': torch.isinf(logits).any().item(),
            'has_nan_loss': torch.isnan(loss).any().item() if hasattr(loss, 'any') else False,
            'has_inf_loss': torch.isinf(loss).any().item() if hasattr(loss, 'any') else False,
            'has_nan_zoom': torch.isnan(zoom_p_10x).any().item(),
            'has_inf_zoom': torch.isinf(zoom_p_10x).any().item(),

            # Normalization stats
            'norm_stats': norm_stats,
        }

        return logits, Y_prob, Y_hat, A_10x, loss

    def _get_raw_for_scale(self, scale):
        """
        返回指定尺度的 prototype raw [2, 512]。
        用于 _project_text / _make_posterior_weighted_intent。
        """
        if scale == '10x':
            raw = self._raw_templates_10x
        elif scale == '20x':
            raw = self._raw_templates_20x
        elif scale == '40x':
            raw = self._raw_templates_40x
        else:
            raw = None

        if raw is not None:
            # 有 raw → 用 raw 合成 prototype
            return self._make_prototype_from_raw(raw)
        else:
            # 退化：用缓存的 prototype
            return self._cached_prototype_raw

    def _assert_visual_bags(self, x_5x, x_10x, x_20x):
        for name, t in (('coarse(x_5x)', x_5x), ('mid(x_10x)', x_10x), ('fine(x_20x)', x_20x)):
            if t.dim() != 2:
                raise ValueError(f'{name}: expected [N,D], got {tuple(t.shape)}')
            if t.shape[-1] != self.feat_dim:
                raise ValueError(f'{name}: dim {t.shape[-1]} != feat_dim {self.feat_dim}')


# ---------------------------------------------------------------------------
# HighRes_CoT — 20x-primary，zoom-out 方向
# ---------------------------------------------------------------------------
class HighRes_CoT(nn.Module, _MultiResTextMixin):
    """
    20x-primary 多倍率模型：细→粗 zoom-out（20x→10x→5x）。

    数据槽位: x_5x(5x粗) / x_10x(10x中) / x_20x(20x细)

    修复 C-5: 截断后显式维护 local_to_global，消除索引错位
    修复 C-6: per-parent gating，正确聚合 child→parent
    """
    def __init__(self, config, num_classes=2, text_feat_dim=512, feat_dim=512,
                 max_10x_patches=None, max_5x_patches=4096, max_20x_patches=2048,
                 topk_5x=16, topk_10x=8, zoom_lambda=0.005,
                 topk_ratio_5x=0.15, topk_ratio_10x=0.15,
                 pg_lambda=0.0, use_dynamic_fusion=False,
                 dropout=0.1, attn_entropy_lambda=0.01, instance_drop_rate=0.0,
                 text_prompt_feature=None,
                 clip_epsilon=0.2, entropy_beta=0.02, intent_drop_rate=0.0,
                 # --[hierarchical uncertainty gating]--
                 use_uncertainty_hier=False,
                 u20_threshold=0.18,
                 u2010_threshold=0.10,
                 gate_temperature=0.05,
                 hard_route_eval=True,
                 roi_topk_10x=8,
                 local_align_lambda=0.2,
                 stage_aux_lambda=0.3,
                 route_cost_lambda=0.02,
                 route_cost_5x_weight=2.0,
                 # --[TPPR-MIL prototype routing]--
                 use_proto_routing=False,
                 num_proto_20x=4,
                 num_proto_10x=3,
                 num_proto_5x=2,
                 proto_text_lambda=0.15,
                 proto_consistency_lambda=0.10,
                 proto_diversity_lambda=0.02,
                 proto_match_alpha=0.6,
                 proto_match_beta=0.4,
                 # --[TPPR-v2-lite]--
                 use_tppr_v2=False,
                 proto_residual_init=-5.0,
                 proto_residual_max=0.10,
                 tppr_hard_min_weight=0.05,
                 # --[TPPR-HMIL]--
                 use_tppr_hmil=False,
                 tppr_hmil_tau=0.2,
                 tppr_hmil_margin=0.2,
                 tppr_hmil_hard_min_weight=0.05,
                 tppr_hmil_topk=2,
                 tppr_hmil_use_5x=False,
                 tppr_hmil_uncertainty_threshold=0.4,
                 tppr_hmil_uncertainty_width=0.3,
                 tppr_hmil_group_dropout=0.25,
                 # --[EviMIL debug]--
                 use_evimil_debug=False,
                 evimil_evidence_threshold=0.15,
                 evimil_ambiguity_threshold=0.05,
                 # --[EviMIL sparse debug]--
                 use_evimil_sparse_debug=False,
                 evimil_sparse_keep_ambiguous=False,
                 evimil_sparse_min_keep=1,
                 evimil_sparse_topk_ratio=0.5,
                 # --[EviMIL sparse aggregation]--
                 use_evimil_sparse_aggregation=False,
                 evimil_sparse_alpha=0.3,
                 evimil_enable_eval_sparse_aggregation=False,
                 # --[EviMIL morphology-aware evidence typing v1]--
                 use_evimil_morphology_typing=False,
                 evimil_morph_keep_ambiguous=True,
                 evimil_morph_conflict_to_ambiguous=True,
                 evimil_morph_conflict_margin=0.05,
                 evimil_morph_non_diagnostic_groups="vesicular_nuclei",
                 evimil_morph_debug=True,
                 # --[EviMIL sparse gate]--
                 evimil_use_ratio_cap=False,
                 evimil_ratio_cap_tau=8.0,
                 evimil_use_delta_cap=False,
                 evimil_delta_cap=0.08,
                 evimil_use_proto_missing_gate=False,
                 evimil_proto_missing_scale=0.5,
                 evimil_use_uncertainty_gate=False):
        super().__init__()
        self.arch_version = "HighRes_CoT_v1_textproj"
        self.num_classes = num_classes
        self.L = 1024
        self.feat_dim = int(feat_dim)
        self.text_feat_dim = int(text_feat_dim)
        self.max_10x_patches = max_10x_patches
        self.max_5x_patches = int(max_5x_patches) if max_5x_patches else None
        self.max_20x_patches = int(max_20x_patches) if max_20x_patches else None
        self.topk_10x = int(topk_10x)
        self.topk_5x = int(topk_5x)
        self.topk_ratio_10x = float(topk_ratio_10x)
        self.topk_ratio_5x = float(topk_ratio_5x)
        self.zoom_lambda = float(zoom_lambda)
        self.dropout_rate = float(dropout)
        self.attn_entropy_lambda = float(attn_entropy_lambda)
        self.instance_drop_rate = float(instance_drop_rate)
        self.pg_lambda = float(pg_lambda)
        self.clip_epsilon = float(clip_epsilon)
        self.entropy_beta = float(entropy_beta)
        self.use_dynamic_fusion = bool(use_dynamic_fusion)

        # --[hierarchical uncertainty gating]--
        self.use_uncertainty_hier = bool(use_uncertainty_hier)
        self.u20_threshold = float(u20_threshold)
        self.u2010_threshold = float(u2010_threshold)
        self.gate_temperature = float(gate_temperature)
        self.hard_route_eval = bool(hard_route_eval)
        self.roi_topk_10x = int(roi_topk_10x)
        self.local_align_lambda = float(local_align_lambda)
        self.stage_aux_lambda = float(stage_aux_lambda)
        self.route_cost_lambda = float(route_cost_lambda)
        self.route_cost_5x_weight = float(route_cost_5x_weight)

        self.critic_net = nn.Sequential(
            nn.Linear(self.L, 128), nn.ReLU(), nn.Linear(128, 1)
        )

        self.fc_feat = nn.Sequential(
            nn.Linear(self.feat_dim, self.L), nn.ReLU(), nn.Dropout(self.dropout_rate)
        )
        self.fc_text = nn.Sequential(
            nn.Linear(self.text_feat_dim, self.L), nn.LayerNorm(self.L)
        )

        self.attention_20x = attention_block(config, intent_drop_rate=intent_drop_rate)
        self.attention_10x = attention_block(config, intent_drop_rate=intent_drop_rate)
        self.attention_5x = attention_block(config, intent_drop_rate=intent_drop_rate)

        self.policy_20x_ln = nn.LayerNorm(self.L)
        self.policy_10x_ln = nn.LayerNorm(self.L)
        self.policy_20x_out = ZoomPolicyHead(self.L)
        self.policy_10x_out = ZoomPolicyHead(self.L)
        self.policy_intent_dropout = nn.Dropout(p=intent_drop_rate) if intent_drop_rate > 0 else None

        with torch.no_grad():
            self.policy_20x_out.net[-2].bias.fill_(0.0)
            self.policy_10x_out.net[-2].bias.fill_(0.0)

        if self.use_dynamic_fusion:
            self.fusion_net = nn.Sequential(
                nn.Linear(self.L * 3, 128), nn.ReLU(), nn.Linear(128, 3)
            )

        self.classifier = nn.Linear(self.L, num_classes)
        self.loss_ce = nn.CrossEntropyLoss()

        # 可学习温度参数，用于归一化后的相似度 logits
        self.logit_scale = nn.Parameter(torch.tensor(0.0))

        self._pending_text_prompt = text_prompt_feature
        self._text_initialized = False
        self._raw_templates_5x = None
        self._raw_templates_10x = None
        self._raw_templates_20x = None
        self._cached_prototype_raw = None

        # --[Legacy ROI head (deprecated, kept for weight compat)]--
        # These layers are no longer used by _topk_local_text_align_loss (which now uses
        # text_proj directly via cosine similarity). Kept only to avoid breaking existing
        # checkpoint weights.
        self.roi_align_fc = nn.Linear(self.L, 128)
        self.roi_align_classifier = nn.Linear(128, num_classes)

        # --[hierarchical stage auxiliary heads]--
        # Each stage (20x, 10x, 5x) gets its own auxiliary classifier for uncertainty routing
        self.aux_head_20x = nn.Linear(self.L, num_classes)
        self.aux_head_10x = nn.Linear(self.L, num_classes)
        self.aux_head_5x = nn.Linear(self.L, num_classes)

        # --[TPPR-MIL prototype routing components]--
        self.use_proto_routing = bool(use_proto_routing)
        self.num_proto_20x = int(num_proto_20x)
        self.num_proto_10x = int(num_proto_10x)
        self.num_proto_5x = int(num_proto_5x)
        self.proto_text_lambda = float(proto_text_lambda)
        self.proto_consistency_lambda = float(proto_consistency_lambda)
        self.proto_diversity_lambda = float(proto_diversity_lambda)

        # --[TPPR-v2-lite]--
        self.use_tppr_v2 = bool(use_tppr_v2)
        self.proto_residual_max = float(proto_residual_max)
        self.tppr_hard_min_weight = float(tppr_hard_min_weight)

        # --[TPPR-HMIL]--
        self.use_tppr_hmil = bool(use_tppr_hmil)
        self.tppr_hmil_tau = float(tppr_hmil_tau)
        self.tppr_hmil_margin = float(tppr_hmil_margin)
        self.tppr_hmil_hard_min_weight = float(tppr_hmil_hard_min_weight)
        self.tppr_hmil_topk = int(tppr_hmil_topk)
        self.tppr_hmil_use_5x = bool(tppr_hmil_use_5x)
        self.tppr_hmil_uncertainty_threshold = float(tppr_hmil_uncertainty_threshold)
        self.tppr_hmil_uncertainty_width = float(tppr_hmil_uncertainty_width)
        self.tppr_hmil_group_dropout = float(tppr_hmil_group_dropout)

        # --[EviMIL debug]--
        self.use_evimil_debug = bool(use_evimil_debug)
        self.evimil_evidence_threshold = float(evimil_evidence_threshold)
        self.evimil_ambiguity_threshold = float(evimil_ambiguity_threshold)

        # --[EviMIL sparse debug]--
        self.use_evimil_sparse_debug = bool(use_evimil_sparse_debug)
        self.evimil_sparse_keep_ambiguous = float(evimil_sparse_keep_ambiguous)
        self.evimil_sparse_min_keep = int(evimil_sparse_min_keep)
        self.evimil_sparse_topk_ratio = float(evimil_sparse_topk_ratio)

        # --[EviMIL sparse aggregation]--
        self.use_evimil_sparse_aggregation = bool(use_evimil_sparse_aggregation)
        self.evimil_sparse_alpha = float(evimil_sparse_alpha)
        self.evimil_enable_eval_sparse_aggregation = bool(evimil_enable_eval_sparse_aggregation)

        # --[EviMIL morphology-aware evidence typing v1]--
        self.use_evimil_morphology_typing = bool(use_evimil_morphology_typing)
        self.evimil_morph_keep_ambiguous = bool(evimil_morph_keep_ambiguous)
        self.evimil_morph_conflict_to_ambiguous = bool(evimil_morph_conflict_to_ambiguous)
        self.evimil_morph_conflict_margin = float(evimil_morph_conflict_margin)
        self.evimil_morph_non_diagnostic_groups = evimil_morph_non_diagnostic_groups
        self.evimil_morph_debug = bool(evimil_morph_debug)

        # --[EviMIL sparse gate]--
        self.evimil_use_ratio_cap = bool(evimil_use_ratio_cap)
        self.evimil_ratio_cap_tau = float(evimil_ratio_cap_tau)
        self.evimil_use_delta_cap = bool(evimil_use_delta_cap)
        self.evimil_delta_cap = float(evimil_delta_cap)
        self.evimil_use_proto_missing_gate = bool(evimil_use_proto_missing_gate)
        self.evimil_proto_missing_scale = float(evimil_proto_missing_scale)
        self.evimil_use_uncertainty_gate = bool(evimil_use_uncertainty_gate)

        # Scale prototype pools
        if self.use_proto_routing:
            self.proto_pool_20x = ScalePrototypePool(
                feat_dim=self.L, num_proto=self.num_proto_20x, text_dim=self.text_feat_dim)
            self.proto_pool_10x = ScalePrototypePool(
                feat_dim=self.L, num_proto=self.num_proto_10x, text_dim=self.text_feat_dim)
            self.proto_pool_5x = ScalePrototypePool(
                feat_dim=self.L, num_proto=self.num_proto_5x, text_dim=self.text_feat_dim)

            # TPPR-v2: learnable residual strength parameter
            if self.use_tppr_v2:
                self.proto_residual_alpha = nn.Parameter(torch.tensor(float(proto_residual_init)))

            # Parent-aware proto builder
            self.parent_proto_builder = ParentAwareProtoBuilder(
                num_proto_10x=self.num_proto_10x, num_proto_5x=self.num_proto_5x, feat_dim=self.L)

            # Text-aware proto matcher
            self.proto_matcher = TextAwareProtoMatcher(
                alpha=proto_match_alpha, beta=proto_match_beta, feat_dim=self.L, text_dim=self.text_feat_dim)

            # Proto router
            self.proto_router = ProtoRouter(
                u20_threshold=u20_threshold, u20_10_threshold=u2010_threshold,
                temperature=gate_temperature)

            # TPPR losses
            self.tppr_losses = TPPRLosses(
                proto_text_lambda=self.proto_text_lambda,
                proto_consistency_lambda=self.proto_consistency_lambda,
                proto_diversity_lambda=self.proto_diversity_lambda,
                text_dim=self.text_feat_dim,
                feat_dim=self.L)

        # Semantic text prototype bank (cached at init_text_features)
        self._semantic_proto_5x = None
        self._semantic_proto_10x = None
        self._semantic_proto_20x = None
        self._class_proto_5x = None
        self._class_proto_10x = None
        self._class_proto_20x = None

    def init_text_features(self, text_prompt_feature=None):
        """
        支持四种格式的文本初始化 (flat/grouped raw, class_prototype, semantic_prototype, 纯tensor)。
        统一使用辅助函数解析，不再直接假设 raw[mag][class] 是 tensor。

        缓存:
          _raw_templates_5x/10x/20x: flat templates {"LUAD": tensor, "LUSC": tensor} 或 None
          _cached_prototype_raw: [2,512] fallback prototype
          _class_proto_5x/10x/20x: [2,512] class prototypes
          _semantic_proto_5x/10x/20x: {"LUAD": {group: [1,512]}, "LUSC": {...}} 或 None
        """
        if text_prompt_feature is None:
            text_prompt_feature = self._pending_text_prompt
        if text_prompt_feature is None:
            return

        device = next(self.parameters()).device
        self._raw_templates_5x = None
        self._raw_templates_10x = None
        self._raw_templates_20x = None
        self._cached_prototype_raw = None
        self._semantic_proto_5x = None
        self._semantic_proto_10x = None
        self._semantic_proto_20x = None
        self._class_proto_5x = None
        self._class_proto_10x = None
        self._class_proto_20x = None

        # 使用统一的辅助函数解析所有文本格式
        sources = _select_best_text_sources(text_prompt_feature, device)

        # 1. 填充 raw templates (已经是 flat 格式)
        for raw_key, cache_key in [('5x', '_raw_templates_5x'), ('10x', '_raw_templates_10x'), ('20x', '_raw_templates_20x')]:
            flat_raw = sources['raw_templates'].get(raw_key)
            if flat_raw is not None:
                # flat_raw = {"LUAD": tensor, "LUSC": tensor}
                # 先确保 device 一致
                flat_device = {}
                for cls_name, t in flat_raw.items():
                    if t is not None:
                        flat_device[cls_name] = t.float().to(device)
                    else:
                        flat_device[cls_name] = None
                setattr(self, cache_key, flat_device)

        # 2. 填充 class prototypes
        for mag, cache_key in [('5x', '_class_proto_5x'), ('10x', '_class_proto_10x'), ('20x', '_class_proto_20x')]:
            cp = sources['class_prototype'].get(mag)
            if cp is not None:
                setattr(self, cache_key, cp.float().to(device))

        # 3. 填充 semantic prototypes (保留原结构，给 TPPR 模块用)
        for mag, cache_key in [('5x', '_semantic_proto_5x'), ('10x', '_semantic_proto_10x'), ('20x', '_semantic_proto_20x')]:
            sem = sources['semantic_prototype'].get(mag)
            if sem is not None:
                # 确保 sem 是 dict 类型，否则设置为 None
                if isinstance(sem, dict):
                    # 递归确保所有嵌套 tensor device 一致
                    sem_device = _dict_tensors_to_device(sem, device)
                    setattr(self, cache_key, sem_device)
                else:
                    # 不是 dict，设置为 None
                    setattr(self, cache_key, None)
            else:
                setattr(self, cache_key, None)

        # 3b. 动态检测语义文本特征的实际维度（用于投影层初始化）
        # 优先用 20x 的语义 prototype，若无则用 class prototype
        detected_text_dim = None
        for mag, cache_key in [('20x', '_semantic_proto_20x'), ('10x', '_semantic_proto_10x'), ('5x', '_semantic_proto_5x')]:
            sem_proto = getattr(self, cache_key, None)
            if sem_proto is not None and isinstance(sem_proto, dict):
                # 从嵌套 dict 中取出第一个 tensor 看维度
                for cls_name in ['LUAD', 'LUSC']:
                    if cls_name in sem_proto and isinstance(sem_proto[cls_name], dict):
                        for g_name, proto in sem_proto[cls_name].items():
                            if isinstance(proto, torch.Tensor) and proto.numel() > 0:
                                detected_text_dim = proto.shape[-1]
                                break
                        break
                if detected_text_dim is not None:
                    break
        if detected_text_dim is None:
            # fallback：用 class_prototype
            for mag in ['20x', '10x', '5x']:
                cp = sources['class_prototype'].get(mag)
                if cp is not None and cp.numel() > 0:
                    detected_text_dim = cp.shape[-1]
                    break
        self._semantic_feat_dim = detected_text_dim if detected_text_dim is not None else 512

        # 4. 设置 fallback prototype (用于无 raw 时的退化)
        if sources['class_prototype'].get('20x') is not None:
            self._cached_prototype_raw = sources['class_prototype']['20x'].float().to(device).detach()
        elif sources['raw_templates'].get('20x') is not None:
            flat = sources['raw_templates']['20x']
            if flat.get('LUAD') is not None and flat.get('LUSC') is not None:
                raw_for_proto = {
                    'LUAD': flat['LUAD'].float().to(device),
                    'LUSC': flat['LUSC'].float().to(device)
                }
                self._cached_prototype_raw = self._make_prototype_from_raw(raw_for_proto)
        elif sources['class_prototype'].get('20x') is not None:
            self._cached_prototype_raw = sources['class_prototype']['20x'].float().to(device).detach()

        # 5. 纯 tensor fallback
        if self._cached_prototype_raw is None and not isinstance(text_prompt_feature, dict):
            tf = text_prompt_feature
            if isinstance(tf, torch.Tensor):
                if tf.shape[0] >= 6:
                    self._cached_prototype_raw = tf[4:6].clone().float().to(device).detach()
                else:
                    self._cached_prototype_raw = tf.float().to(device).detach()

        self._text_initialized = True

    def _get_scale_class_text(self, scale):
        """返回类级原型 [2, 512]，用于 stage logits / posterior-weighted intent。"""
        if scale == '20x':
            if self._class_proto_20x is not None:
                return self._class_proto_20x
            return self._get_raw_for_scale(scale)
        elif scale == '10x':
            if self._class_proto_10x is not None:
                return self._class_proto_10x
            return self._get_raw_for_scale(scale)
        elif scale == '5x':
            if self._class_proto_5x is not None:
                return self._class_proto_5x
            return self._get_raw_for_scale(scale)
        return self._cached_prototype_raw

    def _get_scale_semantic_text_bank(self, scale):
        """
        返回语义子原型组的合并 tensor。

        Returns:
          tensor: [G, 512] 其中 G = num_groups_per_class * num_classes
                  或 None 如果没有语义原型
        """
        if scale == '20x' and self._semantic_proto_20x is not None:
            return self._concat_semantic_groups(self._semantic_proto_20x)
        elif scale == '10x' and self._semantic_proto_10x is not None:
            return self._concat_semantic_groups(self._semantic_proto_10x)
        elif scale == '5x' and self._semantic_proto_5x is not None:
            return self._concat_semantic_groups(self._semantic_proto_5x)
        return None

    def _get_scale_semantic_group_bank(self, scale):
        """
        返回语义子原型组的字典，保留 group name。

        scale: '20x' / '10x' / '5x'
        return:
          {
            'LUAD': {
                group_name: tensor[1, text_dim],
                ...
            },
            'LUSC': {
                group_name: tensor[1, text_dim],
                ...
            }
          }
          如果不存在，返回 None
        """
        if scale == '20x':
            return self._semantic_proto_20x
        elif scale == '10x':
            return self._semantic_proto_10x
        elif scale == '5x':
            return self._semantic_proto_5x
        return None

    def _evimil_quadrant_scores(self, proto, semantic_group_bank, scale='20x',
                                 evidence_threshold=0.15,
                                 ambiguity_threshold=0.05):
        """
        Prototype-level diagnostic evidence quadrant scoring.

        Args:
            proto: [K, L] visual prototypes
            semantic_group_bank: {
                'LUAD': {group_name: tensor[1, 512], ...},
                'LUSC': {group_name: tensor[1, 512], ...}
              }
            scale: '20x' / '10x' / '5x'
            evidence_threshold: minimum similarity to count as evidence
            ambiguity_threshold: margin below which is ambiguous

        Returns:
            scores: dict with keys:
                s_luad, s_lusc, evidence_strength, evidence_margin,
                region_type, top_luad_group, top_lusc_group,
                num_luad_evidence, num_lusc_evidence, num_irrelevant, num_ambiguous,
                top_evidence_indices, top_evidence_groups
        """
        device = next(self.parameters()).device

        # 1. Read LUAD / LUSC groups (raw 512-dim text)
        luad_groups = semantic_group_bank.get('LUAD', {})
        lusc_groups = semantic_group_bank.get('LUSC', {})

        # 2. Concat into [G_luad, 512] / [G_lusc, 512]
        def _stack_groups(groups_dict):
            names, vecs = [], []
            for g_name, vec in groups_dict.items():
                if isinstance(vec, torch.Tensor) and vec.numel() > 0:
                    names.append(g_name)
                    vecs.append(vec.squeeze(0) if vec.dim() > 1 else vec)
            if not vecs:
                return None, []
            return torch.stack(vecs, dim=0), names

        luad_text_raw, luad_names = _stack_groups(luad_groups)
        lusc_text_raw, lusc_names = _stack_groups(lusc_groups)

        # 3. Project prototypes AND text into unified 1024-dim space via fc_text
        proto = proto.to(device)
        # Handle both 512-dim and 1024-dim proto
        if proto.shape[-1] == 512:
            proto_proj = self._project_text(proto)  # [K, 512] → [K, 1024]
        else:
            proto_proj = proto  # already 1024-dim
        proto_norm = F.normalize(proto_proj, dim=-1)  # [K, 1024]

        if luad_text_raw is not None:
            luad_text_raw = luad_text_raw.to(device)
            luad_text_proj = self._project_text(luad_text_raw)  # [G_luad, 1024]
            luad_text_norm = F.normalize(luad_text_proj, dim=-1)
            sim_luad = torch.mm(proto_norm, luad_text_norm.T)   # [K, G_luad]
            s_luad, luad_idx = sim_luad.max(dim=1)
            top_luad_group_list = [luad_names[idx] if idx < len(luad_names) else ''
                                   for idx in luad_idx.cpu().tolist()]
        else:
            s_luad = torch.zeros(proto.shape[0], device=device)
            top_luad_group_list = [''] * proto.shape[0]

        if lusc_text_raw is not None:
            lusc_text_raw = lusc_text_raw.to(device)
            lusc_text_proj = self._project_text(lusc_text_raw)  # [G_lusc, 1024]
            lusc_text_norm = F.normalize(lusc_text_proj, dim=-1)
            sim_lusc = torch.mm(proto_norm, lusc_text_norm.T)   # [K, G_lusc]
            s_lusc, lusc_idx = sim_lusc.max(dim=1)
            top_lusc_group_list = [lusc_names[idx] if idx < len(lusc_names) else ''
                                   for idx in lusc_idx.cpu().tolist()]
        else:
            s_lusc = torch.zeros(proto.shape[0], device=device)
            top_lusc_group_list = [''] * proto.shape[0]

        # 5. Compute derived scalars
        evidence_strength = torch.maximum(s_luad, s_lusc)
        evidence_margin = torch.abs(s_luad - s_lusc)

        # 6. Four-quadrant classification (ambiguous has highest priority) — vectorized
        sl_vec = s_luad  # [K]
        sc_vec = s_lusc  # [K]
        margin_vec = evidence_margin  # [K]

        both_above = (sl_vec >= evidence_threshold) & (sc_vec >= evidence_threshold)
        both_below = (sl_vec <  evidence_threshold) & (sc_vec <  evidence_threshold)
        margin_low = margin_vec < ambiguity_threshold
        is_ambiguous = both_above | (both_below & margin_low)
        is_luad_ev   = (sl_vec >= evidence_threshold) & (sc_vec <  evidence_threshold)
        is_lusc_ev   = (sc_vec >= evidence_threshold) & (sl_vec <  evidence_threshold)
        is_irrel     = ~(is_ambiguous | is_luad_ev | is_lusc_ev)

        region_types = []
        for k_i in range(proto.shape[0]):
            if is_ambiguous[k_i]:
                region_types.append('ambiguous')
            elif is_luad_ev[k_i]:
                region_types.append('LUAD_evidence')
            elif is_lusc_ev[k_i]:
                region_types.append('LUSC_evidence')
            else:
                region_types.append('irrelevant')

        # 7. Counts (vectorized)
        num_luad  = int(is_luad_ev.sum().item())
        num_lusc  = int(is_lusc_ev.sum().item())
        num_irr   = int(is_irrel.sum().item())
        num_amb   = int(is_ambiguous.sum().item())

        # 8. Top-K evidence prototypes (top 5 by strength)
        top_k = min(5, proto.shape[0])
        top_idx = evidence_strength.argsort(descending=True)[:top_k].cpu().tolist()

        top_groups = []
        for idx in top_idx:
            r = region_types[idx]
            if r == 'ambiguous':
                lg = top_luad_group_list[idx]
                cg = top_lusc_group_list[idx]
                top_groups.append(f"ambiguous:{lg}|{cg}")
            elif r == 'irrelevant':
                top_groups.append('irrelevant')
            elif r == 'LUAD_evidence':
                top_groups.append(top_luad_group_list[idx])
            else:
                top_groups.append(top_lusc_group_list[idx])

        return {
            's_luad':              s_luad,
            's_lusc':              s_lusc,
            'evidence_strength':   evidence_strength,
            'evidence_margin':     evidence_margin,
            'region_type':         region_types,
            'top_luad_group':      top_luad_group_list,
            'top_lusc_group':      top_lusc_group_list,
            'num_luad_evidence':   num_luad,
            'num_lusc_evidence':   num_lusc,
            'num_irrelevant':      num_irr,
            'num_ambiguous':       num_amb,
            'top_evidence_indices': top_idx,
            'top_evidence_groups': top_groups,
        }

    def _compute_evimil_sparse_mask(self, evimil_debug_scores, morph_result=None):
        """
        基于 evimil 四象限结果，计算 sparse selection mask。
        只做 debug，不改变主分类逻辑。

        保留规则：
        - LUAD_evidence: 默认保留
        - LUSC_evidence: 默认保留
        - irrelevant: 默认过滤
        - ambiguous: 如果 evimil_sparse_keep_ambiguous=True 则保留，否则过滤

        如果某尺度全部被过滤，则至少保留 evidence_strength 最高的 evimil_sparse_min_keep 个。

        Returns:
            dict: 每个尺度的 sparse mask 和统计信息
        """
        sparse_result = {}

        for scale in ['20x', '10x', '5x']:
            scores = evimil_debug_scores.get(scale)
            if scores is None:
                sparse_result[scale] = {
                    'keep_mask': [],
                    'keep_count': 0,
                    'drop_count': 0,
                    'keep_ratio': 0.0,
                    'kept_groups': '',
                    'dropped_groups': '',
                }
                continue

            region_types = scores.get('region_type', [])
            # DEBUG: Check if region_types is a list or tensor
            if isinstance(region_types, torch.Tensor):
                region_types = region_types.tolist()
            elif not isinstance(region_types, list):
                region_types = list(region_types) if hasattr(region_types, '__iter__') else []
            
            evidence_strength = scores.get('evidence_strength', torch.tensor([]))
            if isinstance(evidence_strength, torch.Tensor):
                evidence_strength_for_topk = evidence_strength
            else:
                evidence_strength_for_topk = torch.tensor(evidence_strength)
            
            top_groups = scores.get('top_evidence_groups', [])

            # Use retyped region types from morphology typing if available
            if morph_result is not None and 'used' in morph_result and morph_result['used']:
                # Check if retyped types are available in scores
                retyped_types = scores.get('region_type_retyped', None)
                if retyped_types is not None:
                    region_types = retyped_types
                # If no retyped types but morph is active, apply non-diagnostic rule here
                elif self.evimil_morph_non_diagnostic_groups:
                    non_diag = set(g.strip() for g in self.evimil_morph_non_diagnostic_groups.split(','))
                    region_types = []
                    for i, rtype in enumerate(scores.get('region_type', [])):
                        group = top_groups[i] if i < len(top_groups) else ''
                        if rtype == 'LUAD_evidence' and group in non_diag:
                            region_types.append('ambiguous_nondiagnostic')
                        else:
                            region_types.append(rtype)
            K = len(region_types)
            
            keep_mask = []

            # 保留 evidence，丢弃 irrelevant，ambiguous 由配置决定
            for i, rtype in enumerate(region_types):
                if rtype in ('LUAD_evidence', 'LUSC_evidence'):
                    keep_mask.append(True)
                elif rtype == 'irrelevant':
                    keep_mask.append(False)
                elif rtype in ('ambiguous_nondiagnostic', 'ambiguous_conflict'):
                    # Morphology-aware: preserve ambiguous but don't give class bias
                    keep_mask.append(self.evimil_morph_keep_ambiguous)
                else:  # ambiguous
                    # Support float ratio: randomly keep fraction of ambiguous prototypes
                    if self.evimil_sparse_keep_ambiguous >= 1.0:
                        keep_mask.append(True)
                    elif self.evimil_sparse_keep_ambiguous <= 0.0:
                        keep_mask.append(False)
                    else:
                        # Bernoulli trial with given probability
                        keep = (torch.rand(1).item() < self.evimil_sparse_keep_ambiguous)
                        keep_mask.append(keep)

            # 如果全部被过滤，至少保留 evidence_strength 最高的 min_keep 个
            keep_count = sum(keep_mask)
            if keep_count == 0 and K > 0 and evidence_strength_for_topk.numel() > 0:
                # 选择 evidence_strength 最高的 min_keep 个
                topk = min(self.evimil_sparse_min_keep, K)
                try:
                    _, top_indices = evidence_strength_for_topk.topk(topk)
                    keep_mask = [i in top_indices.tolist() for i in range(K)]
                    keep_count = topk
                except Exception as e:
                    # Fallback: 保留前 min_keep 个
                    keep_mask = [i < self.evimil_sparse_min_keep for i in range(K)]
                    keep_count = sum(keep_mask)

            drop_count = K - keep_count
            keep_ratio = keep_count / K if K > 0 else 0.0

            # 构建保留/丢弃的 group 字符串
            kept = []
            dropped = []
            for i, (rtype, group) in enumerate(zip(region_types, top_groups)):
                if keep_mask[i]:
                    kept.append(f"{rtype}:{group}")
                else:
                    dropped.append(f"{rtype}:{group}")

            sparse_result[scale] = {
                'keep_mask': keep_mask,
                'keep_count': keep_count,
                'drop_count': drop_count,
                'keep_ratio': keep_ratio,
                'kept_groups': ','.join(kept),
                'dropped_groups': ','.join(dropped),
            }

        # 汇总统计
        total_keep = sum(sparse_result[s]['keep_count'] for s in ['20x', '10x', '5x'])
        total_drop = sum(sparse_result[s]['drop_count'] for s in ['20x', '10x', '5x'])
        total_K = 0
        for s in ['20x', '10x', '5x']:
            scores_s = evimil_debug_scores.get(s, {})
            if scores_s is not None:
                region_type = scores_s.get('region_type', [])
                if isinstance(region_type, torch.Tensor):
                    total_K += region_type.shape[0]
                elif isinstance(region_type, (list, tuple)):
                    total_K += len(region_type)
        total_keep_ratio = total_keep / total_K if total_K > 0 else 0.0

        sparse_result['total'] = {
            'keep_count': total_keep,
            'drop_count': total_drop,
            'keep_ratio': total_keep_ratio,
        }

        return sparse_result

    def _retype_evimil_evidence_morph_v1(self, evimil_debug_scores, hmil_scores=None):
        """
        Morphology-aware evidence retyping v1.

        Rules:
        1. Non-diagnostic group rule: vesicular_nuclei is NOT diagnostic for LUAD
        2. HMIL conflict rule: If EviMIL says LUAD but HMIL neg_score > pos_score, mark ambiguous
        3. Ambiguous keep rule: ambiguous evidence is preserved but doesn't give class bias

        Args:
            evimil_debug_scores: dict from _compute_evimil_sparse_mask
            hmil_scores: dict with hmil_pos_score_*, hmil_neg_score_* per scale

        Returns:
            dict with retyped region types and debug info
        """
        result = {
            'used': False,
            'num_diagnostic_luad': 0,
            'num_diagnostic_lusc': 0,
            'num_ambiguous': 0,
            'num_context': 0,
            'num_irrelevant': 0,
            'num_retyped_from_luad_to_ambiguous': 0,
            'non_diagnostic_group_hits': [],
            'conflict_hits': [],
            'hmil_conflict_margins': {},
        }

        if not self.use_evimil_morphology_typing:
            return result

        non_diag_groups = set()
        if self.evimil_morph_non_diagnostic_groups:
            for g in self.evimil_morph_non_diagnostic_groups.split(','):
                non_diag_groups.add(g.strip())

        result['used'] = True

        for scale in ['20x', '10x', '5x']:
            scores = evimil_debug_scores.get(scale)
            if scores is None:
                continue

            region_types = scores.get('region_type', [])
            if isinstance(region_types, torch.Tensor):
                region_types = region_types.tolist()
            elif not isinstance(region_types, list):
                region_types = list(region_types) if hasattr(region_types, '__iter__') else []

            top_groups = scores.get('top_evidence_groups', [])
            retyped_types = []

            for i, (rtype, group) in enumerate(zip(region_types, top_groups)):
                new_type = rtype
                retyped_reason = None

                # Rule 1: Non-diagnostic group rule
                if group in non_diag_groups:
                    if rtype == 'LUAD_evidence':
                        new_type = 'ambiguous_nondiagnostic'
                        retyped_reason = f'non_diag:{group}'
                        result['non_diagnostic_group_hits'].append(f'{scale}:{group}')
                        result['num_retyped_from_luad_to_ambiguous'] += 1

                # Rule 2: HMIL conflict rule
                if new_type == 'LUAD_evidence' and self.evimil_morph_conflict_to_ambiguous:
                    if hmil_scores is not None:
                        neg_key = f'hmil_neg_score_{scale}'
                        pos_key = f'hmil_pos_score_{scale}'
                        neg_score = hmil_scores.get(neg_key, 0.0)
                        pos_score = hmil_scores.get(pos_key, 0.0)
                        margin = neg_score - pos_score
                        if margin > self.evimil_morph_conflict_margin:
                            new_type = 'ambiguous_conflict'
                            retyped_reason = f'conflict:{margin:.3f}'
                            result['conflict_hits'].append(f'{scale}:{margin:.3f}')
                            result['hmil_conflict_margins'][scale] = margin
                            result['num_retyped_from_luad_to_ambiguous'] += 1

                retyped_types.append(new_type)

                # Count retyped categories
                if new_type == 'LUAD_evidence':
                    result['num_diagnostic_luad'] += 1
                elif new_type == 'LUSC_evidence':
                    result['num_diagnostic_lusc'] += 1
                elif new_type in ('ambiguous_nondiagnostic', 'ambiguous_conflict', 'ambiguous'):
                    result['num_ambiguous'] += 1
                elif new_type == 'context':
                    result['num_context'] += 1
                else:  # irrelevant
                    result['num_irrelevant'] += 1

            # Store retyped types back to scores
            scores['region_type_retyped'] = retyped_types

        return result

    @staticmethod
    def _concat_semantic_groups(semantic_dict):
        """合并 {class: {group: [1, 512]}} -> [G, 512]"""
        if not isinstance(semantic_dict, dict):
            return None
        all_protos = []
        for cls_name in ['LUAD', 'LUSC']:
            if cls_name in semantic_dict and isinstance(semantic_dict[cls_name], dict):
                for g_name, proto in semantic_dict[cls_name].items():
                    if isinstance(proto, torch.Tensor) and proto.numel() > 0:
                        all_protos.append(proto.squeeze(0) if proto.dim() > 1 else proto)
        if all_protos:
            return torch.stack(all_protos, dim=0)
        return None

    def _prototype_text_logits(self, proto, class_text_raw):
        """
        Compute prototype-to-text alignment logits for TPPR-v2-lite.
        
        proto: [K, L] visual prototypes
        class_text_raw: [2, text_dim] class-level text features
        
        return: [1, 2] prototype evidence logits per class
        """
        device = next(self.parameters()).device
        if proto is None or (not isinstance(proto, torch.Tensor)) or proto.numel() == 0:
            return torch.zeros(1, self.num_classes, device=device)
        
        if class_text_raw is None:
            return torch.zeros(1, self.num_classes, device=device)
        
        class_text_raw = class_text_raw.to(proto.device)
        text_proj = self.fc_text(class_text_raw)  # [2, L]
        
        proto_n = F.normalize(proto, dim=-1)
        text_n = F.normalize(text_proj, dim=-1)
        
        sim = torch.mm(proto_n, text_n.T)  # [K, 2]
        logits = sim.mean(dim=0, keepdim=True)  # [1, 2]
        
        # Remove overall offset to preserve confidence baseline
        logits = logits - logits.mean(dim=1, keepdim=True)
        
        if hasattr(self, 'logit_scale'):
            logits = self.logit_scale.exp() * logits

        return logits

    def _tppr_hmil_text_loss(self, proto, semantic_group_bank, label, scale='20x',
                             tau=0.2, margin=0.2, topk=2):
        """
        TPPR-HMIL: Hard-case MIL prototype-text alignment loss.

        proto: [K, L] visual prototypes
        semantic_group_bank:
          {
            'LUAD': {group_name: tensor[1, text_dim], ...},
            'LUSC': {group_name: tensor[1, text_dim], ...}
          }
        label: tensor scalar, 0=LUAD, 1=LUSC
        scale: '20x'/'10x'/'5x' for debug

        return:
          loss: tensor scalar
          info: dict
        """
        info = {
            'hmil_loss_ce': 0.0,
            'hmil_loss_margin': 0.0,
            'hmil_pos_score': 0.0,
            'hmil_neg_score': 0.0,
            'hmil_margin': 0.0,
            'hmil_pred_class': 0,
            'hmil_class_scores': [0.0, 0.0],
            'hmil_top_group_pos': 'NA',
            'hmil_top_group_neg': 'NA',
            'hmil_top_proto_score_pos': 0.0,
            'hmil_top_proto_score_neg': 0.0,
            'hmil_num_proto': 0,
            'hmil_num_groups_luad': 0,
            'hmil_num_groups_lusc': 0,
        }

        device = next(self.parameters()).device

        # 1. proto 无效时返回 0
        if proto is None or (not isinstance(proto, torch.Tensor)) or proto.numel() == 0:
            return torch.tensor(0.0, device=device, requires_grad=True), info

        if semantic_group_bank is None:
            return torch.tensor(0.0, device=device, requires_grad=True), info

        # 调试：检查 semantic_group_bank 的结构
        if not isinstance(semantic_group_bank, dict):
            raise TypeError(f"semantic_group_bank is not a dict, got {type(semantic_group_bank)}")

        K = proto.shape[0]
        class_names = ['LUAD', 'LUSC']
        label_int = int(label.item()) if hasattr(label, 'item') else int(label)

        class_scores = []
        proto_group_scores = {}  # {cls_name: [K]}

        # Semantic group dropout (training only): randomly drop groups, keep at least 1
        def _apply_group_dropout(all_groups, all_names, drop_prob):
            if not self.training or drop_prob <= 0 or len(all_names) <= 1:
                return all_groups, all_names
            kept_groups, kept_names = [], []
            for i, (g_name, g_tensor) in enumerate(zip(all_names, all_groups)):
                if i == 0 or torch.rand(1).item() > drop_prob:
                    kept_groups.append(g_tensor)
                    kept_names.append(g_name)
            if len(kept_names) == 0:
                kept_groups.append(all_groups[0])
                kept_names.append(all_names[0])
            return kept_groups, kept_names

        num_groups_used_luad = 0
        num_groups_used_lusc = 0

        for cls_idx, cls_name in enumerate(class_names):
            if cls_name in semantic_group_bank and semantic_group_bank[cls_name]:
                groups = semantic_group_bank[cls_name]
                if not isinstance(groups, dict):
                    raise TypeError(f"groups for {cls_name} is not a dict, got {type(groups)}: {groups}")
                text_list = []
                group_names = []
                for g_name, proto_tensor in groups.items():
                    if isinstance(proto_tensor, torch.Tensor) and proto_tensor.numel() > 0:
                        text_list.append(proto_tensor.squeeze(0).float())
                        group_names.append(g_name)

                if text_list:
                    # Apply group dropout during training
                    text_list_drop, group_names_drop = _apply_group_dropout(
                        text_list, group_names, self.tppr_hmil_group_dropout)

                    text_raw = torch.stack(text_list_drop, dim=0).to(device)
                    text_proj = self.fc_text(text_raw)

                    proto_n = F.normalize(proto, dim=-1)
                    text_n = F.normalize(text_proj, dim=-1)
                    sim = proto_n @ text_n.T

                    proto_group_score, _ = sim.max(dim=1)
                    proto_group_scores[cls_name] = proto_group_score

                    k_eff = min(topk, K)
                    top_scores = proto_group_score.topk(k=k_eff).values
                    if top_scores.dim() == 0:
                        top_scores = top_scores.unsqueeze(0)
                    class_score = tau * torch.logsumexp(top_scores / tau, dim=0)
                    class_scores.append(class_score)

                    if cls_name == 'LUAD':
                        info['hmil_num_groups_luad'] = len(group_names_drop)
                        info['hmil_num_groups_luad_used'] = len(group_names_drop)
                        num_groups_used_luad = len(group_names_drop)
                    else:
                        info['hmil_num_groups_lusc'] = len(group_names_drop)
                        info['hmil_num_groups_lusc_used'] = len(group_names_drop)
                        num_groups_used_lusc = len(group_names_drop)
                else:
                    class_scores.append(torch.tensor(-1e6, device=device))
                    proto_group_scores[cls_name] = torch.zeros(K, device=device)
                    if cls_name == 'LUAD':
                        info['hmil_num_groups_luad'] = 0
                        info['hmil_num_groups_luad_used'] = 0
                    else:
                        info['hmil_num_groups_lusc'] = 0
                        info['hmil_num_groups_lusc_used'] = 0
            else:
                class_scores.append(torch.tensor(-1e6, device=device))
                proto_group_scores[cls_name] = torch.zeros(K, device=device)
                if cls_name == 'LUAD':
                    info['hmil_num_groups_luad'] = 0
                    info['hmil_num_groups_luad_used'] = 0
                else:
                    info['hmil_num_groups_lusc'] = 0
                    info['hmil_num_groups_lusc_used'] = 0

        # 拼接为 [1, 2]
        if len(class_scores) == 2:
            class_scores_tensor = torch.stack(class_scores, dim=0).unsqueeze(0)  # [1, 2]
        else:
            class_scores_tensor = torch.zeros(1, 2, device=device)

        # CE loss
        ce_loss = F.cross_entropy(class_scores_tensor, label.long())

        # Margin ranking
        pos_score = class_scores_tensor[0, label_int]
        neg_score = class_scores_tensor[0, 1 - label_int]
        margin_value = pos_score - neg_score
        margin_loss = F.relu(margin - margin_value)

        # Total loss
        total_loss = ce_loss + margin_loss

        # 填充 info
        info['hmil_loss_ce'] = ce_loss.item()
        info['hmil_loss_margin'] = margin_loss.item()
        info['hmil_pos_score'] = pos_score.item()
        info['hmil_neg_score'] = neg_score.item()
        info['hmil_margin'] = margin_value.item()
        info['hmil_pred_class'] = class_scores_tensor.argmax(dim=1).item()
        info['hmil_class_scores'] = class_scores_tensor.squeeze(0).tolist()
        info['hmil_num_proto'] = K

        # Top semantic groups
        pos_proto_group_scores = proto_group_scores.get(class_names[label_int], torch.zeros(K, device=device))
        neg_proto_group_scores = proto_group_scores.get(class_names[1 - label_int], torch.zeros(K, device=device))

        if pos_proto_group_scores.numel() > 0 and K > 0:
            # 获取得分最高的 proto 索引（使用 argmax 而不是 max）
            _, top_proto_idx_tensor = pos_proto_group_scores.max(dim=0)
            # 确保 top_proto_idx 是标量
            if top_proto_idx_tensor.numel() == 1:
                top_proto_idx = top_proto_idx_tensor.item()
            else:
                top_proto_idx = int(top_proto_idx_tensor.flatten()[0].item())
            pos_groups = semantic_group_bank.get(class_names[label_int], {})
            if pos_groups and isinstance(pos_groups, dict):
                text_list = []
                group_names = []
                for g_name, proto_tensor in pos_groups.items():
                    if isinstance(proto_tensor, torch.Tensor) and proto_tensor.numel() > 0:
                        text_list.append(proto_tensor.squeeze(0).float())
                        group_names.append(g_name)
                if text_list and top_proto_idx < K:
                    text_raw = torch.stack(text_list, dim=0).to(device)
                    text_proj = self.fc_text(text_raw)
                    proto_n = F.normalize(proto, dim=-1)
                    text_n = F.normalize(text_proj, dim=-1)
                    sim = proto_n @ text_n.T  # [K, G]
                    # 获取 top_proto_idx 对应的 sim 行
                    if top_proto_idx < sim.shape[0]:
                        proto_sim = sim[top_proto_idx]  # [G]
                        _, top_g_idx_flat = proto_sim.max(dim=0)
                        top_g_idx_val = top_g_idx_flat.item() if hasattr(top_g_idx_flat, 'item') else int(top_g_idx_flat)
                        if top_g_idx_val < len(group_names):
                            info['hmil_top_group_pos'] = group_names[top_g_idx_val]
                        info['hmil_top_proto_score_pos'] = pos_proto_group_scores[top_proto_idx].item()

        if neg_proto_group_scores.numel() > 0 and K > 0:
            _, top_proto_idx_tensor = neg_proto_group_scores.max(dim=0)
            if top_proto_idx_tensor.numel() == 1:
                top_proto_idx = top_proto_idx_tensor.item()
            else:
                top_proto_idx = int(top_proto_idx_tensor.flatten()[0].item())
            neg_groups = semantic_group_bank.get(class_names[1 - label_int], {})
            if neg_groups and isinstance(neg_groups, dict):
                text_list = []
                group_names = []
                for g_name, proto_tensor in neg_groups.items():
                    if isinstance(proto_tensor, torch.Tensor) and proto_tensor.numel() > 0:
                        text_list.append(proto_tensor.squeeze(0).float())
                        group_names.append(g_name)
                if text_list and top_proto_idx < K:
                    text_raw = torch.stack(text_list, dim=0).to(device)
                    text_proj = self.fc_text(text_raw)
                    proto_n = F.normalize(proto, dim=-1)
                    text_n = F.normalize(text_proj, dim=-1)
                    sim = proto_n @ text_n.T  # [K, G]
                    if top_proto_idx < sim.shape[0]:
                        proto_sim = sim[top_proto_idx]  # [G]
                        _, top_g_idx_flat = proto_sim.max(dim=0)
                        top_g_idx_val = top_g_idx_flat.item() if hasattr(top_g_idx_flat, 'item') else int(top_g_idx_flat)
                        if top_g_idx_val < len(group_names):
                            info['hmil_top_group_neg'] = group_names[top_g_idx_val]
                        info['hmil_top_proto_score_neg'] = neg_proto_group_scores[top_proto_idx].item()

        return total_loss, info

    def _get_raw_for_scale(self, scale):
        """
        Returns prototype raw [?, 512].
        For BRACS (7 classes): should return [7, 512].
        For TCGA-LUAD/LUSC fallback: [2, 512].
        """
        raw = None
        if scale == '5x':
            raw = self._raw_templates_5x
        elif scale == '10x':
            raw = self._raw_templates_10x
        elif scale == '20x':
            raw = self._raw_templates_20x
        # Note: '40x' scale no longer exists for HighRes_CoT; removed dead branch

        if raw is not None:
            return self._make_prototype_from_raw(raw)
        else:
            return self._cached_prototype_raw

    def _de_tppr_evidence_scores(self, proto, semantic_group_bank, label, scale='20x', tau=0.2, topk=2):
        """
        Diagnostic Evidence (DE) scoring for TPPR.

        Computes class-wise diagnostic evidence scores WITHOUT returning a loss.
        Used for understanding which semantic groups drive each prototype's prediction.

        proto: [K, L] visual prototypes
        semantic_group_bank:
          {
            'LUAD': {group_name: tensor[1, text_dim], ...},
            'LUSC': {group_name: tensor[1, text_dim], ...}
          }
        label: tensor scalar, 0=LUAD, 1=LUSC
        scale: '20x'/'10x'/'5x' for debug

        return:
          class_scores: tensor [1, 2]
          info: dict with de_* fields
        """
        info = {
            'de_pos_score': 0.0,
            'de_neg_score': 0.0,
            'de_margin': 0.0,
            'de_pred_class': 0,
            'de_top_group_pos': 'NA',
            'de_top_group_neg': 'NA',
            'de_top_proto_score_pos': 0.0,
            'de_top_proto_score_neg': 0.0,
            'de_num_proto': 0,
            'de_num_groups_luad': 0,
            'de_num_groups_lusc': 0,
        }

        device = next(self.parameters()).device

        if proto is None or (not isinstance(proto, torch.Tensor)) or proto.numel() == 0:
            info['de_top_group_pos'] = 'NA'
            info['de_top_group_neg'] = 'NA'
            return torch.zeros(1, 2, device=device), info

        if semantic_group_bank is None or not isinstance(semantic_group_bank, dict):
            info['de_top_group_pos'] = 'NA'
            info['de_top_group_neg'] = 'NA'
            return torch.zeros(1, 2, device=device), info

        K = proto.shape[0]
        class_names = ['LUAD', 'LUSC']
        label_int = int(label.item()) if hasattr(label, 'item') else int(label)

        class_scores = []
        proto_group_scores = {}  # {cls_name: [K]}

        for cls_idx, cls_name in enumerate(class_names):
            if cls_name in semantic_group_bank and semantic_group_bank[cls_name]:
                groups = semantic_group_bank[cls_name]
                if not isinstance(groups, dict):
                    class_scores.append(torch.tensor(-1e6, device=device))
                    proto_group_scores[cls_name] = torch.zeros(K, device=device)
                    continue

                text_list = []
                group_names = []
                for g_name, proto_tensor in groups.items():
                    if isinstance(proto_tensor, torch.Tensor) and proto_tensor.numel() > 0:
                        text_list.append(proto_tensor.squeeze(0).float())
                        group_names.append(g_name)

                if text_list:
                    text_raw = torch.stack(text_list, dim=0).to(device)  # [G, text_dim]
                    text_proj = self.fc_text(text_raw)  # [G, L]

                    proto_n = F.normalize(proto, dim=-1)
                    text_n = F.normalize(text_proj, dim=-1)
                    sim = proto_n @ text_n.T  # [K, G]

                    proto_group_score, _ = sim.max(dim=1)  # [K]
                    proto_group_scores[cls_name] = proto_group_score

                    k_eff = min(topk, K)
                    top_scores = proto_group_score.topk(k=k_eff).values
                    if top_scores.dim() == 0:
                        top_scores = top_scores.unsqueeze(0)
                    class_score = tau * torch.logsumexp(top_scores / tau, dim=0)
                    class_scores.append(class_score)

                    if cls_name == 'LUAD':
                        info['de_num_groups_luad'] = len(group_names)
                    else:
                        info['de_num_groups_lusc'] = len(group_names)
                else:
                    class_scores.append(torch.tensor(-1e6, device=device))
                    proto_group_scores[cls_name] = torch.zeros(K, device=device)
            else:
                class_scores.append(torch.tensor(-1e6, device=device))
                proto_group_scores[cls_name] = torch.zeros(K, device=device)

        # class_scores: [1, 2]
        if len(class_scores) == 2:
            class_scores_tensor = torch.stack(class_scores, dim=0).unsqueeze(0)
        else:
            class_scores_tensor = torch.zeros(1, 2, device=device)

        pos_score = class_scores_tensor[0, label_int]
        neg_score = class_scores_tensor[0, 1 - label_int]
        margin_value = pos_score - neg_score

        info['de_pos_score'] = pos_score.item()
        info['de_neg_score'] = neg_score.item()
        info['de_margin'] = margin_value.item()
        info['de_pred_class'] = class_scores_tensor.argmax(dim=1).item()
        info['de_num_proto'] = K

        # Top groups for positive and negative classes
        pos_proto_group_scores = proto_group_scores.get(class_names[label_int], torch.zeros(K, device=device))
        neg_proto_group_scores = proto_group_scores.get(class_names[1 - label_int], torch.zeros(K, device=device))

        if pos_proto_group_scores.numel() > 0 and K > 0:
            top_proto_score_pos, top_proto_idx_pos = pos_proto_group_scores.max(dim=0)
            pos_groups = semantic_group_bank.get(class_names[label_int], {})
            if pos_groups and isinstance(pos_groups, dict):
                pos_text_list = []
                pos_group_names = []
                for g_name, pt in pos_groups.items():
                    if isinstance(pt, torch.Tensor) and pt.numel() > 0:
                        pos_text_list.append(pt.squeeze(0).float())
                        pos_group_names.append(g_name)
                if pos_text_list:
                    pos_text_raw = torch.stack(pos_text_list, dim=0).to(device)
                    pos_text_proj = self.fc_text(pos_text_raw)
                    pos_proto_n = F.normalize(proto, dim=-1)
                    pos_text_n = F.normalize(pos_text_proj, dim=-1)
                    pos_sim = pos_proto_n @ pos_text_n.T
                    proto_to_group_sim = pos_sim[top_proto_idx_pos.item() if top_proto_idx_pos.numel() > 0 else 0]
                    best_group_idx = proto_to_group_sim.argmax().item()
                    info['de_top_proto_score_pos'] = proto_to_group_sim.max().item()
                    if 0 <= best_group_idx < len(pos_group_names):
                        info['de_top_group_pos'] = pos_group_names[best_group_idx]

        if neg_proto_group_scores.numel() > 0 and K > 0:
            top_proto_score_neg, top_proto_idx_neg = neg_proto_group_scores.max(dim=0)
            neg_groups = semantic_group_bank.get(class_names[1 - label_int], {})
            if neg_groups and isinstance(neg_groups, dict):
                neg_text_list = []
                neg_group_names = []
                for g_name, pt in neg_groups.items():
                    if isinstance(pt, torch.Tensor) and pt.numel() > 0:
                        neg_text_list.append(pt.squeeze(0).float())
                        neg_group_names.append(g_name)
                if neg_text_list:
                    neg_text_raw = torch.stack(neg_text_list, dim=0).to(device)
                    neg_text_proj = self.fc_text(neg_text_raw)
                    neg_proto_n = F.normalize(proto, dim=-1)
                    neg_text_n = F.normalize(neg_text_proj, dim=-1)
                    neg_sim = neg_proto_n @ neg_text_n.T
                    proto_to_group_sim = neg_sim[top_proto_idx_neg.item() if top_proto_idx_neg.numel() > 0 else 0]
                    best_group_idx = proto_to_group_sim.argmax().item()
                    info['de_top_proto_score_neg'] = proto_to_group_sim.max().item()
                    if 0 <= best_group_idx < len(neg_group_names):
                        info['de_top_group_neg'] = neg_group_names[best_group_idx]

        return class_scores_tensor, info

    def _instance_drop(self, x, *others):
        if not self.training or self.instance_drop_rate <= 0:
            return (x, *others)
        n = x.shape[0]
        keep_n = max(1, int(n * (1 - self.instance_drop_rate)))
        if keep_n >= n:
            return (x, *others)
        idx = torch.randperm(n, device=x.device)[:keep_n]
        return (x[idx], *(o[idx] for o in others))

    # ------------------------------------------------------------------------
    # --[hierarchical uncertainty gating helpers]--
    # ------------------------------------------------------------------------
    @staticmethod
    def _normalized_entropy_from_logits(logits):
        """
        Normalized entropy: H(p) / log(C), 范围约 [0, 1]。

        Args:
          logits: [1, C] 或 [C]
        Returns:
          u: 标量，越大越不确定
        """
        if logits.dim() == 2:
            logits = logits.squeeze(0)
        p = F.softmax(logits, dim=0)
        C = p.numel()
        ent = -(p * torch.log(p + 1e-8)).sum()
        return ent / max(torch.log(torch.tensor(C, dtype=torch.float32, device=logits.device)), 1e-8)

    def _soft_uncertainty_gate(self, u, threshold, temperature):
        """
        软门控（训练）：gate = sigmoid((u - threshold) / temperature)
        越不确定 → gate 越接近 1。
        """
        return torch.sigmoid((u - threshold) / max(temperature, 1e-8))

    def _hard_uncertainty_gate(self, u, threshold):
        """
        硬门控（推理）：直接判断是否触发。
        Returns: 1.0 (触发) 或 0.0 (跳过)
        """
        return 1.0 if float(u) > float(threshold) else 0.0

    def _topk_local_text_align_loss(self, feat_patches, attn, text_proj, label, k=None):
        """
        20x 局部 ROI-text 对齐损失（真正的 patch ↔ text 语义对齐）。

        流程:
          1. 取 attention top-k patch ROI
          2. patch feat L2 normalize
          3. text_proj L2 normalize
          4. patch-text cosine similarity → [k, 2] class logits
          5. slide label 做 patch-level CE，求 top-k 平均

        Args:
          feat_patches: [N, L] 20x 局部特征（已投影到 L 维度）
          attn:         [1, N] 或 [N] attention weights
          text_proj:    [2, L] 20x projected text prototypes
          label:        ground-truth class index (标量)
          k:            top-k，默认为 self.roi_topk_10x
        Returns:
          local_align_loss: 标量（无 ROI 时返回 0）
        """
        k = k if k is not None else self.roi_topk_10x
        if feat_patches.numel() == 0 or attn.numel() == 0:
            return torch.tensor(0.0, device=feat_patches.device)

        attn_flat = attn.squeeze(0) if attn.dim() > 1 else attn
        k_actual = min(k, attn_flat.numel())
        if k_actual <= 0:
            return torch.tensor(0.0, device=feat_patches.device)

        _, topk_idx = attn_flat.topk(k_actual)
        roi_feat = feat_patches[topk_idx]  # [k, L]

        # L2 normalize patch features
        roi_norm = F.normalize(roi_feat, dim=-1)  # [k, L]
        # L2 normalize text prototypes
        text_norm = F.normalize(text_proj, dim=-1)  # [2, L]

        # Patch-text similarity: [k, 2]
        patch_text_sim = torch.mm(roi_norm, text_norm.T)

        # 可学习温度（复用已有的 logit_scale）
        if hasattr(self, 'logit_scale'):
            patch_text_logits = self.logit_scale.exp() * patch_text_sim
        else:
            patch_text_logits = patch_text_sim

        # Patch-level CE，label 扩展到 [k]
        local_align_loss = F.cross_entropy(
            patch_text_logits, label.expand(k_actual), reduction='mean')
        return local_align_loss

    @staticmethod
    def _build_reverse_map(fwd_map, n_target):
        """从正向映射构建反向映射 rev[tgt] = src（-1 表示无对应）。"""
        rev = torch.full((n_target,), -1, dtype=torch.long, device=fwd_map.device)
        if fwd_map.dim() == 1:
            fwd_map = fwd_map.unsqueeze(1)
        for src_idx in range(fwd_map.shape[0]):
            for w in range(fwd_map.shape[1]):
                tgt = fwd_map[src_idx, w].item()
                if 0 <= tgt < n_target:
                    rev[tgt] = src_idx
        return rev

    @staticmethod
    def _cap_ids(ids, cap):
        if cap is None or ids.numel() <= cap:
            return ids, None
        perm = torch.randperm(ids.numel(), device=ids.device)[:cap]
        return ids[perm], perm

    @staticmethod
    def _build_reverse_map_global(fwd_map):
        """
        从全局正向映射构建全局反向查找表。

        fwd_map: [N_parent, K], 每个元素是 child_global_id（-1 表示无效）
        返回:
          rev: LongTensor, size = max_child_global_id + 1
          rev[child_global_id] = parent_global_id
          若某 child_global_id 无 parent → rev[child_id] = -1

        与 _build_reverse_map 的区别：_build_reverse_map 的 n_target 是"目标数组长度"，
        而这里 n_target = max_child_global_id + 1（child 的全局 id 空间）。
        """
        fwd_map = fwd_map.clone()
        if fwd_map.dim() == 1:
            fwd_map = fwd_map.unsqueeze(1)
        valid_entries = fwd_map[fwd_map >= 0]
        if valid_entries.numel() == 0:
            return torch.zeros(1, dtype=torch.long, device=fwd_map.device) - 1
        max_child = int(valid_entries.max().item())
        rev = torch.full((max_child + 1,), -1, dtype=torch.long, device=fwd_map.device)
        for parent_idx in range(fwd_map.shape[0]):
            for col in range(fwd_map.shape[1]):
                child_id = int(fwd_map[parent_idx, col].item())
                if 0 <= child_id <= max_child:
                    rev[child_id] = parent_idx
        return rev

    @staticmethod
    def _aggregate_probs_to_parents(parent_local_to_global, child_parent_global,
                                    child_probs, default=0.5):
        """
        将 child 的 zoom-out probabilities 正确聚合到 parent。

        Args:
          parent_local_to_global: [N_parent_local] 第 i 个元素 = 当前第 i 个局部 parent 对应的原始全局 id
          child_parent_global:    [N_child] 每个 child 对应的 parent 全局 id
          child_probs:           [N_child] 每个 child 的 zoom-out 概率
          default:              无 child 时的默认概率

        Returns:
          parent_gates: [N_parent_local] 每个 parent 的聚合门控值
                         顺序与 parent_local_to_global 完全对齐
        """
        if parent_local_to_global.numel() == 0:
            return torch.tensor([], device=child_probs.device)

        n_parent = parent_local_to_global.shape[0]
        parent_gates = torch.full((n_parent,), default, device=child_probs.device)

        for i in range(n_parent):
            parent_global = int(parent_local_to_global[i].item())
            mask = child_parent_global == parent_global
            matching = child_probs[mask]
            if matching.numel() > 0:
                parent_gates[i] = matching.mean()

        return parent_gates

    def forward(self, x_5x, x_10x, x_20x, map_5_10, map_10_20,
                label, text_prompt_feature=None, s_cand=None, **kwargs):
        """
        20x-primary 层级式推理（use_uncertainty_hier=True 时启用）。

        三阶段:
          Stage 1 (20x): 主判别，计算 uncertainty u20
          Stage 2 (10x): 条件调用，gate 由 u20 决定
          Stage 3 (5x):  条件调用，gate 由 (u20, u10) 联合决定

        use_uncertainty_hier=False 时保持旧版行为。
        (s_cand/**kwargs: 兼容 train_loop_MultiRes 统一调用接口，HighRes_CoT 不使用)
        """
        device = next(self.parameters()).device
        label = label.long()
        eps = 1e-6

        norm_stats = {}

        if not getattr(self, '_text_initialized', False):
            if text_prompt_feature is not None:
                self.init_text_features(text_prompt_feature)
            elif getattr(self, '_pending_text_prompt', None) is not None:
                self.init_text_features()

        # 阶段 1: 20x 主判别
        orig_num_20x = x_20x.shape[0]
        local_to_global_20 = torch.arange(orig_num_20x, device=device)

        if self.max_10x_patches and x_20x.shape[0] > self.max_10x_patches:
            perm = torch.randperm(x_20x.shape[0], device=device)[:self.max_10x_patches]
            x_20x = x_20x[perm]
            local_to_global_20 = local_to_global_20[perm]

        feat_20x = self.fc_feat(x_20x.float().to(device))

        text_proj_20x = self._project_text(self._get_raw_for_scale('20x'))
        intent_20x, logits_20x_raw, prob_20x, stats_20x = self._make_posterior_weighted_intent(
            text_proj_20x, feat_20x.mean(dim=0, keepdim=True), return_stats=True)
        norm_stats['20x'] = stats_20x

        if self.policy_intent_dropout is not None and self.training:
            intent_20x_policy = self.policy_intent_dropout(intent_20x)
        else:
            intent_20x_policy = intent_20x

        M_20x, A_20x = self.attention_20x(feat_20x, text_intent=intent_20x)

        if self._raw_templates_20x is not None:
            logits_20x = self._aggregate_templates(self._raw_templates_20x, M_20x, '20x')
        else:
            logits_20x = logits_20x_raw

        feat_20x_policy = feat_20x * torch.sigmoid(intent_20x_policy)
        feat_20x_policy = self.policy_20x_ln(feat_20x_policy)
        zoom_out_p_20x = self.policy_20x_out(feat_20x_policy)

        # Stage-1 auxiliary CE + uncertainty 计算（stage loss 约束主干表征，不 detach）
        aux_loss_20x = F.cross_entropy(self.aux_head_20x(M_20x), label)
        u20 = self._normalized_entropy_from_logits(logits_20x)
        self.last_u20 = u20.detach().item() if isinstance(u20, torch.Tensor) else float(u20)

        # 不确定性门控决策（保持 tensor 支持梯度）
        gate_10x = torch.tensor(1.0, device=device)  # 默认全参与
        call_10x = True
        call_5x = True

        if self.use_uncertainty_hier:
            if self.training:
                # 训练：soft gate，保留 tensor
                gate_10x = self._soft_uncertainty_gate(u20, self.u20_threshold, self.gate_temperature)
            else:
                if self.hard_route_eval:
                    call_10x = float(u20) > float(self.u20_threshold)
                    gate_10x = torch.tensor(1.0 if call_10x else 0.0, device=device)
                else:
                    gate_10x = self._soft_uncertainty_gate(u20, self.u20_threshold, self.gate_temperature)

        self.last_call_10x = call_10x
        self.last_call_5x = call_5x
        self.last_gate_10x = gate_10x.detach().item() if gate_10x.numel() == 1 else float(gate_10x)

        # 阶段 2: 10x 条件调用
        rev_20global_to_10global = self._build_reverse_map_global(map_10_20)

        n_sel_20x = min(zoom_out_p_20x.shape[0],
                         max(self.topk_10x, int(zoom_out_p_20x.shape[0] * self.topk_ratio_10x)))
        _, sel_20x_local = zoom_out_p_20x.topk(n_sel_20x)

        if self.pg_lambda > 0:
            unsel = torch.ones(zoom_out_p_20x.shape[0], dtype=torch.bool, device=device)
            unsel[sel_20x_local] = False
            log_prob_20x = (torch.log(zoom_out_p_20x[sel_20x_local] + eps).sum()
                           + torch.log(1 - zoom_out_p_20x[unsel] + eps).sum())
        else:
            log_prob_20x = torch.tensor(0.0, device=device)

        selected_20x_global = local_to_global_20[sel_20x_local]
        max_idx_20 = rev_20global_to_10global.shape[0] - 1
        valid_20 = (selected_20x_global >= 0) & (selected_20x_global <= max_idx_20)
        selected_20x_global = selected_20x_global[valid_20]
        sel_probs_20x = zoom_out_p_20x[sel_20x_local][valid_20]

        parent_10x_global = rev_20global_to_10global[selected_20x_global]
        valid_10x = parent_10x_global >= 0
        parent_10x_global = parent_10x_global[valid_10x]
        sel_probs_20x = sel_probs_20x[valid_10x]

        ids_10x_global_raw = parent_10x_global.unique().long()
        ids_10x_global_raw, _ = self._cap_ids(ids_10x_global_raw, self.max_5x_patches)
        in_bound = (ids_10x_global_raw >= 0) & (ids_10x_global_raw < x_10x.shape[0])
        ids_10x_global = ids_10x_global_raw[in_bound].clone()

        M_10x_repr = torch.zeros(1, self.L, device=device)
        logits_10x = torch.zeros(1, self.num_classes, device=device)
        A_10x = None
        feat_10x_for_proto = None  # for proto_pool_10x
        A_10x_for_proto = None     # for proto_pool_10x
        u10 = torch.tensor(0.0, device=device)
        aux_loss_10x = torch.tensor(0.0, device=device)
        zoom_out_p_10x = torch.zeros(0, device=device)
        log_prob_10x = torch.tensor(0.0, device=device)
        ids_5x_global = torch.zeros(0, dtype=torch.long, device=device)

        logits_20_10 = torch.zeros(1, self.num_classes, device=device)
        u20_10 = torch.tensor(0.0, device=device)
        u10 = torch.tensor(0.0, device=device)  # 兜底：10x 被跳过时的默认不确定性
        gate_5x = torch.tensor(0.0, device=device)  # 函数级兜底：skip_10x=True 时 10x 块未执行，gate_5x 未被赋值

        # 硬路由跳过：eval 时若 20x 足够确定，直接跳过 10x 分支
        skip_10x = (not call_10x) and (not self.training) and self.use_uncertainty_hier and self.hard_route_eval
        if skip_10x:
            call_5x = False  # 10x 未计算则无法触发 5x
        elif ids_10x_global.numel() > 0:
            feat_10x = self.fc_feat(x_10x[ids_10x_global].float().to(device))

            parent_gates_10x = self._aggregate_probs_to_parents(
                parent_local_to_global=ids_10x_global,
                child_parent_global=parent_10x_global,
                child_probs=sel_probs_20x,
                default=0.5
            )
            feat_10x_gated = feat_10x * parent_gates_10x.unsqueeze(-1)

            text_proj_10x = self._project_text(self._get_raw_for_scale('10x'))
            intent_10x, logits_10x_raw, prob_10x_raw = self._make_posterior_weighted_intent(
                text_proj_10x, feat_10x_gated.mean(dim=0, keepdim=True))
            if self.policy_intent_dropout is not None and self.training:
                intent_10x_policy = self.policy_intent_dropout(intent_10x)
            else:
                intent_10x_policy = intent_10x

            M_10x, A_10x = self.attention_10x(feat_10x_gated, text_intent=intent_10x)
            M_10x_repr = M_10x
            feat_10x_for_proto = feat_10x   # [N_10x, 1024] for proto_pool_10x
            A_10x_for_proto = A_10x       # [1, N_10x] for proto_pool_10x

            if self._raw_templates_10x is not None:
                logits_10x = self._aggregate_templates(self._raw_templates_10x, M_10x, '10x')
            else:
                logits_10x = logits_10x_raw
            u10 = self._normalized_entropy_from_logits(logits_10x)
            self.last_u10 = u10.detach().item() if isinstance(u10, torch.Tensor) else float(u10)

            # Stage-2 auxiliary CE（不 detach，让 loss 约束主干 10x 表征）
            if self.use_uncertainty_hier and not call_10x and self.training:
                aux_loss_10x = torch.tensor(0.0, device=device)
            else:
                aux_loss_10x = F.cross_entropy(self.aux_head_10x(M_10x), label)

            feat_10x_policy = feat_10x_gated * torch.sigmoid(intent_10x_policy)
            feat_10x_policy = self.policy_10x_ln(feat_10x_policy)
            zoom_out_p_10x = self.policy_10x_out(feat_10x_policy.detach())

            if self.pg_lambda > 0:
                unsel2 = torch.ones(zoom_out_p_10x.shape[0], dtype=torch.bool, device=device)
                sel_10x_local_2 = zoom_out_p_10x.topk(min(zoom_out_p_10x.shape[0], self.topk_5x))[1]
                unsel2[sel_10x_local_2] = False
                log_prob_10x = (torch.log(zoom_out_p_10x[sel_10x_local_2] + eps).sum()
                               + torch.log(1 - zoom_out_p_10x[unsel2] + eps).sum())

            # 阶段 2→3 门控：基于 (20x+10x) 组合后的不确定性决定是否调用 5x
            if self.use_uncertainty_hier:
                # 先构造阶段二组合 logits
                logits_20_10 = (logits_20x + gate_10x * logits_10x) / (1.0 + gate_10x + eps)
                u20_10 = self._normalized_entropy_from_logits(logits_20_10)

                if self.training:
                    # 训练：soft gate，保留 tensor
                    gate_5x = self._soft_uncertainty_gate(u20_10, self.u2010_threshold, self.gate_temperature)
                else:
                    if self.hard_route_eval:
                        call_5x = float(u20_10) > float(self.u2010_threshold) and call_10x
                        gate_5x = torch.tensor(1.0 if call_5x else 0.0, device=device)
                    else:
                        gate_5x = self._soft_uncertainty_gate(u20_10, self.u2010_threshold, self.gate_temperature)
                self.last_call_5x = call_5x
                self.last_gate_5x = gate_5x.detach().item() if gate_5x.numel() == 1 else float(gate_5x)
            else:
                gate_5x = torch.tensor(1.0, device=device)
                self.last_call_5x = True
                self.last_gate_5x = 1.0

        # 阶段 3: 5x 条件调用
        M_5x_repr = torch.zeros(1, self.L, device=device)
        logits_5x = torch.zeros(1, self.num_classes, device=device)
        aux_loss_5x = torch.tensor(0.0, device=device)
        feat_5x_for_proto = None  # for proto_pool_5x
        A_5x_for_proto = None     # for proto_pool_5x

        # 硬路由跳过：eval 时若 (20x+10x) 足够确定，直接跳过 5x 分支
        skip_5x = (not call_5x) and (not self.training) and self.use_uncertainty_hier and self.hard_route_eval
        if not skip_5x and ids_10x_global.numel() > 0 and A_10x is not None and zoom_out_p_10x.numel() > 0:
            n_sel_10x = min(zoom_out_p_10x.shape[0],
                             max(self.topk_5x, int(zoom_out_p_10x.shape[0] * self.topk_ratio_5x)))
            _, sel_10x_local_2 = zoom_out_p_10x.topk(n_sel_10x)

            rev_10global_to_5global = self._build_reverse_map_global(map_5_10)
            selected_10x_global_for_5x = ids_10x_global[sel_10x_local_2]
            max_idx = rev_10global_to_5global.shape[0] - 1
            valid_mask = (selected_10x_global_for_5x >= 0) & (selected_10x_global_for_5x <= max_idx)
            selected_10x_global_for_5x = selected_10x_global_for_5x[valid_mask]
            selected_10x_probs_for_5x = zoom_out_p_10x[sel_10x_local_2][valid_mask]

            if selected_10x_global_for_5x.numel() > 0:
                parent_5x_global = rev_10global_to_5global[selected_10x_global_for_5x]
                valid_5x = parent_5x_global >= 0
                parent_5x_global = parent_5x_global[valid_5x]
                selected_10x_probs_for_5x = selected_10x_probs_for_5x[valid_5x]

                ids_5x_global_raw = parent_5x_global.unique().long()
                ids_5x_global_raw, _ = self._cap_ids(ids_5x_global_raw, self.max_5x_patches)
                in_b5 = (ids_5x_global_raw >= 0) & (ids_5x_global_raw < x_5x.shape[0])
                ids_5x_global = ids_5x_global_raw[in_b5].clone()

                if ids_5x_global.numel() > 0:
                    feat_5x = self.fc_feat(x_5x[ids_5x_global].float().to(device))
                    parent_gates_5x = self._aggregate_probs_to_parents(
                        parent_local_to_global=ids_5x_global,
                        child_parent_global=parent_5x_global,
                        child_probs=selected_10x_probs_for_5x,
                        default=0.5
                    )
                    feat_5x_gated = feat_5x * parent_gates_5x.unsqueeze(-1)

                    text_proj_5x = self._project_text(self._get_raw_for_scale('5x'))
                    intent_5x, logits_5x_raw, _ = self._make_posterior_weighted_intent(
                        text_proj_5x, feat_5x_gated.mean(dim=0, keepdim=True))
                    if self.policy_intent_dropout is not None and self.training:
                        intent_5x_policy = self.policy_intent_dropout(intent_5x)
                    else:
                        intent_5x_policy = intent_5x

                    M_5x, A_5x_for_proto_temp = self.attention_5x(feat_5x_gated, text_intent=intent_5x_policy)
                    M_5x_repr = M_5x
                    feat_5x_for_proto = feat_5x     # [N_5x, 1024] for proto_pool_5x
                    A_5x_for_proto = A_5x_for_proto_temp  # [1, N_5x] for proto_pool_5x

                    if self._raw_templates_5x is not None:
                        logits_5x = self._aggregate_templates(self._raw_templates_5x, M_5x, '5x')
                    else:
                        logits_5x = logits_5x_raw

                    aux_loss_5x = F.cross_entropy(self.aux_head_5x(M_5x), label)

        self.last_gate_5x = gate_5x.detach().item() if gate_5x.numel() == 1 else float(gate_5x)

        # 层级式融合（tensor gates 支持梯度）
        if self.use_uncertainty_hier:
            w20 = torch.tensor(1.0, device=device)
            w10 = gate_10x
            w5 = gate_5x
            w_total = w20 + w10 + w5 + eps
            logits_hier = (w20 * logits_20x + w10 * logits_10x + w5 * logits_5x) / w_total
            route_cost = self.route_cost_lambda * (w10 + self.route_cost_5x_weight * w5)
            self.last_fusion_weights = [(w20 / w_total).detach().item(), 
                                        (w10 / w_total).detach().item(), 
                                        (w5 / w_total).detach().item()]
        else:
            if self.use_dynamic_fusion:
                fusion_input = torch.cat([M_20x, M_10x_repr, M_5x_repr], dim=-1)
                fusion_w = F.softmax(self.fusion_net(fusion_input), dim=-1)
                logits_hier = (fusion_w[:, 0:1] * logits_20x
                             + fusion_w[:, 1:2] * logits_10x
                             + fusion_w[:, 2:3] * logits_5x)
                self.last_fusion_weights = fusion_w.detach().cpu().squeeze(0).tolist()
            else:
                # 不确定性驱动自适应融合：20x ≥ 60%
                alpha = u20.detach().clamp(0.0, 0.4)
                beta = u10.detach().clamp(0.0, 0.4)
                w20 = 1.0 - alpha
                w10 = alpha * (1.0 - beta)
                w5 = alpha * beta
                w_total = w20 + w10 + w5 + eps
                logits_hier = (w20 * logits_20x + w10 * logits_10x + w5 * logits_5x) / w_total
                self.last_fusion_weights = [(w20 / w_total).detach().item(),
                                            (w10 / w_total).detach().item(),
                                            (w5 / w_total).detach().item()]
            route_cost = torch.tensor(0.0, device=device)

        logits = logits_hier

        proto_forward_reached = 1
        proto_branch_entered = 0
        proto_active = 0
        tppr_error = 0
        tppr_error_msg = ""
        proto_text_loss = torch.tensor(0.0, device=device)
        proto_consistency_loss = torch.tensor(0.0, device=device)
        proto_diversity_loss = torch.tensor(0.0, device=device)
        proto_text_term = torch.tensor(0.0, device=device)
        proto_consistency_term = torch.tensor(0.0, device=device)
        proto_diversity_term = torch.tensor(0.0, device=device)
        proto_stage_w20 = 1.0
        proto_stage_w10 = 0.0
        proto_stage_w5 = 0.0
        proto_counts_20x = 0
        proto_counts_10x = 0
        proto_counts_5x = 0
        d20_10 = 0.0
        d20_5 = 0.0
        # TPPR-v2-lite default values (outside TPPR branch)
        proto_logits_20x = torch.zeros(1, self.num_classes, device=device)
        proto_logits_10x = torch.zeros(1, self.num_classes, device=device)
        proto_logits_5x = torch.zeros(1, self.num_classes, device=device)
        proto_logits_fused = torch.zeros(1, self.num_classes, device=device)
        proto_residual_strength = torch.tensor(0.0, device=device)
        proto_hard_gate = torch.tensor(0.0, device=device)
        proto_logit_delta = torch.tensor(0.0, device=device)
        tppr_hard_weight = torch.tensor(1.0, device=device)
        final_logits_before_proto = logits.detach().cpu().squeeze(0).tolist()
        final_logits_after_proto = logits.detach().cpu().squeeze(0).tolist()
        hmil_info_all = {}
        evimil_debug_scores = {'20x': None, '10x': None, '5x': None}
        evimil_gate_active = 0
        evimil_quadrant_computed = 0
        evimil_error_msg = ""
        evimil_morph_result = None  # Always initialize for debug info
        evimil_bank20_available = 0
        evimil_bank10_available = 0
        evimil_bank5_available = 0
        evimil_proto20_available = 0
        evimil_proto10_available = 0
        evimil_proto5_available = 0
        evimil_sparse_debug = None
        # EviMIL sparse aggregation debug fields
        evimil_sparse_aggregation_used = 0
        evimil_sparse_num_scales_used = 0
        evimil_sparse_logits_norm = 0.0
        evimil_dense_logits_norm = 0.0
        evimil_final_delta_norm = 0.0
        evimil_sparse_prob_luad = 0.0
        evimil_sparse_prob_lusc = 0.0
        evimil_sparse_agg_error_msg = ""
        # EviMIL sparse gate debug fields (default init)
        evimil_alpha_eff = 0.0
        evimil_sparse_dense_ratio = 0.0
        evimil_ratio_gate = 0.0
        evimil_delta_gate = 0.0
        evimil_unc_gate = 0.0
        evimil_proto_missing_gate_applied = 0

        # Determine if we need to run proto branch for EviMIL
        need_proto_for_evimil = (
            self.use_evimil_debug
            or self.use_evimil_sparse_debug
            or self.use_evimil_sparse_aggregation
            or self.evimil_enable_eval_sparse_aggregation
        )

        run_proto_branch = self.use_proto_routing and (
            self.training
            or self.use_tppr_v2
            or need_proto_for_evimil
        )

        # TPPR-v2: run during both train and eval to influence final predictions
        if run_proto_branch:
            proto_branch_entered = 1

            # ── 预初始化所有变量，避免 except 块 / 非 proto routing 路径下的 UnboundLocalError ──
            proto_20x = None; proto_10x = None; proto_5x = None
            proto_counts_20x = 0; proto_counts_10x = 0; proto_counts_5x = 0
            d20_10 = 0.0; d20_5 = 0.0
            proto_text_loss = torch.tensor(0.0, device=device)
            proto_consistency_loss = torch.tensor(0.0, device=device)
            proto_diversity_loss = torch.tensor(0.0, device=device)
            proto_text_term = torch.tensor(0.0, device=device)
            proto_consistency_term = torch.tensor(0.0, device=device)
            proto_diversity_term = torch.tensor(0.0, device=device)
            proto_stage_w20 = 1.0; proto_stage_w10 = 0.0; proto_stage_w5 = 0.0
            proto_logits_20x = torch.zeros(1, self.num_classes, device=device)
            proto_logits_10x = torch.zeros(1, self.num_classes, device=device)
            proto_logits_5x  = torch.zeros(1, self.num_classes, device=device)
            proto_logits_fused = torch.zeros(1, self.num_classes, device=device)
            proto_residual_strength = torch.tensor(0.0, device=device)
            proto_hard_gate = torch.tensor(0.0, device=device)
            proto_logit_delta = torch.tensor(0.0, device=device)
            tppr_hard_weight = torch.tensor(1.0, device=device)
            hmil_info_all = {}
            evimil_morph_result = None  # Always initialize for debug info
            # print(f"DEBUG_logits_BEFORE_CPU logits.shape={logits.shape} device={logits.device}", flush=True)  # perf: disabled
            final_logits_before_proto = logits.detach().cpu().squeeze(0).tolist()
            # print(f"DEBUG logits.cpu OK", flush=True)  # perf: disabled
            final_logits_after_proto = logits.detach().cpu().squeeze(0).tolist()
            # EviMIL quadrant: 预初始化（proto 构建成功后覆盖，异常时保留默认值）
            evimil_debug_scores = {'20x': None, '10x': None, '5x': None}
            evimil_gate_active = 0
            evimil_quadrant_computed = 0
            evimil_error_msg = ""
            evimil_bank20_available = 0
            evimil_bank10_available = 0
            evimil_bank5_available = 0
            evimil_proto20_available = 0
            evimil_proto10_available = 0
            evimil_proto5_available = 0
            evimil_sparse_debug = None

            # text_raw_* 定义在 try 外，使 except 块也能安全引用
            text_raw_20x = self._get_scale_semantic_text_bank('20x') if self._semantic_proto_20x is not None else None
            text_raw_10x = self._get_scale_semantic_text_bank('10x') if self._semantic_proto_10x is not None else None
            text_raw_5x  = self._get_scale_semantic_text_bank('5x')  if self._semantic_proto_5x  is not None else None

            try:
                # ── Shape Guards ────────────────────────────────────────────
                if text_raw_20x is not None and text_raw_20x.dim() != 2:
                    raise TypeError(f"text_raw_20x: dim={text_raw_20x.dim()}, expected 2")
                if feat_20x.dim() != 2 or feat_20x.shape[-1] != self.L:
                    raise TypeError(f"feat_20x: shape={tuple(feat_20x.shape)}, expected [..., {self.L}]")
                if A_20x.dim() != 2 or A_20x.shape[0] != 1 or A_20x.shape[1] != feat_20x.shape[0]:
                    raise TypeError(f"A_20x: shape={tuple(A_20x.shape)}, expected [1, {feat_20x.shape[0]}]")

                # ── Step 1: 构建 prototypes ────────────────────────────────
                proto_20x, assign_20x, weight_20x = self.proto_pool_20x(
                    feat_20x, A_20x, text_proto=text_raw_20x, topk_ratio=self.topk_ratio_10x)
                if proto_20x is None or not isinstance(proto_20x, torch.Tensor) or proto_20x.dim() != 2 or proto_20x.numel() == 0:
                    raise ValueError(f"proto_20x invalid: type={type(proto_20x)}")
                proto_counts_20x = proto_20x.shape[0]

                # ── Step 1b: 构建 10x prototypes（用 10x 自身特征，不用 feat_20x）──
                proto_10x = None; proto_counts_10x = 0
                if call_10x and feat_10x_for_proto is not None and A_10x_for_proto is not None \
                        and feat_10x_for_proto.shape[-1] == self.L:
                    proto_10x, _, _ = self.proto_pool_10x(
                        feat_10x_for_proto, A_10x_for_proto,
                        text_proto=text_raw_10x, topk_ratio=self.topk_ratio_5x)
                    if proto_10x is not None and isinstance(proto_10x, torch.Tensor) and proto_10x.numel() > 0:
                        proto_counts_10x = proto_10x.shape[0]
                    else:
                        proto_10x = None; proto_counts_10x = 0

                # ── Step 1c: 构建 5x prototypes（用 5x 自身特征，不用 feat_20x）──
                proto_5x = None; proto_counts_5x = 0
                if call_5x and feat_5x_for_proto is not None and A_5x_for_proto is not None \
                        and feat_5x_for_proto.shape[-1] == self.L:
                    proto_5x, _, _ = self.proto_pool_5x(
                        feat_5x_for_proto, A_5x_for_proto,
                        text_proto=text_raw_5x, topk_ratio=self.topk_ratio_5x)
                    if proto_5x is not None and isinstance(proto_5x, torch.Tensor) and proto_5x.numel() > 0:
                        proto_counts_5x = proto_5x.shape[0]
                    else:
                        proto_5x = None; proto_counts_5x = 0

                # ── Step 2: EviMIL quadrant evidence scoring（紧跟 proto 构建，不依赖 proto_matcher / tppr_losses）──
                # 诊断：检查 bank 和 proto 是否可用
                evimil_bank20_available = 1 if self._get_scale_semantic_group_bank('20x') is not None else 0
                evimil_bank10_available = 1 if self._get_scale_semantic_group_bank('10x') is not None else 0
                evimil_bank5_available = 1 if self._get_scale_semantic_group_bank('5x') is not None else 0
                evimil_proto20_available = 1 if proto_20x is not None and proto_20x.numel() > 0 else 0
                evimil_proto10_available = 1 if proto_10x is not None and proto_10x.numel() > 0 else 0
                evimil_proto5_available = 1 if proto_5x is not None and proto_5x.numel() > 0 else 0
                evimil_error_msg_parts = []

                # ──[EviMIL gate]────────────────────────────────────────────────
                # 每个子模块可由各自开关独立启用，不再依赖单一 use_evimil_debug 总闸门。
                evimil_gate_active = (
                    bool(getattr(self, 'use_evimil_debug', False))
                    or bool(getattr(self, 'use_evimil_sparse_debug', False))
                    or bool(getattr(self, 'use_evimil_sparse_aggregation', False))
                    or bool(getattr(self, 'evimil_enable_eval_sparse_aggregation', False))
                )

                if evimil_gate_active:
                    with torch.no_grad():  # perf: prevent autograd graph accumulation in EviMIL debug-only computations
                        for _sc, _bk in [('20x', '20x'), ('10x', '10x'), ('5x', '5x')]:
                            _bank = self._get_scale_semantic_group_bank(_bk)
                            _proto = locals().get(f'proto_{_bk}')
                            if _bank is None:
                                evimil_error_msg_parts.append(f"bank{_sc}=None")
                            if _proto is None or _proto.numel() == 0:
                                evimil_error_msg_parts.append(f"proto{_sc}=None")
                            if _proto is not None and _proto.numel() > 0 and _bank is not None:
                                try:
                                    evimil_debug_scores[_bk] = self._evimil_quadrant_scores(
                                        _proto, _bank, scale=_bk,
                                        evidence_threshold=self.evimil_evidence_threshold,
                                        ambiguity_threshold=self.evimil_ambiguity_threshold)
                                except Exception as e:
                                    evimil_error_msg_parts.append(f"quadrant_{_sc}_error:{str(e)[:50]}")
                    evimil_quadrant_computed = 1
                    if evimil_error_msg_parts:
                        evimil_error_msg = "; ".join(evimil_error_msg_parts)
                    else:
                        evimil_error_msg = ""

                    # ──[EviMIL sparse selection debug / eval-sparse]─────────────────────
                    # Enable when use_evimil_sparse_debug OR evimil_enable_eval_sparse_aggregation
                    if self.use_evimil_sparse_debug or self.evimil_enable_eval_sparse_aggregation:
                        evimil_sparse = self._compute_evimil_sparse_mask(evimil_debug_scores)

                        # ──[EviMIL morphology-aware evidence typing v1]────────────
                        if self.use_evimil_morphology_typing:
                            # Collect HMIL scores for conflict detection
                            hmil_scores = {}
                            for scale in ['20x', '10x', '5x']:
                                hmil_scores[f'hmil_pos_score_{scale}'] = hmil_info_all.get(scale, {}).get('hmil_pos_score', 0.0)
                                hmil_scores[f'hmil_neg_score_{scale}'] = hmil_info_all.get(scale, {}).get('hmil_neg_score', 0.0)
                            evimil_morph_result = self._retype_evimil_evidence_morph_v1(
                                evimil_debug_scores, hmil_scores=hmil_scores)
                            # Re-compute sparse mask with retyped region types
                            evimil_sparse = self._compute_evimil_sparse_mask(
                                evimil_debug_scores, morph_result=evimil_morph_result)

                        evimil_sparse_debug = evimil_sparse
                    else:
                        evimil_sparse_debug = None

                # ── Step 3: proto_matcher（仅在 proto 维度正确时调用）────────────────
                # shape guard：proto 必须为 [K, 1024]
                _match_error = None
                if proto_20x.shape[-1] != self.L:
                    _match_error = f"proto_20x last_dim={proto_20x.shape[-1]} != L={self.L}"
                if proto_10x is not None and proto_10x.shape[-1] != self.L:
                    _match_error = f"proto_10x last_dim={proto_10x.shape[-1]} != L={self.L}"
                if proto_5x is not None and proto_5x.shape[-1] != self.L:
                    _match_error = f"proto_5x last_dim={proto_5x.shape[-1]} != L={self.L}"

                if _match_error is None:
                    if proto_10x is not None and proto_10x.numel() > 0 and proto_counts_10x > 0:
                        match_out_10 = self.proto_matcher(
                            proto_20x=proto_20x, proto_10x=proto_10x,
                            text_raw_20x=text_raw_20x, text_raw_10x=text_raw_10x)
                        d20_10 = float(match_out_10.get('disagreement_20_10', 0.0))

                    if proto_5x is not None and proto_5x.numel() > 0 and proto_counts_5x > 0:
                        match_out_5 = self.proto_matcher(
                            proto_20x=proto_20x, proto_5x=proto_5x,
                            text_raw_20x=text_raw_20x, text_raw_5x=text_raw_5x)
                        d20_5 = float(match_out_5.get('disagreement_20_5', 0.0))
                else:
                    # proto 维度错误，跳过 proto_matcher
                    d20_10 = 0.0; d20_5 = 0.0

                # ── Step 4: proto_router ───────────────────────────────────
                u20_scalar = u20.detach().item() if isinstance(u20, torch.Tensor) else float(u20)
                proto_gate_10x, proto_gate_5x, route_info = self.proto_router(
                    u20=torch.tensor(u20_scalar, device=device),
                    d20_10=torch.tensor(d20_10, device=device),
                    u20_10=u20_10 if isinstance(u20_10, torch.Tensor) else None,
                    d20_5=torch.tensor(d20_5, device=device))
                gate_10x_val = proto_gate_10x.detach().item() if isinstance(proto_gate_10x, torch.Tensor) else float(proto_gate_10x)
                gate_5x_val  = proto_gate_5x.detach().item()  if isinstance(proto_gate_5x,  torch.Tensor) else float(proto_gate_5x)
                proto_stage_w20 = 1.0
                proto_stage_w10 = float(route_info.get('stage_w10', gate_10x_val))
                proto_stage_w5  = float(route_info.get('stage_w5',  gate_5x_val))

                # ── Step 5: TPPR losses — 仅在 use_tppr_hmil 或 lambda > 0 时计算 ─────
                _tppr_active = self.use_tppr_hmil or self.proto_text_lambda > 0 \
                               or self.proto_consistency_lambda > 0 or self.proto_diversity_lambda > 0
                if _tppr_active:
                    # HMIL path
                    if self.use_tppr_hmil:
                        hmil_losses = []
                        hmil_info_all = {}
                        for _sc, _bank_k in [('20x', '20x'), ('10x', '10x'), ('5x', '5x')]:
                            _proto = locals().get(f'proto_{_sc}')
                            _bank   = self._get_scale_semantic_group_bank(_bank_k)
                            if _proto is not None and _proto.numel() > 0 and _bank is not None:
                                loss_s, info_s = self._tppr_hmil_text_loss(
                                    _proto, _bank, label, scale=_sc,
                                    tau=self.tppr_hmil_tau,
                                    margin=self.tppr_hmil_margin,
                                    topk=self.tppr_hmil_topk)
                                hmil_losses.append(loss_s)
                                hmil_info_all[_sc] = info_s
                            else:
                                hmil_info_all[_sc] = {}
                        proto_text_loss = torch.stack(hmil_losses).mean() if hmil_losses else torch.tensor(0.0, device=device)
                    else:
                        # Old TPPR: only compute if lambda > 0
                        l_pt_20 = torch.tensor(0.0, device=device)
                        l_pt_10 = torch.tensor(0.0, device=device)
                        l_pt_5  = torch.tensor(0.0, device=device)
                        if self.proto_text_lambda > 0:
                            if proto_20x is not None and proto_20x.numel() > 0 and text_raw_20x is not None:
                                l_pt_20 = self.tppr_losses.proto_text_loss(proto_20x, text_raw_20x, label)
                            if proto_10x is not None and proto_10x.numel() > 0 and text_raw_10x is not None and proto_counts_10x > 0:
                                l_pt_10 = self.tppr_losses.proto_text_loss(proto_10x, text_raw_10x, label)
                            if proto_5x  is not None and proto_5x.numel()  > 0 and text_raw_5x  is not None and proto_counts_5x  > 0:
                                l_pt_5  = self.tppr_losses.proto_text_loss(proto_5x,  text_raw_5x,  label)
                        proto_text_loss = l_pt_20 + l_pt_10 + l_pt_5

                    call_10x_bool = bool(call_10x)
                    call_5x_bool  = bool(call_5x)
                    l_pc_10 = self.tppr_losses.proto_consistency_loss(proto_20x, proto_10x, parent_called=call_10x_bool) \
                               if proto_10x is not None and proto_10x.numel() > 0 and proto_counts_10x > 0 \
                               else torch.tensor(0.0, device=device)
                    l_pc_5  = self.tppr_losses.proto_consistency_loss(proto_20x, proto_5x,  parent_called=call_5x_bool) \
                               if proto_5x  is not None and proto_5x.numel()  > 0 and proto_counts_5x  > 0 \
                               else torch.tensor(0.0, device=device)
                    proto_consistency_loss = l_pc_10 + l_pc_5

                    l_pd_20 = self.tppr_losses.proto_diversity_loss(proto_20x) if proto_20x is not None and proto_20x.numel() > 0 else torch.tensor(0.0, device=device)
                    l_pd_10 = self.tppr_losses.proto_diversity_loss(proto_10x) if proto_10x is not None and proto_10x.numel() > 0 and proto_counts_10x > 0 else torch.tensor(0.0, device=device)
                    l_pd_5  = self.tppr_losses.proto_diversity_loss(proto_5x)  if proto_5x  is not None and proto_5x.numel()  > 0 and proto_counts_5x  > 0 else torch.tensor(0.0, device=device)
                    proto_diversity_loss = l_pd_20 + l_pd_10 + l_pd_5

                    proto_text_term        = self.proto_text_lambda        * proto_text_loss
                    proto_consistency_term = self.proto_consistency_lambda * proto_consistency_loss
                    proto_diversity_term  = self.proto_diversity_lambda  * proto_diversity_loss

                    if self.use_tppr_hmil:
                        u20_for_hw = u20.detach() if isinstance(u20, torch.Tensor) else torch.tensor(float(u20), device=device)
                        hard_raw = (u20_for_hw - self.tppr_hmil_uncertainty_threshold) / max(self.tppr_hmil_uncertainty_width, 1e-6)
                        tppr_hard_weight = torch.clamp(hard_raw, min=0.0, max=1.0)
                    elif self.use_tppr_v2:
                        tppr_hard_weight = torch.clamp((proto_gate_10x.detach() + proto_gate_5x.detach()) / 2.0,
                                                        min=self.tppr_hard_min_weight, max=1.0)
                    else:
                        tppr_hard_weight = torch.tensor(1.0, device=device)
                else:
                    # TPPR losses 跳过：proto_text_term / consistency / diversity 保持预初始化的 0
                    proto_text_term        = torch.tensor(0.0, device=device)
                    proto_consistency_term = torch.tensor(0.0, device=device)
                    proto_diversity_term  = torch.tensor(0.0, device=device)
                    tppr_hard_weight = torch.tensor(1.0, device=device)

                # ── Step 6: TPPR-v2-lite residual logits ──────────────────────
                if self.use_tppr_v2:
                    class_text_20x = self._get_scale_class_text('20x')
                    class_text_10x = self._get_scale_class_text('10x')
                    class_text_5x  = self._get_scale_class_text('5x')
                    proto_logits_20x = self._prototype_text_logits(proto_20x, class_text_20x)
                    proto_logits_10x = self._prototype_text_logits(proto_10x, class_text_10x)
                    proto_logits_5x  = self._prototype_text_logits(proto_5x,  class_text_5x)
                    pw20 = torch.tensor(1.0, device=device)
                    pw10 = proto_gate_10x if isinstance(proto_gate_10x, torch.Tensor) else torch.tensor(float(proto_gate_10x), device=device)
                    pw5  = proto_gate_5x  if isinstance(proto_gate_5x,  torch.Tensor) else torch.tensor(float(proto_gate_5x),  device=device)
                    pw_total = pw20 + pw10 + pw5 + 1e-8
                    proto_logits_fused = (pw20 * proto_logits_20x + pw10 * proto_logits_10x + pw5 * proto_logits_5x) / pw_total
                    proto_hard_gate = torch.clamp((proto_gate_10x.detach() + proto_gate_5x.detach()) / 2.0, 0.0, 1.0)
                    proto_residual_strength = self.proto_residual_max * torch.sigmoid(self.proto_residual_alpha)
                    logits_before_v2 = logits
                    logits = logits + proto_residual_strength * proto_hard_gate * proto_logits_fused
                    proto_logit_delta = (logits - logits_before_v2).abs().mean()

                # ── Step 7: 记录 logits ────────────────────────────────────────
                final_logits_before_proto = logits.detach().cpu().squeeze(0).tolist()

                # ──[EviMIL sparse aggregation]────────────────────────────────────
                # Enable when use_evimil_sparse_aggregation=1 OR evimil_enable_eval_sparse_aggregation=1
                # This allows eval replay to compute sparse aggregation without TPPR-v2 residual logits
                evimil_sparse_aggregation_used = 0
                evimil_sparse_num_scales_used = 0
                evimil_sparse_logits_norm = 0.0
                evimil_dense_logits_norm = float(logits.norm().item())
                evimil_final_delta_norm = 0.0
                evimil_sparse_prob_luad = 0.0
                evimil_sparse_prob_lusc = 0.0
                evimil_sparse_agg_error_msg = ""
                self.last_evimil_sparse_logits = None
                dense_logits_for_blend = logits.detach()
                # --[EviMIL gate debug init]--
                evimil_alpha_eff = 0.0
                evimil_sparse_dense_ratio = 0.0
                evimil_ratio_gate = 0.0
                evimil_delta_gate = 0.0
                evimil_unc_gate = 0.0
                evimil_proto_missing_gate_applied = 0

                _sparse_agg_enabled = self.use_evimil_sparse_aggregation or self.evimil_enable_eval_sparse_aggregation
                if _sparse_agg_enabled and evimil_sparse_debug is not None:
                    try:
                        # 收集每个尺度的 sparse representation
                        sparse_reprs = []
                        scale_weights = []

                        for scale in ['20x', '10x', '5x']:
                            mask_info = evimil_sparse_debug.get(scale, {})
                            keep_mask = mask_info.get('keep_mask', [])
                            
                            # 获取对应尺度的 proto
                            _proto = locals().get(f'proto_{scale}')
                            if _proto is None or _proto.numel() == 0:
                                continue
                            
                            # 如果 keep_mask 为空但 proto 存在，使用前几个 proto 作为 fallback
                            if not keep_mask or len(keep_mask) == 0:
                                # 使用前 min_keep 个 proto 作为 fallback
                                _topk = min(self.evimil_sparse_min_keep, _proto.shape[0])
                                selected_proto = _proto[:_topk]
                            else:
                                # 应用 mask 选择 prototype
                                keep_indices = [i for i, m in enumerate(keep_mask) if m]
                                if not keep_indices:
                                    continue
                                selected_proto = _proto[keep_indices]  # [K_keep, 1024]
                            
                            if selected_proto.numel() == 0:
                                continue

                            # Mean pooling 得到 sparse representation
                            sparse_repr = selected_proto.mean(dim=0, keepdim=True)  # [1, 1024]
                            sparse_reprs.append(sparse_repr)

                            # 按保留数量加权
                            scale_weights.append(selected_proto.shape[0])

                        if sparse_reprs:
                            # 加权平均多个尺度的 sparse repr
                            weights_tensor = torch.tensor(scale_weights, dtype=torch.float32, device=device)
                            weights_tensor = weights_tensor / weights_tensor.sum()

                            # Stack and weighted sum
                            sparse_stacked = torch.cat(sparse_reprs, dim=0)  # [num_scales, 1024]
                            sparse_repr_final = (sparse_stacked * weights_tensor.view(-1, 1)).sum(dim=0, keepdim=True)  # [1, 1024]

                            # 用 classifier 得到 sparse logits
                            evimil_sparse_logits = self.classifier(sparse_repr_final)  # [1, 2]

                            # 安全检查
                            if torch.isnan(evimil_sparse_logits).any() or torch.isinf(evimil_sparse_logits).any():
                                raise ValueError("evimil_sparse_logits contains NaN/Inf")

                            # 记录 stats
                            evimil_sparse_aggregation_used = 1
                            evimil_sparse_num_scales_used = len(sparse_reprs)
                            evimil_sparse_logits_norm = float(evimil_sparse_logits.norm().item())
                            evimil_sparse_prob_luad = float(torch.softmax(evimil_sparse_logits, dim=-1)[0, 0].item())
                            evimil_sparse_prob_lusc = float(torch.softmax(evimil_sparse_logits, dim=-1)[0, 1].item())
                            # 保存原始 sparse logits 供 replay 使用
                            self.last_evimil_sparse_logits = evimil_sparse_logits.detach().cpu()

                            # Blend: logits = (1-alpha_eff) * dense + alpha_eff * sparse
                            alpha = self.evimil_sparse_alpha
                            alpha_eff = alpha

                            # Compute norms for gate computations
                            _dense_norm = dense_logits_for_blend.norm()
                            _sparse_norm = evimil_sparse_logits.norm()
                            _sparse_dense_ratio = _sparse_norm / (_dense_norm + 1e-8)
                            evimil_sparse_dense_ratio = float(_sparse_dense_ratio.item())

                            # Version A: ratio cap gate
                            _ratio_gate = torch.tensor(1.0, device=device)
                            if getattr(self, 'evimil_use_ratio_cap', False):
                                tau = getattr(self, 'evimil_ratio_cap_tau', 8.0)
                                _ratio_gate = torch.clamp(tau / (_sparse_dense_ratio + 1e-8), max=1.0).detach()
                                alpha_eff = alpha_eff * _ratio_gate
                            evimil_ratio_gate = float(_ratio_gate.item())

                            # Version B: delta cap gate
                            _delta_gate = torch.tensor(1.0, device=device)
                            if getattr(self, 'evimil_use_delta_cap', False):
                                delta_cap_val = getattr(self, 'evimil_delta_cap', 0.08)
                                _sparse_delta = alpha * (evimil_sparse_logits - dense_logits_for_blend)
                                _delta_norm = _sparse_delta.norm()
                                _delta_gate = torch.clamp(delta_cap_val / (_delta_norm + 1e-8), max=1.0).detach()
                                alpha_eff = alpha_eff * _delta_gate
                            evimil_delta_gate = float(_delta_gate.item())

                            # Version C: proto5x missing gate
                            _proto_missing_gate_applied = 0
                            if getattr(self, 'evimil_use_proto_missing_gate', False):
                                if not evimil_proto5_available:
                                    scale = getattr(self, 'evimil_proto_missing_scale', 0.5)
                                    alpha_eff = alpha_eff * scale
                                    _proto_missing_gate_applied = 1
                            evimil_proto_missing_gate_applied = _proto_missing_gate_applied

                            # Version D: uncertainty gate (on dense logits)
                            _unc_gate = torch.tensor(1.0, device=device)
                            if getattr(self, 'evimil_use_uncertainty_gate', False):
                                _dense_probs = torch.softmax(dense_logits_for_blend, dim=-1)
                                _u_dense = -(_dense_probs * torch.log(_dense_probs + 1e-8)).sum(dim=-1) / torch.log(
                                    torch.tensor(self.num_classes, dtype=torch.float32, device=device))
                                _unc_gate = torch.clamp((_u_dense - 0.25) / (0.60 - 0.25), 0.0, 1.0).detach()
                                alpha_eff = alpha_eff * _unc_gate
                            evimil_unc_gate = float(_unc_gate.item())

                            # Store effective alpha as float
                            evimil_alpha_eff = float(alpha_eff.item()) if isinstance(alpha_eff, torch.Tensor) else float(alpha_eff)

                            logits = (1 - alpha_eff) * dense_logits_for_blend + alpha_eff * evimil_sparse_logits
                            evimil_final_delta_norm = float((logits - dense_logits_for_blend).norm().item())

                    except Exception as e:
                        evimil_sparse_agg_error_msg = str(e)[:80]
                        # Fallback 到 dense logits
                        logits = dense_logits_for_blend

                final_logits_after_proto  = logits.detach().cpu().squeeze(0).tolist()

                # ── 成功：proto_active=1 ───────────────────────────────────────
                proto_active = 1

            except Exception as e:
                # TPPR 出错：降级处理，保留已计算的 evimil_debug_scores
                import traceback
                proto_active = 0
                tppr_error = 1
                tb_list = traceback.format_exception(type(e), e, e.__traceback__)
                tb_str = ''.join(tb_list)
                _t20 = tuple(text_raw_20x.shape) if text_raw_20x is not None else 'N/A'
                _t10 = tuple(text_raw_10x.shape) if text_raw_10x is not None else 'N/A'
                _t5  = tuple(text_raw_5x.shape)  if text_raw_5x  is not None else 'N/A'
                tppr_error_msg = f"{str(e)[:60]} | t20={_t20} t10={_t10} t5={_t5} | {tb_str[-80:].strip()}"
                # evimil_debug_scores / evimil_quadrant_computed 已在 try 块前预初始化，保留默认值


        # ce_loss 已在上方 TPPR 分支中保持不变（TPPR 作为 regularization）
        ce_loss = self.loss_ce(logits, label)

        target_zoom = 0.3
        zoom_reg = (zoom_out_p_20x.mean() - target_zoom).abs()
        if zoom_out_p_10x.numel() > 0:
            zoom_reg = zoom_reg + (zoom_out_p_10x.mean() - target_zoom).abs()

        ent20 = -(A_20x * torch.log(A_20x + eps)).sum() / max(A_20x.numel(), 1)
        if A_10x is not None:
            ent10 = -(A_10x * torch.log(A_10x + eps)).sum() / max(A_10x.numel(), 1)
            attn_entropy = 0.5 * (ent20 + ent10)
        else:
            attn_entropy = ent20

        loss = ce_loss + self.zoom_lambda * zoom_reg + self.attn_entropy_lambda * attn_entropy

        # 路由代价正则：鼓励 20x 确定时直接输出，减少不必要的尺度调用
        if self.use_uncertainty_hier:
            loss = loss + route_cost

        # TPPR-MIL prototype losses（主 loss 构造完成后再累加）
        # tppr_hard_weight 已在上方 proto routing 块中根据 use_tppr_hmil/use_tppr_v2 计算
        if self.use_proto_routing and self.training:
            loss = loss + tppr_hard_weight * (
                proto_text_term + proto_consistency_term + proto_diversity_term
            )

        # ROI 局部对齐损失
        local_align_loss = torch.tensor(0.0, device=device)
        if self.local_align_lambda > 0:
            roi_feat_for_align = self.fc_feat(x_20x.float().to(device))
            local_align_loss = self._topk_local_text_align_loss(
                roi_feat_for_align, A_20x, text_proj_20x, label)
            loss = loss + self.local_align_lambda * local_align_loss

        # 层级辅助损失
        if self.use_uncertainty_hier and self.stage_aux_lambda > 0:
            total_aux = self.stage_aux_lambda * (aux_loss_20x + aux_loss_10x + aux_loss_5x)
            loss = loss + total_aux

        # Actor-Critic PG
        V_s = self.critic_net(M_20x.detach()).squeeze()
        pg_loss_val = 0.0
        critic_loss_val = 0.0
        policy_entropy = torch.tensor(0.0, device=device)
        if self.pg_lambda > 0 and self.training:
            with torch.no_grad():
                pred = torch.argmax(logits, dim=1)
                reward = torch.where(pred == label,
                                    torch.tensor(1.0, device=device),
                                    torch.tensor(-1.0, device=device)).squeeze()
                advantage = (reward - V_s).clamp(-self.clip_epsilon, self.clip_epsilon)
            critic_loss = F.mse_loss(V_s, reward)
            critic_loss_val = critic_loss.item()
            total_lp = (log_prob_20x + log_prob_10x) / max(zoom_out_p_20x.numel() + zoom_out_p_10x.numel(), 1)
            pg_loss = -(advantage * total_lp)
            pol20 = -(zoom_out_p_20x * torch.log(zoom_out_p_20x + eps)
                      + (1 - zoom_out_p_20x) * torch.log(1 - zoom_out_p_20x + eps)).mean()
            if zoom_out_p_10x.numel() > 0:
                pol10 = -(zoom_out_p_10x * torch.log(zoom_out_p_10x + eps)
                          + (1 - zoom_out_p_10x) * torch.log(1 - zoom_out_p_10x + eps)).mean()
                policy_entropy = 0.5 * (pol20 + pol10)
            else:
                policy_entropy = pol20
            loss = (loss + self.pg_lambda * pg_loss
                    + self.pg_lambda * critic_loss
                    - self.entropy_beta * policy_entropy)
            pg_loss_val = pg_loss.item()

        self.last_pg_loss = pg_loss_val
        self.last_critic_loss = critic_loss_val
        self.last_pg_baseline = V_s.item() if not V_s.dim() else V_s.mean().item()
        self.last_zoom_p_20x = zoom_out_p_20x.mean().item()
        self.last_zoom_rate_20x = (zoom_out_p_20x > 0.5).float().mean().item()
        self.last_zoom_p_10x = zoom_out_p_10x.mean().item() if zoom_out_p_10x.numel() > 0 else 0.0
        self.last_zoom_rate_10x = (zoom_out_p_10x > 0.5).float().mean().item() if zoom_out_p_10x.numel() > 0 else 0.0
        self.last_sel_20x = ids_10x_global.numel()
        self.last_sel_5x = ids_5x_global.numel()

        Y_prob = F.softmax(logits, dim=1)
        Y_hat = torch.argmax(logits, dim=1)

        # Debug info
        attn_entropy_term = self.attn_entropy_lambda * attn_entropy
        policy_entropy_term = (-self.entropy_beta * policy_entropy
                               if self.pg_lambda > 0 and self.training else torch.tensor(0.0))
        pg_term = self.pg_lambda * pg_loss_val
        critic_term = self.pg_lambda * critic_loss_val if self.pg_lambda > 0 else 0.0

        zoom_ent_20 = -(zoom_out_p_20x * torch.log(zoom_out_p_20x + eps)
                        + (1 - zoom_out_p_20x) * torch.log(1 - zoom_out_p_20x + eps)).mean().item()
        zoom_ent_10 = 0.0
        if zoom_out_p_10x.numel() > 0:
            zoom_ent_10 = -(zoom_out_p_10x * torch.log(zoom_out_p_10x + eps)
                            + (1 - zoom_out_p_10x) * torch.log(1 - zoom_out_p_10x + eps)).mean().item()

        ent10_val = ent10.item() if A_10x is not None and hasattr(ent10, 'item') else 0.0

        self.last_debug_info = {
            'model_type': 'HighRes_CoT',
            'hierarchical': self.use_uncertainty_hier,
            'batch_label': label.item() if label.numel() == 1 else label.cpu().tolist(),
            'pred_class': Y_hat.item() if Y_hat.numel() == 1 else Y_hat.cpu().tolist(),
            'logits': logits.detach().cpu(),
            'probs': Y_prob.detach().cpu(),

            # Loss decomposition
            'ce_loss': ce_loss.item(),
            'zoom_reg': zoom_reg.item() if hasattr(zoom_reg, 'item') else zoom_reg,
            'attn_entropy': attn_entropy.item() if hasattr(attn_entropy, 'item') else attn_entropy,
            'pg_loss': pg_loss_val,
            'critic_loss': critic_loss_val,
            'policy_entropy': policy_entropy.item() if hasattr(policy_entropy, 'item') else policy_entropy,
            'total_loss': loss.item(),
            'attn_entropy_term': attn_entropy_term,
            'policy_entropy_term': policy_entropy_term,
            'pg_term': pg_term,
            'critic_term': critic_term,

            # New hierarchical fields
            'u20': u20.detach().item() if isinstance(u20, torch.Tensor) else float(u20),
            'u10': u10.detach().item() if isinstance(u10, torch.Tensor) else float(u10),
            'u20_10': u20_10.detach().item() if isinstance(u20_10, torch.Tensor) else float(u20_10),
            'gate_10x': gate_10x.detach().item() if isinstance(gate_10x, torch.Tensor) else float(gate_10x),
            'gate_5x': gate_5x.detach().item() if isinstance(gate_5x, torch.Tensor) else float(gate_5x),
            'call_10x': call_10x,
            'call_5x': call_5x,
            'local_align_loss': local_align_loss.detach().item() if isinstance(local_align_loss, torch.Tensor) else float(local_align_loss),
            'route_cost': route_cost.detach().item() if isinstance(route_cost, torch.Tensor) else float(route_cost),
            'aux_loss_20x': aux_loss_20x.detach().item() if isinstance(aux_loss_20x, torch.Tensor) else float(aux_loss_20x),
            'aux_loss_10x': aux_loss_10x.detach().item() if isinstance(aux_loss_10x, torch.Tensor) else float(aux_loss_10x),
            'aux_loss_5x': aux_loss_5x.detach().item() if isinstance(aux_loss_5x, torch.Tensor) else float(aux_loss_5x),

            # Scale logits
            'logits_20x': logits_20x.detach().cpu(),
            'logits_10x': logits_10x.detach().cpu(),
            'logits_5x': logits_5x.detach().cpu(),
            'logits_20_10': logits_20_10.detach().cpu(),
            'logits_final': logits.detach().cpu(),

            # Representations
            'M_20x': M_20x.detach().cpu(),
            'M_10x': M_10x_repr.detach().cpu(),
            'M_5x': M_5x_repr.detach().cpu(),

            # Attention
            'A_20x': A_20x.detach().cpu(),
            'A_10x': A_10x.detach().cpu() if A_10x is not None else None,
            'attn_entropy_20x': ent20.item() if hasattr(ent20, 'item') else ent20,
            'attn_entropy_10x': ent10_val,
            'top1_attn_20x': A_20x.max().item() if A_20x.numel() > 0 else 0.0,
            'top1_attn_10x': A_10x.max().item() if A_10x is not None and A_10x.numel() > 0 else 0.0,

            # Zoom policy
            'zoom_out_p_20x': zoom_out_p_20x.detach().cpu(),
            'zoom_out_p_10x': zoom_out_p_10x.detach().cpu() if zoom_out_p_10x.numel() > 0 else torch.tensor([]),
            'zoom_entropy_20x': zoom_ent_20,
            'zoom_entropy_10x': zoom_ent_10,

            # Selection counts
            'n_input_20x': orig_num_20x,
            'n_selected_10x': ids_10x_global.numel(),
            'n_selected_5x': ids_5x_global.numel(),

            # Fusion
            'fusion_weights': self.last_fusion_weights,

            # Nan/Inf
            'has_nan_logits': torch.isnan(logits).any().item(),
            'has_inf_logits': torch.isinf(logits).any().item(),
            'has_nan_loss': torch.isnan(loss).any().item() if hasattr(loss, 'any') else False,
            'has_inf_loss': torch.isinf(loss).any().item() if hasattr(loss, 'any') else False,
            'has_nan_zoom': torch.isnan(zoom_out_p_20x).any().item(),
            'has_inf_zoom': torch.isinf(zoom_out_p_20x).any().item(),

            # Normalization
            'norm_stats': norm_stats,

            # ──[TPPR-MIL prototype routing fields]──
            # Config
            'use_proto_routing': int(getattr(self, 'use_proto_routing', 0)),
            'proto_forward_reached': int(proto_forward_reached),
            'proto_branch_entered': int(proto_branch_entered),
            'proto_active': int(proto_active),

            # TPPR-v2-lite config and metrics
            'use_tppr_v2': int(getattr(self, 'use_tppr_v2', 0)),
            'proto_residual_strength': float(proto_residual_strength.detach().item() if isinstance(proto_residual_strength, torch.Tensor) else proto_residual_strength),
            'proto_hard_gate': float(proto_hard_gate.detach().item() if isinstance(proto_hard_gate, torch.Tensor) else proto_hard_gate),
            'tppr_hard_weight': float(tppr_hard_weight.detach().item() if isinstance(tppr_hard_weight, torch.Tensor) else tppr_hard_weight),
            'proto_logit_delta_mean': float(proto_logit_delta.detach().item() if isinstance(proto_logit_delta, torch.Tensor) else proto_logit_delta),

            # Error tracking
            'tppr_error': int(tppr_error),
            'tppr_error_msg': tppr_error_msg,

            # Prototype counts
            'proto_counts_20x': int(proto_counts_20x),
            'proto_counts_10x': int(proto_counts_10x),
            'proto_counts_5x': int(proto_counts_5x),

            # Prototype disagreement
            'd20_10': float(d20_10),
            'd20_5': float(d20_5),

            # Proto routing weights
            'proto_stage_w20': float(proto_stage_w20),
            'proto_stage_w10': float(proto_stage_w10),
            'proto_stage_w5': float(proto_stage_w5),

            # Proto losses
            'proto_text_loss': float(proto_text_loss.detach().item() if isinstance(proto_text_loss, torch.Tensor) else proto_text_loss),
            'proto_consistency_loss': float(proto_consistency_loss.detach().item() if isinstance(proto_consistency_loss, torch.Tensor) else proto_consistency_loss),
            'proto_diversity_loss': float(proto_diversity_loss.detach().item() if isinstance(proto_diversity_loss, torch.Tensor) else proto_diversity_loss),
            'proto_text_term': float(proto_text_term.detach().item() if isinstance(proto_text_term, torch.Tensor) else proto_text_term),
            'proto_consistency_term': float(proto_consistency_term.detach().item() if isinstance(proto_consistency_term, torch.Tensor) else proto_consistency_term),
            'proto_diversity_term': float(proto_diversity_term.detach().item() if isinstance(proto_diversity_term, torch.Tensor) else proto_diversity_term),

            # TPPR-HMIL debug info
            'use_tppr_hmil': int(self.use_tppr_hmil),
            'tppr_hmil_tau': float(self.tppr_hmil_tau),
            'tppr_hmil_margin': float(self.tppr_hmil_margin),
            'tppr_hmil_topk': int(self.tppr_hmil_topk),
            'tppr_hmil_use_5x': int(self.tppr_hmil_use_5x),
            'tppr_hmil_uncertainty_threshold': float(self.tppr_hmil_uncertainty_threshold),
            'tppr_hmil_uncertainty_width': float(self.tppr_hmil_uncertainty_width),
            'tppr_hmil_group_dropout': float(self.tppr_hmil_group_dropout),

            # ──[EviMIL quadrant evidence scoring]──────────────────────────────
            'evimil_gate_active': int(evimil_gate_active),
            'evimil_debug_active': int(self.use_evimil_debug),
            'evimil_quadrant_computed': int(evimil_quadrant_computed),
            'evimil_error_msg': str(evimil_error_msg) if 'evimil_error_msg' in dir() and evimil_error_msg else "",
            'evimil_bank20_available': int(evimil_bank20_available),
            'evimil_bank10_available': int(evimil_bank10_available),
            'evimil_bank5_available': int(evimil_bank5_available),
            'evimil_proto20_available': int(evimil_proto20_available),
            'evimil_proto10_available': int(evimil_proto10_available),
            'evimil_proto5_available': int(evimil_proto5_available),

            # 20x quadrant stats
            'evimil_20x_num_luad_evidence': int(evimil_debug_scores.get('20x', {}).get('num_luad_evidence', 0) if evimil_debug_scores.get('20x') is not None else 0),
            'evimil_20x_num_lusc_evidence': int(evimil_debug_scores.get('20x', {}).get('num_lusc_evidence', 0) if evimil_debug_scores.get('20x') is not None else 0),
            'evimil_20x_num_irrelevant':    int(evimil_debug_scores.get('20x', {}).get('num_irrelevant', 0) if evimil_debug_scores.get('20x') is not None else 0),
            'evimil_20x_num_ambiguous':     int(evimil_debug_scores.get('20x', {}).get('num_ambiguous', 0) if evimil_debug_scores.get('20x') is not None else 0),
            'evimil_20x_top_groups':        ','.join(evimil_debug_scores.get('20x', {}).get('top_evidence_groups', []) if evimil_debug_scores.get('20x') is not None else []),
            'evimil_20x_mean_strength':     float(evimil_debug_scores['20x']['evidence_strength'].mean().item()) if evimil_debug_scores.get('20x') is not None else 0.0,
            'evimil_20x_mean_margin':       float(evimil_debug_scores['20x']['evidence_margin'].mean().item()) if evimil_debug_scores.get('20x') is not None else 0.0,

            # 10x quadrant stats
            'evimil_10x_num_luad_evidence': int(evimil_debug_scores.get('10x', {}).get('num_luad_evidence', 0) if evimil_debug_scores.get('10x') is not None else 0),
            'evimil_10x_num_lusc_evidence': int(evimil_debug_scores.get('10x', {}).get('num_lusc_evidence', 0) if evimil_debug_scores.get('10x') is not None else 0),
            'evimil_10x_num_irrelevant':    int(evimil_debug_scores.get('10x', {}).get('num_irrelevant', 0) if evimil_debug_scores.get('10x') is not None else 0),
            'evimil_10x_num_ambiguous':     int(evimil_debug_scores.get('10x', {}).get('num_ambiguous', 0) if evimil_debug_scores.get('10x') is not None else 0),
            'evimil_10x_top_groups':        ','.join(evimil_debug_scores.get('10x', {}).get('top_evidence_groups', []) if evimil_debug_scores.get('10x') is not None else []),
            'evimil_10x_mean_strength':     float(evimil_debug_scores['10x']['evidence_strength'].mean().item()) if evimil_debug_scores.get('10x') is not None else 0.0,
            'evimil_10x_mean_margin':       float(evimil_debug_scores['10x']['evidence_margin'].mean().item()) if evimil_debug_scores.get('10x') is not None else 0.0,

            # 5x quadrant stats
            'evimil_5x_num_luad_evidence': int(evimil_debug_scores.get('5x', {}).get('num_luad_evidence', 0) if evimil_debug_scores.get('5x') is not None else 0),
            'evimil_5x_num_lusc_evidence': int(evimil_debug_scores.get('5x', {}).get('num_lusc_evidence', 0) if evimil_debug_scores.get('5x') is not None else 0),
            'evimil_5x_num_irrelevant':    int(evimil_debug_scores.get('5x', {}).get('num_irrelevant', 0) if evimil_debug_scores.get('5x') is not None else 0),
            'evimil_5x_num_ambiguous':     int(evimil_debug_scores.get('5x', {}).get('num_ambiguous', 0) if evimil_debug_scores.get('5x') is not None else 0),
            'evimil_5x_top_groups':        ','.join(evimil_debug_scores.get('5x', {}).get('top_evidence_groups', []) if evimil_debug_scores.get('5x') is not None else []),
            'evimil_5x_mean_strength':     float(evimil_debug_scores['5x']['evidence_strength'].mean().item()) if evimil_debug_scores.get('5x') is not None else 0.0,
            'evimil_5x_mean_margin':       float(evimil_debug_scores['5x']['evidence_margin'].mean().item()) if evimil_debug_scores.get('5x') is not None else 0.0,

            # ──[EviMIL sparse selection debug]──────────────────────────────────
            'use_evimil_sparse_debug': int(self.use_evimil_sparse_debug),
            'evimil_sparse_keep_ambiguous': float(self.evimil_sparse_keep_ambiguous),
            'evimil_sparse_min_keep': int(self.evimil_sparse_min_keep),
            'evimil_sparse_topk_ratio': float(self.evimil_sparse_topk_ratio),

            # 20x sparse stats
            'evimil_20x_sparse_keep_count': int(evimil_sparse_debug.get('20x', {}).get('keep_count', 0) if evimil_sparse_debug else 0),
            'evimil_20x_sparse_drop_count': int(evimil_sparse_debug.get('20x', {}).get('drop_count', 0) if evimil_sparse_debug else 0),
            'evimil_20x_sparse_keep_ratio': float(evimil_sparse_debug.get('20x', {}).get('keep_ratio', 0.0) if evimil_sparse_debug else 0.0),
            'evimil_20x_sparse_kept_groups': str(evimil_sparse_debug.get('20x', {}).get('kept_groups', '') if evimil_sparse_debug else ''),

            # 10x sparse stats
            'evimil_10x_sparse_keep_count': int(evimil_sparse_debug.get('10x', {}).get('keep_count', 0) if evimil_sparse_debug else 0),
            'evimil_10x_sparse_drop_count': int(evimil_sparse_debug.get('10x', {}).get('drop_count', 0) if evimil_sparse_debug else 0),
            'evimil_10x_sparse_keep_ratio': float(evimil_sparse_debug.get('10x', {}).get('keep_ratio', 0.0) if evimil_sparse_debug else 0.0),
            'evimil_10x_sparse_kept_groups': str(evimil_sparse_debug.get('10x', {}).get('kept_groups', '') if evimil_sparse_debug else ''),

            # 5x sparse stats
            'evimil_5x_sparse_keep_count': int(evimil_sparse_debug.get('5x', {}).get('keep_count', 0) if evimil_sparse_debug else 0),
            'evimil_5x_sparse_drop_count': int(evimil_sparse_debug.get('5x', {}).get('drop_count', 0) if evimil_sparse_debug else 0),
            'evimil_5x_sparse_keep_ratio': float(evimil_sparse_debug.get('5x', {}).get('keep_ratio', 0.0) if evimil_sparse_debug else 0.0),
            'evimil_5x_sparse_kept_groups': str(evimil_sparse_debug.get('5x', {}).get('kept_groups', '') if evimil_sparse_debug else ''),

            # Total sparse stats
            'evimil_sparse_total_keep_count': int(evimil_sparse_debug.get('total', {}).get('keep_count', 0) if evimil_sparse_debug else 0),
            'evimil_sparse_total_drop_count': int(evimil_sparse_debug.get('total', {}).get('drop_count', 0) if evimil_sparse_debug else 0),
            'evimil_sparse_total_keep_ratio': float(evimil_sparse_debug.get('total', {}).get('keep_ratio', 0.0) if evimil_sparse_debug else 0.0),

            # ──[EviMIL sparse aggregation debug]──────────────────────────────────
            'use_evimil_sparse_aggregation': int(self.use_evimil_sparse_aggregation),
            'evimil_sparse_alpha': float(self.evimil_sparse_alpha),
            'evimil_sparse_aggregation_used': int(evimil_sparse_aggregation_used),
            'evimil_sparse_num_scales_used': int(evimil_sparse_num_scales_used),
            'evimil_sparse_logits_norm': float(evimil_sparse_logits_norm),
            'evimil_dense_logits_norm': float(evimil_dense_logits_norm),
            'evimil_final_delta_norm': float(evimil_final_delta_norm),
            'evimil_sparse_prob_luad': float(evimil_sparse_prob_luad),
            'evimil_sparse_prob_lusc': float(evimil_sparse_prob_lusc),
            'evimil_sparse_agg_error_msg': str(evimil_sparse_agg_error_msg),

            # ──[EviMIL sparse gate debug]──────────────────────────────────────
            'evimil_alpha_eff': float(evimil_alpha_eff),
            'evimil_sparse_dense_ratio': float(evimil_sparse_dense_ratio),
            'evimil_ratio_gate': float(evimil_ratio_gate),
            'evimil_delta_gate': float(evimil_delta_gate),
            'evimil_unc_gate': float(evimil_unc_gate),
            'evimil_proto_missing_gate_applied': int(evimil_proto_missing_gate_applied),

            # ──[EviMIL morphology-aware evidence typing v1 debug]────────────────
            'use_evimil_morphology_typing': int(self.use_evimil_morphology_typing),
            'evimil_morph_typing_used': int(evimil_morph_result.get('used', 0) if evimil_morph_result else 0),
            'evimil_morph_num_diagnostic_luad': int(evimil_morph_result.get('num_diagnostic_luad', 0) if evimil_morph_result else 0),
            'evimil_morph_num_diagnostic_lusc': int(evimil_morph_result.get('num_diagnostic_lusc', 0) if evimil_morph_result else 0),
            'evimil_morph_num_ambiguous': int(evimil_morph_result.get('num_ambiguous', 0) if evimil_morph_result else 0),
            'evimil_morph_num_context': int(evimil_morph_result.get('num_context', 0) if evimil_morph_result else 0),
            'evimil_morph_num_irrelevant': int(evimil_morph_result.get('num_irrelevant', 0) if evimil_morph_result else 0),
            'evimil_morph_num_retyped_from_luad': int(evimil_morph_result.get('num_retyped_from_luad_to_ambiguous', 0) if evimil_morph_result else 0),
            'evimil_morph_non_diag_hits': str(','.join(evimil_morph_result.get('non_diagnostic_group_hits', []) if evimil_morph_result else [])),
            'evimil_morph_conflict_hits': str(','.join(evimil_morph_result.get('conflict_hits', []) if evimil_morph_result else [])),
            'evimil_morph_keep_ambiguous': int(self.evimil_morph_keep_ambiguous),

            # Logits before/after TPPR
            'final_logits_before_proto': final_logits_before_proto,
            'final_logits_after_proto': final_logits_after_proto,

            # TPPR-v2 prototype logits (detached for logging)
            'proto_logits_20x': proto_logits_20x.detach().cpu().squeeze(0).tolist(),
            'proto_logits_10x': proto_logits_10x.detach().cpu().squeeze(0).tolist(),
            'proto_logits_5x': proto_logits_5x.detach().cpu().squeeze(0).tolist(),
            'proto_logits_fused': proto_logits_fused.detach().cpu().squeeze(0).tolist(),
        }

        # Add HMIL-specific debug fields
        if self.use_tppr_hmil:
            u20_hw = u20.detach() if isinstance(u20, torch.Tensor) else torch.tensor(float(u20), device=next(self.parameters()).device)
            self.last_debug_info.update({
                'tppr_hmil_hard_weight': float(tppr_hard_weight.detach().item() if isinstance(tppr_hard_weight, torch.Tensor) else float(tppr_hard_weight)),
                'tppr_hmil_uncertainty_for_weight': float(u20_hw.detach().item()),

                'hmil_text_loss': float(proto_text_loss.detach().item() if isinstance(proto_text_loss, torch.Tensor) else float(proto_text_loss)),
                'hmil_text_term': float(proto_text_term.detach().item() if isinstance(proto_text_term, torch.Tensor) else float(proto_text_term)),

                'hmil_loss_20x': float(hmil_info_all.get('20x', {}).get('hmil_loss_ce', 0.0)),
                'hmil_loss_10x': float(hmil_info_all.get('10x', {}).get('hmil_loss_ce', 0.0)),
                'hmil_loss_5x': float(hmil_info_all.get('5x', {}).get('hmil_loss_ce', 0.0)),

                'hmil_margin_20x': float(hmil_info_all.get('20x', {}).get('hmil_margin', 0.0)),
                'hmil_margin_10x': float(hmil_info_all.get('10x', {}).get('hmil_margin', 0.0)),
                'hmil_margin_5x': float(hmil_info_all.get('5x', {}).get('hmil_margin', 0.0)),

                'hmil_pos_score_20x': float(hmil_info_all.get('20x', {}).get('hmil_pos_score', 0.0)),
                'hmil_neg_score_20x': float(hmil_info_all.get('20x', {}).get('hmil_neg_score', 0.0)),
                'hmil_pos_score_10x': float(hmil_info_all.get('10x', {}).get('hmil_pos_score', 0.0)),
                'hmil_neg_score_10x': float(hmil_info_all.get('10x', {}).get('hmil_neg_score', 0.0)),
                'hmil_pos_score_5x': float(hmil_info_all.get('5x', {}).get('hmil_pos_score', 0.0)),
                'hmil_neg_score_5x': float(hmil_info_all.get('5x', {}).get('hmil_neg_score', 0.0)),

                'hmil_pred_class_20x': int(hmil_info_all.get('20x', {}).get('hmil_pred_class', 0)),
                'hmil_pred_class_10x': int(hmil_info_all.get('10x', {}).get('hmil_pred_class', 0)),
                'hmil_pred_class_5x': int(hmil_info_all.get('5x', {}).get('hmil_pred_class', 0)),

                'hmil_top_group_pos_20x': str(hmil_info_all.get('20x', {}).get('hmil_top_group_pos', 'NA')),
                'hmil_top_group_neg_20x': str(hmil_info_all.get('20x', {}).get('hmil_top_group_neg', 'NA')),
                'hmil_top_group_pos_10x': str(hmil_info_all.get('10x', {}).get('hmil_top_group_pos', 'NA')),
                'hmil_top_group_neg_10x': str(hmil_info_all.get('10x', {}).get('hmil_top_group_neg', 'NA')),
                'hmil_top_group_pos_5x': str(hmil_info_all.get('5x', {}).get('hmil_top_group_pos', 'NA')),
                'hmil_top_group_neg_5x': str(hmil_info_all.get('5x', {}).get('hmil_top_group_neg', 'NA')),

                # Group dropout stats
                'hmil_num_groups_luad_used': int(hmil_info_all.get('20x', {}).get('hmil_num_groups_luad_used', 0)),
                'hmil_num_groups_lusc_used': int(hmil_info_all.get('20x', {}).get('hmil_num_groups_lusc_used', 0)),
            })
        else:
            # Default values when not using HMIL
            self.last_debug_info.update({
                'tppr_hmil_hard_weight': 0.0,
                'hmil_text_loss': 0.0,
                'hmil_text_term': 0.0,
                'hmil_loss_20x': 0.0, 'hmil_loss_10x': 0.0, 'hmil_loss_5x': 0.0,
                'hmil_margin_20x': 0.0, 'hmil_margin_10x': 0.0, 'hmil_margin_5x': 0.0,
                'hmil_pos_score_20x': 0.0, 'hmil_neg_score_20x': 0.0,
                'hmil_pos_score_10x': 0.0, 'hmil_neg_score_10x': 0.0,
                'hmil_pos_score_5x': 0.0, 'hmil_neg_score_5x': 0.0,
                'hmil_pred_class_20x': 0, 'hmil_pred_class_10x': 0, 'hmil_pred_class_5x': 0,
                'hmil_top_group_pos_20x': 'NA', 'hmil_top_group_neg_20x': 'NA',
                'hmil_top_group_pos_10x': 'NA', 'hmil_top_group_neg_10x': 'NA',
                'hmil_top_group_pos_5x': 'NA', 'hmil_top_group_neg_5x': 'NA',
            })

        return logits, Y_prob, Y_hat, A_20x, loss


# ---------------------------------------------------------------------------
# TPPR-MIL = Text-guided Parent-aware Prototype Routing MIL
# 核心模块：ScalePrototypePool, ParentAwareProtoBuilder, TextAwareProtoMatcher, ProtoRouter
# ---------------------------------------------------------------------------

class ScalePrototypePool(nn.Module):
    """
    尺度原型池：把 patch-level 表征聚成少量语义原型。

    输入:
      - feat_patches: [N, L] patch 特征
      - attention: [1, N] attention weights
      - text_proto: [G, L] 文本语义原型（用于初始化/引导）
      - num_proto: int 原型数量

    输出:
      - proto: [K, L] 形成的原型
      - proto_assign: [N, K] 软分配权重
      - proto_weight: [K] 每个原型的权重（来自 attention）
    """
    def __init__(self, feat_dim=1024, num_proto=4, text_dim=512):
        super().__init__()
        self.num_proto = num_proto
        self.feat_dim = feat_dim
        self.text_dim = text_dim
        # 可学习的原型 queries
        self.proto_queries = nn.Parameter(torch.randn(num_proto, feat_dim) * 0.02)
        # 文本→视觉投影（512 → 1024）
        self.text_to_feat_proj = nn.Linear(text_dim, feat_dim) if text_dim != feat_dim else nn.Identity()
        # 原型文本融合（投影后的 text 与 feat 拼接后，再投影回 feat_dim）
        self.proto_text_fusion = nn.Linear(feat_dim * 2, feat_dim)
        # 软分配网络
        self.assign_net = nn.Sequential(
            nn.Linear(feat_dim * 2, feat_dim),
            nn.ReLU(),
            nn.Linear(feat_dim, 1)
        )

    def forward(self, feat_patches, attention, text_proto=None, topk_ratio=0.3):
        """
        Args:
          feat_patches: [N, L] patch 特征
          attention: [1, N] attention weights
          text_proto: [G, L] 可选的文本语义原型
          topk_ratio: 保留多少 top-patch 来形成原型

        Returns:
          proto: [K, L] 形成的原型
          proto_assign: [N, K] 软分配
          proto_weight: [K] 原型聚合权重
        """
        device = feat_patches.device
        N, L = feat_patches.shape

        # Guard: feat_patches must be [N, 1024]
        if feat_patches.dim() != 2 or feat_patches.shape[-1] != self.feat_dim:
            raise TypeError(f"ScalePrototypePool.feat_patches: shape={tuple(feat_patches.shape)}, expected [*, {self.feat_dim}]")

        # Guard: attention must be [1, N]
        if attention.dim() != 2 or attention.shape[0] != 1 or attention.shape[1] != N:
            raise TypeError(f"ScalePrototypePool.attention: shape={tuple(attention.shape)}, expected [1, {N}]")

        # Guard: text_proto must be [G, 512] if provided
        if text_proto is not None:
            if text_proto.dim() != 2:
                raise TypeError(f"ScalePrototypePool.text_proto: dim={text_proto.dim()}, expected 2 (shape={tuple(text_proto.shape)})")
            if text_proto.shape[-1] != self.text_dim:
                raise TypeError(f"ScalePrototypePool.text_proto: last_dim={text_proto.shape[-1]}, expected text_dim={self.text_dim} (shape={tuple(text_proto.shape)})")

        # Guard: self.text_to_feat_proj must have in_features = text_dim
        _proj_in = self.text_to_feat_proj.in_features
        if _proj_in != self.text_dim:
            raise TypeError(f"ScalePrototypePool.text_to_feat_proj.in_features={_proj_in} != text_dim={self.text_dim}")

        # 1. 取 attention top-k patches
        attn_flat = attention.squeeze(0)  # [N]
        k = max(1, int(N * topk_ratio))
        _, topk_idx = attn_flat.topk(min(k, N))

        roi_feat = feat_patches[topk_idx]  # [k, L]
        roi_attn = attn_flat[topk_idx]  # [k]

        # 2. 初始化原型 queries
        K = self.num_proto
        if K > roi_feat.shape[0]:
            # 如果 patches 少于 proto 数量，复制
            proto_init = roi_feat[:1].expand(K, -1)
        else:
            # 从 patches 中选择 K 个作为初始原型
            proto_init = roi_feat[:K]

        # 3. 文本引导原型 refinement（如果提供）
        if text_proto is not None and self.proto_text_fusion is not None:
            # 投影 text_proto (text_dim -> feat_dim)
            text_proto_proj = self.text_to_feat_proj(text_proto)  # [G, feat_dim]
            # 取最近的 text_proto 作为语义锚
            text_sim = torch.mm(F.normalize(roi_feat, dim=-1),
                                F.normalize(text_proto_proj, dim=-1).T)  # [k, G]
            best_text_idx = text_sim.argmax(dim=1)  # [k]
            text_anchors = text_proto_proj[best_text_idx]  # [k, feat_dim]
            # 融合视觉和文本
            fused = torch.cat([roi_feat, text_anchors], dim=-1)  # [k, 2*feat_dim]
            refined = self.proto_text_fusion(fused)  # [k, feat_dim]
            # 用 refinement 替换前 min(k, K) 个原型
            n_refine = min(k, K)
            proto_init[:n_refine] = refined[:n_refine]

        # 4. 迭代 refinement（轻量版，1 步）
        proto = proto_init.detach().clone()  # [K, L] 可梯度
        proto.requires_grad_(True)

        # 5. 软分配：计算每个 patch 对每个原型的分配权重
        # [N, K] = [N, L] @ [L, K]^T
        sim = torch.mm(F.normalize(feat_patches, dim=-1),
                       F.normalize(proto.detach(), dim=-1).T)  # [N, K]
        # temperature softmax
        assign = F.softmax(sim / 0.1, dim=1)  # [N, K]

        # 6. 聚合权重
        proto_weight = torch.zeros(K, device=device)
        for k_idx in range(K):
            proto_weight[k_idx] = (assign[:, k_idx] * attn_flat).sum()
        proto_weight = proto_weight / (proto_weight.sum() + 1e-8)

        # 7. 更新原型
        with torch.no_grad():
            # 计算加权原型
            assign_norm = assign / (assign.sum(dim=0, keepdim=True) + 1e-8)
            new_proto = torch.mm(assign_norm.T, feat_patches)  # [K, L]
            proto.copy_(new_proto)

        return proto, assign, proto_weight


class ParentAwareProtoBuilder(nn.Module):
    """
    Parent-aware 原型构建器。

    利用真实 parent-child map，在 20x 当前关注区域对应的父区域里，
    构建 10x / 5x support prototypes。

    输入:
      - selected_global_ids: 当前尺度选中的全局 patch ids
      - parent_map: 反向映射表 child_id -> parent_id
      - feat_parent: [N_parent, L] 父尺度特征
      - attention: [1, N_parent] 父尺度 attention
      - scale_tag: '10x' 或 '5x'

    输出:
      - parent_proto: [K_parent, L] 在父区域形成的原型
      - parent_assign: 软分配矩阵
      - parent_region_ids: 被使用的父区域 ids
    """
    def __init__(self, num_proto_10x=3, num_proto_5x=2, feat_dim=1024):
        super().__init__()
        self.num_proto_10x = num_proto_10x
        self.num_proto_5x = num_proto_5x

    def forward(self, selected_global_ids, parent_map, feat_parent, attention,
                num_proto, scale_tag='10x'):
        """
        Args:
          selected_global_ids: [M] 当前尺度选中的全局 ids
          parent_map: LongTensor, size = max_child_id + 1, parent_map[child_id] = parent_id
          feat_parent: [N_parent, L] 父尺度特征
          attention: [1, N_parent] attention weights
          num_proto: 每个父区域的原型数量
          scale_tag: '10x' 或 '5x'

        Returns:
          parent_proto: [K, L] 或 None
          parent_assign: [N_parent, K] 或 None
          parent_region_ids: 被使用的父区域 ids
        """
        device = feat_parent.device

        # 1. 找出选中的 child 对应的 parent regions
        if selected_global_ids.numel() == 0:
            return None, None, torch.tensor([], device=device, dtype=torch.long)

        # 限制 child id 在 parent_map 范围内
        max_idx = min(selected_global_ids.max().item(), parent_map.shape[0] - 1)
        valid_ids = selected_global_ids[selected_global_ids <= max_idx]
        if valid_ids.numel() == 0:
            return None, None, torch.tensor([], device=device, dtype=torch.long)

        parent_ids = parent_map[valid_ids]  # [M']
        valid_parent = parent_ids[parent_ids >= 0]  # 去掉 -1

        if valid_parent.numel() == 0:
            return None, None, torch.tensor([], device=device, dtype=torch.long)

        # 2. 在父区域上聚合成 K 个原型
        parent_region_ids = valid_parent.unique()  # [R] 使用的父区域数

        # 边界过滤：parent_region_ids 可能是全局 patch ID（> N_parent）
        # 需要截断到 [0, N_parent-1] 范围内
        N_parent = feat_parent.shape[0]
        parent_region_ids = parent_region_ids[
            (parent_region_ids >= 0) & (parent_region_ids < N_parent)
        ]

        if parent_region_ids.numel() == 0:
            return None, None, torch.tensor([], device=device, dtype=torch.long)

        # 为每个区域计算一个局部原型
        R = parent_region_ids.shape[0]
        attn_flat = attention.squeeze(0)  # [N_parent]

        # 构建 region mask
        proto_list = []
        assign_list = []
        weight_list = []

        for r_idx in range(R):
            region_id = parent_region_ids[r_idx]
            # 确保 region_id 是标量 Python int
            if isinstance(region_id, torch.Tensor):
                region_id_val = region_id.item() if region_id.numel() == 1 else int(region_id)
            else:
                region_id_val = int(region_id)
            mask = (torch.arange(N_parent, device=device) == region_id_val)

            if mask.sum() < 1:
                continue

            region_feat = feat_parent[mask]  # [Nr, L]
            region_attn = attn_flat[mask]  # [Nr]

            # 简单加权平均作为区域原型
            weights = F.softmax(region_attn, dim=0)
            region_proto = (region_feat * weights.unsqueeze(-1)).sum(dim=0, keepdim=True)  # [1, L]
            proto_list.append(region_proto)

            # 分配矩阵
            sim = torch.mm(F.normalize(region_feat, dim=-1),
                          F.normalize(region_proto, dim=-1).T).squeeze(-1)  # [Nr]
            assign = F.softmax(sim / 0.1, dim=0)  # [Nr]
            assign_list.append(assign)

            weight_list.append(region_attn.sum())

        if len(proto_list) == 0:
            return None, None, parent_region_ids

        # 合并所有区域原型
        parent_proto = torch.cat(proto_list, dim=0)  # [R, L]

        # 合并分配矩阵（填充到同一长度）
        max_Nr = max(a.shape[0] for a in assign_list) if assign_list else 0
        parent_assign = torch.zeros(feat_parent.shape[0], len(assign_list), device=device)
        for i, assign in enumerate(assign_list):
            if assign.shape[0] > 0:
                parent_assign[:assign.shape[0], i] = assign

        parent_weight = torch.tensor(weight_list, device=device)
        parent_weight = parent_weight / (parent_weight.sum() + 1e-8)

        return parent_proto, parent_assign, parent_region_ids


class TextAwareProtoMatcher(nn.Module):
    """
    文本感知的原型匹配器。

    进行 prototype-level cross-scale interaction，但不使用 OT。
    匹配分数 = alpha * visual_cosine + beta * text_semantic_cosine

    输入:
      - proto_20x: [K20, L] 20x 原型
      - proto_10x: [K10, L] 10x 原型
      - proto_5x: [K5, L] 5x 原型
      - text_raw_20x: [G20, 512] 20x 文本语义原型 (raw text)
      - text_raw_10x: [G10, 512] 10x 文本语义原型 (raw text)
      - text_raw_5x: [G5, 512] 5x 文本语义原型 (raw text)

    输出:
      - sim_20_10: [K20, K10] 20x-10x 相似度
      - sim_20_5: [K20, K5] 20x-5x 相似度
      - disagreement_20_10: 标量 20x-10x 不一致度
      - disagreement_20_5: 标量 20x-5x 不一致度
    """
    def __init__(self, alpha=0.6, beta=0.4, feat_dim=1024, text_dim=512):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(alpha))  # 可学习的 visual 权重
        self.beta = nn.Parameter(torch.tensor(beta))   # 可学习的 text 权重
        # 文本→视觉投影（512 → 1024）
        self.text_to_feat = nn.Linear(text_dim, feat_dim) if text_dim != feat_dim else nn.Identity()

    def forward(self, proto_20x, proto_10x=None, proto_5x=None,
                text_raw_20x=None, text_raw_10x=None, text_raw_5x=None):
        """
        Returns:
          sim_20_10: [K20, K10] 或 None
          sim_20_5: [K20, K5] 或 None
          disagreement_20_10: scalar
          disagreement_20_5: scalar
        """
        device = proto_20x.device
        results = {}

        # 归一化
        proto_20x_n = F.normalize(proto_20x, dim=-1) if proto_20x is not None else None

        # 投影 text prototypes (text_dim -> feat_dim)，text_raw_* = [G, 512] raw text
        t20_p = self.text_to_feat(text_raw_20x) if text_raw_20x is not None else None
        t10_p = self.text_to_feat(text_raw_10x) if text_raw_10x is not None else None
        t5_p  = self.text_to_feat(text_raw_5x)  if text_raw_5x  is not None else None

        # 20x-10x 匹配
        if proto_10x is not None and proto_10x.numel() > 0:
            proto_10x_n = F.normalize(proto_10x, dim=-1)
            # visual cosine
            sim_visual = torch.mm(proto_20x_n, proto_10x_n.T)  # [K20, K10]

            # text semantic cosine
            sim_text = None
            if t20_p is not None and t10_p is not None:
                t20_n = F.normalize(t20_p, dim=-1)
                t10_n = F.normalize(t10_p, dim=-1)
                # prototype 与本尺度 text prototype 的语义一致性
                p20_txt = torch.mm(proto_20x_n, t20_n.T).mean(dim=1, keepdim=True)  # [K20, 1]
                p10_txt = torch.mm(proto_10x_n, t10_n.T).mean(dim=1, keepdim=True)  # [K10, 1]
                # cross-scale text consistency
                sim_text = torch.mm(p20_txt, p10_txt.T)  # [K20, K10]

            if sim_text is not None:
                # 加权组合
                w_v = torch.sigmoid(self.alpha)
                w_t = torch.sigmoid(self.beta)
                sim_20_10 = w_v * sim_visual + w_t * sim_text
            else:
                sim_20_10 = sim_visual

            # disagreement = 1 - max similarity (越小越一致)
            max_sim_10 = sim_20_10.max(dim=1)[0]  # [K20] 每个 20x proto 与 10x 的最佳匹配
            disagreement_20_10 = (1 - max_sim_10).mean().item()
            results['sim_20_10'] = sim_20_10
            results['disagreement_20_10'] = disagreement_20_10
        else:
            sim_20_10 = None
            disagreement_20_10 = 0.0

        # 20x-5x 匹配
        if proto_5x is not None and proto_5x.numel() > 0:
            proto_5x_n = F.normalize(proto_5x, dim=-1)
            sim_visual = torch.mm(proto_20x_n, proto_5x_n.T)  # [K20, K5]

            sim_text = None
            if t20_p is not None and t5_p is not None:
                t20_n = F.normalize(t20_p, dim=-1)
                t5_n = F.normalize(t5_p, dim=-1)
                p20_txt = torch.mm(proto_20x_n, t20_n.T).mean(dim=1, keepdim=True)
                p5_txt = torch.mm(proto_5x_n, t5_n.T).mean(dim=1, keepdim=True)
                sim_text = torch.mm(p20_txt, p5_txt.T)

            if sim_text is not None:
                w_v = torch.sigmoid(self.alpha)
                w_t = torch.sigmoid(self.beta)
                sim_20_5 = w_v * sim_visual + w_t * sim_text
            else:
                sim_20_5 = sim_visual

            max_sim_5 = sim_20_5.max(dim=1)[0]
            disagreement_20_5 = (1 - max_sim_5).mean().item()
            results['sim_20_5'] = sim_20_5
            results['disagreement_20_5'] = disagreement_20_5
        else:
            sim_20_5 = None
            disagreement_20_5 = 0.0

        return results


class ProtoRouter(nn.Module):
    """
    原型感知的路由决策器。

    把 uncertainty 和 prototype disagreement 合起来决定是否调用更粗倍率。

    gate_10x = sigmoid(a1 * u20 + b1 * d20_10 - t1)
    gate_5x  = sigmoid(a2 * u20_10 + b2 * d20_5 - t2)

    输入:
      - u20: 20x 不确定性
      - u20_10: (20x + 10x) 组合不确定性
      - d20_10: 20x-10x prototype disagreement
      - d20_5: 20x-5x prototype disagreement

    输出:
      - gate_10x: [1] 调用 10x 的概率
      - gate_5x: [1] 调用 5x 的概率
    """
    def __init__(self, 
                 u20_weight=1.0, d20_10_weight=0.5,
                 u20_10_weight=1.0, d20_5_weight=0.5,
                 u20_threshold=0.18, u20_10_threshold=0.10,
                 temperature=0.05):
        super().__init__()
        # 可学习的路由权重
        self.u20_weight = nn.Parameter(torch.tensor(u20_weight))
        self.d20_10_weight = nn.Parameter(torch.tensor(d20_10_weight))
        self.u20_10_weight = nn.Parameter(torch.tensor(u20_10_weight))
        self.d20_5_weight = nn.Parameter(torch.tensor(d20_5_weight))

        # 可学习的阈值偏置
        self.u20_bias = nn.Parameter(torch.tensor(-u20_threshold))
        self.u20_10_bias = nn.Parameter(torch.tensor(-u20_10_threshold))

        self.temperature = temperature

    def forward(self, u20, d20_10=0.0, u20_10=None, d20_5=0.0):
        """
        Args:
          u20: 标量 tensor
          d20_10: 标量 tensor
          u20_10: 标量 tensor 或 None
          d20_5: 标量 tensor

        Returns:
          gate_10x: [1]
          gate_5x: [1]
          route_info: dict 调试信息
        """
        device = u20.device if isinstance(u20, torch.Tensor) else torch.device('cpu')

        # 20x -> 10x gate
        score_10x = (self.u20_weight * u20 + self.d20_10_weight * d20_10 + self.u20_bias)
        gate_10x = torch.sigmoid(score_10x / max(self.temperature, 1e-8))

        # 20x+10x -> 5x gate
        if u20_10 is not None:
            score_5x = (self.u20_10_weight * u20_10 + self.d20_5_weight * d20_5 + self.u20_10_bias)
        else:
            score_5x = self.d20_5_weight * d20_5 + self.u20_10_bias
        gate_5x = torch.sigmoid(score_5x / max(self.temperature, 1e-8))

        route_info = {
            'gate_10x': gate_10x.item() if gate_10x.numel() == 1 else gate_10x.detach(),
            'gate_5x': gate_5x.item() if gate_5x.numel() == 1 else gate_5x.detach(),
            'score_10x': score_10x.item() if score_10x.numel() == 1 else score_10x.detach(),
            'score_5x': score_5x.item() if score_5x.numel() == 1 else score_5x.detach(),
            'd20_10': d20_10,
            'd20_5': d20_5,
            'u20_weight': self.u20_weight.item(),
            'd20_10_weight': self.d20_10_weight.item(),
            'u20_10_weight': self.u20_10_weight.item(),
            'd20_5_weight': self.d20_5_weight.item(),
            # stage_w 字段用于 TPPR 分支（默认使用 gate 值）
            'stage_w20': 1.0,
            'stage_w10': gate_10x.item() if gate_10x.numel() == 1 else float(gate_10x.detach().cpu().numpy()),
            'stage_w5': gate_5x.item() if gate_5x.numel() == 1 else float(gate_5x.detach().cpu().numpy()),
        }

        return gate_10x, gate_5x, route_info


# ---------------------------------------------------------------------------
# TPPR-MIL Loss Functions
# ---------------------------------------------------------------------------

class TPPRLosses(nn.Module):
    """
    TPPR-MIL 相关损失函数集合。

    新增 3 个 prototype 相关损失:
    1. L_proto_text: prototype 与文本语义一致性对齐
    2. L_proto_consistency: cross-scale prototype 一致性
    3. L_proto_diversity: 同尺度 prototype 多样性
    """
    def __init__(self,
                 proto_text_lambda=0.15,
                 proto_consistency_lambda=0.10,
                 proto_diversity_lambda=0.02,
                 text_dim=512,
                 feat_dim=1024):
        super().__init__()
        self.proto_text_lambda = proto_text_lambda
        self.proto_consistency_lambda = proto_consistency_lambda
        self.proto_diversity_lambda = proto_diversity_lambda
        # 文本→视觉投影（512 → 1024），用于 proto_text_loss
        self.text_to_feat = nn.Linear(text_dim, feat_dim) if text_dim != feat_dim else nn.Identity()

    def proto_text_loss(self, proto, text_proto, label, num_classes=2):
        """
        Prototype 与文本语义对齐损失。

        鼓励 proto 更接近 ground-truth class 的 text prototypes。

        Args:
          proto: [K, L] 视觉原型
          text_proto: [G, L] 文本语义原型
          label: ground-truth class index

        Returns:
          loss: 标量
        """
        if proto is None or proto.numel() == 0:
            return torch.tensor(0.0)

        device = proto.device
        proto_n = F.normalize(proto, dim=-1)  # [K, L_vis]
        # 投影 text_proto (text_dim -> feat_dim) 再归一化
        text_proj = self.text_to_feat(text_proto)  # [G, feat_dim]
        text_n = F.normalize(text_proj, dim=-1)  # [G, feat_dim]

        # 计算每个 proto 与所有 text proto 的相似度
        sim = torch.mm(proto_n, text_n.T)  # [K, G]

        # 文本原型按 class 排列 (G = num_classes * groups_per_class)
        G_per_class = text_proj.shape[0] // num_classes
        target_class = label.item() if label.numel() == 1 else label

        # 对角线监督：proto 应该更像本类的 text proto
        if target_class == 0:
            target_range = slice(0, G_per_class)
        else:
            target_range = slice(G_per_class, G_per_class * 2)

        target_sim = sim[:, target_range].mean(dim=1)  # [K]
        # 鼓励高相似度
        loss = 1 - target_sim.mean()

        return loss

    def proto_consistency_loss(self, proto_child, proto_parent, parent_called=True):
        """
        Cross-scale prototype 一致性损失。

        鼓励 parent-aware prototype 与 child prototype 保持一致。

        Args:
          proto_child: [Kc, L] 子尺度原型
          proto_parent: [Kp, L] 父尺度原型
          parent_called: bool 是否调用了父尺度

        Returns:
          loss: 标量
        """
        if not parent_called or proto_child is None or proto_parent is None:
            return torch.tensor(0.0)

        if proto_child.numel() == 0 or proto_parent.numel() == 0:
            return torch.tensor(0.0)

        # 对每个 child proto，找最近的 parent proto
        child_n = F.normalize(proto_child, dim=-1)
        parent_n = F.normalize(proto_parent, dim=-1)

        # [Kc, Kp] cross-scale similarity
        sim = torch.mm(child_n, parent_n.T)
        # 每个 child proto 与其最佳匹配 parent proto 的一致性
        best_sim = sim.max(dim=1)[0]  # [Kc]

        # 鼓励高一致性
        loss = 1 - best_sim.mean()

        return loss

    def proto_diversity_loss(self, proto):
        """
        Prototype 多样性损失。

        鼓励同尺度的多个 prototype 互相不同（正交）。

        Args:
          proto: [K, L] 同尺度原型

        Returns:
          loss: 标量
        """
        if proto is None or proto.shape[0] < 2:
            return torch.tensor(0.0)

        K = proto.shape[0]
        if K < 2:
            return torch.tensor(0.0)

        # 计算成对相似度
        proto_n = F.normalize(proto, dim=-1)
        sim = torch.mm(proto_n, proto_n.T)  # [K, K]

        # 排除对角线
        mask = 1 - torch.eye(K, device=proto.device)
        off_diag_sim = (sim * mask).sum() / max(mask.sum(), 1)

        # 鼓励低相似度（越低越好）
        loss = off_diag_sim

        return loss

    def forward(self, proto_20x, proto_10x, proto_5x,
                text_raw_20x, text_raw_10x, text_raw_5x,
                label, call_10x=True, call_5x=True):
        """
        计算所有 prototype 相关损失。

        Returns:
          total_proto_loss: 标量
          proto_loss_dict: dict 各分项
        """
        loss_dict = {}
        total = torch.tensor(0.0, device=label.device)

        # 1. L_proto_text
        if proto_20x is not None and text_raw_20x is not None:
            l_pt_20 = self.proto_text_loss(proto_20x, text_raw_20x, label)
            loss_dict['l_proto_text_20x'] = l_pt_20.item() if hasattr(l_pt_20, 'item') else 0
            total = total + self.proto_text_lambda * l_pt_20

        if proto_10x is not None and text_raw_10x is not None and call_10x:
            l_pt_10 = self.proto_text_loss(proto_10x, text_raw_10x, label)
            loss_dict['l_proto_text_10x'] = l_pt_10.item() if hasattr(l_pt_10, 'item') else 0
            total = total + self.proto_text_lambda * l_pt_10

        if proto_5x is not None and text_raw_5x is not None and call_5x:
            l_pt_5 = self.proto_text_loss(proto_5x, text_raw_5x, label)
            loss_dict['l_proto_text_5x'] = l_pt_5.item() if hasattr(l_pt_5, 'item') else 0
            total = total + self.proto_text_lambda * l_pt_5

        # 2. L_proto_consistency
        if proto_20x is not None and proto_10x is not None and call_10x:
            l_pc_10 = self.proto_consistency_loss(proto_20x, proto_10x, parent_called=call_10x)
            loss_dict['l_proto_consistency_10x'] = l_pc_10.item() if hasattr(l_pc_10, 'item') else 0
            total = total + self.proto_consistency_lambda * l_pc_10

        if proto_20x is not None and proto_5x is not None and call_5x:
            l_pc_5 = self.proto_consistency_loss(proto_20x, proto_5x, parent_called=call_5x)
            loss_dict['l_proto_consistency_5x'] = l_pc_5.item() if hasattr(l_pc_5, 'item') else 0
            total = total + self.proto_consistency_lambda * l_pc_5

        # 3. L_proto_diversity
        if proto_20x is not None and proto_20x.shape[0] >= 2:
            l_pd_20 = self.proto_diversity_loss(proto_20x)
            loss_dict['l_proto_diversity_20x'] = l_pd_20.item() if hasattr(l_pd_20, 'item') else 0
            total = total + self.proto_diversity_lambda * l_pd_20

        if proto_10x is not None and proto_10x.shape[0] >= 2:
            l_pd_10 = self.proto_diversity_loss(proto_10x)
            loss_dict['l_proto_diversity_10x'] = l_pd_10.item() if hasattr(l_pd_10, 'item') else 0
            total = total + self.proto_diversity_lambda * l_pd_10

        if proto_5x is not None and proto_5x.shape[0] >= 2:
            l_pd_5 = self.proto_diversity_loss(proto_5x)
            loss_dict['l_proto_diversity_5x'] = l_pd_5.item() if hasattr(l_pd_5, 'item') else 0
            total = total + self.proto_diversity_lambda * l_pd_5

        loss_dict['l_proto_text_total'] = loss_dict.get('l_proto_text_20x', 0)
        loss_dict['l_proto_consistency_total'] = loss_dict.get('l_proto_consistency_10x', 0) + loss_dict.get('l_proto_consistency_5x', 0)
        loss_dict['l_proto_diversity_total'] = loss_dict.get('l_proto_diversity_20x', 0) + loss_dict.get('l_proto_diversity_10x', 0) + loss_dict.get('l_proto_diversity_5x', 0)

        return total, loss_dict


def get_multi_res_config():
    class Config:
        hidden_size = 256
    return Config()

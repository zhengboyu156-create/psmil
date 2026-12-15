"""
ABMIL + 文本引导门控 (Text-Guided Attention Gating)
=====================================================
单倍率 (single-scale 20x) 的 ABMIL，利用文本原型 (text prototypes)
对 patch 特征做门控调制，并用余弦相似度分类器替代线性分类头。

架构对比:
  - ABMIL:         H → AttentionPooling → Linear Classifier → logits
  - ABMIL_TEXT:    H → sigmoid(text_intent) 门控 → AttentionPooling
                       → CosineSimilarity(text_proto, slide_embedding) → logits

关键设计:
  1. 文本门控: H_att = H * sigmoid(intent)
     - intent 是根据当前 slide 的 bag-mean 与文本原型计算的加权文本向量
     - 本质是"slide 的 bag-mean 最匹配哪个类别，就用该类的文本语义来调制 patch"

  2. 余弦分类器: logits = logit_scale * cos(text_proto, slide_embedding)
     - 替代 nn.Linear，利用 CLIP 风格的余弦相似度做分类
     - 文本原型既用于门控 (gate) 也用于分类 (classifier)，实现"双任务对齐"

  3. 推理流程:
     (a) 计算 bag_mean = mean(H, dim=0)                   -- 所有 patch 的平均表示
     (b) 计算 intent = posterior_weighted_text(bag_mean)   -- 与文本原型的加权期望
     (c) H_att = H * sigmoid(intent)                      -- 用意图向量调制 patch
     (d) M = AttentionPooling(H_att)                       -- 门控注意力聚合
     (e) logits = logit_scale * cos(text_proj, M)          -- 余弦相似度分类

适配自 MAP-MIL 的 DAttentionText (modules/abmil_text.py)。
兼容 EviMIL 的 train_loop_MultiRes 接口。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


def initialize_weights(module):
    """
    递归遍历 module 的所有子模块，对 nn.Linear 执行 Xavier 正态初始化。

    Xavier 正态初始化 (Glorot initialization):
      - 权重从 N(0, sqrt(2 / (fan_in + fan_out))) 采样
      - 适用于 tanh/sigmoid 激活，对 ReLU 也可用 (实际使用 kaiming 更优但历史沿用)
      - 偏置初始化为 0

    注意: 此函数会覆盖之前任何手动初始化 (如 fc_text 的 eye init)。
          当前代码中 nn.init.eye_ 先执行，然后 apply(initialize_weights)
          会将其覆盖。这是 2026-05-17 引入的一个潜在问题。
    """
    for m in module.modules():
        if isinstance(m, nn.Linear):
            # Xavier 正态分布初始化权重
            nn.init.xavier_normal_(m.weight)
            if m.bias is not None:
                # 偏置初始化为 0
                nn.init.zeros_(m.bias)


class AttentionGated(nn.Module):
    """
    门控注意力机制 (Gated Attention Mechanism)
    ==========================================
    出自 Ilse et al. 2018 "Attention-based Deep Multiple Instance Learning"

    与标准 Attention 的区别:
      - 标准 Attention:  A = softmax(w^T * tanh(V * x))
      - 门控 Attention:  A = softmax(w^T * (tanh(V * x) ⊙ sigmoid(U * x)))

    门控机制引入 sigmoid 分支提供逐元素的"信息门"，控制 tanh 分支的每个
    特征的通过程度。直觉上: tanh 决定每个特征的"方向"，sigmoid 决定
    每个特征的"幅度"。两者逐元素相乘后，通过 softmax 归一化为注意力权重。

    Args:
        input_dim:  输入特征维度 (默认 512)
        hidden_dim: 注意力隐层维度 (默认 128)
    """

    def __init__(self, input_dim=512, hidden_dim=128):
        super().__init__()
        # attention_a: tanh 分支 — 控制特征的"方向" (正/负/零)
        self.attention_a = nn.Sequential(
            nn.Linear(input_dim, hidden_dim, bias=False),
            nn.ReLU(),
        )

        # attention_b: sigmoid 分支 — 控制特征的"幅度" (0~1 通过率)
        self.attention_b = nn.Sequential(
            nn.Linear(input_dim, hidden_dim, bias=False),
            nn.Sigmoid(),
        )

        # attention_c: 将隐层表征映射为单个注意力分数
        self.attention_c = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, x):
        """
        Args:
            x: patch 特征矩阵, shape [N, D]  (N=patch数, D=特征维度)

        Returns:
            M:     聚合后的 slide 级特征, shape [1, D]
            A:     softmax 归一化的注意力权重, shape [1, N]   (用于推断)
            A_raw: 未归一化的注意力 logits, shape [1, N]      (用于熵计算/调试)
        """
        # 分支 a: 线性投影 + ReLU, shape [N, H]
        a = self.attention_a(x)

        # 分支 b: 线性投影 + Sigmoid, shape [N, H]
        b = self.attention_b(x)

        # 逐元素门控: tanh分支 × sigmoid分支, shape [N, H]
        A = a.mul(b)

        # 映射为单标量分数, shape [N, 1]
        A = self.attention_c(A)

        # 转置为 [1, N] 方便后续与 x 做矩阵乘法
        A = torch.transpose(A, 1, 0)

        # 保存原始 logits (未 softmax)，用于熵计算和调试
        A_raw = A.clone()

        # Softmax 归一化为注意力权重, shape [1, N]
        A = F.softmax(A, dim=1)

        # 加权求和聚合: M = A * x, shape [1, D]
        M = torch.mm(A, x)

        return M, A, A_raw


class ABMIL_TEXT(nn.Module):
    """
    ABMIL 文本引导门控模型
    ======================
    核心创新: 利用预编码的文本类别原型 (text class prototypes) 实现两个功能:
      1. 门控调制 (Gate): 用文本意图向量对 patch 特征做通道级调制
      2. 余弦分类 (Classifier): 用 slide 嵌入与文本原型的余弦相似度分类

    Forward 签名适配 train_loop_MultiRes:
        forward(x_5, x_10, x_20, m5_10, m10_20, label, text_feat=None)
    实际只使用 x_20 (细倍率):
      - preset 5_10_20:  x_20 = 20x 特征
      - preset 10_20_40: x_20 = 40x 特征
    其他两个倍率 (x_5, x_10) 和映射 (m5_10, m10_20) 被忽略，
    仅为兼容 train_loop_MultiRes 接口。

    Args:
        input_dim:                  输入 CONCH patch 特征维度 (默认 512)
        n_classes:                  分类数 (BRACS 为 7)
        feat_dim:                   内部表示维度 (默认 512)
        hidden_dim:                 注意力隐层维度 (默认 128)
        dropout:                    Dropout 概率 (0.0 表示不启用)
        text_prompt_feature_path:   文本原型 .pt 文件路径 (None 则禁用文本)
    """

    def __init__(self, input_dim=512, n_classes=2, feat_dim=512, hidden_dim=128,
                 dropout=0.25, text_prompt_feature_path=None, use_scale='20x'):
        super().__init__()
        self.n_classes = n_classes
        self.L = feat_dim  # 内部表示维度 (Latent dim)
        self.use_scale = use_scale  # '5x', '10x', '20x' — 使用哪个倍率的图像特征

        # =====================================================================
        # 1. 特征投影器 (Feature Projector)
        #    CONCH 特征 → 内部表示空间
        #    结构: Linear(512→512) + ReLU (+ 可选 Dropout)
        #    与标准 ABMIL 完全相同的结构
        # =====================================================================
        self.feature = nn.Sequential(
            nn.Linear(input_dim, self.L, bias=False),
            nn.ReLU(),
        )
        if dropout > 0:
            # 训练时随机丢弃部分神经元，防过拟合
            self.feature.add_module('dropout', nn.Dropout(dropout))

        # =====================================================================
        # 2. 文本投影层 (Text Projection)
        #    将预编码的文本原型映射到与 patch 特征兼容的空间
        #    训练过程中逐步学习最优投影
        #
        #    初始化策略: 先用 xavier_normal (由后续的 self.apply 统一执行)，
        #    再用 nn.init.eye_ 覆盖为单位矩阵，确保 text_proj ≈ text_proto
        #    在训练初期给文本门控提供有意义的引导信号
        # =====================================================================
        self.fc_text = nn.Linear(self.L, self.L)

        # =====================================================================
        # 3. 可学习对数温度系数 (Learnable Logit Scale)
        #    CLIP 风格的温度参数 τ:
        #      logits = exp(logit_scale) * cos(text, image)
        #      logit_scale = ln(1/τ)
        #    初始化: τ=0.07，即 logit_scale = ln(1/0.07) ≈ 2.66
        #    训练过程中自动调节余弦相似度的缩放幅度
        # =====================================================================
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

        # =====================================================================
        # 4. 门控注意力池化 (Gated Attention Pooling)
        #    结构: AttentionGated(512, 128)
        #    对门控调制后的 H_att 执行注意力加权聚合
        # =====================================================================
        self.attention = AttentionGated(self.L, hidden_dim)

        # =====================================================================
        # 5. 线性分类器 (备用)
        #    仅当 text_enabled=False 时使用
        #    当文本启用时，使用余弦相似度分类器替代此线性层
        # =====================================================================
        self.classifier = nn.Linear(self.L, n_classes, bias=False)

        # =====================================================================
        # 6. 加载文本原型 (Text Prototypes)
        #    _text_proto: [n_classes, L] 的冻结参数
        #    存储预编码的类别文本原型，不参与梯度更新
        # =====================================================================
        self.text_enabled = False
        # 先用零向量占位，后续 _load_text 会替换
        self.register_buffer('_text_proto', torch.zeros(n_classes, self.L))
        if text_prompt_feature_path is not None:
            self._load_text(text_prompt_feature_path)

        # =====================================================================
        # 7. 全局权重初始化
        #    递归遍历所有子模块，对 nn.Linear 执行 Xavier 正态初始化。
        #    先统一做 xavier_normal，再单独将 fc_text 覆盖为单位矩阵，
        #    确保 fc_text 在训练初期 text_proj ≈ text_proto (经过 fc_text 近似恒等)
        # =====================================================================
        self.apply(initialize_weights)

        # fc_text 覆盖为单位矩阵: 文本投影在训练初期近似恒等映射
        # 必须在 apply 之后执行，否则会被 xavier_normal 覆盖
        nn.init.eye_(self.fc_text.weight)
        if self.fc_text.bias is not None:
            nn.init.zeros_(self.fc_text.bias)

        # =====================================================================
        # 8. 兼容属性 (train_loop_MultiRes 要求的接口)
        #    这些属性在 train_loop_MultiRes 中用于调试日志和 loss 追踪，
        #    ABMIL_TEXT 不使用多倍率/缩放策略 (内设置为零/假)
        # =====================================================================
        self.last_zoom_rate_10x = 0.0       # 未使用 10x zoom
        self.last_zoom_rate_20x = 0.0       # 未使用 20x zoom
        self.last_zoom_p_10x = 0.0          # 未使用
        self.last_zoom_p_20x = 0.0          # 未使用
        self.last_pg_loss = 0.0             # 未使用 PG loss
        self.last_debug_info = {
            'model_type': 'ABMIL_TEXT',
            'proto_active': 0,              # 未使用原型路由
            'tppr_error': 0,                # 未使用 TPPR
            'tppr_error_msg': '',
            'ce_loss': 0,                   # 交叉熵损失
            'total_loss': 0,                # 总损失
            'attn_entropy': 0,              # 注意力熵
            'zoom_reg': 0,                  # zoom 正则项
            'hierarchical': False,          # 未使用分层架构
            'fusion_weights': [0.0, 0.0, 1.0],  # 融合权重: [5x, 10x, 20x] = [0,0,1] (仅用20x)
            'logits': None,                 # 最后一批的 logits
            'probs': None,                  # 最后一批的预测概率
            'pred_class': None,             # 最后一批的预测类别
            'batch_label': None,            # 最后一批的真实标签
        }

    def _load_text(self, path):
        """
        从文件加载文本类别原型。

        支持多种文件格式:
          - 纯 tensor:         [n_classes, dim]  直接加载
          - dict (by-scale):   {'class_prototype': {'20x': [n_classes, dim]}}
          - dict (flat):       {'class_prototype': [n_classes, dim]}
          - dict (by-index):   {'0': [dim], '1': [dim], ...}

        加载后:
          - 转为 float32 精度
          - 校验类别数是否匹配
          - 注册为不可训练参数 (requires_grad=False)
          - 设置 text_enabled = True

        Args:
            path: 文本原型 .pt 文件路径
        """
        # 加载文件 (CPU 模式下加载，避免 GPU 内存浪费)
        td = torch.load(path, map_location='cpu')
        proto = None

        # ---- 格式 1: dict 类型 ----
        # 格式 1a: {'class_prototype': {'20x': tensor([n_classes, dim])}}
        #   → 取 20x 倍率的原型
        if isinstance(td, dict):
            if 'class_prototype' in td and '20x' in td['class_prototype']:
                proto = td['class_prototype']['20x']
            # 格式 1b: {'prototype': {'20x': tensor([n_classes, dim])}}
            elif 'prototype' in td and '20x' in td['prototype']:
                proto = td['prototype']['20x']
            # 格式 1c: {'class_prototype': tensor([n_classes, dim])}
            elif 'class_prototype' in td:
                proto = td['class_prototype']
            # 格式 1d: {'prototype': tensor([n_classes, dim])}
            elif 'prototype' in td:
                proto = td['prototype']
            # 格式 1e: {'0': tensor([dim]), '1': tensor([dim]), ...}
            #   → 按数字 key 排序后堆叠
            elif set(td.keys()) == {'0', '1'} or any(k.isdigit() for k in td.keys()):
                proto = torch.stack([td[k] for k in sorted(td.keys(), key=int)])

        # ---- 格式 2: 纯 tensor 类型 ----
        # 直接就是 [n_classes, dim] 的 tensor
        # 例如 bracs7_conch_text_features.pt / bracs_text_63_20x.pt
        if isinstance(td, torch.Tensor):
            proto = td

        # 如果所有格式都匹配失败，抛出异常
        if proto is None:
            raise KeyError(
                f"Text feature file format not recognized. Keys/type: "
                f"{list(td.keys()) if isinstance(td, dict) else type(td)}")

        # 转为 float32 精度
        proto = proto.float()

        # 校验类别数: 文本原型的类别数必须与模型分类数一致
        if proto.shape[0] != self.n_classes:
            raise ValueError(
                f"Text prototype n_classes={proto.shape[0]} != model n_classes={self.n_classes}")

        # 注册为不可训练参数 (frozen parameter)
        # 使用 nn.Parameter 而非 buffer，因为 forward 中需要对其做 fc_text 投影
        self._text_proto = nn.Parameter(proto, requires_grad=False)
        self.text_enabled = True
        print(f"[ABMIL_TEXT] Loaded text prototypes from {path}, shape={proto.shape}")

    # =========================================================================
    # 核心方法: _compute_text_intent
    # =========================================================================
    def _compute_text_intent(self, bag_mean):
        """
        根据当前 slide 的 bag-mean 计算文本意图向量 (text intent)。

        数学过程:
          1. 将文本原型通过 fc_text 投影到特征空间:
             text_proj = fc_text(_text_proto)                     [nc, L]

          2. 归一化 bag_mean 和 text_proj:
             bag_norm  = normalize(bag_mean)                      [L]
             text_norm = normalize(text_proj)                     [nc, L]

          3. 计算 bag_mean 与每个文本原型的余弦相似度:
             logits = exp(logit_scale) * text_norm @ bag_norm     [nc]

          4. 通过 softmax 得到后验概率 (posterior):
             probs = softmax(logits)                              [1, nc]

          5. 加权求和得到意图向量 (posterior-weighted expectation):
             intent = sum_i(probs_i * text_proj_i)                [L]

        直觉解释:
          - logits[i] 表示 slide 的 bag-mean 与类别 i 的文本原型的相似度
          - probs[i] 是对每个类别的"注意力" (后验概率)
          - intent 是所有文本原型的加权平均，权重由 bag-mean 与各类的
            匹配程度决定。这本质上是在隐式地"猜测"当前 slide 可能属于
            哪些类别，然后以该猜测为基础构建门控向量。

        Args:
            bag_mean: slide 所有 patch 的平均特征, shape [L]

        Returns:
            intent:    后验加权文本向量, shape [L]
            logits_2d: bag_mean 与各类文本原型的余弦相似度, shape [1, nc]
            probs:     softmax 归一化的后验概率, shape [1, nc]
        """
        # 确保 bag_mean 是一维 [L]
        if bag_mean.dim() == 2:
            bag_mean = bag_mean.squeeze(0)

        nc = self._text_proto.shape[0]

        text_proj = self.fc_text(self._text_proto)
        bag_norm = F.normalize(bag_mean, dim=-1, eps=1e-8)
        text_norm = F.normalize(text_proj, dim=-1, eps=1e-8)

        logits = self.logit_scale.exp() * torch.matmul(text_norm, bag_norm)
        logits_2d = logits.unsqueeze(0)

        probs = F.softmax(logits_2d, dim=1)
        intent = torch.sum(probs.unsqueeze(-1) * text_proj.unsqueeze(0), dim=1)

        if torch.isnan(intent).any() or torch.isinf(intent).any():
            intent = text_proj.mean(dim=0, keepdim=True)
            probs = torch.ones_like(probs) / nc

        return intent.squeeze(0), logits_2d, probs

    def forward(self, x_5, x_10, x_20, m5_10, m10_20, label=None, text_feat=None, **kwargs):
        """
        前向传播。

        数据流:
          x [N,D] → feature() → H [N,L]
            → (if text) bag_mean → compute_text_intent → sigmoid gate → H_att [N,L]
            → attention(H_att) → M [1,L]
            → (if text) cosine_sim(text_proj, M) → logits [1,nc]
            → softmax → Y_prob, Y_hat → loss

        Args:
            x_5:       5x 粗倍率 patch 特征 [N_5, D]
            x_10:      10x 中倍率 patch 特征 [N_10, D]
            x_20:      20x 细倍率 patch 特征 [N_20, D]
            m5_10:     5x→10x 映射矩阵
            m10_20:    10x→20x 映射矩阵
            label:     ground-truth 标签 (batch_size=1)
            text_feat: 外部文本特征 (传 None，使用内部 _text_proto)

        Returns:
            logits: 分类 logits,  shape [1, n_classes]
            Y_prob: 预测概率,     shape [1, n_classes]
            Y_hat:  预测类别索引,  shape [1]
            A:      注意力权重,    shape [1, N]
            loss:   交叉熵损失 (label=None 时返回 0)
        """
        # =====================================================================
        # 阶段 1: 特征提取
        #   根据 self.use_scale 选择对应的倍率
        # =====================================================================
        scale_map = {'5x': x_5, '10x': x_10, '20x': x_20}
        x = scale_map.get(self.use_scale, x_20).float()  # [N, D_input]

        H = self.feature(x)  # [N, L]

        # =====================================================================
        # 阶段 3: 文本门控调制 (Text-Conditioned Gating)
        #
        #   核心公式: H_att = H ⊙ sigmoid(intent)
        #
        #   流程:
        #     a) bag_mean = mean(H, dim=0)     → [1, L]  — slide 级 bag 表示
        #     b) intent = compute_text_intent(bag_mean)  → [L]    — 文本意图向量
        #     c) gate = sigmoid(intent)         → [L]    — 将意图映射到 (0,1)
        #     d) H_att = H * gate               → [N, L] — 逐通道门控调制
        #
        #   直觉:
        #     - sigmoid 输出 (0,1) 之间的值，控制每个特征维度的"通过率"
        #     - 接近 1 → 该维度被保留/放大
        #     - 接近 0 → 该维度被抑制
        #     - intent 向量的每个元素对应一个特征通道，代表"文本认为该
        #       通道对当前 slide 分类的重要性"
        #
        #   与 D2 模型的对比:
        #     - B2 (本模型):  sigmoid gate，范围 (0, 1)
        #     - D2 (d2_abmil_text): tanh 残差门控，范围 (0.5, 1.5)
        # =====================================================================
        if self.text_enabled:
            bag_mean = H.mean(dim=0, keepdim=True)

            intent, _, _ = self._compute_text_intent(bag_mean)

            if torch.isnan(intent).any() or torch.isinf(intent).any():
                intent = torch.nan_to_num(intent, nan=0.0, posinf=10.0, neginf=-10.0)
            H_att = H * torch.sigmoid(intent.unsqueeze(0))
        else:
            H_att = H

        # =====================================================================
        # 阶段 4: 注意力聚合 (Attention Pooling)
        #
        #   AttentionGated 对 H_att 执行:
        #     A = softmax(w^T * (tanh(V*H_att) ⊙ sigmoid(U*H_att)))  → [1, N]
        #     M = A @ H_att                                              → [1, L]
        #
        #   其中 M 是加权聚合后的 slide 级表示
        # =====================================================================
        M, A, _ = self.attention(H_att)

        if self.text_enabled:
            text_proj = self.fc_text(self._text_proto)
            M_norm = F.normalize(M.squeeze(0), dim=-1, eps=1e-8)
            T_norm = F.normalize(text_proj, dim=-1, eps=1e-8)
            logits = self.logit_scale.exp() * torch.matmul(T_norm, M_norm)
            logits = logits.unsqueeze(0)
        else:
            logits = self.classifier(M)

        # =====================================================================
        # 阶段 6: 预测与损失
        # =====================================================================
        Y_prob = F.softmax(logits, dim=1)                 # [1, nc]
        Y_hat = torch.argmax(Y_prob, dim=1)               # [1]

        if label is not None:
            loss = F.cross_entropy(logits, label)          # 标量
        else:
            # 推理模式: 无标签时不计算 loss
            loss = torch.tensor(0.0, device=x.device)

        # =====================================================================
        # 阶段 7: 更新调试信息 (供 train_loop_MultiRes 的 debug_logger 使用)
        # =====================================================================
        self.last_debug_info['ce_loss'] = loss.item()
        self.last_debug_info['total_loss'] = loss.item()
        self.last_debug_info['logits'] = logits.detach().cpu()
        self.last_debug_info['probs'] = Y_prob.detach().cpu()
        self.last_debug_info['pred_class'] = Y_hat.item()
        self.last_debug_info['batch_label'] = label.item() if label is not None else -1

        return logits, Y_prob, Y_hat, A, loss

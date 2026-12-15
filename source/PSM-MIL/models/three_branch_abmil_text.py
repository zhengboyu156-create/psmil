"""
ThreeBranchABMIL_TEXT —— 三分支文本引导 ABMIL + 可学习 logit 融合
==================================================================
三个独立的 ABMIL_TEXT 分支 (5x / 10x / 20x)，各用对应倍率的文本特征，
通过可学习权重 α 进行 logit 级融合。

融合公式:
  α = softmax(raw_alpha)                                      [3]
  logits = α5 * logits_5 + α10 * logits_10 + α20 * logits_20  [1, 7]

损失:
  L_slide = CE(logits, y)
  L_aux   = (CE(logits_5) + CE(logits_10) + CE(logits_20)) / 3
  L_total = L_slide + λ * L_aux

每个分支的数据流 (与 ABMIL_TEXT 完全一致):
  x → feature() → H → bag_mean → text_intent → sigmoid gate → H_att
    → GatedAttention → M → cosine(text_proj, M) → logits
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from models.abmil_text import ABMIL_TEXT


class ThreeBranchABMIL_TEXT(nn.Module):
    """
    三分支文本引导 ABMIL。

    Args:
        input_dim:              输入特征维度 (默认 512)
        n_classes:               分类数 (BRACS 为 7)
        feat_dim:                内部表示维度 (默认 512)
        hidden_dim:              注意力隐层维度 (默认 128)
        dropout:                 Dropout 概率
        text_feat_5x_path:       5x 文本特征 .pt 路径
        text_feat_10x_path:      10x 文本特征 .pt 路径
        text_feat_20x_path:      20x 文本特征 .pt 路径
        branch_aux_lambda:       分支辅助 loss 权重 (默认 0.3)
        init_alpha:              初始融合权重 (α5, α10, α20)
    """

    def __init__(self, input_dim=512, n_classes=7, feat_dim=512, hidden_dim=128,
                 dropout=0.0,
                 text_feat_5x_path=None,
                 text_feat_10x_path=None,
                 text_feat_20x_path=None,
                 branch_aux_lambda=0.35,
                 init_alpha=(1.0, 1.0, 1.0),
                 fix_alpha=False):
        super().__init__()
        self.n_classes = n_classes
        self.branch_aux_lambda = branch_aux_lambda
        self.fix_alpha = fix_alpha

        # ── 三个独立分支，各用对应倍率的图像+文本 ──
        self.branch_5 = ABMIL_TEXT(
            input_dim=input_dim, n_classes=n_classes, feat_dim=feat_dim,
            hidden_dim=hidden_dim, dropout=dropout,
            text_prompt_feature_path=text_feat_5x_path, use_scale='5x')

        self.branch_10 = ABMIL_TEXT(
            input_dim=input_dim, n_classes=n_classes, feat_dim=feat_dim,
            hidden_dim=hidden_dim, dropout=dropout,
            text_prompt_feature_path=text_feat_10x_path, use_scale='10x')

        self.branch_20 = ABMIL_TEXT(
            input_dim=input_dim, n_classes=n_classes, feat_dim=feat_dim,
            hidden_dim=hidden_dim, dropout=dropout,
            text_prompt_feature_path=text_feat_20x_path, use_scale='20x')

        # ── 融合权重: raw_alpha → alpha ──
        init_raw = torch.tensor(init_alpha, dtype=torch.float32)
        if fix_alpha:
            self.register_buffer('raw_alpha', init_raw)  # 直接用 init_alpha 值，不做 log/softmax
        else:
            # 可学习: raw_alpha 存 log 值，通过 softmax 得到 alpha
            init_raw = torch.log(init_raw)
            self.raw_alpha = nn.Parameter(init_raw)

        # 供 train_loop_MultiRes 读取的调试信息
        self.last_debug_info = {}

    @property
    def alpha(self):
        """融合权重 α"""
        if self.fix_alpha:
            return self.raw_alpha  # 直接使用，不做任何变换
        return F.softmax(self.raw_alpha, dim=0)  # [3]

    def forward(self, x_5, x_10, x_20, m5_10, m10_20, label=None,
                text_feat=None, **kwargs):
        """
        三个分支独立前向 → α 加权融合 logits → 总 loss。

        Returns:
            logits:  融合后分类 logits  [1, n_classes]
            Y_prob:  预测概率            [1, n_classes]
            Y_hat:   预测类别            [1]
            A:       20x 分支注意力      [1, N_20]
            loss:    总损失 (标量)
        """
        # ── 分支独立前向 (不计算各自 loss) ──
        logits_5, _, _, A_5, _ = self.branch_5(
            x_5, x_10, x_20, m5_10, m10_20, label=None)
        logits_10, _, _, A_10, _ = self.branch_10(
            x_5, x_10, x_20, m5_10, m10_20, label=None)
        logits_20, _, _, A_20, _ = self.branch_20(
            x_5, x_10, x_20, m5_10, m10_20, label=None)

        # ── α 加权融合 ──
        alpha = self.alpha  # [3]
        logits = (alpha[0] * logits_5 +
                  alpha[1] * logits_10 +
                  alpha[2] * logits_20)  # [1, C]

        Y_prob = F.softmax(logits, dim=1)   # [1, C]
        Y_hat = torch.argmax(Y_prob, dim=1)  # [1]

        # ── 损失计算 ──
        if label is not None:
            # 主损失: 融合 logits 的 CE
            loss_slide = F.cross_entropy(logits, label)
            # 辅助损失: 各分支 logits 的 CE (均值)
            loss_5  = F.cross_entropy(logits_5,  label)
            loss_10 = F.cross_entropy(logits_10, label)
            loss_20 = F.cross_entropy(logits_20, label)
            loss_aux = loss_5 + loss_10 + loss_20
            loss = loss_slide + self.branch_aux_lambda * loss_aux
        else:
            loss = torch.tensor(0.0, device=logits.device)

        # ── 调试信息 ──
        self.last_debug_info['ce_loss'] = loss.item() if label is not None else 0.0
        self.last_debug_info['total_loss'] = loss.item() if label is not None else 0.0
        self.last_debug_info['logits'] = logits.detach().cpu()
        self.last_debug_info['probs'] = Y_prob.detach().cpu()
        self.last_debug_info['pred_class'] = Y_hat.item()
        self.last_debug_info['batch_label'] = label.item() if label is not None else -1
        self.last_debug_info['alpha'] = alpha.detach().cpu()

        return logits, Y_prob, Y_hat, A_20, loss

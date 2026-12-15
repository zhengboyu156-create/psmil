# -*- coding: utf-8 -*-
"""Attention MIL heads (self-contained; avoids importing full model_utils on newer PyTorch)."""
from __future__ import print_function, division

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Attn_Net_Gated(nn.Module):
    def __init__(self, L=1024, D=256, dropout=False, n_classes=1):
        super(Attn_Net_Gated, self).__init__()
        self.attention_a = [
            nn.Linear(L, D),
            nn.Tanh()]
        self.attention_b = [nn.Linear(L, D), nn.Sigmoid()]
        if dropout:
            self.attention_a.append(nn.Dropout(0.25))
            self.attention_b.append(nn.Dropout(0.25))
        self.attention_a = nn.Sequential(*self.attention_a)
        self.attention_b = nn.Sequential(*self.attention_b)
        self.attention_c = nn.Linear(D, n_classes)

    def forward(self, x):
        a = self.attention_a(x)
        b = self.attention_b(x)
        A = a.mul(b)
        A = self.attention_c(A)
        return A, x


def init_max_weights(module):
    for m in module.modules():
        if isinstance(m, nn.Linear):
            stdv = 1.0 / math.sqrt(m.weight.size(1))
            m.weight.data.normal_(0, stdv)
            if m.bias is not None:
                m.bias.data.zero_()


class DimReduction(nn.Module):
    """Dimension reduction layer (from MAP-MIL ABMIL)."""
    def __init__(self, n_channels, m_dim=256, numLayer_Res=0):
        super(DimReduction, self).__init__()
        self.fc1 = nn.Linear(n_channels, m_dim, bias=False)
        self.relu1 = nn.ReLU(inplace=True)
        self.numRes = numLayer_Res
        self.resBlocks = nn.Sequential()
        for _ in range(numLayer_Res):
            self.resBlocks.append(
                nn.Sequential(
                    nn.Linear(m_dim, m_dim, bias=False),
                    nn.ReLU(inplace=True),
                    nn.Linear(m_dim, m_dim, bias=False),
                    nn.ReLU(inplace=True),
                )
            )

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu1(x)
        if self.numRes > 0:
            identity = x
            x = self.resBlocks(x)
            x = x + identity
        return x


class Classifier_1fc(nn.Module):
    """Single FC classifier with optional dropout (from MAP-MIL ABMIL)."""
    def __init__(self, n_channels, n_classes, droprate=0.0):
        super(Classifier_1fc, self).__init__()
        self.fc = nn.Linear(n_channels, n_classes)
        self.droprate = droprate
        if self.droprate != 0.0:
            self.dropout = nn.Dropout(p=self.droprate)

    def forward(self, x):
        if self.droprate != 0.0:
            x = self.dropout(x)
        x = self.fc(x)
        return x


class MIL_fc(nn.Module):
    """ABMIL baseline (MAP-MIL architecture): DimReduction → Gated Attention → Classifier.

    Pipeline: input_dim → DimReduction(→256) → Attn_Net_Gated(256,128) → Softmax
              → Weighted Pool → Classifier_1fc(256→n_classes)
    """

    def __init__(self, gate=True, size_arg="small", dropout=False, n_classes=2,
                 input_dim=1024, droprate=0.0):
        super(MIL_fc, self).__init__()
        self.n_classes = n_classes
        self.dimreduction = DimReduction(input_dim, 256)
        self.attention = Attn_Net_Gated(L=256, D=128, dropout=dropout, n_classes=1)
        self.classifier = Classifier_1fc(256, n_classes, droprate)

    def forward(self, h, label=None, instance_eval=False):
        h = h.float()
        if h.dim() == 3:
            h = h[0]
        med_feat = self.dimreduction(h)
        A, _ = self.attention(med_feat)
        A = torch.transpose(A, 1, 0)
        A = F.softmax(A, dim=1)
        M = torch.mm(A, med_feat)
        logits = self.classifier(M)
        Y_prob = F.softmax(logits, dim=1)
        Y_hat = torch.topk(logits, 1, dim=1)[1]
        return logits, Y_prob, Y_hat, A, None


class MIL_fc_mc(nn.Module):
    """Multi-class ABMIL baseline (MAP-MIL architecture)."""

    def __init__(self, gate=True, size_arg="small", dropout=False, n_classes=3,
                 input_dim=1024, droprate=0.0):
        super(MIL_fc_mc, self).__init__()
        self.n_classes = n_classes
        self.dimreduction = DimReduction(input_dim, 256)
        self.attention = Attn_Net_Gated(L=256, D=128, dropout=dropout, n_classes=1)
        self.classifier = Classifier_1fc(256, n_classes, droprate)

    def forward(self, h, label=None, instance_eval=False):
        h = h.float()
        if h.dim() == 3:
            h = h[0]
        med_feat = self.dimreduction(h)
        A, _ = self.attention(med_feat)
        A = torch.transpose(A, 1, 0)
        A = F.softmax(A, dim=1)
        M = torch.mm(A, med_feat)
        logits = self.classifier(M)
        Y_prob = F.softmax(logits, dim=1)
        Y_hat = torch.topk(logits, 1, dim=1)[1]
        return logits, Y_prob, Y_hat, A, None

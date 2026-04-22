"""
因子择时模型 — Panel Temporal Fusion Transformer
- Panel结构: 每支ETF有独立特征, 共享时序编码器
- Cross-Asset Attention: 捕捉资产间关联
- Ranking Head: ListMLE loss 做截面排序
- 支持 regime conditioning
"""
import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from config.settings import FactorTimingConfig

logger = logging.getLogger(__name__)


# ────────────── 基础组件 ──────────────

class TemporalAttentionPool(nn.Module):
    """时序注意力池化: 替代GRU取最后一步, 避免37:1压缩比的信息损失"""
    def __init__(self, d_model: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T, d] -> [B, d]"""
        w = torch.softmax(self.attn(x), dim=1)  # [B, T, 1]
        return (w * x).sum(dim=1)  # [B, d]

class GatedLinearUnit(nn.Module):
    """GLU: 门控线性单元"""
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.fc = nn.Linear(input_dim, output_dim)
        self.gate = nn.Linear(input_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x) * torch.sigmoid(self.gate(x))


class GatedResidualNetwork(nn.Module):
    """GRN: 门控残差网络"""
    def __init__(
        self, input_dim: int, hidden_dim: int, output_dim: int,
        context_dim: int = 0, dropout: float = 0.1,
    ):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.context_proj = nn.Linear(context_dim, hidden_dim, bias=False) if context_dim > 0 else None
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        self.gate = GatedLinearUnit(output_dim, output_dim)
        self.norm = nn.LayerNorm(output_dim)
        self.dropout = nn.Dropout(dropout)
        self.skip = nn.Linear(input_dim, output_dim) if input_dim != output_dim else nn.Identity()

    def forward(self, x: torch.Tensor, context: Optional[torch.Tensor] = None) -> torch.Tensor:
        residual = self.skip(x)
        h = F.elu(self.fc1(x))
        if self.context_proj is not None and context is not None:
            h = h + self.context_proj(context)
        h = self.dropout(F.elu(self.fc2(h)))
        h = self.gate(h)
        return self.norm(h + residual)


# ────────────── Panel TFT 主模型 ──────────────

class PanelTFT(nn.Module):
    """
    Panel Temporal Fusion Transformer
    
    输入: [B, T, N, F] — B批次, T时间步, N支ETF, F个特征
    输出: [B, N] — 每支ETF的预测分数

    架构:
        1. Input Projection: [F] -> [d]  (shared across ETFs)
        2. Temporal GRU + Attention Pool: 对每支ETF独立做时序编码
        3. Global Attention: 全局截面注意力 (简化版, 匹配小样本)
        4. Output Head: [d] -> [1] per ETF
    """

    def __init__(self, cfg: FactorTimingConfig, n_input_features: int, regime_dim: int = 0,
                 group_indices: Optional[List[List[int]]] = None):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model

        # 1. Input projection (shared across all ETFs)
        self.input_proj = nn.Sequential(
            nn.Linear(n_input_features, d),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )

        # 2. Temporal encoder: GRU (shared across ETFs) + attention pooling
        self.temporal_gru = nn.GRU(
            input_size=d,
            hidden_size=d,
            num_layers=1,
            batch_first=True,
            dropout=0.0,
        )
        self.temporal_pool = TemporalAttentionPool(d)

        # 3. 简化的全局截面注意力 (匹配小样本, 移除分层架构)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d, num_heads=cfg.n_heads, dropout=cfg.dropout, batch_first=True)
        self.cross_norm = nn.LayerNorm(d)

        self.cross_ffn = nn.Sequential(
            nn.Linear(d, cfg.d_ff),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_ff, d),
            nn.Dropout(cfg.dropout),
        )
        self.cross_ffn_norm = nn.LayerNorm(d)

        # 4. Regime conditioning (optional)
        self.regime_dim = regime_dim
        if regime_dim > 0:
            self.regime_gate = GatedResidualNetwork(d, d, d, regime_dim, cfg.dropout)

        # 5. Output head
        self.point_head = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d, 1),
        )

    def forward(
        self,
        x: torch.Tensor,              # [B, T, N, F]
        regime_z: Optional[torch.Tensor] = None,  # [B, regime_dim]
    ) -> Dict[str, torch.Tensor]:
        B, T, N, F = x.shape
        d = self.cfg.d_model

        # 1. Input projection: [B, T, N, F] -> [B, T, N, d]
        h = self.input_proj(x)

        # 2. Temporal GRU + attention pool
        h_flat = h.permute(0, 2, 1, 3).reshape(B * N, T, d)
        gru_out, _ = self.temporal_gru(h_flat)
        h_temporal = self.temporal_pool(gru_out)  # [B*N, d]
        h_temporal = h_temporal.view(B, N, d)  # [B, N, d]

        # 3. 全局截面注意力 (简化版)
        attn_out, _ = self.cross_attn(h_temporal, h_temporal, h_temporal)
        h_cross = self.cross_norm(h_temporal + attn_out)
        h_cross = self.cross_ffn_norm(h_cross + self.cross_ffn(h_cross))

        # 4. Regime conditioning
        if self.regime_dim > 0 and regime_z is not None:
            rz = regime_z.unsqueeze(1).expand(-1, N, -1)
            h_flat2 = h_cross.reshape(B * N, d)
            rz_flat = rz.reshape(B * N, -1)
            h_flat2 = self.regime_gate(h_flat2, rz_flat)
            h_cross = h_flat2.view(B, N, d)

        # 5. Output
        scores = self.point_head(h_cross).squeeze(-1)  # [B, N]
        return {"scores": scores}


# ────────────── 损失函数 ──────────────

class ListMLELoss(nn.Module):
    """ListMLE ranking loss"""
    def forward(self, scores: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        scores: [B, N] 模型预测分数
        targets: [B, N] 真实收益率 (用于排序)
        """
        sorted_idx = targets.argsort(dim=-1, descending=True)
        sorted_scores = scores.gather(1, sorted_idx)
        max_score = sorted_scores.max(dim=-1, keepdim=True).values
        shifted = sorted_scores - max_score
        cumsums = shifted.flip(dims=[-1]).logcumsumexp(dim=-1).flip(dims=[-1])
        loss = (cumsums - shifted).mean()
        return loss


class PanelTimingLoss(nn.Module):
    """Panel TFT纯排序损失: ListMLE
    
    截面标准化后的特征只保留相对排名信息,
    MSE要求拟合绝对收益值与此不匹配, 因此改为纯排序目标。
    """
    def __init__(self, rank_weight: float = 1.0):
        super().__init__()
        self.rank_loss = ListMLELoss()

    def forward(self, output: Dict[str, torch.Tensor], target: torch.Tensor) -> Dict[str, torch.Tensor]:
        scores = output["scores"]  # [B, N]
        r_loss = self.rank_loss(scores, target)
        return {"total": r_loss, "mse": torch.tensor(0.0), "ranking": r_loss}

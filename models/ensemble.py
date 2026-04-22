"""
多策略融合模块 — Mixture of Experts (MoE)
- Expert 1: 因子择时信号 (FactorTimingTFT)
- Expert 2: GAT行业轮动信号 (TemporalGAT)
- Expert 3: 简单动量/均值回归 baseline
- Gating Network: 以 regime 状态向量 z 为输入, 动态分配权重
"""
import logging
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config.settings import EnsembleConfig

logger = logging.getLogger(__name__)


class MomentumMeanReversionBaseline(nn.Module):
    """
    Expert 3: 简单动量+均值回归信号
    不使用神经网络, 直接用规则计算
    """

    def __init__(self, n_assets: int, momentum_weight: float = 0.6):
        super().__init__()
        self.n_assets = n_assets
        self.momentum_weight = momentum_weight
        # 可学习的动量和均值回归权重
        self.alpha = nn.Parameter(torch.tensor(momentum_weight))

    def forward(self, recent_returns: torch.Tensor) -> torch.Tensor:
        """
        recent_returns: [B, n_lookback, n_assets] 近期各资产收益率
        返回: [B, n_assets] 信号分数
        """
        # 动量: 近20期累计收益
        momentum = recent_returns[:, -20:, :].sum(dim=1)  # [B, N]

        # 均值回归: 近5期 vs 近60期, 偏离越大越倾向回归
        short_mom = recent_returns[:, -5:, :].sum(dim=1)
        long_mom = recent_returns[:, -60:, :].sum(dim=1) if recent_returns.size(1) >= 60 else momentum
        mean_rev = -(short_mom - long_mom)  # 短期涨太多 -> 看空

        alpha = torch.sigmoid(self.alpha)
        signal = alpha * momentum + (1 - alpha) * mean_rev

        return signal


class GatingNetwork(nn.Module):
    """
    Gating Network: 根据 regime 状态动态分配各 expert 的权重
    """

    def __init__(self, regime_dim: int, n_experts: int, hidden_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(regime_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, n_experts),
        )
        # 温度参数 (控制权重分配的集中度)
        self.temperature = nn.Parameter(torch.tensor(1.0))

    def forward(self, regime_z: torch.Tensor) -> torch.Tensor:
        """
        regime_z: [B, regime_dim]
        返回: [B, n_experts] softmax权重
        """
        logits = self.net(regime_z)
        weights = F.softmax(logits / self.temperature.clamp(min=0.1), dim=-1)
        return weights


class MixtureOfExperts(nn.Module):
    """
    MoE策略融合: 动态加权多个expert的输出
    """

    def __init__(self, cfg: EnsembleConfig, n_assets: int):
        super().__init__()
        self.cfg = cfg
        self.n_assets = n_assets

        # Gating network
        self.gating = GatingNetwork(cfg.regime_dim, cfg.n_experts, cfg.gating_hidden_dim)

        # Expert signal投影 (将各expert的输出统一到同一空间)
        self.expert_projectors = nn.ModuleList([
            nn.Sequential(
                nn.Linear(n_assets, n_assets),
                nn.Tanh(),
            )
            for _ in range(cfg.n_experts)
        ])

        # 最终输出投影
        self.output_proj = nn.Sequential(
            nn.Linear(n_assets, n_assets),
            nn.Tanh(),
        )

    def forward(
        self,
        expert_signals: List[torch.Tensor],  # list of [B, n_assets]
        regime_z: torch.Tensor,               # [B, regime_dim]
    ) -> Dict[str, torch.Tensor]:
        """
        expert_signals: 各expert的原始信号 [B, n_assets] x n_experts
        regime_z: regime状态向量 [B, regime_dim]
        返回: 融合后的信号 + gating权重 (用于可解释性)
        """
        B = regime_z.size(0)

        # 计算gating权重
        weights = self.gating(regime_z)  # [B, n_experts]

        # 投影各expert信号
        projected = []
        for i, (signal, proj) in enumerate(zip(expert_signals, self.expert_projectors)):
            projected.append(proj(signal))  # [B, n_assets]

        # 加权融合
        stacked = torch.stack(projected, dim=1)  # [B, n_experts, n_assets]
        weights_expanded = weights.unsqueeze(-1)  # [B, n_experts, 1]
        fused = (stacked * weights_expanded).sum(dim=1)  # [B, n_assets]

        # 最终投影
        output = self.output_proj(fused)

        return {
            "signal": output,          # [B, n_assets]
            "expert_weights": weights,  # [B, n_experts] 可解释性
            "expert_signals": projected,
        }


class EnsembleStrategy:
    """
    策略层: 整合所有模型的推理流程
    """

    def __init__(
        self,
        cfg: EnsembleConfig,
        n_assets: int,
        factor_timing_model=None,
        sector_gat_model=None,
        regime_model=None,
    ):
        self.cfg = cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.factor_timing = factor_timing_model
        self.sector_gat = sector_gat_model
        self.regime_vae = regime_model

        self.baseline = MomentumMeanReversionBaseline(n_assets).to(self.device)
        self.moe = MixtureOfExperts(cfg, n_assets).to(self.device)

    @torch.no_grad()
    def generate_signals(
        self,
        factor_timing_input: Optional[torch.Tensor] = None,
        sector_gat_input: Optional[Dict] = None,
        regime_input: Optional[torch.Tensor] = None,
        recent_returns: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """生成综合信号"""
        expert_signals = []

        # Expert 1: 因子择时
        if self.factor_timing is not None and factor_timing_input is not None:
            self.factor_timing.eval()
            ft_out = self.factor_timing(factor_timing_input)
            expert_signals.append(ft_out["point_pred"])
        else:
            # placeholder
            B = recent_returns.size(0) if recent_returns is not None else 1
            expert_signals.append(torch.zeros(B, self.moe.n_assets, device=self.device))

        # Expert 2: GAT行业轮动
        if self.sector_gat is not None and sector_gat_input is not None:
            self.sector_gat.eval()
            gat_out = self.sector_gat(**sector_gat_input)
            expert_signals.append(gat_out["scores"])
        else:
            B = expert_signals[0].size(0)
            expert_signals.append(torch.zeros(B, self.moe.n_assets, device=self.device))

        # Expert 3: 动量/均值回归 baseline
        if recent_returns is not None:
            baseline_signal = self.baseline(recent_returns)
            expert_signals.append(baseline_signal)
        else:
            B = expert_signals[0].size(0)
            expert_signals.append(torch.zeros(B, self.moe.n_assets, device=self.device))

        # Regime状态
        if self.regime_vae is not None and regime_input is not None:
            self.regime_vae.eval()
            regime_out = self.regime_vae(regime_input)
            regime_z = regime_out["z"]
        else:
            B = expert_signals[0].size(0)
            regime_z = torch.zeros(B, self.cfg.regime_dim, device=self.device)

        # MoE融合
        output = self.moe(expert_signals, regime_z)

        return output

    def get_expert_contribution(self, output: Dict) -> Dict[str, float]:
        """分析各expert的贡献度"""
        weights = output["expert_weights"].mean(dim=0).cpu().numpy()
        return {
            "factor_timing_weight": float(weights[0]),
            "sector_rotation_weight": float(weights[1]),
            "momentum_baseline_weight": float(weights[2]),
        }

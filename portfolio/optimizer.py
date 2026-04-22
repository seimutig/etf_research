"""
组合优化模块
- 均值方差优化 (带收缩估计的协方差矩阵)
- Risk Parity
- Conditional优化 (根据regime调整风险预算)
- 换手率约束 + 交易成本
"""
import logging
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.optimize import minimize

from config.settings import BacktestConfig

logger = logging.getLogger(__name__)


class PortfolioOptimizer:
    """组合优化器"""

    def __init__(self, cfg: BacktestConfig = BacktestConfig()):
        self.cfg = cfg

    # ──────────────── 均值方差优化 ────────────────

    def mean_variance(
        self,
        expected_returns: np.ndarray,  # [N]
        cov_matrix: np.ndarray,        # [N, N]
        risk_aversion: float = 1.0,
        prev_weights: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        均值方差优化 (带约束)
        max: mu'w - (gamma/2) * w'Sigma*w - tc * |w - w_prev|
        """
        N = len(expected_returns)

        # 收缩估计 (Ledoit-Wolf)
        cov = self._shrink_covariance(cov_matrix)

        def objective(w):
            ret = expected_returns @ w
            risk = w @ cov @ w
            cost = 0
            if prev_weights is not None:
                turnover = np.abs(w - prev_weights).sum()
                cost = self.cfg.transaction_cost * turnover
            return -(ret - risk_aversion * 0.5 * risk - cost)

        # 约束
        constraints = [
            {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},  # 权重和为1
        ]

        # 换手率约束
        if prev_weights is not None:
            constraints.append({
                "type": "ineq",
                "fun": lambda w: self.cfg.max_turnover - np.abs(w - prev_weights).sum(),
            })

        # 边界: [0, max_weight_single]
        bounds = [(0, self.cfg.max_weight_single)] * N

        # 初始值
        w0 = prev_weights if prev_weights is not None else np.ones(N) / N

        result = minimize(
            objective, w0, method="SLSQP",
            bounds=bounds, constraints=constraints,
            options={"maxiter": 500, "ftol": 1e-10},
        )

        if result.success:
            return result.x
        else:
            logger.warning(f"均值方差优化未收敛: {result.message}")
            return w0

    # ──────────────── Risk Parity ────────────────

    def risk_parity(
        self,
        cov_matrix: np.ndarray,
        risk_budget: Optional[np.ndarray] = None,
        prev_weights: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        风险平价: 每个资产贡献相同的组合风险
        可选: risk_budget 指定不等的风险预算
        """
        N = cov_matrix.shape[0]
        cov = self._shrink_covariance(cov_matrix)

        if risk_budget is None:
            risk_budget = np.ones(N) / N

        def objective(w):
            portfolio_var = w @ cov @ w
            if portfolio_var < 1e-12:
                return 0
            portfolio_vol = np.sqrt(portfolio_var)
            # 每个资产的风险贡献
            marginal_risk = cov @ w
            risk_contrib = w * marginal_risk / portfolio_vol
            # 目标: 风险贡献 = risk_budget * total_risk
            target_contrib = risk_budget * portfolio_vol
            return np.sum((risk_contrib - target_contrib) ** 2)

        constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

        if prev_weights is not None:
            constraints.append({
                "type": "ineq",
                "fun": lambda w: self.cfg.max_turnover - np.abs(w - prev_weights).sum(),
            })

        bounds = [(0.001, self.cfg.max_weight_single)] * N
        w0 = prev_weights if prev_weights is not None else np.ones(N) / N

        result = minimize(
            objective, w0, method="SLSQP",
            bounds=bounds, constraints=constraints,
            options={"maxiter": 500},
        )

        if result.success:
            w = result.x
            w = w / w.sum()
            return w
        else:
            logger.warning(f"Risk Parity优化未收敛: {result.message}")
            return w0

    # ──────────────── Conditional优化 ────────────────

    def conditional_optimize(
        self,
        expected_returns: np.ndarray,
        cov_matrix: np.ndarray,
        regime_state: np.ndarray,  # regime概率或状态向量
        prev_weights: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Regime-conditional 优化
        - 扩张期: 更激进 (高risk aversion -> 低)
        - 收缩期: 更保守 (低risk aversion -> 高)
        """
        # 根据regime状态调整风险厌恶系数
        if len(regime_state) >= 3:
            # 假设 state[0]=扩张, state[1]=过渡, state[2]=收缩
            p_expand = regime_state[0] if len(regime_state) > 0 else 0.33
            p_contract = regime_state[2] if len(regime_state) > 2 else 0.33

            # 扩张期降低风险厌恶, 收缩期提高
            risk_aversion = 0.5 + 2.0 * p_contract - 1.0 * p_expand
            risk_aversion = np.clip(risk_aversion, 0.2, 3.0)
        else:
            risk_aversion = 1.0

        # 收缩期调整风险预算 (降低高波动资产的配置)
        if len(regime_state) >= 3 and regime_state[2] > 0.5:
            # 收缩期: 用Risk Parity替代MVO
            vols = np.sqrt(np.diag(cov_matrix))
            risk_budget = 1.0 / (vols + 1e-8)
            risk_budget = risk_budget / risk_budget.sum()
            weights = self.risk_parity(cov_matrix, risk_budget, prev_weights)
        else:
            weights = self.mean_variance(expected_returns, cov_matrix, risk_aversion, prev_weights)

        return weights

    # ──────────────── 信号 -> 最优权重 ────────────────

    def signal_to_weights(
        self,
        signal_scores: np.ndarray,
        cov_matrix: np.ndarray,
        method: str = "signal_tilt",
        prev_weights: Optional[np.ndarray] = None,
        regime_state: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        从模型信号分数生成最终投资组合权重
        method:
          - 'signal_tilt': 信号作为expected return, 做MVO
          - 'risk_parity': 纯RP (忽略信号)
          - 'conditional': regime-aware优化
          - 'top_k': 选信号最强的K个等权配置
        """
        N = len(signal_scores)

        if method == "signal_tilt":
            return self.mean_variance(signal_scores, cov_matrix, prev_weights=prev_weights)

        elif method == "risk_parity":
            # 用信号调整风险预算
            signal_exp = np.exp(signal_scores - signal_scores.max())
            risk_budget = signal_exp / signal_exp.sum()
            return self.risk_parity(cov_matrix, risk_budget, prev_weights)

        elif method == "conditional":
            if regime_state is None:
                regime_state = np.array([0.33, 0.34, 0.33])
            return self.conditional_optimize(signal_scores, cov_matrix, regime_state, prev_weights)

        elif method == "top_k":
            k = max(3, N // 5)  # top 20%
            top_idx = np.argsort(signal_scores)[-k:]
            weights = np.zeros(N)
            weights[top_idx] = 1.0 / k
            # 换手率约束
            if prev_weights is not None:
                turnover = np.abs(weights - prev_weights).sum()
                if turnover > self.cfg.max_turnover:
                    blend = self.cfg.max_turnover / max(turnover, 1e-8)
                    weights = blend * weights + (1 - blend) * prev_weights
                    weights = weights / weights.sum()
            return weights

        else:
            raise ValueError(f"未知方法: {method}")

    # ──────────────── 工具方法 ────────────────

    @staticmethod
    def _shrink_covariance(cov: np.ndarray, shrinkage: float = 0.1) -> np.ndarray:
        """Ledoit-Wolf类型的收缩估计"""
        N = cov.shape[0]
        # 目标: 对角矩阵 (各资产独立)
        target = np.diag(np.diag(cov))
        return (1 - shrinkage) * cov + shrinkage * target

    @staticmethod
    def estimate_covariance(returns: np.ndarray, method: str = "exponential", halflife: int = 26) -> np.ndarray:
        """
        估计协方差矩阵
        returns: [T, N] 收益率矩阵
        """
        T, N = returns.shape
        returns_clean = np.nan_to_num(returns)

        if method == "exponential":
            # 指数加权协方差
            weights = np.exp(-np.log(2) / halflife * np.arange(T)[::-1])
            weights = weights / weights.sum()
            mean = (returns_clean.T * weights).sum(axis=1)
            centered = returns_clean - mean
            cov = (centered.T * weights) @ centered
        elif method == "sample":
            cov = np.cov(returns_clean, rowvar=False)
        else:
            cov = np.cov(returns_clean, rowvar=False)

        # 确保正定
        eigvals = np.linalg.eigvalsh(cov)
        if eigvals.min() < 0:
            cov += (-eigvals.min() + 1e-6) * np.eye(N)

        return cov

    def apply_transaction_cost(
        self,
        new_weights: np.ndarray,
        prev_weights: np.ndarray,
    ) -> float:
        """计算交易成本"""
        turnover = np.abs(new_weights - prev_weights).sum()
        cost = turnover * (self.cfg.transaction_cost + self.cfg.slippage)
        return cost

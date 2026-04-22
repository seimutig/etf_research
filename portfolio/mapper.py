"""
因子-ETF映射模块
- 维护因子暴露矩阵 B: [n_etf, n_factors]
- 从因子信号反推ETF权重: w_etf = B^T @ w_factor
- 支持约束: 单ETF权重上限、行业暴露上限
"""
import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from config.settings import ETF_UNIVERSE, SECTOR_ETFS, BacktestConfig

logger = logging.getLogger(__name__)


class FactorETFMapper:
    """
    因子 -> ETF 权重映射
    核心: 每个ETF对因子的暴露矩阵 B
    """

    def __init__(self, etf_codes: List[str], factor_names: List[str]):
        self.etf_codes = etf_codes
        self.factor_names = factor_names
        self.n_etf = len(etf_codes)
        self.n_factors = len(factor_names)

        # 构建ETF-因子暴露矩阵
        self.exposure_matrix = self._build_exposure_matrix()

    def _build_exposure_matrix(self) -> np.ndarray:
        """
        构建因子暴露矩阵 B: [n_etf, n_factors]
        每个ETF对每个因子的暴露度
        """
        # 建立因子名到ETF的映射
        etf_lookup = {e["code"]: e for e in ETF_UNIVERSE}
        factor_to_idx = {f: i for i, f in enumerate(self.factor_names)}

        B = np.zeros((self.n_etf, self.n_factors))

        for i, code in enumerate(self.etf_codes):
            if code not in etf_lookup:
                continue
            etf = etf_lookup[code]
            sub = etf["sub"]

            # 直接暴露: 如果因子名和ETF子类别匹配
            if sub in factor_to_idx:
                B[i, factor_to_idx[sub]] = 1.0

            # 宽基ETF对多个风格因子有暴露
            category = etf["category"]
            if category == "broad":
                for f_name in ["dividend", "value", "growth"]:
                    if f_name in factor_to_idx:
                        B[i, factor_to_idx[f_name]] = 0.3

        # 归一化: 每行归一化，确保暴露度和为1
        row_sums = B.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        B = B / row_sums

        logger.info(f"因子暴露矩阵: [{self.n_etf}, {self.n_factors}], 非零比例: {(B > 0).mean():.2%}")
        return B

    def update_exposure_from_returns(
        self,
        etf_returns: pd.DataFrame,
        factor_returns: pd.DataFrame,
        window: int = 52,
    ) -> np.ndarray:
        """
        基于收益率回归更新因子暴露矩阵 (动态)
        使用滚动回归: r_etf = B @ r_factor + epsilon
        """
        common_dates = etf_returns.index.intersection(factor_returns.index)
        if len(common_dates) < window:
            return self.exposure_matrix

        etf_arr = etf_returns.loc[common_dates].tail(window).values  # [T, n_etf]
        factor_arr = factor_returns.loc[common_dates].tail(window).values  # [T, n_factors]

        # OLS: B = (F'F)^{-1} F' R
        FtF = factor_arr.T @ factor_arr
        FtR = factor_arr.T @ etf_arr

        try:
            # 加正则化
            reg = np.eye(self.n_factors) * 0.01
            B_new = np.linalg.solve(FtF + reg, FtR).T  # [n_etf, n_factors]
            # Clip负暴露
            B_new = np.clip(B_new, 0, None)
            # 归一化
            row_sums = B_new.sum(axis=1, keepdims=True)
            row_sums[row_sums == 0] = 1.0
            B_new = B_new / row_sums
            self.exposure_matrix = B_new
        except np.linalg.LinAlgError:
            logger.warning("暴露矩阵回归失败, 保持原矩阵")

        return self.exposure_matrix

    def factor_to_etf_weights(
        self,
        factor_signals: np.ndarray,
        cfg: BacktestConfig = BacktestConfig(),
    ) -> np.ndarray:
        """
        从因子信号映射到ETF权重
        factor_signals: [n_factors] 各因子的信号强度
        返回: [n_etf] ETF权重
        """
        # w_etf = B @ w_factor (暴露矩阵转置映射)
        raw_weights = self.exposure_matrix @ factor_signals  # [n_etf]

        # 归一化到权重
        weights = self._normalize_weights(raw_weights, cfg)

        return weights

    def sector_scores_to_etf_weights(
        self,
        sector_scores: np.ndarray,
        sector_names: List[str],
        cfg: BacktestConfig = BacktestConfig(),
    ) -> np.ndarray:
        """
        从行业排序分数映射到ETF权重
        sector_scores: [n_sectors] 各行业的分数
        """
        etf_lookup = {e["code"]: e for e in ETF_UNIVERSE}
        score_map = dict(zip(sector_names, sector_scores))

        raw_weights = np.zeros(self.n_etf)
        for i, code in enumerate(self.etf_codes):
            if code in etf_lookup:
                sub = etf_lookup[code]["sub"]
                if sub in score_map:
                    raw_weights[i] = score_map[sub]

        weights = self._normalize_weights(raw_weights, cfg)
        return weights

    def _normalize_weights(
        self,
        raw_weights: np.ndarray,
        cfg: BacktestConfig,
    ) -> np.ndarray:
        """权重归一化 + 约束"""
        # 只做多 (权重非负)
        weights = np.maximum(raw_weights, 0)

        # 单ETF权重上限
        weights = np.minimum(weights, cfg.max_weight_single)

        # 归一化使权重和为1
        total = weights.sum()
        if total > 0:
            weights = weights / total
        else:
            # 等权
            weights = np.ones(self.n_etf) / self.n_etf

        # 再次检查单ETF上限 (归一化后可能超)
        weights = np.minimum(weights, cfg.max_weight_single)
        if weights.sum() > 0:
            weights = weights / weights.sum()

        return weights

    def combine_signals(
        self,
        factor_signals: Optional[np.ndarray] = None,
        sector_signals: Optional[np.ndarray] = None,
        sector_names: Optional[List[str]] = None,
        ensemble_signal: Optional[np.ndarray] = None,
        weights_scheme: str = "ensemble",
        cfg: BacktestConfig = BacktestConfig(),
    ) -> np.ndarray:
        """
        综合多个信号源, 生成最终ETF权重
        """
        if weights_scheme == "ensemble" and ensemble_signal is not None:
            return self._normalize_weights(ensemble_signal, cfg)

        all_weights = []

        if factor_signals is not None:
            w = self.factor_to_etf_weights(factor_signals, cfg)
            all_weights.append(w)

        if sector_signals is not None and sector_names is not None:
            w = self.sector_scores_to_etf_weights(sector_signals, sector_names, cfg)
            all_weights.append(w)

        if not all_weights:
            return np.ones(self.n_etf) / self.n_etf

        # 等权平均
        combined = np.mean(all_weights, axis=0)
        return self._normalize_weights(combined, cfg)

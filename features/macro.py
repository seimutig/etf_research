"""
宏观因子计算模块
关键原则: 不使用原始level值，全部使用变换后的信号
- 同比/环比变化率
- 相对历史分位数位置 (rolling percentile rank)
- 趋势方向 (一阶差分符号)
- 加速度 (二阶差分)
"""
import logging
from typing import Dict, List

import numpy as np
import pandas as pd

from config.settings import FeatureConfig

logger = logging.getLogger(__name__)


class MacroFeatures:
    """宏观因子生成器"""

    def __init__(self, cfg: FeatureConfig = FeatureConfig()):
        self.cfg = cfg

    def compute_all(self, macro_df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """
        从日频宏观DataFrame计算所有衍生因子
        输入: macro_df  index=date, columns=[cn_10y_yield, shibor_on, cpi, pmi, ...]
        输出: dict of Series/DataFrame, key为因子名
        """
        features = {}

        for col in macro_df.columns:
            series = macro_df[col].dropna()
            if len(series) < 60:
                logger.warning(f"宏观指标 {col} 数据不足60条, 跳过")
                continue

            # ── 变化率 ──
            # 对接近零的序列使用差分代替pct_change，避免除零产生inf
            for period in self.cfg.macro_diff_periods:
                if series.abs().median() < 0.1:
                    # 绝对水平很低(如CPI同比≈0%)，用差分代替比率
                    features[f"{col}_chg_{period}d"] = series.diff(period)
                else:
                    chg = series.pct_change(period)
                    chg = chg.replace([np.inf, -np.inf], np.nan)
                    features[f"{col}_chg_{period}d"] = chg

            # ── Rolling Percentile Rank (分位数位置) ──
            features[f"{col}_pctrank"] = self._rolling_percentile_rank(
                series, self.cfg.macro_rolling_window
            )

            # ── 趋势方向 (一阶差分符号) ──
            diff1 = series.diff(20)  # 用20日变化的符号, 避免日频噪声
            features[f"{col}_trend"] = np.sign(diff1)

            # ── 加速度 (二阶差分) ──
            diff2 = diff1.diff(20)
            features[f"{col}_accel"] = diff2

            # ── Z-score (滚动标准化) ──
            roll_mean = series.rolling(self.cfg.macro_rolling_window, min_periods=60).mean()
            roll_std = series.rolling(self.cfg.macro_rolling_window, min_periods=60).std()
            roll_std = roll_std.replace(0, np.nan)
            features[f"{col}_zscore"] = (series - roll_mean) / roll_std

        # ── 组合衍生因子 ──
        # 期限利差变化 (如果有)
        if "term_spread" in macro_df.columns:
            ts = macro_df["term_spread"]
            features["term_spread_chg_20d"] = ts.diff(20)
            features["term_spread_pctrank"] = self._rolling_percentile_rank(
                ts, self.cfg.macro_rolling_window
            )

        # CPI-PPI剪刀差 (如果有)
        if "ppi_cpi_spread" in macro_df.columns:
            spread = macro_df["ppi_cpi_spread"]
            features["ppi_cpi_spread_chg"] = spread.diff(20)
            features["ppi_cpi_spread_zscore"] = self._rolling_zscore(
                spread, self.cfg.macro_rolling_window
            )

        # 货币-信用象限 (M2 vs 信用利差方向)
        if "m2_yoy" in macro_df.columns and "cn_10y_yield" in macro_df.columns:
            m2_trend = np.sign(macro_df["m2_yoy"].diff(20))
            yield_trend = np.sign(macro_df["cn_10y_yield"].diff(20))
            # 四象限: 宽货币紧信用=1, 宽货币宽信用=2, etc.
            features["money_credit_regime"] = m2_trend * 2 + yield_trend

        # 合并为DataFrame
        result_df = pd.DataFrame(features)
        result_df.index = macro_df.index[: len(result_df)] if len(result_df) != len(macro_df) else macro_df.index

        # 对齐index
        result_df = result_df.reindex(macro_df.index)

        logger.info(f"宏观因子计算完成: {len([k for k in features])} 个因子")
        return features

    def to_weekly(self, features: Dict[str, pd.Series]) -> Dict[str, pd.Series]:
        """日频因子转周频"""
        weekly = {}
        for name, s in features.items():
            if isinstance(s, pd.Series):
                weekly[name] = s.resample("W-FRI").last()
            elif isinstance(s, pd.DataFrame):
                weekly[name] = s.resample("W-FRI").last()
        return weekly

    @staticmethod
    def _rolling_percentile_rank(series: pd.Series, window: int) -> pd.Series:
        """滚动分位数排名: 当前值在过去window期中的百分位位置"""
        def pct_rank(x):
            if len(x) < 2 or np.isnan(x[-1]):
                return np.nan
            return (x[:-1] < x[-1]).mean()

        return series.rolling(window, min_periods=60).apply(pct_rank, raw=True)

    @staticmethod
    def _rolling_zscore(series: pd.Series, window: int) -> pd.Series:
        """滚动Z-Score"""
        roll_mean = series.rolling(window, min_periods=60).mean()
        roll_std = series.rolling(window, min_periods=60).std().replace(0, np.nan)
        return (series - roll_mean) / roll_std

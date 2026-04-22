"""
跨资产因子计算模块
- 商品领先信号: 南华工业品 -> 周期股ETF
- 利率领先信号: 期限利差变化 -> 金融/成长风格切换
- 汇率信号: 美元指数强弱 -> 出口链/内需链切换
"""
import logging
from typing import Dict

import numpy as np
import pandas as pd

from config.settings import FeatureConfig

logger = logging.getLogger(__name__)


class CrossAssetFeatures:
    """跨资产因子生成器"""

    def __init__(self, cfg: FeatureConfig = FeatureConfig()):
        self.cfg = cfg

    def compute_all(
        self,
        cross_df: pd.DataFrame,
        macro_df: pd.DataFrame,
    ) -> Dict[str, pd.Series]:
        """
        计算跨资产领先/同步信号
        cross_df: index=date, columns=[nh_commodity, vix, ...]
        macro_df: index=date, columns=[cn_10y_yield, term_spread, ...]
        """
        features = {}

        # ── 商品领先信号 ──
        if "nh_commodity" in cross_df.columns:
            nh = cross_df["nh_commodity"]
            # 商品动量 (多窗口)
            for w in [5, 10, 20, 60]:
                features[f"commodity_mom_{w}d"] = nh.pct_change(w)
            # 商品波动率
            nh_ret = np.log(nh / nh.shift(1))
            features["commodity_vol"] = nh_ret.rolling(20).std() * np.sqrt(252)
            # 商品趋势强度
            features["commodity_trend"] = np.sign(nh.diff(20))
            # 商品相对位置 (rolling percentile)
            features["commodity_pctrank"] = self._rolling_percentile_rank(nh, 252)

        # ── VIX 恐慌信号 ──
        if "vix" in cross_df.columns:
            vix = cross_df["vix"]
            # VIX level 的分位数
            features["vix_pctrank"] = self._rolling_percentile_rank(vix, 252)
            # VIX 变化率
            features["vix_chg_5d"] = vix.pct_change(5)
            features["vix_chg_20d"] = vix.pct_change(20)
            # VIX term structure proxy (用短期变化 vs 长期变化)
            features["vix_term"] = vix.pct_change(5) - vix.pct_change(60)

        # ── 利率领先信号 ──
        if "cn_10y_yield" in macro_df.columns:
            y10 = macro_df["cn_10y_yield"]
            # 利率动量
            features["yield_mom_20d"] = y10.diff(20)
            features["yield_mom_60d"] = y10.diff(60)
            # 利率分位数
            features["yield_pctrank"] = self._rolling_percentile_rank(y10, 252)

        if "term_spread" in macro_df.columns:
            ts = macro_df["term_spread"]
            # 期限利差动量 (金融/成长风格切换的领先指标)
            features["term_spread_mom"] = ts.diff(20)
            # 期限利差方向
            features["term_spread_direction"] = np.sign(ts.diff(20))
            # 期限利差分位数
            features["term_spread_pctrank"] = self._rolling_percentile_rank(ts, 252)

        # ── Shibor 流动性信号 ──
        if "shibor_on" in macro_df.columns:
            shibor = macro_df["shibor_on"]
            features["shibor_chg_5d"] = shibor.diff(5)
            features["shibor_chg_20d"] = shibor.diff(20)
            features["shibor_pctrank"] = self._rolling_percentile_rank(shibor, 252)
            # 流动性紧张程度 (shibor z-score)
            roll_mean = shibor.rolling(252, min_periods=60).mean()
            roll_std = shibor.rolling(252, min_periods=60).std().replace(0, np.nan)
            features["shibor_zscore"] = (shibor - roll_mean) / roll_std

        # ── 跨资产动量扩散 ──
        # 同时有商品和利率数据时，构造跨资产动量扩散指标
        mom_signals = []
        if "nh_commodity" in cross_df.columns:
            mom_signals.append(np.sign(cross_df["nh_commodity"].pct_change(20)))
        if "cn_10y_yield" in macro_df.columns:
            mom_signals.append(-np.sign(macro_df["cn_10y_yield"].diff(20)))  # 利率下行利好
        if "vix" in cross_df.columns:
            mom_signals.append(-np.sign(cross_df["vix"].pct_change(20)))  # VIX下行利好

        if len(mom_signals) >= 2:
            # 跨资产动量一致性: 多少个资产类别同向
            aligned = sum(mom_signals)
            features["cross_asset_momentum_breadth"] = aligned / len(mom_signals)

        logger.info(f"跨资产因子计算完成: {len(features)} 个因子")
        return features

    def to_weekly(self, features: Dict[str, pd.Series]) -> Dict[str, pd.Series]:
        """日频因子转周频"""
        weekly = {}
        for name, s in features.items():
            if isinstance(s, pd.Series):
                weekly[name] = s.resample("W-FRI").last()
        return weekly

    @staticmethod
    def _rolling_percentile_rank(series: pd.Series, window: int) -> pd.Series:
        """滚动分位数排名"""
        def pct_rank(x):
            if len(x) < 2 or np.isnan(x[-1]):
                return np.nan
            return (x[:-1] < x[-1]).mean()
        return series.rolling(window, min_periods=60).apply(pct_rank, raw=True)

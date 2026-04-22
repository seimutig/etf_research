"""
量价因子计算模块
- 动量因子: 多窗口收益率、动量加速度
- 波动因子: 已实现波动率、波动率偏度、Parkinson波动率
- 流动性因子: Amihud illiquidity、成交额变化率
- 微观结构: 涨跌比、换手率分布
- 技术因子: 均线偏离度、布林带位置、RSI
"""
import logging
from typing import Dict, List

import numpy as np
import pandas as pd

from config.settings import FeatureConfig

logger = logging.getLogger(__name__)


class PriceVolumeFeatures:
    """量价因子生成器"""

    def __init__(self, cfg: FeatureConfig = FeatureConfig()):
        self.cfg = cfg

    def compute_all(
        self,
        close: pd.DataFrame,
        high: pd.DataFrame,
        low: pd.DataFrame,
        volume: pd.DataFrame,
        amount: pd.DataFrame,
        turnover: pd.DataFrame,
    ) -> Dict[str, pd.DataFrame]:
        """
        计算所有量价因子
        输入: 宽表 [dates x etf_codes]
        输出: dict of DataFrames，key 为因子名
        """
        features = {}

        # ── 动量因子 ──
        for w in self.cfg.momentum_windows:
            features[f"mom_{w}d"] = close.pct_change(w)

        # 动量加速度: 短期动量 - 长期动量
        if len(self.cfg.momentum_windows) >= 2:
            short_w = self.cfg.momentum_windows[0]
            long_w = self.cfg.momentum_windows[-1]
            features["mom_accel"] = close.pct_change(short_w) - close.pct_change(long_w)

        # ── 波动因子 ──
        w = self.cfg.volatility_window
        daily_ret = np.log(close / close.shift(1))

        # 已实现波动率
        features["realized_vol"] = daily_ret.rolling(w).std() * np.sqrt(252)

        # 波动率偏度 (收益率偏度作为proxy)
        features["vol_skew"] = daily_ret.rolling(w).skew()

        # Parkinson波动率 (基于high-low)
        hl_ratio = np.log(high / low)
        features["parkinson_vol"] = np.sqrt(
            hl_ratio.pow(2).rolling(w).mean() / (4 * np.log(2))
        ) * np.sqrt(252)

        # 波动率变化率
        rv = daily_ret.rolling(w).std()
        features["vol_change"] = rv.pct_change(w)

        # ── 流动性因子 ──
        w = self.cfg.liquidity_window

        # Amihud illiquidity: avg(|return| / amount)
        abs_ret = daily_ret.abs()
        # 避免除零
        safe_amount = amount.replace(0, np.nan)
        amihud_daily = abs_ret / safe_amount
        features["amihud_illiq"] = amihud_daily.rolling(w).mean()

        # 成交额变化率
        features["amount_change"] = amount.rolling(w).mean().pct_change(w)

        # 成交额波动率
        features["amount_vol"] = amount.rolling(w).std() / amount.rolling(w).mean()

        # ── 微观结构 ──
        # 涨跌比: 过去N天上涨天数占比
        up_days = (daily_ret > 0).astype(float)
        features["up_ratio"] = up_days.rolling(w).mean()

        # 换手率均值
        features["turnover_mean"] = turnover.rolling(w).mean()

        # 换手率偏度
        features["turnover_skew"] = turnover.rolling(w).skew()

        # ── 技术因子 ──
        bw = self.cfg.bollinger_window

        # 均线偏离度: (price - MA) / MA
        for ma_w in [5, 10, 20, 60]:
            ma = close.rolling(ma_w).mean()
            features[f"ma_bias_{ma_w}d"] = (close - ma) / ma

        # 布林带位置: (price - lower) / (upper - lower)
        ma = close.rolling(bw).mean()
        std = close.rolling(bw).std()
        upper = ma + 2 * std
        lower = ma - 2 * std
        bb_range = upper - lower
        bb_range = bb_range.replace(0, np.nan)
        features["bollinger_pos"] = (close - lower) / bb_range

        # RSI
        features["rsi"] = self._compute_rsi(close, self.cfg.rsi_window)

        # MACD-like: 12日EMA - 26日EMA 的偏离度
        ema12 = close.ewm(span=12).mean()
        ema26 = close.ewm(span=26).mean()
        macd_line = ema12 - ema26
        features["macd_norm"] = macd_line / close  # 归一化

        logger.info(f"量价因子计算完成: {len(features)} 个因子")
        return features

    @staticmethod
    def _compute_rsi(close: pd.DataFrame, window: int) -> pd.DataFrame:
        """计算RSI"""
        delta = close.diff()
        gain = delta.clip(lower=0)
        loss = (-delta).clip(lower=0)
        avg_gain = gain.rolling(window).mean()
        avg_loss = loss.rolling(window).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        rsi = 100 - (100 / (1 + rs))
        return rsi / 100.0  # 归一化到 [0, 1]

    def to_weekly(self, features: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
        """日频因子转周频 (取每周五的值)"""
        weekly = {}
        for name, df in features.items():
            weekly[name] = df.resample("W-FRI").last()
        return weekly

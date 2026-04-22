"""
特征矩阵构建模块
- 统一接口构建特征矩阵 [T, N_etf, N_features]
- 截面标准化 (cross-sectional z-score)
- 时序标准化 (rolling z-score)
- 特征缺失率过滤
- 因子收益率计算 (用于因子择时模型的目标变量)
"""
import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config.settings import (
    ETF_UNIVERSE,
    SECTOR_ETFS,
    SUPPLY_CHAIN_EDGES,
    FeatureConfig,
    BacktestConfig,
    PROCESSED_DIR,
)
from data.processor import DataProcessor
from features.price_volume import PriceVolumeFeatures
from features.macro import MacroFeatures
from features.cross_asset import CrossAssetFeatures

logger = logging.getLogger(__name__)


class FeatureBuilder:
    """统一特征矩阵构建器"""

    def __init__(self, cfg: FeatureConfig = FeatureConfig()):
        self.cfg = cfg
        self.pv_engine = PriceVolumeFeatures(cfg)
        self.macro_engine = MacroFeatures(cfg)
        self.cross_engine = CrossAssetFeatures(cfg)

    def build_all(self) -> Dict:
        """
        构建所有模型需要的特征和目标变量
        返回:
            dict with keys:
            - factor_panel_weekly: [T_weeks, N_etf, F]   因子择时Panel输入
            - factor_returns_weekly: [T_weeks, N_etf]     因子择时目标
            - sector_node_features_weekly: [T_weeks, n_sectors, n_node_feat]  GAT节点特征
            - sector_returns_weekly: [T_weeks, n_sectors]    GAT目标
            - sector_static_edges: [2, n_edges]              产业链静态边
            - sector_dynamic_corr_weekly: [T_weeks, n_sectors, n_sectors]  动态相关性
            - macro_features_weekly: [T_weeks, n_macro_feat]  Regime输入
            - calendar_features_weekly: [T_weeks, n_cal]      日历特征
            - dates_weekly: DatetimeIndex
        """
        logger.info("开始构建特征矩阵...")

        # 1. 加载处理后的数据
        close = DataProcessor.load_processed_etf("close")
        high = DataProcessor.load_processed_etf("high")
        low = DataProcessor.load_processed_etf("low")
        volume = DataProcessor.load_processed_etf("volume")
        amount = DataProcessor.load_processed_etf("amount")
        turnover = DataProcessor.load_processed_etf("turnover")
        weekly_return = DataProcessor.load_processed_etf("weekly_return")
        macro_df = DataProcessor.load_processed_macro()
        cross_df = DataProcessor.load_processed_cross_asset()

        # 2. 量价因子 (日频 -> 周频)
        pv_features_daily = self.pv_engine.compute_all(close, high, low, volume, amount, turnover)
        pv_features_weekly = self.pv_engine.to_weekly(pv_features_daily)

        # 3. 宏观因子 (日频 -> 周频)
        macro_features_daily = self.macro_engine.compute_all(macro_df)
        macro_features_weekly = self.macro_engine.to_weekly(macro_features_daily)

        # 4. 跨资产因子 (日频 -> 周频)
        cross_features_daily = self.cross_engine.compute_all(cross_df, macro_df)
        cross_features_weekly = self.cross_engine.to_weekly(cross_features_daily)

        # 5. 构建因子择时的输入和目标
        factor_timing_data = self._build_factor_timing_data(
            pv_features_weekly, macro_features_weekly, cross_features_weekly,
            weekly_return
        )

        # 6. 构建GAT行业轮动的输入和目标
        sector_data = self._build_sector_rotation_data(
            pv_features_weekly, weekly_return, close
        )

        # 7. 构建Regime特征
        regime_data = self._build_regime_data(macro_features_weekly, cross_features_weekly)

        # 8. 日历特征
        dates_weekly = factor_timing_data["dates"]
        calendar = self._build_calendar_features(dates_weekly)

        result = {
            **factor_timing_data,
            **sector_data,
            **regime_data,
            "calendar_features_weekly": calendar,
        }

        # 保存
        self._save_features(result)
        logger.info("特征矩阵构建完成!")
        return result

    def _build_factor_timing_data(
        self,
        pv_weekly: Dict[str, pd.DataFrame],
        macro_weekly: Dict[str, pd.Series],
        cross_weekly: Dict[str, pd.Series],
        weekly_return: pd.DataFrame,
    ) -> Dict:
        """
        构建因子择时模型的 Panel 输入
        输出: [T, N_etf, F] 三维panel — 每支ETF有独立的个股特征 + 共享宏观/跨资产
        """
        etf_codes = [e["code"] for e in ETF_UNIVERSE if e["code"] in weekly_return.columns]
        etf_subs = [e["sub"] for e in ETF_UNIVERSE if e["code"] in weekly_return.columns]
        N = len(etf_codes)

        # ── 1) 个股量价因子: [T, N, n_pv] ──
        pv_names = []
        pv_list = []
        for name, df in pv_weekly.items():
            valid = [c for c in etf_codes if c in df.columns]
            if len(valid) == N:
                pv_list.append(df[etf_codes].values)  # [T_pv, N]
                pv_names.append(name)
        if pv_list:
            pv_panel = np.stack(pv_list, axis=-1)  # [T_pv, N, n_pv]
        else:
            pv_panel = np.zeros((len(weekly_return), N, 1))
            pv_names = ["dummy_pv"]
        n_pv = len(pv_names)

        # ── 2) 宏观因子 → 压缩到低维 (shared across ETFs) ──
        macro_series = []
        for name, s in macro_weekly.items():
            macro_series.append(s.rename(name))
        macro_df = pd.concat(macro_series, axis=1).ffill().fillna(0)
        macro_arr = macro_df.values.astype(np.float64)  # 用float64避免精度丢失
        # 简单PCA压缩: 取前 n_macro_pca 个主成分
        n_macro_pca = min(10, macro_arr.shape[1])
        from sklearn.decomposition import PCA
        # 清理inf/nan，再clip极端值到±10 (zscore/pctrank等特征的合理范围)
        macro_arr_clean = np.nan_to_num(macro_arr, nan=0.0, posinf=0.0, neginf=0.0)
        # clip到合理范围: 避免极端值主导PCA
        macro_arr_clean = np.clip(macro_arr_clean, -10, 10)
        # PCA只在训练期数据上fit，避免测试集信息泄露
        pca = PCA(n_components=n_macro_pca, random_state=42)
        bt_cfg = BacktestConfig()
        train_mask = macro_df.index <= pd.Timestamp(bt_cfg.train_end)
        pca.fit(macro_arr_clean[train_mask])
        macro_pca = pca.transform(macro_arr_clean)  # [T_macro, n_macro_pca]
        logger.info(f"宏观因子PCA: {macro_arr.shape[1]}维 -> {n_macro_pca}维, "
                    f"explained_var={pca.explained_variance_ratio_.sum():.3f}")

        # ── 3) 跨资产因子 (shared across ETFs) ──
        cross_series = []
        cross_names = []
        for name, s in cross_weekly.items():
            cross_series.append(s.rename(name))
            cross_names.append(name)
        cross_df = pd.concat(cross_series, axis=1).ffill().fillna(0)
        cross_arr = cross_df.values.astype(np.float64)
        # 清理inf并clip
        cross_arr = np.nan_to_num(cross_arr, nan=0.0, posinf=0.0, neginf=0.0)
        cross_arr = np.clip(cross_arr, -10, 10)
        n_cross = cross_arr.shape[1]

        # ── 4) ETF收益率 [T, N] ──
        etf_returns = weekly_return[etf_codes].copy()
        etf_returns.columns = etf_subs

        # ── 5) 对齐所有时间轴 ──
        # 所有数据的公共日期
        pv_dates = list(pv_weekly.values())[0].index if pv_weekly else weekly_return.index
        common_dates = pv_dates.intersection(macro_df.index).intersection(
            cross_df.index).intersection(etf_returns.index)
        common_dates = common_dates.sort_values()

        # 对齐
        min_len = min(len(common_dates), pv_panel.shape[0])
        common_dates = common_dates[:min_len]
        pv_panel = pv_panel[:min_len]

        # macro/cross 按日期对齐
        macro_pca_aligned = pd.DataFrame(macro_pca, index=macro_df.index).reindex(
            common_dates).ffill().fillna(0).values  # [T, n_macro_pca]
        cross_aligned = cross_df.reindex(common_dates).ffill().fillna(0).values  # [T, n_cross]
        etf_ret_arr = etf_returns.reindex(common_dates).fillna(0).values  # [T, N]

        T = len(common_dates)

        # ── 6) 拼接panel: [T, N, F] ──
        # 个股特征 pv_panel: [T, N, n_pv]
        # 共享特征: macro_pca_aligned [T, n_macro_pca] → broadcast到 [T, N, n_macro_pca]
        # 共享特征: cross_aligned [T, n_cross] → broadcast到 [T, N, n_cross]
        macro_broadcast = np.tile(macro_pca_aligned[:, np.newaxis, :], (1, N, 1))  # [T, N, n_macro_pca]
        cross_broadcast = np.tile(cross_aligned[:, np.newaxis, :], (1, N, 1))  # [T, N, n_cross]

        panel = np.concatenate([pv_panel, macro_broadcast, cross_broadcast], axis=-1)  # [T, N, F]
        # 彻底清理inf/nan并clip，避免float32 cast溢出
        panel = np.nan_to_num(panel, nan=0.0, posinf=0.0, neginf=0.0)
        panel = np.clip(panel, -1e6, 1e6)
        panel = panel.astype(np.float32)

        # 分段标准化: PV用截面z-score, 共享特征用时序z-score
        # (共享特征broadcast后N维完全相同, 截面z-score会将其清零)
        pv_part = panel[:, :, :n_pv]
        pv_part = self._cross_sectional_zscore_3d(pv_part)

        shared_part = panel[:, :, n_pv:]  # [T, N, n_shared] (N维相同)
        shared_1d = shared_part[:, 0, :]  # 取一个ETF即可 [T, n_shared]
        shared_normed = self._rolling_zscore_matrix(shared_1d, window=52)  # [T, n_shared]
        shared_normed = np.tile(shared_normed[:, np.newaxis, :], (1, N, 1))

        panel = np.concatenate([pv_part, shared_normed], axis=-1)

        n_feat = panel.shape[-1]
        logger.info(f"因子择时Panel: [{T}, {N}, {n_feat}] "
                    f"(pv={n_pv}, macro_pca={n_macro_pca}, cross={n_cross})")

        return {
            "factor_panel_weekly": panel,         # [T, N, F]
            "factor_returns_weekly": etf_ret_arr,  # [T, N]
            "factor_feature_names": pv_names + [f"macro_pc{i}" for i in range(n_macro_pca)] + cross_names,
            "factor_names": etf_subs,
            "factor_codes": etf_codes,
            "macro_pca_weekly": macro_pca_aligned,  # [T, n_macro_pca] 供GAT使用
            "dates": common_dates,
        }

    def _compute_factor_returns(
        self, weekly_return: pd.DataFrame, etf_codes: List[str]
    ) -> pd.DataFrame:
        """
        计算风格因子和行业因子的周收益率
        方法: 选取代表性ETF的收益率作为因子收益率
        """
        factor_map = {}
        for etf in ETF_UNIVERSE:
            if etf["code"] in etf_codes and etf["code"] in weekly_return.columns:
                factor_map[etf["sub"]] = etf["code"]

        factor_returns = pd.DataFrame()
        for factor_name, code in factor_map.items():
            if code in weekly_return.columns:
                factor_returns[factor_name] = weekly_return[code]

        return factor_returns

    def _build_sector_rotation_data(
        self,
        pv_weekly: Dict[str, pd.DataFrame],
        weekly_return: pd.DataFrame,
        close_daily: pd.DataFrame,
    ) -> Dict:
        """构建GAT行业轮动的输入"""
        sector_codes = [e["code"] for e in SECTOR_ETFS if e["code"] in weekly_return.columns]
        sector_subs = [e["sub"] for e in SECTOR_ETFS if e["code"] in weekly_return.columns]
        n_sectors = len(sector_codes)

        # 行业收益率
        sector_returns = weekly_return[sector_codes].copy()
        sector_returns.columns = sector_subs

        # 节点特征: 每个行业ETF的量价因子
        node_feat_names = []
        node_feat_list = []
        for name, df in pv_weekly.items():
            valid = [c for c in sector_codes if c in df.columns]
            if len(valid) == len(sector_codes):
                node_feat_list.append(df[sector_codes].values)
                node_feat_names.append(name)

        if not node_feat_list:
            logger.warning("无法构建行业节点特征")
            n_feat = 0
            dates = sector_returns.index
            node_features = np.zeros((len(dates), n_sectors, 1))
        else:
            # [n_features, T, n_sectors] -> [T, n_sectors, n_features]
            node_features = np.stack(node_feat_list, axis=-1)  # [T, n_sectors, n_feat]

        # 对齐时间
        common_dates = sector_returns.dropna(how="all").index
        min_len = min(len(common_dates), node_features.shape[0])
        common_dates = common_dates[:min_len]
        node_features = node_features[:min_len]
        sector_returns_arr = sector_returns.loc[common_dates].fillna(0).values

        # 节点特征标准化 (截面z-score)
        node_features = self._cross_sectional_zscore_3d(node_features)

        # 静态边: 产业链
        sub_to_idx = {sub: i for i, sub in enumerate(sector_subs)}
        static_edges = []
        for src, dst in SUPPLY_CHAIN_EDGES:
            if src in sub_to_idx and dst in sub_to_idx:
                static_edges.append([sub_to_idx[src], sub_to_idx[dst]])
                static_edges.append([sub_to_idx[dst], sub_to_idx[src]])  # 双向

        if static_edges:
            static_edge_index = np.array(static_edges).T  # [2, E]
        else:
            static_edge_index = np.zeros((2, 0), dtype=int)

        # 动态相关性矩阵 (基于日频收益率的滚动相关性, 降采样到周频)
        daily_ret = np.log(close_daily[sector_codes] / close_daily[sector_codes].shift(1))
        dynamic_corr = self._compute_rolling_correlation(daily_ret, window=60)

        return {
            "sector_node_features_weekly": node_features,
            "sector_returns_weekly": sector_returns_arr,
            "sector_static_edges": static_edge_index,
            "sector_dynamic_corr_weekly": dynamic_corr,
            "sector_names": sector_subs,
            "sector_dates": common_dates,
        }

    def _build_regime_data(
        self,
        macro_weekly: Dict[str, pd.Series],
        cross_weekly: Dict[str, pd.Series],
    ) -> Dict:
        """构建Regime建模的输入"""
        series_list = []
        for name, s in macro_weekly.items():
            series_list.append(s.rename(name))
        for name, s in cross_weekly.items():
            series_list.append(s.rename(name))

        if not series_list:
            return {"macro_features_weekly": np.zeros((0, 1))}

        regime_df = pd.concat(series_list, axis=1).ffill().fillna(0)

        # 过滤高缺失列
        missing_rate = regime_df.isnull().mean()
        valid = missing_rate[missing_rate < self.cfg.missing_threshold].index
        regime_df = regime_df[valid]

        # 标准化
        regime_arr = self._rolling_zscore_matrix(regime_df.values, window=52)

        return {
            "macro_features_weekly": regime_arr,
            "macro_feature_names": list(regime_df.columns),
        }

    @staticmethod
    def _build_calendar_features(dates: pd.DatetimeIndex) -> np.ndarray:
        """构建日历特征: 月份、季度、是否财报季等"""
        month = np.array([d.month for d in dates], dtype=np.float32)
        quarter = np.array([d.quarter for d in dates], dtype=np.float32)

        # 月份的sin/cos编码
        month_sin = np.sin(2 * np.pi * month / 12)
        month_cos = np.cos(2 * np.pi * month / 12)

        # 财报季标记 (1/4/7/10月)
        is_earnings = np.isin(month, [1, 4, 7, 10]).astype(np.float32)

        # 年末效应 (12月/1月)
        is_year_end = np.isin(month, [12, 1]).astype(np.float32)

        # 两会效应 (3月)
        is_lianghui = (month == 3).astype(np.float32)

        calendar = np.stack([month_sin, month_cos, is_earnings, is_year_end, is_lianghui], axis=-1)
        return calendar

    @staticmethod
    def _rolling_zscore_matrix(arr: np.ndarray, window: int = 52) -> np.ndarray:
        """对二维矩阵做逐列rolling z-score"""
        result = np.zeros_like(arr)
        for i in range(arr.shape[0]):
            start = max(0, i - window + 1)
            window_data = arr[start: i + 1]
            mean = np.nanmean(window_data, axis=0)
            std = np.nanstd(window_data, axis=0)
            std[std == 0] = 1.0
            result[i] = (arr[i] - mean) / std
        # clip极端值
        result = np.clip(result, -3, 3)
        return result

    @staticmethod
    def _cross_sectional_zscore_3d(arr: np.ndarray) -> np.ndarray:
        """对 [T, N, F] 的数组做截面标准化 (沿N维度)"""
        mean = np.nanmean(arr, axis=1, keepdims=True)
        std = np.nanstd(arr, axis=1, keepdims=True)
        std[std == 0] = 1.0
        result = (arr - mean) / std
        return np.clip(np.nan_to_num(result), -3, 3)

    @staticmethod
    def _compute_rolling_correlation(
        daily_ret: pd.DataFrame, window: int = 60
    ) -> np.ndarray:
        """计算滚动相关性矩阵, 降采样到周频"""
        # 周频采样点
        weekly_dates = daily_ret.resample("W-FRI").last().index
        n = len(daily_ret.columns)
        corr_matrices = []

        for date in weekly_dates:
            # 取date之前window天的日收益率
            mask = daily_ret.index <= date
            window_data = daily_ret[mask].tail(window)
            if len(window_data) >= 30:
                corr = window_data.corr().values
                corr = np.nan_to_num(corr)
            else:
                corr = np.eye(n)
            corr_matrices.append(corr)

        return np.array(corr_matrices)  # [T_weeks, n_sectors, n_sectors]

    def _save_features(self, result: Dict):
        """保存构建好的特征"""
        out_dir = PROCESSED_DIR / "features"
        out_dir.mkdir(parents=True, exist_ok=True)

        for key, val in result.items():
            if isinstance(val, np.ndarray):
                np.save(out_dir / f"{key}.npy", val)
            elif isinstance(val, pd.DatetimeIndex):
                pd.Series(val).to_pickle(out_dir / f"{key}.pkl")
            elif isinstance(val, list):
                pd.Series(val).to_pickle(out_dir / f"{key}.pkl")

        logger.info(f"特征已保存至 {out_dir}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    builder = FeatureBuilder()
    builder.build_all()

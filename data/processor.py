"""
数据处理管道：清洗、对齐、收益率计算、标准化
"""
import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from config.settings import ETF_UNIVERSE, RAW_DIR, PROCESSED_DIR

logger = logging.getLogger(__name__)


class DataProcessor:
    """数据清洗与处理"""

    def __init__(self):
        self.etf_dir = RAW_DIR / "etf"
        self.macro_dir = RAW_DIR / "macro"
        self.cross_asset_dir = RAW_DIR / "cross_asset"

    # ──────────────── 加载原始数据 ────────────────
    def load_raw_etf(self) -> pd.DataFrame:
        path = self.etf_dir / "etf_daily.parquet"
        df = pd.read_parquet(path)
        df["date"] = pd.to_datetime(df["date"])
        return df

    def load_raw_macro(self) -> Dict[str, pd.DataFrame]:
        result = {}
        for f in self.macro_dir.glob("*.parquet"):
            result[f.stem] = pd.read_parquet(f)
        return result

    def load_raw_cross_asset(self) -> Dict[str, pd.DataFrame]:
        result = {}
        for f in self.cross_asset_dir.glob("*.parquet"):
            result[f.stem] = pd.read_parquet(f)
        return result

    # ──────────────── ETF数据处理 ────────────────
    def process_etf(self, df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """处理ETF行情数据 -> 宽表 pivot"""
        if df is None:
            df = self.load_raw_etf()

        logger.info(f"原始ETF数据: {df.shape}, ETF数: {df['code'].nunique()}")

        # 1. 类型转换
        numeric_cols = ["open", "high", "low", "close", "volume", "amount", "turnover"]
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        # 2. 构建统一交易日历
        all_dates = df["date"].sort_values().unique()
        all_codes = sorted(df["code"].unique())
        logger.info(f"交易日范围: {all_dates[0]} ~ {all_dates[-1]}, 共{len(all_dates)}天")

        # 3. Pivot: 每个字段一个宽表
        pivots = {}
        for col in ["close", "open", "high", "low", "volume", "amount", "turnover"]:
            if col in df.columns:
                pv = df.pivot_table(index="date", columns="code", values=col, aggfunc="last")
                pv = pv.sort_index()
                pivots[col] = pv

        close = pivots["close"]

        # 4. 前向填充（停牌处理，最多填5天）
        close_filled = close.ffill(limit=5)

        # 5. 异常值检测：单日涨跌幅 > 20% 标记为NaN (ETF极少出现)
        daily_ret = close_filled.pct_change()
        mask_outlier = daily_ret.abs() > 0.20
        if mask_outlier.any().any():
            n = mask_outlier.sum().sum()
            logger.warning(f"检测到 {n} 个异常日收益率(>20%), 已标记为NaN")
            close_filled[mask_outlier] = np.nan
            close_filled = close_filled.ffill(limit=5)

        # 6. 计算收益率
        log_return = np.log(close_filled / close_filled.shift(1))

        # 7. 周频收益率（每周五收盘价 / 上周五收盘价）
        weekly_close = close_filled.resample("W-FRI").last()
        weekly_return = np.log(weekly_close / weekly_close.shift(1))

        # 8. 缺失率统计
        missing_rate = close_filled.isnull().mean()
        valid_etfs = missing_rate[missing_rate < 0.3].index.tolist()
        logger.info(f"有效ETF（缺失率<30%）: {len(valid_etfs)}/{len(all_codes)}")

        # 9. 保存处理后的数据
        result = {
            "close": close_filled,
            "open": pivots.get("open", pd.DataFrame()).reindex_like(close_filled).ffill(limit=5),
            "high": pivots.get("high", pd.DataFrame()).reindex_like(close_filled).ffill(limit=5),
            "low": pivots.get("low", pd.DataFrame()).reindex_like(close_filled).ffill(limit=5),
            "volume": pivots.get("volume", pd.DataFrame()).reindex_like(close_filled).fillna(0),
            "amount": pivots.get("amount", pd.DataFrame()).reindex_like(close_filled).fillna(0),
            "turnover": pivots.get("turnover", pd.DataFrame()).reindex_like(close_filled).fillna(0),
            "daily_return": log_return,
            "weekly_close": weekly_close,
            "weekly_return": weekly_return,
        }

        out_dir = PROCESSED_DIR / "etf"
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, data in result.items():
            data.to_parquet(out_dir / f"{name}.parquet")

        logger.info(f"ETF处理完成, 保存至 {out_dir}")
        return close_filled

    # ──────────────── 宏观数据处理 ────────────────
    @staticmethod
    def _parse_cn_date(s):
        """解析 '2026年03月份' 等中文日期格式"""
        import re
        s = str(s).strip()
        m = re.match(r"(\d{4})年(\d{1,2})月", s)
        if m:
            return pd.Timestamp(f"{m.group(1)}-{m.group(2)}-01")
        try:
            return pd.Timestamp(s)
        except:
            return pd.NaT

    def process_macro(self, raw: Optional[Dict] = None) -> pd.DataFrame:
        """将各宏观指标统一为日频时间序列DataFrame (前向填充到日频)"""
        if raw is None:
            raw = self.load_raw_macro()

        series_list = []

        # 国债收益率 (已是日频)
        if "cn_bond_yield" in raw:
            df = raw["cn_bond_yield"].copy()
            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"])
                df = df.set_index("date").sort_index()
                df = df[~df.index.duplicated(keep="last")]
                # 精确匹配：中国国债收益率10年 / 中国国债收益率2年
                for col in df.columns:
                    if col == "中国国债收益率10年":
                        series_list.append(pd.to_numeric(df[col], errors="coerce").rename("cn_10y_yield"))
                    elif col == "中国国债收益率2年":
                        series_list.append(pd.to_numeric(df[col], errors="coerce").rename("cn_2y_yield"))
                    elif col == "中国国债收益率10年-2年":
                        series_list.append(pd.to_numeric(df[col], errors="coerce").rename("term_spread_raw"))

        # Shibor
        if "shibor" in raw:
            df = raw["shibor"].copy()
            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"])
                df = df.set_index("date").sort_index()
                if "shibor_on" in df.columns:
                    series_list.append(pd.to_numeric(df["shibor_on"], errors="coerce").rename("shibor_on"))

        # CPI (月频 -> 日频)  列: 商品, 日期, 今值, 预测值, 前值
        if "cpi" in raw:
            df = raw["cpi"].copy()
            try:
                if "日期" in df.columns and "今值" in df.columns:
                    df["date"] = pd.to_datetime(df["日期"])
                    df = df.dropna(subset=["date"])
                    s = df.set_index("date")["今值"]
                    s = pd.to_numeric(s, errors="coerce").rename("cpi")
                    series_list.append(s)
                else:
                    date_col = df.columns[0]
                    val_col = df.columns[1] if len(df.columns) > 1 else None
                    if val_col:
                        df["date"] = df[date_col].apply(self._parse_cn_date)
                        df = df.dropna(subset=["date"])
                        s = df.set_index("date")[val_col]
                        s = pd.to_numeric(s, errors="coerce").rename("cpi")
                        series_list.append(s)
            except Exception as e:
                logger.warning(f"CPI处理失败: {e}")

        # PMI  列: 月份, 制造业-指数, ...
        if "pmi" in raw:
            df = raw["pmi"].copy()
            try:
                date_col = df.columns[0]
                val_col = df.columns[1] if len(df.columns) > 1 else None
                if val_col:
                    df["date"] = df[date_col].apply(self._parse_cn_date)
                    df = df.dropna(subset=["date"])
                    s = df.set_index("date")[val_col]
                    s = pd.to_numeric(s, errors="coerce").rename("pmi")
                    series_list.append(s)
            except Exception as e:
                logger.warning(f"PMI处理失败: {e}")

        # PPI  列: 月份, 当月, ...
        if "ppi" in raw:
            df = raw["ppi"].copy()
            try:
                date_col = df.columns[0]
                val_col = df.columns[1] if len(df.columns) > 1 else None
                if val_col:
                    df["date"] = df[date_col].apply(self._parse_cn_date)
                    df = df.dropna(subset=["date"])
                    s = df.set_index("date")[val_col]
                    s = pd.to_numeric(s, errors="coerce").rename("ppi")
                    series_list.append(s)
            except Exception as e:
                logger.warning(f"PPI处理失败: {e}")

        # M2  列: 月份, 货币和准货币(M2)-数量(亿元), 货币和准货币(M2)-同比增长, ...
        if "money_supply" in raw:
            df = raw["money_supply"].copy()
            try:
                date_col = df.columns[0]
                # 找M2同比增长列
                m2_col = None
                for col in df.columns:
                    if "m2" in str(col).lower() and "同比" in str(col):
                        m2_col = col
                        break
                if m2_col is None:
                    m2_col = df.columns[2] if len(df.columns) > 2 else df.columns[1]
                df["date"] = df[date_col].apply(self._parse_cn_date)
                df = df.dropna(subset=["date"])
                s = df.set_index("date")[m2_col]
                s = pd.to_numeric(s, errors="coerce").rename("m2_yoy")
                series_list.append(s)
            except Exception as e:
                logger.warning(f"M2处理失败: {e}")

        # 合并为日频DataFrame
        if not series_list:
            logger.warning("未能处理任何宏观数据")
            return pd.DataFrame()

        macro_df = pd.concat(
            [s[~s.index.duplicated(keep="last")] for s in series_list],
            axis=1,
        ).sort_index()
        # 再次去重索引
        macro_df = macro_df[~macro_df.index.duplicated(keep="last")]

        # 前向填充到日频（月频数据在发布前使用上期值）
        date_range = pd.date_range(macro_df.index.min(), macro_df.index.max(), freq="B")
        macro_df = macro_df.reindex(date_range).ffill()
        macro_df.index.name = "date"

        # 计算衍生指标
        if "cn_10y_yield" in macro_df.columns and "cn_2y_yield" in macro_df.columns:
            if "term_spread_raw" not in macro_df.columns:
                macro_df["term_spread"] = macro_df["cn_10y_yield"].values - macro_df["cn_2y_yield"].values
            else:
                macro_df["term_spread"] = macro_df["term_spread_raw"]
                macro_df = macro_df.drop(columns=["term_spread_raw"])

        if "cpi" in macro_df.columns and "ppi" in macro_df.columns:
            macro_df["ppi_cpi_spread"] = macro_df["ppi"].values - macro_df["cpi"].values

        # 保存
        out_path = PROCESSED_DIR / "macro" / "macro_daily.parquet"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        macro_df.to_parquet(out_path)
        logger.info(f"宏观数据处理完成: {macro_df.shape}, 列={list(macro_df.columns)}")

        return macro_df

    # ──────────────── 跨资产数据处理 ────────────────
    def process_cross_asset(self, raw: Optional[Dict] = None) -> pd.DataFrame:
        """处理跨资产参考数据"""
        if raw is None:
            raw = self.load_raw_cross_asset()

        series_list = []

        # 铜期货 (商品周期-全球定价)
        if "copper" in raw:
            df = raw["copper"].copy()
            try:
                if "date" in df.columns:
                    df["date"] = pd.to_datetime(df["date"])
                    df = df.set_index("date").sort_index()
                    if "close" in df.columns:
                        series_list.append(pd.to_numeric(df["close"], errors="coerce").rename("copper"))
                    if "open_interest" in df.columns:
                        series_list.append(pd.to_numeric(df["open_interest"], errors="coerce").rename("copper_oi"))
            except Exception as e:
                logger.warning(f"铜数据处理失败: {e}")

        # 螺纹钢期货 (商品周期-中国内需)
        if "rebar" in raw:
            df = raw["rebar"].copy()
            try:
                if "date" in df.columns:
                    df["date"] = pd.to_datetime(df["date"])
                    df = df.set_index("date").sort_index()
                    if "close" in df.columns:
                        series_list.append(pd.to_numeric(df["close"], errors="coerce").rename("rebar"))
            except Exception as e:
                logger.warning(f"螺纹钢数据处理失败: {e}")

        # QVIX 中国波动率
        if "cn_vix" in raw:
            df = raw["cn_vix"].copy()
            try:
                if "date" in df.columns:
                    df["date"] = pd.to_datetime(df["date"])
                    df = df.set_index("date").sort_index()
                    col = "vix" if "vix" in df.columns else df.columns[0]
                    series_list.append(pd.to_numeric(df[col], errors="coerce").rename("cn_vix"))
            except Exception as e:
                logger.warning(f"QVIX处理失败: {e}")

        # 美元指数
        if "usd_index" in raw:
            df = raw["usd_index"].copy()
            try:
                date_col = [c for c in df.columns if "日期" in str(c) or "date" in str(c).lower()]
                val_col = [c for c in df.columns if "中行" in str(c) or "中间" in str(c) or "close" in str(c).lower()]
                if date_col:
                    df[date_col[0]] = pd.to_datetime(df[date_col[0]])
                    df = df.set_index(date_col[0]).sort_index()
                    if val_col:
                        series_list.append(pd.to_numeric(df[val_col[0]], errors="coerce").rename("usd_cny"))
                    else:
                        # 取第一列数值列
                        for c in df.columns:
                            s = pd.to_numeric(df[c], errors="coerce")
                            if s.notna().sum() > 100:
                                series_list.append(s.rename("usd_cny"))
                                break
            except Exception as e:
                logger.warning(f"美元指数处理失败: {e}")

        # LPR
        if "lpr" in raw:
            df = raw["lpr"].copy()
            try:
                if "date" in df.columns:
                    df["date"] = pd.to_datetime(df["date"])
                    df = df.set_index("date").sort_index()
                    for col in df.columns:
                        if "1Y" in str(col).upper() or "LPR1Y" in str(col).upper():
                            series_list.append(pd.to_numeric(df[col], errors="coerce").rename("lpr_1y"))
                            break
            except Exception as e:
                logger.warning(f"LPR处理失败: {e}")

        if not series_list:
            logger.warning("未能处理任何跨资产数据")
            return pd.DataFrame()

        cross_df = pd.concat(series_list, axis=1).sort_index()
        date_range = pd.date_range(cross_df.index.min(), cross_df.index.max(), freq="B")
        cross_df = cross_df.reindex(date_range).ffill()
        cross_df.index.name = "date"

        out_path = PROCESSED_DIR / "cross_asset" / "cross_asset_daily.parquet"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cross_df.to_parquet(out_path)
        logger.info(f"跨资产数据处理完成: {cross_df.shape}")

        return cross_df

    # ──────────────── 主流程 ────────────────
    def process_all(self) -> Dict[str, pd.DataFrame]:
        """一键处理所有数据"""
        logger.info("开始数据处理...")
        etf_close = self.process_etf()
        macro = self.process_macro()
        cross = self.process_cross_asset()
        logger.info("数据处理全部完成!")
        return {"etf_close": etf_close, "macro": macro, "cross_asset": cross}

    # ──────────────── 便捷加载 ────────────────
    @staticmethod
    def load_processed_etf(field: str = "close") -> pd.DataFrame:
        """加载已处理的ETF数据"""
        return pd.read_parquet(PROCESSED_DIR / "etf" / f"{field}.parquet")

    @staticmethod
    def load_processed_macro() -> pd.DataFrame:
        return pd.read_parquet(PROCESSED_DIR / "macro" / "macro_daily.parquet")

    @staticmethod
    def load_processed_cross_asset() -> pd.DataFrame:
        return pd.read_parquet(PROCESSED_DIR / "cross_asset" / "cross_asset_daily.parquet")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    processor = DataProcessor()
    processor.process_all()

"""
AKShare 数据采集模块
- ETF日频行情
- 行业指数
- 宏观经济数据
- 跨资产数据
"""
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional

import akshare as ak
import pandas as pd

from config.settings import (
    ETF_UNIVERSE,
    RAW_DIR,
    BacktestConfig,
)

logger = logging.getLogger(__name__)


class DataFetcher:
    """AKShare 数据采集器"""

    def __init__(self, start_date: str = "20170101", end_date: str = "20251231"):
        self.start_date = start_date
        self.end_date = end_date
        self.etf_dir = RAW_DIR / "etf"
        self.macro_dir = RAW_DIR / "macro"
        self.cross_asset_dir = RAW_DIR / "cross_asset"
        self.index_dir = RAW_DIR / "index"
        for d in [self.etf_dir, self.macro_dir, self.cross_asset_dir, self.index_dir]:
            d.mkdir(parents=True, exist_ok=True)

    # ──────────────── ETF 行情 ────────────────
    @staticmethod
    def _code_to_sina_symbol(code: str) -> str:
        """6位代码 -> 新浪格式(sh/sz前缀)"""
        if code.startswith(("51", "58", "56")):
            return f"sh{code}"
        else:
            return f"sz{code}"

    def fetch_etf_daily(self, code: str, name: str = "") -> Optional[pd.DataFrame]:
        """获取单支ETF的日频行情 - 优先使用新浪接口"""
        max_retries = 3
        start_dt = pd.Timestamp(self.start_date)
        end_dt = pd.Timestamp(self.end_date)

        for attempt in range(max_retries):
            try:
                sina_sym = self._code_to_sina_symbol(code)
                df = ak.fund_etf_hist_sina(symbol=sina_sym)
                if df is None or df.empty:
                    logger.warning(f"ETF {code} ({name}): 无数据")
                    return None

                # 新浪返回列: date, prevclose, open, high, low, close, volume, amount
                df["date"] = pd.to_datetime(df["date"])
                df = df[(df["date"] >= start_dt) & (df["date"] <= end_dt)]
                df = df.sort_values("date").reset_index(drop=True)
                df["code"] = code
                # 统一列（新浪无turnover列，用0填充）
                if "turnover" not in df.columns:
                    df["turnover"] = 0.0
                cols = ["date", "code", "open", "high", "low", "close",
                        "volume", "amount", "turnover"]
                df = df[[c for c in cols if c in df.columns]]
                return df
            except Exception as e:
                wait = 2.0 * (2 ** attempt)
                if attempt < max_retries - 1:
                    logger.warning(f"ETF {code} ({name}) 第{attempt+1}次失败: {e}, {wait:.0f}s后重试")
                    time.sleep(wait)
                else:
                    logger.error(f"ETF {code} ({name}) 最终失败: {e}")
        return None

    def fetch_all_etfs(self, sleep: float = 1.5) -> pd.DataFrame:
        """批量采集所有ETF行情，支持增量"""
        path = self.etf_dir / "etf_daily.parquet"
        existing_codes = set()
        existing_frames = []
        if path.exists():
            old = pd.read_parquet(path)
            existing_codes = set(old["code"].unique())
            existing_frames.append(old)
            logger.info(f"已有 {len(existing_codes)} 支ETF数据, 仅采集缺失部分")

        todo = [e for e in ETF_UNIVERSE if e["code"] not in existing_codes]
        if not todo:
            logger.info("所有ETF数据已存在, 无需采集")
            return old

        frames = []
        success, fail = 0, 0
        for i, etf in enumerate(todo):
            logger.info(f"[{i+1}/{len(todo)}] 采集 {etf['code']} {etf['name']}")
            df = self.fetch_etf_daily(etf["code"], etf["name"])
            if df is not None:
                df["name"] = etf["name"]
                df["category"] = etf["category"]
                df["sub"] = etf["sub"]
                frames.append(df)
                success += 1
                logger.info(f"  成功: {len(df)} 条")
            else:
                fail += 1
            time.sleep(sleep)

        all_frames = existing_frames + frames
        if not all_frames:
            raise RuntimeError("未采集到任何ETF数据")

        result = pd.concat(all_frames, ignore_index=True)
        result.to_parquet(path, index=False)
        total = result["code"].nunique()
        logger.info(f"ETF行情已保存: {path}  共{total}支 (本轮成功{success},失败{fail}), shape={result.shape}")
        return result

    # ──────────────── 宏观数据 ────────────────
    def fetch_macro_data(self) -> Dict[str, pd.DataFrame]:
        """采集宏观经济指标"""
        macro_data = {}

        # 1. 中国10年期国债收益率
        try:
            df = ak.bond_zh_us_rate(start_date=self.start_date[:4] + "-01-01")
            if df is not None and not df.empty:
                df = df.rename(columns={"日期": "date"})
                df["date"] = pd.to_datetime(df["date"])
                macro_data["cn_bond_yield"] = df
                logger.info(f"国债收益率: {df.shape}")
        except Exception as e:
            logger.error(f"国债收益率采集失败: {e}")

        # 2. Shibor
        try:
            df = ak.rate_interbank(
                market="上海银行同业拆借市场",
                symbol="Shibor人民币",
                indicator="隔夜",
            )
            if df is not None and not df.empty:
                df = df.rename(columns={"报告日": "date", "利率": "shibor_on"})
                df["date"] = pd.to_datetime(df["date"])
                df = df[["date", "shibor_on"]]
                macro_data["shibor"] = df
                logger.info(f"Shibor: {df.shape}")
        except Exception as e:
            logger.error(f"Shibor采集失败: {e}")

        # 3. CPI
        try:
            df = ak.macro_china_cpi_monthly()
            if df is not None and not df.empty:
                macro_data["cpi"] = df
                logger.info(f"CPI: {df.shape}")
        except Exception as e:
            logger.error(f"CPI采集失败: {e}")

        # 4. PMI
        try:
            df = ak.macro_china_pmi()
            if df is not None and not df.empty:
                macro_data["pmi"] = df
                logger.info(f"PMI: {df.shape}")
        except Exception as e:
            logger.error(f"PMI采集失败: {e}")

        # 5. 社融
        try:
            df = ak.macro_china_shrzgm()
            if df is not None and not df.empty:
                macro_data["social_finance"] = df
                logger.info(f"社融: {df.shape}")
        except Exception as e:
            logger.error(f"社融采集失败: {e}")

        # 6. M2
        try:
            df = ak.macro_china_money_supply()
            if df is not None and not df.empty:
                macro_data["money_supply"] = df
                logger.info(f"M2: {df.shape}")
        except Exception as e:
            logger.error(f"M2采集失败: {e}")

        # 7. PPI
        try:
            df = ak.macro_china_ppi()
            if df is not None and not df.empty:
                macro_data["ppi"] = df
                logger.info(f"PPI: {df.shape}")
        except Exception as e:
            logger.error(f"PPI采集失败: {e}")

        # 保存
        for name, df in macro_data.items():
            path = self.macro_dir / f"{name}.parquet"
            df.to_parquet(path, index=False)

        logger.info(f"宏观数据采集完成, 共{len(macro_data)}项")
        return macro_data

    # ──────────────── 跨资产数据 ────────────────
    def fetch_cross_asset_data(self) -> Dict[str, pd.DataFrame]:
        """采集跨资产参考数据"""
        cross_data = {}

        # 1. 工业品期货（铜+螺纹钢）替代南华综合商品指数
        # 铜 = 全球定价, 螺纹 = 中国内需, 综合反映商品周期
        for sym, label in [("CU0", "copper"), ("RB0", "rebar")]:
            try:
                df = ak.futures_main_sina(symbol=sym)
                if df is not None and not df.empty:
                    df = df.rename(columns={
                        "日期": "date", "收盘价": "close",
                        "成交量": "volume", "持仓量": "open_interest",
                    })
                    df["date"] = pd.to_datetime(df["date"])
                    start_dt = pd.Timestamp(self.start_date)
                    df = df[df["date"] >= start_dt]
                    cross_data[label] = df[["date", "close", "volume", "open_interest"]]
                    logger.info(f"{label}: {df.shape}")
            except Exception as e:
                logger.error(f"{label}采集失败: {e}")

        # 2. 50ETF波动率指数 QVIX（中国版VIX，期权隐含波动率）
        try:
            df = ak.index_option_50etf_qvix()
            if df is not None and not df.empty:
                df["date"] = pd.to_datetime(df["date"])
                cross_data["cn_vix"] = df[["date", "close"]].rename(columns={"close": "vix"})
                logger.info(f"QVIX(中国波动率): {df.shape}")
        except Exception as e:
            logger.error(f"QVIX采集失败: {e}")

        # 2. 美元指数 (通过外汇接口)
        try:
            df = ak.currency_boc_sina(symbol="美元", start_date=self.start_date, end_date=self.end_date)
            if df is not None and not df.empty:
                cross_data["usd_index"] = df
                logger.info(f"美元指数: {df.shape}")
        except Exception as e:
            logger.error(f"美元指数采集失败: {e}")

        # 3. LPR利率 (作为信用周期参考)
        try:
            df = ak.macro_china_lpr()
            if df is not None and not df.empty:
                df = df.rename(columns={"TRADE_DATE": "date"})
                df["date"] = pd.to_datetime(df["date"])
                cross_data["lpr"] = df
                logger.info(f"LPR: {df.shape}")
        except Exception as e:
            logger.error(f"LPR采集失败: {e}")

        # 保存
        for name, df in cross_data.items():
            path = self.cross_asset_dir / f"{name}.parquet"
            df.to_parquet(path, index=False)

        logger.info(f"跨资产数据采集完成, 共{len(cross_data)}项")
        return cross_data

    # ──────────────── 主流程 ────────────────
    def fetch_all(self):
        """一键采集所有数据"""
        logger.info("=" * 60)
        logger.info("开始全量数据采集")
        logger.info("=" * 60)

        logger.info("\n>>> 1/3 采集ETF行情...")
        etf_df = self.fetch_all_etfs()

        logger.info("\n>>> 2/3 采集宏观数据...")
        macro = self.fetch_macro_data()

        logger.info("\n>>> 3/3 采集跨资产数据...")
        cross = self.fetch_cross_asset_data()

        logger.info("=" * 60)
        logger.info("全量数据采集完成!")
        logger.info(f"  ETF: {etf_df.shape[0]} 行, {etf_df['code'].nunique()} 支")
        logger.info(f"  宏观: {len(macro)} 项")
        logger.info(f"  跨资产: {len(cross)} 项")
        logger.info("=" * 60)

        return {"etf": etf_df, "macro": macro, "cross_asset": cross}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    fetcher = DataFetcher()
    fetcher.fetch_all()

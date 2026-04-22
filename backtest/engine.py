"""
回测引擎
- 严格时间序列分割 (避免look-ahead bias)
- 滚动训练 (expanding window, 季度retrain)
- 交易成本 + 滑点
- 多策略并行回测
"""
import logging
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config.settings import BacktestConfig

logger = logging.getLogger(__name__)


@dataclass
class TradeRecord:
    """单次交易记录"""
    date: pd.Timestamp
    weights: np.ndarray
    returns: float  # 组合收益率
    turnover: float
    cost: float
    nav: float  # 累计净值


class BacktestEngine:
    """
    周频回测引擎
    """

    def __init__(self, cfg: BacktestConfig = BacktestConfig()):
        self.cfg = cfg

    def run(
        self,
        signal_fn: Callable,
        weekly_returns: pd.DataFrame,
        dates: pd.DatetimeIndex,
        benchmark_returns: Optional[pd.Series] = None,
        initial_capital: float = 1.0,
    ) -> Dict:
        """
        运行回测

        参数:
            signal_fn: 信号生成函数
                signature: signal_fn(t_idx, history_data) -> weights: np.ndarray [N]
                t_idx: 当前时间步索引
                history_data: 当前时间步之前的所有数据
            weekly_returns: [T, N] 周频ETF收益率
            dates: 周频日期索引
            benchmark_returns: [T] benchmark周频收益率
            initial_capital: 初始资金

        返回:
            回测结果字典
        """
        n_periods = len(dates)
        n_assets = weekly_returns.shape[1]

        # 确定回测区间
        test_start = pd.Timestamp(self.cfg.test_start)
        test_mask = dates >= test_start
        test_indices = np.where(test_mask)[0]

        if len(test_indices) == 0:
            logger.error("测试期无数据")
            return {}

        logger.info(f"回测区间: {dates[test_indices[0]]} ~ {dates[test_indices[-1]]}")
        logger.info(f"共 {len(test_indices)} 个交易周, {n_assets} 个资产")

        # 初始化
        nav = initial_capital
        prev_weights = np.zeros(n_assets)
        records = []

        for t_idx in test_indices:
            date = dates[t_idx]

            # 获取当前周的收益率
            if t_idx >= len(weekly_returns):
                break
            period_return = weekly_returns.iloc[t_idx].values  # [N]
            period_return = np.nan_to_num(period_return)

            # 信号生成 (只能看到t_idx之前的数据)
            try:
                new_weights = signal_fn(t_idx, weekly_returns.iloc[:t_idx])
            except Exception as e:
                logger.warning(f"信号生成失败 @ {date}: {e}, 保持上期权重")
                new_weights = prev_weights.copy()

            # 确保权重合法
            new_weights = np.nan_to_num(new_weights)
            new_weights = np.maximum(new_weights, 0)
            if new_weights.sum() > 0:
                new_weights = new_weights / new_weights.sum()
            else:
                new_weights = np.ones(n_assets) / n_assets

            # 换手率
            turnover = np.abs(new_weights - prev_weights).sum()

            # 换手率约束
            if turnover > self.cfg.max_turnover and prev_weights.sum() > 0:
                blend = self.cfg.max_turnover / max(turnover, 1e-8)
                new_weights = blend * new_weights + (1 - blend) * prev_weights
                new_weights = new_weights / new_weights.sum()
                turnover = np.abs(new_weights - prev_weights).sum()

            # 交易成本
            cost = turnover * (self.cfg.transaction_cost + self.cfg.slippage)

            # 组合收益率
            portfolio_return = (new_weights * period_return).sum() - cost

            # 更新净值
            nav *= (1 + portfolio_return)

            records.append(TradeRecord(
                date=date,
                weights=new_weights.copy(),
                returns=portfolio_return,
                turnover=turnover,
                cost=cost,
                nav=nav,
            ))

            prev_weights = new_weights.copy()

        # 构建结果
        result = self._compile_results(records, benchmark_returns, dates, test_indices)
        return result

    def _compile_results(
        self,
        records: List[TradeRecord],
        benchmark_returns: Optional[pd.Series],
        dates: pd.DatetimeIndex,
        test_indices: np.ndarray,
    ) -> Dict:
        """编译回测结果"""
        if not records:
            return {}

        result_dates = [r.date for r in records]
        navs = [r.nav for r in records]
        returns = [r.returns for r in records]
        turnovers = [r.turnover for r in records]
        costs = [r.cost for r in records]

        nav_series = pd.Series(navs, index=result_dates, name="nav")
        return_series = pd.Series(returns, index=result_dates, name="return")
        turnover_series = pd.Series(turnovers, index=result_dates, name="turnover")
        cost_series = pd.Series(costs, index=result_dates, name="cost")

        # Benchmark
        bm_nav = None
        if benchmark_returns is not None:
            bm_rets = benchmark_returns.reindex(result_dates).fillna(0)
            bm_nav = (1 + bm_rets).cumprod()

        # 权重历史
        weight_history = pd.DataFrame(
            [r.weights for r in records],
            index=result_dates,
        )

        return {
            "nav": nav_series,
            "returns": return_series,
            "turnover": turnover_series,
            "cost": cost_series,
            "benchmark_nav": bm_nav,
            "weight_history": weight_history,
            "records": records,
        }

    def run_rolling(
        self,
        train_fn: Callable,
        predict_fn: Callable,
        weekly_returns: pd.DataFrame,
        features: np.ndarray,
        dates: pd.DatetimeIndex,
        benchmark_returns: Optional[pd.Series] = None,
    ) -> Dict:
        """
        滚动训练+回测
        每个季度retrain模型, 用expanding window

        参数:
            train_fn: 训练函数 signature: train_fn(X_train, y_train) -> model
            predict_fn: 预测函数 signature: predict_fn(model, X) -> weights
            weekly_returns: 周频收益率
            features: 特征矩阵
            dates: 日期
            benchmark_returns: benchmark
        """
        test_start = pd.Timestamp(self.cfg.test_start)
        test_mask = dates >= test_start
        test_indices = np.where(test_mask)[0]

        if len(test_indices) == 0:
            return {}

        # 确定retrain时间点
        retrain_dates = self._get_retrain_dates(dates, test_indices)
        logger.info(f"Retrain时间点: {len(retrain_dates)} 个")

        current_model = None
        n_assets = weekly_returns.shape[1]
        nav = 1.0
        prev_weights = np.zeros(n_assets)
        records = []

        retrain_idx = 0
        for t_idx in test_indices:
            date = dates[t_idx]

            # 检查是否需要retrain
            if retrain_idx < len(retrain_dates) and date >= retrain_dates[retrain_idx]:
                logger.info(f"Retrain @ {date}")
                # Expanding window: 用所有历史数据训练
                train_end = t_idx
                X_train = features[:train_end]
                y_train = weekly_returns.iloc[:train_end].values

                try:
                    current_model = train_fn(X_train, y_train)
                except Exception as e:
                    logger.error(f"Retrain失败 @ {date}: {e}")

                retrain_idx += 1

            # 预测
            if t_idx >= len(weekly_returns):
                break

            period_return = weekly_returns.iloc[t_idx].values
            period_return = np.nan_to_num(period_return)

            if current_model is not None:
                try:
                    new_weights = predict_fn(current_model, features[t_idx:t_idx+1])
                    new_weights = new_weights.flatten()
                except Exception as e:
                    logger.warning(f"预测失败 @ {date}: {e}")
                    new_weights = prev_weights.copy()
            else:
                new_weights = np.ones(n_assets) / n_assets

            # 权重处理
            new_weights = np.nan_to_num(new_weights)
            new_weights = np.maximum(new_weights, 0)
            if new_weights.sum() > 0:
                new_weights = new_weights / new_weights.sum()
            else:
                new_weights = np.ones(n_assets) / n_assets

            turnover = np.abs(new_weights - prev_weights).sum()
            if turnover > self.cfg.max_turnover and prev_weights.sum() > 0:
                blend = self.cfg.max_turnover / max(turnover, 1e-8)
                new_weights = blend * new_weights + (1 - blend) * prev_weights
                new_weights = new_weights / new_weights.sum()
                turnover = np.abs(new_weights - prev_weights).sum()

            cost = turnover * (self.cfg.transaction_cost + self.cfg.slippage)
            portfolio_return = (new_weights * period_return).sum() - cost
            nav *= (1 + portfolio_return)

            records.append(TradeRecord(
                date=date,
                weights=new_weights.copy(),
                returns=portfolio_return,
                turnover=turnover,
                cost=cost,
                nav=nav,
            ))
            prev_weights = new_weights.copy()

        return self._compile_results(records, benchmark_returns, dates, test_indices)

    def _get_retrain_dates(
        self, dates: pd.DatetimeIndex, test_indices: np.ndarray
    ) -> List[pd.Timestamp]:
        """获取retrain时间点 (每季度)"""
        test_dates = dates[test_indices]
        if self.cfg.retrain_freq == "Q":
            # 每个季度第一周
            quarters = test_dates.to_period("Q")
            retrain = []
            seen = set()
            for d, q in zip(test_dates, quarters):
                if q not in seen:
                    retrain.append(d)
                    seen.add(q)
            return retrain
        elif self.cfg.retrain_freq == "M":
            months = test_dates.to_period("M")
            retrain = []
            seen = set()
            for d, m in zip(test_dates, months):
                if m not in seen:
                    retrain.append(d)
                    seen.add(m)
            return retrain
        else:
            return [test_dates[0]]

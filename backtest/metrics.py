"""
回测评估指标模块
- 收益指标: 年化收益率、Sharpe、Calmar、Sortino
- 风险指标: 最大回撤、波动率、下行波动率
- 信号质量: IC/Rank IC/ICIR、分组回测
- Regime分析: 不同市场状态下的表现
- 归因分析: 各策略/因子的收益贡献
"""
import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)

WEEKS_PER_YEAR = 52


class PerformanceMetrics:
    """策略绩效指标"""

    @staticmethod
    def compute_all(
        returns: pd.Series,
        benchmark_returns: Optional[pd.Series] = None,
        risk_free_rate: float = 0.02,
    ) -> Dict[str, float]:
        """计算所有绩效指标"""
        r = returns.dropna()
        if len(r) < 2:
            return {}

        metrics = {}

        # ── 收益指标 ──
        total_return = (1 + r).prod() - 1
        n_years = len(r) / WEEKS_PER_YEAR
        annualized_return = (1 + total_return) ** (1 / max(n_years, 0.01)) - 1

        metrics["total_return"] = total_return
        metrics["annualized_return"] = annualized_return

        # ── 风险指标 ──
        vol = r.std() * np.sqrt(WEEKS_PER_YEAR)
        metrics["annualized_vol"] = vol

        downside = r[r < 0]
        downside_vol = downside.std() * np.sqrt(WEEKS_PER_YEAR) if len(downside) > 0 else 0
        metrics["downside_vol"] = downside_vol

        # 最大回撤
        cum_nav = (1 + r).cumprod()
        running_max = cum_nav.cummax()
        drawdown = (cum_nav - running_max) / running_max
        max_dd = drawdown.min()
        metrics["max_drawdown"] = max_dd

        # 最大回撤持续时间 (周数)
        dd_duration = 0
        max_dd_duration = 0
        for dd in drawdown:
            if dd < 0:
                dd_duration += 1
                max_dd_duration = max(max_dd_duration, dd_duration)
            else:
                dd_duration = 0
        metrics["max_dd_duration_weeks"] = max_dd_duration

        # ── 风险调整收益 ──
        rf_weekly = (1 + risk_free_rate) ** (1 / WEEKS_PER_YEAR) - 1
        excess_r = r - rf_weekly

        sharpe = excess_r.mean() / max(excess_r.std(), 1e-8) * np.sqrt(WEEKS_PER_YEAR)
        metrics["sharpe_ratio"] = sharpe

        sortino = excess_r.mean() / max(downside_vol / np.sqrt(WEEKS_PER_YEAR), 1e-8) * np.sqrt(WEEKS_PER_YEAR)
        metrics["sortino_ratio"] = sortino

        calmar = annualized_return / max(abs(max_dd), 1e-8)
        metrics["calmar_ratio"] = calmar

        # 胜率
        win_rate = (r > 0).mean()
        metrics["win_rate"] = win_rate

        # 盈亏比
        avg_win = r[r > 0].mean() if (r > 0).any() else 0
        avg_loss = abs(r[r < 0].mean()) if (r < 0).any() else 1e-8
        metrics["profit_loss_ratio"] = avg_win / max(avg_loss, 1e-8)

        # ── Benchmark相关 ──
        if benchmark_returns is not None:
            bm = benchmark_returns.reindex(r.index).fillna(0)

            # Alpha和Beta
            if len(bm) > 10:
                beta, alpha, _, _, _ = stats.linregress(bm, r)
                metrics["alpha"] = alpha * WEEKS_PER_YEAR  # 年化
                metrics["beta"] = beta

            # 信息比率
            active_return = r - bm
            tracking_error = active_return.std() * np.sqrt(WEEKS_PER_YEAR)
            ir = active_return.mean() * WEEKS_PER_YEAR / max(tracking_error, 1e-8)
            metrics["information_ratio"] = ir
            metrics["tracking_error"] = tracking_error

            # 超额最大回撤
            cum_active = (1 + active_return).cumprod()
            active_dd = (cum_active - cum_active.cummax()) / cum_active.cummax()
            metrics["excess_max_drawdown"] = active_dd.min()

        return metrics


class SignalMetrics:
    """信号质量指标"""

    @staticmethod
    def compute_ic(
        predictions: np.ndarray,
        actuals: np.ndarray,
    ) -> Dict[str, float]:
        """
        计算IC (Information Coefficient)
        predictions: [T, N] 预测值
        actuals: [T, N] 实际收益率
        """
        T, N = predictions.shape
        ics = []
        rank_ics = []

        for t in range(T):
            pred = predictions[t]
            actual = actuals[t]

            # 去除NaN
            mask = ~(np.isnan(pred) | np.isnan(actual))
            if mask.sum() < 5:
                continue

            p, a = pred[mask], actual[mask]

            # Pearson IC
            ic = np.corrcoef(p, a)[0, 1]
            if not np.isnan(ic):
                ics.append(ic)

            # Spearman Rank IC
            rho, _ = stats.spearmanr(p, a)
            if not np.isnan(rho):
                rank_ics.append(rho)

        result = {}
        if ics:
            ics = np.array(ics)
            result["ic_mean"] = ics.mean()
            result["ic_std"] = ics.std()
            result["icir"] = ics.mean() / max(ics.std(), 1e-8)
            result["ic_positive_ratio"] = (ics > 0).mean()

        if rank_ics:
            rank_ics = np.array(rank_ics)
            result["rank_ic_mean"] = rank_ics.mean()
            result["rank_ic_std"] = rank_ics.std()
            result["rank_icir"] = rank_ics.mean() / max(rank_ics.std(), 1e-8)

        return result

    @staticmethod
    def compute_group_returns(
        predictions: np.ndarray,
        actuals: np.ndarray,
        n_groups: int = 5,
    ) -> Dict[str, np.ndarray]:
        """
        分组回测: 按预测值排序分组, 计算各组收益率
        """
        T, N = predictions.shape
        group_returns = np.zeros((T, n_groups))

        for t in range(T):
            pred = predictions[t]
            actual = actuals[t]

            mask = ~(np.isnan(pred) | np.isnan(actual))
            if mask.sum() < n_groups:
                group_returns[t] = np.nan
                continue

            p, a = pred[mask], actual[mask]
            sorted_idx = np.argsort(p)
            group_size = len(sorted_idx) // n_groups

            for g in range(n_groups):
                start = g * group_size
                end = start + group_size if g < n_groups - 1 else len(sorted_idx)
                group_idx = sorted_idx[start:end]
                group_returns[t, g] = a[group_idx].mean()

        # 多空收益
        long_short = group_returns[:, -1] - group_returns[:, 0]

        return {
            "group_returns": group_returns,  # [T, n_groups]
            "long_short": long_short,  # [T]
            "group_means": np.nanmean(group_returns, axis=0),  # [n_groups]
            "long_short_mean": np.nanmean(long_short),
            "long_short_sharpe": np.nanmean(long_short) / max(np.nanstd(long_short), 1e-8) * np.sqrt(WEEKS_PER_YEAR),
        }


class RegimeMetrics:
    """Regime分析: 不同市场状态下的策略表现"""

    @staticmethod
    def compute_regime_metrics(
        returns: pd.Series,
        regime_labels: np.ndarray,
        regime_names: List[str] = None,
    ) -> Dict[str, Dict]:
        """
        returns: 策略收益率序列
        regime_labels: [T] 每期的regime标签 (0, 1, 2, ...)
        """
        if regime_names is None:
            regime_names = [f"State_{i}" for i in range(int(regime_labels.max()) + 1)]

        r = returns.values[:len(regime_labels)]
        result = {}

        for state_id, name in enumerate(regime_names):
            mask = regime_labels[:len(r)] == state_id
            if mask.sum() < 2:
                continue

            state_r = r[mask]
            result[name] = {
                "count": int(mask.sum()),
                "ratio": mask.mean(),
                "mean_return": state_r.mean() * WEEKS_PER_YEAR,
                "vol": state_r.std() * np.sqrt(WEEKS_PER_YEAR),
                "sharpe": state_r.mean() / max(state_r.std(), 1e-8) * np.sqrt(WEEKS_PER_YEAR),
                "win_rate": (state_r > 0).mean(),
                "max_drawdown": _max_drawdown(state_r),
            }

        return result


class AttributionMetrics:
    """归因分析"""

    @staticmethod
    def compute_attribution(
        total_returns: pd.Series,
        weight_history: pd.DataFrame,
        asset_returns: pd.DataFrame,
        group_map: Dict[str, List[int]],  # 分组映射 {"sector": [0,1,2], "style": [3,4,5], ...}
    ) -> Dict[str, pd.Series]:
        """
        Brinson归因: 分解收益来源
        """
        result = {}
        dates = total_returns.index

        for group_name, asset_indices in group_map.items():
            group_weights = weight_history.iloc[:, asset_indices].values
            group_returns = asset_returns.iloc[:, asset_indices].reindex(dates).fillna(0).values

            contribution = (group_weights * group_returns).sum(axis=1)
            result[group_name] = pd.Series(contribution, index=dates, name=group_name)

        return result


def _max_drawdown(returns: np.ndarray) -> float:
    """计算最大回撤"""
    cum = np.cumprod(1 + returns)
    running_max = np.maximum.accumulate(cum)
    dd = (cum - running_max) / running_max
    return dd.min() if len(dd) > 0 else 0.0


def print_metrics(metrics: Dict[str, float], title: str = "Performance"):
    """打印格式化的指标"""
    print(f"\n{'='*50}")
    print(f"  {title}")
    print(f"{'='*50}")

    fmt_map = {
        "total_return": ("总收益率", "{:.2%}"),
        "annualized_return": ("年化收益率", "{:.2%}"),
        "annualized_vol": ("年化波动率", "{:.2%}"),
        "max_drawdown": ("最大回撤", "{:.2%}"),
        "max_dd_duration_weeks": ("最大回撤持续(周)", "{:.0f}"),
        "sharpe_ratio": ("Sharpe Ratio", "{:.3f}"),
        "sortino_ratio": ("Sortino Ratio", "{:.3f}"),
        "calmar_ratio": ("Calmar Ratio", "{:.3f}"),
        "win_rate": ("胜率", "{:.2%}"),
        "profit_loss_ratio": ("盈亏比", "{:.2f}"),
        "alpha": ("Alpha (年化)", "{:.2%}"),
        "beta": ("Beta", "{:.3f}"),
        "information_ratio": ("信息比率", "{:.3f}"),
        "tracking_error": ("跟踪误差", "{:.2%}"),
        "ic_mean": ("IC均值", "{:.4f}"),
        "rank_ic_mean": ("Rank IC均值", "{:.4f}"),
        "icir": ("ICIR", "{:.3f}"),
        "rank_icir": ("Rank ICIR", "{:.3f}"),
    }

    for key, value in metrics.items():
        if key in fmt_map:
            label, fmt = fmt_map[key]
            print(f"  {label:20s}: {fmt.format(value)}")
        else:
            print(f"  {key:20s}: {value:.4f}")

    print(f"{'='*50}\n")

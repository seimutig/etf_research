"""
回测可视化模块
- 净值曲线 (含benchmark对比)
- IC时间序列与衰减分析
- 因子暴露热力图
- Regime状态与策略表现叠加图
- 行业attention权重可视化
"""
import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    plt.rcParams["font.sans-serif"] = ["SimHei", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    HAS_MPL = True
except ImportError:
    HAS_MPL = False
    logger.warning("matplotlib未安装, 可视化功能不可用")


class BacktestVisualizer:
    """回测可视化"""

    def __init__(self, output_dir: str = "outputs/results"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def plot_nav(
        self,
        nav: pd.Series,
        benchmark_nav: Optional[pd.Series] = None,
        title: str = "Strategy NAV",
        filename: str = "nav_curve.png",
    ):
        """净值曲线"""
        if not HAS_MPL:
            return
        fig, axes = plt.subplots(2, 1, figsize=(14, 8), height_ratios=[3, 1], sharex=True)

        # 上图: 净值
        ax = axes[0]
        ax.plot(nav.index, nav.values, label="Strategy", linewidth=1.5, color="#2196F3")
        if benchmark_nav is not None:
            bm = benchmark_nav.reindex(nav.index)
            ax.plot(bm.index, bm.values, label="Benchmark", linewidth=1.0, color="#999999", linestyle="--")
        ax.set_ylabel("NAV")
        ax.set_title(title)
        ax.legend(loc="upper left")
        ax.grid(True, alpha=0.3)

        # 下图: 回撤
        cum = nav / nav.iloc[0]
        dd = (cum - cum.cummax()) / cum.cummax()
        ax2 = axes[1]
        ax2.fill_between(dd.index, dd.values, 0, alpha=0.5, color="#F44336")
        ax2.set_ylabel("Drawdown")
        ax2.set_xlabel("Date")
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        path = self.output_dir / filename
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"净值曲线已保存: {path}")

    def plot_ic_series(
        self,
        ic_values: np.ndarray,
        dates: Optional[pd.DatetimeIndex] = None,
        title: str = "IC Time Series",
        filename: str = "ic_series.png",
    ):
        """IC时间序列"""
        if not HAS_MPL:
            return
        fig, axes = plt.subplots(2, 1, figsize=(14, 6), sharex=True)

        x = dates if dates is not None else range(len(ic_values))

        # IC序列
        ax = axes[0]
        colors = ["#4CAF50" if v > 0 else "#F44336" for v in ic_values]
        ax.bar(x, ic_values, color=colors, alpha=0.7, width=5 if dates is not None else 0.8)
        ax.axhline(y=0, color="black", linewidth=0.5)
        ax.axhline(y=ic_values.mean(), color="#2196F3", linewidth=1, linestyle="--",
                   label=f"Mean IC: {ic_values.mean():.4f}")
        ax.set_ylabel("IC")
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 累计IC
        ax2 = axes[1]
        cum_ic = np.cumsum(ic_values)
        ax2.plot(x, cum_ic, color="#2196F3", linewidth=1.5)
        ax2.set_ylabel("Cumulative IC")
        ax2.set_xlabel("Date")
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        path = self.output_dir / filename
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"IC序列已保存: {path}")

    def plot_group_returns(
        self,
        group_means: np.ndarray,
        long_short_sharpe: float,
        n_groups: int = 5,
        title: str = "Group Returns",
        filename: str = "group_returns.png",
    ):
        """分组回测柱状图"""
        if not HAS_MPL:
            return
        fig, ax = plt.subplots(figsize=(10, 6))

        labels = [f"G{i+1}" for i in range(n_groups)]
        colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, n_groups))

        ax.bar(labels, group_means * 52, color=colors, edgecolor="white", linewidth=0.5)
        ax.set_ylabel("Annualized Return")
        ax.set_title(f"{title}\nLong-Short Sharpe: {long_short_sharpe:.3f}")
        ax.axhline(y=0, color="black", linewidth=0.5)
        ax.grid(True, alpha=0.3, axis="y")

        # 标注数值
        for i, v in enumerate(group_means * 52):
            ax.text(i, v + 0.001, f"{v:.1%}", ha="center", va="bottom", fontsize=9)

        plt.tight_layout()
        path = self.output_dir / filename
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"分组回测已保存: {path}")

    def plot_regime_analysis(
        self,
        nav: pd.Series,
        regime_labels: np.ndarray,
        regime_names: List[str],
        title: str = "Regime Analysis",
        filename: str = "regime_analysis.png",
    ):
        """Regime状态与策略表现叠加图"""
        if not HAS_MPL:
            return
        fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True, height_ratios=[3, 1])

        dates = nav.index[:len(regime_labels)]
        labels = regime_labels[:len(dates)]

        # 上图: 净值 + regime着色
        ax = axes[0]
        regime_colors = ["#4CAF50", "#FFC107", "#F44336"]  # 扩张=绿, 过渡=黄, 收缩=红

        for state_id, (name, color) in enumerate(zip(regime_names, regime_colors)):
            mask = labels == state_id
            if mask.any():
                regions = self._get_contiguous_regions(mask)
                for start, end in regions:
                    ax.axvspan(dates[start], dates[min(end, len(dates)-1)],
                              alpha=0.15, color=color, label=name if start == regions[0][0] else None)

        ax.plot(dates, nav.reindex(dates).values, linewidth=1.5, color="#2196F3")
        ax.set_ylabel("NAV")
        ax.set_title(title)
        ax.legend(loc="upper left")
        ax.grid(True, alpha=0.3)

        # 下图: regime状态
        ax2 = axes[1]
        for state_id, color in enumerate(regime_colors):
            mask = labels == state_id
            ax2.fill_between(dates, mask.astype(float) * (state_id + 1), 0, alpha=0.5, color=color)
        ax2.set_ylabel("Regime")
        ax2.set_xlabel("Date")
        ax2.set_yticks([0.5, 1.5, 2.5])
        ax2.set_yticklabels(regime_names[:3] if len(regime_names) >= 3 else regime_names)

        plt.tight_layout()
        path = self.output_dir / filename
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"Regime分析已保存: {path}")

    def plot_attention_heatmap(
        self,
        attention_weights: np.ndarray,
        sector_names: List[str],
        title: str = "Sector Attention Weights",
        filename: str = "attention_heatmap.png",
    ):
        """行业attention权重热力图"""
        if not HAS_MPL:
            return
        fig, ax = plt.subplots(figsize=(12, 10))

        im = ax.imshow(attention_weights, cmap="YlOrRd", aspect="auto")
        ax.set_xticks(range(len(sector_names)))
        ax.set_yticks(range(len(sector_names)))
        ax.set_xticklabels(sector_names, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(sector_names, fontsize=8)
        ax.set_title(title)

        plt.colorbar(im, ax=ax, shrink=0.8)

        plt.tight_layout()
        path = self.output_dir / filename
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"Attention热力图已保存: {path}")

    def plot_weight_history(
        self,
        weight_history: pd.DataFrame,
        top_n: int = 10,
        title: str = "Portfolio Weight History",
        filename: str = "weight_history.png",
    ):
        """组合权重历史 (面积图)"""
        if not HAS_MPL:
            return
        # 选top N权重最大的资产
        avg_weights = weight_history.mean()
        top_assets = avg_weights.nlargest(top_n).index
        plot_df = weight_history[top_assets]

        fig, ax = plt.subplots(figsize=(14, 6))
        ax.stackplot(plot_df.index, plot_df.T, labels=top_assets, alpha=0.8)
        ax.set_ylabel("Weight")
        ax.set_title(title)
        ax.legend(loc="upper left", fontsize=7, ncol=2)
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        path = self.output_dir / filename
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"权重历史已保存: {path}")

    def plot_factor_exposure(
        self,
        exposure_df: pd.DataFrame,
        title: str = "Factor Exposure Over Time",
        filename: str = "factor_exposure.png",
    ):
        """因子暴露热力图"""
        if not HAS_MPL:
            return
        fig, ax = plt.subplots(figsize=(14, 6))

        # 降采样 (每月一个数据点)
        monthly = exposure_df.resample("ME").mean() if hasattr(exposure_df.index, "freq") else exposure_df

        im = ax.imshow(monthly.T, cmap="RdYlGn", aspect="auto", vmin=-2, vmax=2)
        ax.set_yticks(range(len(monthly.columns)))
        ax.set_yticklabels(monthly.columns, fontsize=8)
        ax.set_title(title)
        plt.colorbar(im, ax=ax, shrink=0.8)

        plt.tight_layout()
        path = self.output_dir / filename
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"因子暴露已保存: {path}")

    def generate_full_report(self, backtest_result: Dict, metrics: Dict, signal_metrics: Dict = None):
        """生成完整的可视化报告"""
        logger.info("生成可视化报告...")

        # 1. 净值曲线
        if "nav" in backtest_result:
            self.plot_nav(
                backtest_result["nav"],
                backtest_result.get("benchmark_nav"),
                title="ETF Factor Timing Strategy",
            )

        # 2. 权重历史
        if "weight_history" in backtest_result:
            self.plot_weight_history(backtest_result["weight_history"])

        logger.info("可视化报告生成完成!")

    @staticmethod
    def _get_contiguous_regions(mask: np.ndarray) -> List[tuple]:
        """找到连续True区域的起止索引"""
        regions = []
        in_region = False
        start = 0
        for i, v in enumerate(mask):
            if v and not in_region:
                start = i
                in_region = True
            elif not v and in_region:
                regions.append((start, i - 1))
                in_region = False
        if in_region:
            regions.append((start, len(mask) - 1))
        return regions

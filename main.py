"""
A股ETF量化研究框架 — 主入口
端到端流程: 数据采集 -> 特征工程 -> 模型训练 -> 回测评估
"""
import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

# 添加项目根目录到path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import (
    BacktestConfig,
    EnsembleConfig,
    FactorTimingConfig,
    FeatureConfig,
    RegimeConfig,
    SectorGATConfig,
)
from data.fetcher import DataFetcher
from data.processor import DataProcessor
from data.dataset import (
    FactorTimingDataset,
    RegimeDataset,
    SectorRotationDataset,
    TimeSeriesSplitter,
    sector_rotation_collate_fn,
)
from features.builder import FeatureBuilder
from models.factor_timing import FactorTimingTrainer
from models.sector_gat import SectorGATTrainer
from models.regime import RegimeTrainer
from backtest.engine import BacktestEngine
from backtest.metrics import PerformanceMetrics, SignalMetrics, print_metrics
from backtest.visualizer import BacktestVisualizer
from portfolio.mapper import FactorETFMapper
from portfolio.optimizer import PortfolioOptimizer
from research.experiments import ExperimentTracker

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def step_fetch_data():
    """Step 1: 数据采集"""
    logger.info("=" * 60)
    logger.info("Step 1: 数据采集")
    logger.info("=" * 60)
    fetcher = DataFetcher()
    fetcher.fetch_all()


def step_process_data():
    """Step 2: 数据处理"""
    logger.info("=" * 60)
    logger.info("Step 2: 数据处理")
    logger.info("=" * 60)
    processor = DataProcessor()
    processor.process_all()


def step_build_features():
    """Step 3: 特征工程"""
    logger.info("=" * 60)
    logger.info("Step 3: 特征工程")
    logger.info("=" * 60)
    builder = FeatureBuilder()
    return builder.build_all()


def step_train_regime(features: dict, cfg: RegimeConfig = RegimeConfig()):
    """Step 4: Regime建模 (先于其他模型)"""
    logger.info("=" * 60)
    logger.info("Step 4: Regime建模")
    logger.info("=" * 60)

    macro_features = features["macro_features_weekly"]
    n_features = macro_features.shape[1] if len(macro_features.shape) > 1 else 1

    trainer = RegimeTrainer(cfg, n_features)

    # HMM
    hmm_states = trainer.fit_hmm(macro_features)

    # VAE
    regime_dataset = RegimeDataset(
        macro_features=macro_features,
        lookback=cfg.vae_input_weeks,
        hmm_labels=hmm_states,
    )
    regime_loader = DataLoader(regime_dataset, batch_size=cfg.vae_batch_size, shuffle=True)
    trainer.fit_vae(regime_loader)

    # 获取状态向量
    eval_loader = DataLoader(regime_dataset, batch_size=cfg.vae_batch_size, shuffle=False)
    regime_z = trainer.encode(eval_loader)

    logger.info(f"Regime状态向量: shape={regime_z.shape}")
    return hmm_states, regime_z, trainer


def step_train_factor_timing(
    features: dict,
    regime_z: np.ndarray = None,
    cfg: FactorTimingConfig = FactorTimingConfig(),
    bt_cfg: BacktestConfig = BacktestConfig(),
):
    """Step 5: 因子择时模型训练"""
    logger.info("=" * 60)
    logger.info("Step 5: 因子择时模型训练")
    logger.info("=" * 60)

    factor_features = features["factor_features_weekly"]
    factor_returns = features["factor_returns_weekly"]
    dates = features["dates"]

    n_input = factor_features.shape[1]
    cfg.n_factors = factor_returns.shape[1]
    regime_dim = regime_z.shape[1] if regime_z is not None else 0

    # 时间分割
    splitter = TimeSeriesSplitter(bt_cfg.train_end, bt_cfg.val_end)
    splits = splitter.split_index(dates)

    # 构建Dataset
    calendar = features.get("calendar_features_weekly")
    dataset = FactorTimingDataset(factor_features, factor_returns, cfg.lookback_weeks, calendar)

    # 按时间分割 (调整为dataset的有效范围)
    total_len = len(dataset)
    train_end_idx = max(0, len(splits["train"]) - cfg.lookback_weeks - 1)
    val_end_idx = train_end_idx + max(0, len(splits["val"]))

    train_indices = list(range(min(train_end_idx, total_len)))
    val_indices = list(range(train_end_idx, min(val_end_idx, total_len)))

    if not train_indices or not val_indices:
        logger.warning("数据不足以构建训练/验证集")
        return None

    train_subset = torch.utils.data.Subset(dataset, train_indices)
    val_subset = torch.utils.data.Subset(dataset, val_indices)

    train_loader = DataLoader(train_subset, batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=cfg.batch_size, shuffle=False)

    logger.info(f"训练集: {len(train_indices)} 样本, 验证集: {len(val_indices)} 样本")
    logger.info(f"输入特征: {n_input}, 目标因子: {cfg.n_factors}, Regime维度: {regime_dim}")

    # 训练
    trainer = FactorTimingTrainer(cfg, n_input, regime_dim)
    history = trainer.fit(train_loader, val_loader)

    return trainer


def step_train_sector_gat(
    features: dict,
    cfg: SectorGATConfig = SectorGATConfig(),
    bt_cfg: BacktestConfig = BacktestConfig(),
):
    """Step 6: GAT行业轮动训练"""
    logger.info("=" * 60)
    logger.info("Step 6: GAT行业轮动训练")
    logger.info("=" * 60)

    node_features = features["sector_node_features_weekly"]
    sector_returns = features["sector_returns_weekly"]
    static_edges = features["sector_static_edges"]
    dynamic_corr = features.get("sector_dynamic_corr_weekly")

    if node_features.shape[0] == 0:
        logger.warning("无行业数据, 跳过GAT训练")
        return None

    n_node_feat = node_features.shape[-1]
    cfg.n_sectors = node_features.shape[1]

    dataset = SectorRotationDataset(
        node_features=node_features,
        sector_returns=sector_returns,
        static_edge_index=static_edges,
        dynamic_corr=dynamic_corr,
        lookback=cfg.lookback_weeks,
        dynamic_edge_threshold=cfg.dynamic_edge_threshold,
    )

    total_len = len(dataset)
    train_size = int(total_len * 0.7)
    val_size = total_len - train_size

    train_indices = list(range(train_size))
    val_indices = list(range(train_size, total_len))

    train_subset = torch.utils.data.Subset(dataset, train_indices)
    val_subset = torch.utils.data.Subset(dataset, val_indices)

    train_loader = DataLoader(
        train_subset, batch_size=cfg.batch_size, shuffle=True,
        collate_fn=sector_rotation_collate_fn,
    )
    val_loader = DataLoader(
        val_subset, batch_size=cfg.batch_size, shuffle=False,
        collate_fn=sector_rotation_collate_fn,
    )

    logger.info(f"训练集: {len(train_indices)}, 验证集: {len(val_indices)}")
    logger.info(f"节点数: {cfg.n_sectors}, 节点特征: {n_node_feat}")

    trainer = SectorGATTrainer(cfg, n_node_feat)
    history = trainer.fit(train_loader, val_loader)

    return trainer


def step_backtest(
    features: dict,
    factor_timing_trainer=None,
    bt_cfg: BacktestConfig = BacktestConfig(),
):
    """Step 7: 回测"""
    logger.info("=" * 60)
    logger.info("Step 7: 回测")
    logger.info("=" * 60)

    # 加载周频收益率
    processor = DataProcessor()
    weekly_return = processor.load_processed_etf("weekly_return")

    from config.settings import ETF_UNIVERSE
    etf_codes = [e["code"] for e in ETF_UNIVERSE if e["code"] in weekly_return.columns]
    weekly_return = weekly_return[etf_codes]
    dates = weekly_return.index

    # Benchmark
    bm_code = bt_cfg.benchmark
    benchmark = weekly_return[bm_code] if bm_code in weekly_return.columns else None

    # 组合优化器
    optimizer = PortfolioOptimizer(bt_cfg)

    # 信号函数: 简单的动量策略作为baseline
    def momentum_signal_fn(t_idx, history_data):
        if t_idx < 20:
            return np.ones(len(etf_codes)) / len(etf_codes)
        # 20周动量
        recent = history_data.tail(20)
        mom = recent.sum()
        scores = mom.values
        scores = np.nan_to_num(scores)
        # 用优化器生成权重
        cov = optimizer.estimate_covariance(history_data.tail(52).values)
        weights = optimizer.signal_to_weights(scores, cov, method="signal_tilt")
        return weights

    # 运行回测
    engine = BacktestEngine(bt_cfg)
    result = engine.run(
        signal_fn=momentum_signal_fn,
        weekly_returns=weekly_return,
        dates=dates,
        benchmark_returns=benchmark,
    )

    if result and "returns" in result:
        metrics = PerformanceMetrics.compute_all(result["returns"], benchmark)
        print_metrics(metrics, "Momentum Baseline Strategy")

        # 可视化
        viz = BacktestVisualizer()
        viz.generate_full_report(result, metrics)

    return result


def main():
    parser = argparse.ArgumentParser(description="A股ETF量化研究框架")
    parser.add_argument("--step", type=str, default="all",
                       choices=["fetch", "process", "features", "regime", "factor_timing",
                               "sector_gat", "backtest", "all"],
                       help="运行指定步骤")
    parser.add_argument("--skip-fetch", action="store_true", help="跳过数据采集(使用已有数据)")
    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("  A股ETF量化研究框架")
    logger.info("=" * 60)

    tracker = ExperimentTracker(f"run_{int(time.time())}")
    tracker.log_config("backtest", BacktestConfig())
    tracker.log_config("factor_timing", FactorTimingConfig())
    tracker.log_config("sector_gat", SectorGATConfig())
    tracker.log_config("regime", RegimeConfig())

    try:
        if args.step in ["fetch", "all"]:
            if not args.skip_fetch:
                step_fetch_data()

        if args.step in ["process", "all"]:
            step_process_data()

        features = None
        if args.step in ["features", "all"]:
            features = step_build_features()

        regime_z = None
        if args.step in ["regime", "all"]:
            if features is None:
                features = step_build_features()
            hmm_states, regime_z, regime_trainer = step_train_regime(features)

        if args.step in ["factor_timing", "all"]:
            if features is None:
                features = step_build_features()
            ft_trainer = step_train_factor_timing(features, regime_z)

        if args.step in ["sector_gat", "all"]:
            if features is None:
                features = step_build_features()
            gat_trainer = step_train_sector_gat(features)

        if args.step in ["backtest", "all"]:
            if features is None:
                features = step_build_features()
            result = step_backtest(features)

        tracker.log_note("实验完成")

    except Exception as e:
        logger.error(f"实验失败: {e}", exc_info=True)
        tracker.log_note(f"实验失败: {str(e)}")
    finally:
        tracker.save()

    logger.info("Done!")


if __name__ == "__main__":
    import time
    main()

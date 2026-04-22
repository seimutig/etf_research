"""
端到端训练+回测脚本
1. 加载已处理数据和特征
2. 训练 Regime (HMM + VAE)
3. 训练 Panel TFT (因子择时 + 截面排序)
4. 训练 GAT Sector Rotation
5. 回测: 融合TFT+GAT信号, 评估性能
"""
import sys
sys.path.insert(0, ".")
import logging
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

from config.settings import (
    RegimeConfig, FactorTimingConfig, SectorGATConfig,
    BacktestConfig, ETF_UNIVERSE, SECTOR_ETFS,
)
from data.processor import DataProcessor
from data.dataset import (
    FactorTimingDataset, SectorRotationDataset, RegimeDataset,
    TimeSeriesSplitter, sector_rotation_collate_fn,
)
from features.builder import FeatureBuilder
from models.regime import GaussianHMM, RegimeVAE, RegimeTrainer, RegimeVAELoss
from models.factor_timing import PanelTFT, PanelTimingLoss
from models.sector_gat import TemporalGAT

# ════════════════════ 配置 ════════════════════
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
REGIME_CFG = RegimeConfig()
FT_CFG = FactorTimingConfig()
GAT_CFG = SectorGATConfig()
BT_CFG = BacktestConfig()

# ════════════════════ Step 1: 加载特征 ════════════════════
def load_features():
    logger.info("=" * 60)
    logger.info("Step 1: 加载/构建特征")
    fb = FeatureBuilder()
    features = fb.build_all()
    logger.info(f"  因子择时Panel: {features['factor_panel_weekly'].shape}")
    logger.info(f"  因子择时目标: {features['factor_returns_weekly'].shape}")
    logger.info(f"  GAT: nodes={features['sector_node_features_weekly'].shape}, "
                f"edges={features['sector_static_edges'].shape}")
    logger.info(f"  Regime宏观: {features['macro_features_weekly'].shape}")
    return features

# ════════════════════ Step 2: 训练 Regime ════════════════════
def train_regime(features):
    logger.info("=" * 60)
    logger.info("Step 2: 训练 Regime 模型 (HMM + VAE)")
    
    macro_feat = features["macro_features_weekly"]
    dates = features["dates"]
    
    if hasattr(macro_feat, "index"):
        macro_weekly = macro_feat.resample("W-FRI").last().dropna(how="all")
        common_idx = macro_weekly.index.intersection(dates)
        if len(common_idx) > 0:
            macro_arr = macro_weekly.loc[common_idx].values
        else:
            macro_arr = macro_weekly.values[:len(dates)]
    else:
        macro_arr = np.array(macro_feat)
    
    macro_arr = np.nan_to_num(macro_arr, nan=0.0).astype(np.float32)
    n_features = macro_arr.shape[1]
    logger.info(f"  Regime输入: {macro_arr.shape}")

    # HMM (多次初始化取最优, Step 4 会进一步强化)
    hmm = GaussianHMM(REGIME_CFG)
    hmm_states = hmm.fit(macro_arr)
    logger.info(f"  HMM状态分布: {np.bincount(hmm_states)}")

    # VAE
    regime_ds = RegimeDataset(macro_arr, lookback=REGIME_CFG.vae_input_weeks, hmm_labels=hmm_states)
    regime_dl = DataLoader(regime_ds, batch_size=32, shuffle=True)
    
    trainer = RegimeTrainer(REGIME_CFG, n_features)
    trainer.hmm = hmm
    
    logger.info("  训练 VAE Regime Encoder...")
    vae = trainer.vae
    criterion = trainer.criterion
    optimizer = trainer.optimizer
    
    for epoch in range(REGIME_CFG.vae_epochs):
        vae.train()
        total_loss = 0
        n_batch = 0
        for batch in regime_dl:
            x = batch["x"].to(DEVICE)
            label = batch.get("label")
            if label is not None:
                label = label.to(DEVICE)
            output = vae(x)
            losses = criterion(output, x, label)
            optimizer.zero_grad()
            losses["total"].backward()
            optimizer.step()
            total_loss += losses["total"].item()
            n_batch += 1
        if epoch % 10 == 0 or epoch == REGIME_CFG.vae_epochs - 1:
            logger.info(f"  VAE Epoch {epoch:3d}/{REGIME_CFG.vae_epochs} | Loss: {total_loss/max(n_batch,1):.4f}")

    # 提取regime_z
    vae.eval()
    all_z = []
    with torch.no_grad():
        for batch in DataLoader(regime_ds, batch_size=64, shuffle=False):
            x = batch["x"].to(DEVICE)
            output = vae(x)
            all_z.append(output["z"].cpu())
    regime_z = torch.cat(all_z, dim=0).numpy()
    logger.info(f"  Regime Z: {regime_z.shape}")
    
    return hmm, vae, hmm_states, regime_z, macro_arr

# ════════════════════ Step 3: 训练 Panel TFT ════════════════════
def train_factor_timing(features, regime_z):
    logger.info("=" * 60)
    logger.info("Step 3: 训练 Panel TFT (因子择时 + 截面排序)")
    
    panel = features["factor_panel_weekly"]     # [T, N, F]
    etf_ret = features["factor_returns_weekly"]  # [T, N]
    dates = features["dates"]
    
    panel = np.nan_to_num(np.array(panel, dtype=np.float32), nan=0.0)
    etf_ret = np.nan_to_num(np.array(etf_ret, dtype=np.float32), nan=0.0)
    
    T, N, F = panel.shape
    lookback = FT_CFG.lookback_weeks
    logger.info(f"  Panel输入: [{T}, {N}, {F}], lookback={lookback}")
    
    # 时间分割
    splitter = TimeSeriesSplitter(train_end="2022-12-31", val_end="2023-12-31")
    splits = splitter.split_index(dates)
    train_idx, val_idx, test_idx = splits["train"], splits["val"], splits["test"]
    
    train_end = train_idx[-1] + 1 if len(train_idx) > 0 else 0
    val_end = val_idx[-1] + 1 if len(val_idx) > 0 else train_end
    
    # 严格分割
    val_start = max(0, train_end - lookback)
    test_start = max(0, val_end - lookback)
    
    train_ds = FactorTimingDataset(panel[:train_end], etf_ret[:train_end], lookback=lookback)
    val_ds = FactorTimingDataset(panel[val_start:val_end], etf_ret[val_start:val_end], lookback=lookback)
    test_ds = FactorTimingDataset(panel[test_start:], etf_ret[test_start:], lookback=lookback)
    
    logger.info(f"  Train: {len(train_idx)}, Val: {len(val_idx)}, Test: {len(test_idx)}")
    logger.info(f"  数据集: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}")
    
    train_dl = DataLoader(train_ds, batch_size=FT_CFG.batch_size, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=64, shuffle=False)
    test_dl = DataLoader(test_ds, batch_size=64, shuffle=False)
    
    # 模型
    FT_CFG.n_factors = N
    regime_dim = regime_z.shape[1] if regime_z is not None else 0
    
    model = PanelTFT(
        cfg=FT_CFG,
        n_input_features=F,
        regime_dim=regime_dim,
    ).to(DEVICE)
    
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"  PanelTFT参数量: {n_params:,}")
    
    criterion = PanelTimingLoss(rank_weight=FT_CFG.rank_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=FT_CFG.lr, weight_decay=FT_CFG.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=FT_CFG.epochs)
    
    # 训练
    best_val_loss = float("inf")
    patience_counter = 0
    best_state = None
    
    for epoch in range(FT_CFG.epochs):
        model.train()
        train_loss = 0
        n = 0
        for batch in train_dl:
            x = batch["x"].to(DEVICE)   # [B, T, N, F]
            y = batch["y"].to(DEVICE)   # [B, N]
            output = model(x)
            loss = criterion(output, y)["total"]
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()
            n += 1
        scheduler.step()
        
        # 验证
        model.eval()
        val_loss = 0
        val_ics = []
        val_n = 0
        with torch.no_grad():
            for batch in val_dl:
                x = batch["x"].to(DEVICE)
                y = batch["y"].to(DEVICE)
                output = model(x)
                loss = criterion(output, y)["total"]
                val_loss += loss.item()
                val_n += 1
                # 截面IC
                scores = output["scores"].cpu().numpy()
                actual = y.cpu().numpy()
                for t in range(scores.shape[0]):
                    mask = np.isfinite(scores[t]) & np.isfinite(actual[t])
                    if mask.sum() > 5:
                        ic = np.corrcoef(scores[t][mask], actual[t][mask])[0, 1]
                        if np.isfinite(ic):
                            val_ics.append(ic)
        
        avg_train = train_loss / max(n, 1)
        avg_val = val_loss / max(val_n, 1)
        val_ic = np.nanmean(val_ics) if val_ics else 0.0
        
        if epoch % 10 == 0 or epoch == FT_CFG.epochs - 1:
            logger.info(f"  TFT Epoch {epoch:3d}/{FT_CFG.epochs} | "
                       f"Train: {avg_train:.4f} | Val: {avg_val:.4f} | Val IC: {val_ic:.4f}")
        
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            patience_counter = 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= FT_CFG.patience:
                logger.info(f"  Early stopping at epoch {epoch}")
                break
    
    if best_state is not None:
        model.load_state_dict(best_state)
    
    # 测试集评估
    model.eval()
    all_scores, all_targets = [], []
    with torch.no_grad():
        for batch in test_dl:
            x = batch["x"].to(DEVICE)
            y = batch["y"]
            output = model(x)
            all_scores.append(output["scores"].cpu().numpy())
            all_targets.append(y.numpy())
    
    preds = np.concatenate(all_scores, axis=0)   # [T_test, N]
    targets = np.concatenate(all_targets, axis=0)  # [T_test, N]
    
    # 截面IC
    ics = []
    for t in range(len(preds)):
        p, a = preds[t], targets[t]
        mask = np.isfinite(p) & np.isfinite(a) & (np.abs(a) > 1e-10)
        if mask.sum() > 5:
            ic = np.corrcoef(p[mask], a[mask])[0, 1]
            if np.isfinite(ic):
                ics.append(ic)
    
    mean_ic = np.nanmean(ics) if ics else 0.0
    icir = mean_ic / (np.nanstd(ics) + 1e-8) if ics else 0.0
    
    # 方向准确率
    pred_dir = (preds > 0).astype(float)
    act_dir = (targets > 0).astype(float)
    mask = np.isfinite(preds) & np.isfinite(targets)
    dir_acc = (pred_dir[mask] == act_dir[mask]).mean() if mask.sum() > 0 else 0.5
    
    logger.info(f"  测试集 截面IC: {mean_ic:.4f}, ICIR: {icir:.4f} ({len(ics)} weeks)")
    logger.info(f"  测试集 方向准确率: {dir_acc:.4f}")
    
    return model, preds, targets, dates[test_idx]

# ════════════════════ Step 4: 训练 GAT ════════════════════
def train_gat(features):
    logger.info("=" * 60)
    logger.info("Step 4: 训练 GAT Sector Rotation")
    
    node_feat = features["sector_node_features_weekly"]
    sector_ret = features["sector_returns_weekly"]
    static_edges = features["sector_static_edges"]
    sector_dates = features["sector_dates"]
    
    node_feat = np.nan_to_num(np.array(node_feat, dtype=np.float32), nan=0.0)
    sector_ret = np.nan_to_num(np.array(sector_ret, dtype=np.float32), nan=0.0)
    
    T, N, F = node_feat.shape
    logger.info(f"  GAT输入: T={T}, N={N}行业, F={F}特征")
    
    # 分割
    splitter = TimeSeriesSplitter(train_end="2022-12-31", val_end="2023-12-31")
    splits = splitter.split_index(sector_dates)
    train_idx, val_idx, test_idx = splits["train"], splits["val"], splits["test"]
    lookback = GAT_CFG.lookback_weeks
    
    dynamic_corr = features["sector_dynamic_corr_weekly"]
    if hasattr(dynamic_corr, "values"):
        dynamic_corr = np.array(dynamic_corr)
    
    train_end = train_idx[-1] + 1 if len(train_idx) > 0 else 0
    val_end = val_idx[-1] + 1 if len(val_idx) > 0 else train_end
    
    # 严格分割
    val_start = max(0, train_end - lookback)
    test_start = max(0, val_end - lookback)
    
    train_ds = SectorRotationDataset(
        node_feat[:train_end], sector_ret[:train_end], static_edges, 
        dynamic_corr[:train_end] if dynamic_corr is not None else None,
        lookback=lookback
    )
    val_ds = SectorRotationDataset(
        node_feat[val_start:val_end], sector_ret[val_start:val_end], static_edges,
        dynamic_corr[val_start:val_end] if dynamic_corr is not None else None,
        lookback=lookback
    )
    test_ds = SectorRotationDataset(
        node_feat[test_start:], sector_ret[test_start:], static_edges,
        dynamic_corr[test_start:] if dynamic_corr is not None else None,
        lookback=lookback
    )
    
    logger.info(f"  数据集: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}")
    
    train_dl = DataLoader(train_ds, batch_size=GAT_CFG.batch_size, shuffle=True, collate_fn=sector_rotation_collate_fn)
    val_dl = DataLoader(val_ds, batch_size=32, shuffle=False, collate_fn=sector_rotation_collate_fn)
    test_dl = DataLoader(test_ds, batch_size=32, shuffle=False, collate_fn=sector_rotation_collate_fn)
    
    model = TemporalGAT(cfg=GAT_CFG, n_node_features=F).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"  GAT参数量: {n_params:,}")
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=GAT_CFG.lr, weight_decay=GAT_CFG.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=GAT_CFG.epochs)
    
    def listmle_loss(scores, targets):
        sorted_idx = torch.argsort(targets, dim=-1, descending=True)
        sorted_scores = torch.gather(scores, -1, sorted_idx)
        max_score = sorted_scores.max(dim=-1, keepdim=True).values
        log_cumsumexp = torch.logcumsumexp(
            (sorted_scores - max_score).flip(dims=[-1]), dim=-1
        ).flip(dims=[-1])
        loss = -(sorted_scores - max_score - log_cumsumexp).mean()
        return loss
    
    best_val_ic = -float("inf")
    patience_counter = 0
    best_state = None
    
    for epoch in range(GAT_CFG.epochs):
        model.train()
        total_loss = 0
        n = 0
        for batch in train_dl:
            x = batch["x"].to(DEVICE)
            y_ret = batch["y_return"].to(DEVICE)
            edge_indices = batch["edge_index"]
            
            batch_loss = 0
            for i in range(x.shape[0]):
                xi = x[i:i+1]
                ei = edge_indices[i].to(DEVICE)
                out = model(xi, [ei])
                scores = out["scores"]
                loss = listmle_loss(scores.squeeze(0), y_ret[i])
                batch_loss = batch_loss + loss
            batch_loss = batch_loss / x.shape[0]
            
            optimizer.zero_grad()
            batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += batch_loss.item()
            n += 1
        scheduler.step()
        
        if epoch % 10 == 0 or epoch == GAT_CFG.epochs - 1:
            model.eval()
            val_ics = []
            with torch.no_grad():
                for batch in val_dl:
                    x = batch["x"].to(DEVICE)
                    y_ret = batch["y_return"].numpy()
                    edge_indices = batch["edge_index"]
                    for i in range(x.shape[0]):
                        xi = x[i:i+1]
                        ei = edge_indices[i].to(DEVICE)
                        out = model(xi, [ei])
                        scores = out["scores"].squeeze(0).cpu().numpy()
                        actual = y_ret[i]
                        mask = np.isfinite(scores) & np.isfinite(actual)
                        if mask.sum() > 3:
                            ic = np.corrcoef(scores[mask], actual[mask])[0, 1]
                            if np.isfinite(ic):
                                val_ics.append(ic)
            
            val_ic = np.nanmean(val_ics) if val_ics else 0
            logger.info(f"  GAT Epoch {epoch:3d}/{GAT_CFG.epochs} | "
                       f"Train Loss: {total_loss/max(n,1):.4f} | Val IC: {val_ic:.4f}")
            
            # Early stopping based on val IC
            if val_ic > best_val_ic:
                best_val_ic = val_ic
                patience_counter = 0
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                patience_counter += 1
                if patience_counter >= (GAT_CFG.patience // 10 + 1):
                    logger.info(f"  GAT Early stopping at epoch {epoch}")
                    break
    
    if best_state is not None:
        model.load_state_dict(best_state)
    
    # 测试集IC
    model.eval()
    test_ics = []
    gat_test_scores = []
    gat_test_actuals = []
    with torch.no_grad():
        for batch in test_dl:
            x = batch["x"].to(DEVICE)
            y_ret = batch["y_return"].numpy()
            edge_indices = batch["edge_index"]
            for i in range(x.shape[0]):
                xi = x[i:i+1]
                ei = edge_indices[i].to(DEVICE)
                scores = model(xi, [ei])["scores"].squeeze(0).cpu().numpy()
                actual = y_ret[i]
                gat_test_scores.append(scores)
                gat_test_actuals.append(actual)
                mask = np.isfinite(scores) & np.isfinite(actual)
                if mask.sum() > 3:
                    ic = np.corrcoef(scores[mask], actual[mask])[0, 1]
                    if np.isfinite(ic):
                        test_ics.append(ic)
    
    test_ic = np.nanmean(test_ics) if test_ics else 0
    test_icir = test_ic / (np.nanstd(test_ics) + 1e-8) if test_ics else 0
    logger.info(f"  GAT测试集 IC: {test_ic:.4f}, ICIR: {test_icir:.4f}")
    
    gat_scores_arr = np.array(gat_test_scores) if gat_test_scores else None  # [T_test, N_sector]
    return model, gat_scores_arr

# ════════════════════ Step 5: 回测 ════════════════════
def run_backtest(features, ft_preds, ft_test_dates, gat_scores):
    logger.info("=" * 60)
    logger.info("Step 5: 回测验证")
    
    weekly_return = DataProcessor.load_processed_etf("weekly_return")
    
    # TFT覆盖的ETF
    ft_codes = features["factor_codes"]       # 42支ETF代码
    ft_names = features["factor_names"]        # 42支ETF子名
    
    # GAT覆盖的行业ETF
    sector_codes = [e["code"] for e in SECTOR_ETFS if e["code"] in weekly_return.columns]
    sector_subs = [e["sub"] for e in SECTOR_ETFS if e["code"] in weekly_return.columns]
    
    # 建立code到index的映射
    ft_code_to_idx = {c: i for i, c in enumerate(ft_codes)}
    sector_code_to_idx = {c: i for i, c in enumerate(sector_codes)}
    
    # 用TFT预测信号做策略
    n_top = 10
    strategy_returns = []
    benchmark_returns = []
    rebalance_dates = []
    prev_holdings = None
    
    for t, date in enumerate(ft_test_dates):
        if date not in weekly_return.index:
            continue
        if t >= len(ft_preds):
            continue
        
        # TFT信号: 全部42支ETF
        tft_scores = ft_preds[t].copy()  # [N]
        
        # GAT信号: 25支行业ETF (如果有)
        # 融合: 对行业ETF, final = 0.5*tft + 0.5*gat; 对非行业ETF, final = tft
        final_scores = tft_scores.copy()
        if gat_scores is not None and t < len(gat_scores):
            for sc, si in sector_code_to_idx.items():
                if sc in ft_code_to_idx:
                    ft_i = ft_code_to_idx[sc]
                    gat_s = gat_scores[t, si] if si < gat_scores.shape[1] else 0
                    # z-score两个信号再融合
                    final_scores[ft_i] = 0.5 * tft_scores[ft_i] + 0.5 * gat_s
        
        # 获取实际收益
        valid_codes = [c for c in ft_codes if c in weekly_return.columns]
        actual_rets = weekly_return.loc[date, valid_codes].values
        
        valid_mask = np.isfinite(final_scores[:len(valid_codes)]) & np.isfinite(actual_rets)
        if valid_mask.sum() < n_top:
            continue
        
        scores = np.where(valid_mask, final_scores[:len(valid_codes)], -np.inf)
        top_k = np.argsort(scores)[-n_top:]
        
        # 策略收益: top-K等权
        strat_ret = np.nanmean(actual_rets[top_k])
        
        # Benchmark: 沪深300ETF
        bench_code = BT_CFG.benchmark
        if bench_code in weekly_return.columns and date in weekly_return.index:
            bench_ret = weekly_return.loc[date, bench_code]
            if not np.isfinite(bench_ret):
                bench_ret = 0.0
        else:
            bench_ret = np.nanmean(actual_rets[valid_mask])
        
        # 交易成本
        if prev_holdings is not None:
            new_holdings = set(top_k.tolist())
            old_holdings = set(prev_holdings.tolist())
            turnover = len(new_holdings - old_holdings) / n_top
            cost = turnover * BT_CFG.transaction_cost * 2  # 双边
            strat_ret -= cost
        prev_holdings = top_k
        
        strategy_returns.append(strat_ret)
        benchmark_returns.append(bench_ret)
        rebalance_dates.append(date)
    
    if len(strategy_returns) < 10:
        logger.warning("  回测周数不足, 跳过")
        return {}
    
    strategy_returns = np.array(strategy_returns)
    benchmark_returns = np.array(benchmark_returns)
    excess_returns = strategy_returns - benchmark_returns
    
    # 累计净值
    strat_cum = np.cumprod(1 + strategy_returns)
    bench_cum = np.cumprod(1 + benchmark_returns)
    
    # 性能指标
    n_weeks = len(strategy_returns)
    ann_factor = 52
    
    strat_ann_ret = np.mean(strategy_returns) * ann_factor
    strat_ann_vol = np.std(strategy_returns) * np.sqrt(ann_factor)
    strat_sharpe = strat_ann_ret / (strat_ann_vol + 1e-8)
    
    bench_ann_ret = np.mean(benchmark_returns) * ann_factor
    bench_ann_vol = np.std(benchmark_returns) * np.sqrt(ann_factor)
    bench_sharpe = bench_ann_ret / (bench_ann_vol + 1e-8)
    
    excess_ann_ret = np.mean(excess_returns) * ann_factor
    excess_ir = excess_ann_ret / (np.std(excess_returns) * np.sqrt(ann_factor) + 1e-8)
    
    def max_drawdown(cum_returns):
        peak = np.maximum.accumulate(cum_returns)
        dd = (cum_returns - peak) / peak
        return np.min(dd)
    
    strat_mdd = max_drawdown(strat_cum)
    bench_mdd = max_drawdown(bench_cum)
    strat_calmar = strat_ann_ret / (abs(strat_mdd) + 1e-8)
    
    # 胜率
    win_rate = (excess_returns > 0).mean()
    
    logger.info("=" * 60)
    logger.info("                    回测结果")
    logger.info("=" * 60)
    logger.info(f"  测试期: {rebalance_dates[0]} ~ {rebalance_dates[-1]} ({n_weeks}周)")
    logger.info(f"  Top-{n_top} 策略 (TFT+GAT融合):")
    logger.info(f"    年化收益: {strat_ann_ret*100:+.2f}%")
    logger.info(f"    年化波动: {strat_ann_vol*100:.2f}%")
    logger.info(f"    Sharpe:   {strat_sharpe:.3f}")
    logger.info(f"    最大回撤: {strat_mdd*100:.2f}%")
    logger.info(f"    Calmar:   {strat_calmar:.3f}")
    logger.info(f"")
    logger.info(f"  沪深300 Benchmark:")
    logger.info(f"    年化收益: {bench_ann_ret*100:+.2f}%")
    logger.info(f"    Sharpe:   {bench_sharpe:.3f}")
    logger.info(f"    最大回撤: {bench_mdd*100:.2f}%")
    logger.info(f"")
    logger.info(f"  超额:")
    logger.info(f"    年化超额: {excess_ann_ret*100:+.2f}%")
    logger.info(f"    IR:       {excess_ir:.3f}")
    logger.info(f"    周胜率:   {win_rate*100:.1f}%")
    logger.info(f"    累计净值: 策略={strat_cum[-1]:.4f}, 基准={bench_cum[-1]:.4f}")
    logger.info("=" * 60)
    
    return {
        "strategy_returns": strategy_returns,
        "benchmark_returns": benchmark_returns,
        "dates": rebalance_dates,
        "sharpe": strat_sharpe,
        "calmar": strat_calmar,
        "ir": excess_ir,
    }

# ════════════════════ Main ════════════════════
if __name__ == "__main__":
    logger.info("🚀 A股ETF量化研究框架 - 端到端运行")
    
    # Step 1
    features = load_features()
    
    # Step 2
    hmm, vae, hmm_states, regime_z, macro_arr = train_regime(features)
    
    # Step 3
    ft_model, ft_preds, ft_targets, test_dates = train_factor_timing(features, regime_z)
    
    # Step 4
    gat_model, gat_scores = train_gat(features)
    
    # Step 5
    results = run_backtest(features, ft_preds, test_dates, gat_scores)
    
    logger.info("✅ 全流程完成!")

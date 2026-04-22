"""
端到端训练+回测脚本 v5: 多周期目标平滑 + 毒性模型剔除 + 信号加权
1. 加载已处理数据和特征
2. 训练 Regime (HMM + VAE)
3. 训练线性截面基线模型 (Walk-forward RidgeCV, 4周目标平滑)
4. 训练 Panel TFT (Walk-forward 季度retrain, 4周目标平滑)
5. 训练 GAT Sector Rotation (Walk-forward 季度retrain)
6. 回测: 毒性模型自动剔除 + 信号强度加权
"""
import sys
sys.path.insert(0, ".")
import logging
import numpy as np
import pandas as pd
import scipy.stats
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from torch.utils.data import DataLoader

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

from config.settings import (
    RegimeConfig, FactorTimingConfig, SectorGATConfig,
    BacktestConfig, ETF_UNIVERSE, SECTOR_ETFS, ETF_CATEGORY_GROUPS,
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

    hmm = GaussianHMM(REGIME_CFG)
    hmm_states = hmm.fit(macro_arr)
    logger.info(f"  HMM状态分布: {np.bincount(hmm_states)}")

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

# ════════════════════ Step 3: 线性截面基线 (Walk-forward) ════════════════════
def train_linear_baseline(features):
    logger.info("=" * 60)
    logger.info("Step 3: 训练线性截面基线模型 (Walk-forward RidgeCV)")
    
    panel = features["factor_panel_weekly"]     # [T, N, F]
    ret = features["factor_returns_weekly"]      # [T, N]
    dates = features["dates"]
    
    panel = np.nan_to_num(np.array(panel, dtype=np.float32), nan=0.0)
    ret = np.nan_to_num(np.array(ret, dtype=np.float32), nan=0.0)
    
    T, N, F = panel.shape
    predictions = np.full((T, N), np.nan)
    
    splitter = TimeSeriesSplitter(train_end="2022-12-31", val_end="2023-12-31")
    splits = splitter.split_index(dates)
    test_start = splits["test"][0] if len(splits["test"]) > 0 else T
    
    # 构造4周前瞻均值目标 (信噪比更高)
    FWD_WEEKS = 4
    ret_smooth = np.full_like(ret, np.nan)
    for t in range(T - FWD_WEEKS):
        ret_smooth[t] = np.nanmean(ret[t+1:t+1+FWD_WEEKS], axis=0)  # panel[t] -> avg(ret[t+1:t+5])
    
    # Walk-forward: 每季度(13周)retrain, expanding window
    retrain_points = list(range(test_start, T, 13))
    if retrain_points[-1] + 13 < T:
        retrain_points.append(retrain_points[-1] + 13)
    
    for qi, rp in enumerate(retrain_points):
        # 训练: panel[s] -> ret_smooth[s] (已含+1偏移，无泄漏)
        # ret_smooth[s] = avg(ret[s+1:s+5]), panel[s]只用close[s]
        train_end = min(rp - 1, T - FWD_WEEKS)  # 确保目标有效
        if train_end < 10:
            continue
        X_train = panel[:train_end].reshape(-1, F)
        y_fwd = ret_smooth[:train_end]
        
        # 目标: 截面rank (百分位, 更稳定)
        n_train_weeks = train_end
        y_rank = np.zeros(n_train_weeks * N)
        for s in range(n_train_weeks):
            valid = np.isfinite(y_fwd[s])
            if valid.sum() > 0:
                y_rank[s * N:(s + 1) * N] = scipy.stats.rankdata(np.nan_to_num(y_fwd[s])) / N
        
        mask = np.isfinite(X_train).all(axis=1) & np.isfinite(y_rank)
        if mask.sum() < 200:
            logger.warning(f"  Linear Q{qi}: 样本不足 ({mask.sum()}), 跳过")
            continue
        
        model = RidgeCV(alphas=[0.01, 0.1, 1.0, 10.0, 100.0])
        model.fit(X_train[mask], y_rank[mask])
        
        # 预测下一个季度: 用 panel[t] 预测未来4周趋势排名 (用于本周排序)
        pred_end = min(rp + 13, T)
        for t in range(rp, pred_end):
            x_t = panel[t]  # panel[t]预测avg(ret[t+1:t+5])，无泄漏
            valid = np.isfinite(x_t).all(axis=1)
            pred = np.full(N, np.nan)
            if valid.sum() > 0:
                pred[valid] = model.predict(x_t[valid])
            predictions[t] = pred
        
        logger.info(f"  Linear Q{qi}: weeks [{rp},{pred_end}) | "
                    f"alpha={model.alpha_:.1f} | train_samples={mask.sum()}")
    
    # 测试集IC评估
    test_idx = splits["test"]
    ics = []
    for t in test_idx:
        if t >= T or not np.isfinite(predictions[t]).all():
            continue
        p, a = predictions[t], ret[t]
        m = np.isfinite(p) & np.isfinite(a)
        if m.sum() > 5:
            ic, _ = spearmanr(p[m], a[m])
            if np.isfinite(ic):
                ics.append(ic)
    
    mean_ic = np.nanmean(ics) if ics else 0
    icir = mean_ic / (np.nanstd(ics) + 1e-8) if ics else 0
    logger.info(f"  线性模型 测试IC: {mean_ic:.4f}, ICIR: {icir:.4f} ({len(ics)} weeks)")
    
    return predictions

# ════════════════════ Step 4: Walk-forward TFT ════════════════════
def train_factor_timing(features, regime_z):
    logger.info("=" * 60)
    logger.info("Step 4: Walk-forward Panel TFT (季度retrain)")
    
    panel = features["factor_panel_weekly"]
    etf_ret = features["factor_returns_weekly"]
    dates = features["dates"]
    
    panel = np.nan_to_num(np.array(panel, dtype=np.float32), nan=0.0)
    etf_ret = np.nan_to_num(np.array(etf_ret, dtype=np.float32), nan=0.0)
    
    T, N, F = panel.shape
    lookback = FT_CFG.lookback_weeks
    FT_CFG.n_factors = N
    regime_dim = regime_z.shape[1] if regime_z is not None else 0
    
    # 构造4周前瞻均值目标 (信噪比更高)
    FWD_WEEKS = 4
    etf_ret_smooth = np.full_like(etf_ret, np.nan)
    for t in range(T - FWD_WEEKS):
        etf_ret_smooth[t] = np.nanmean(etf_ret[t+1:t+1+FWD_WEEKS], axis=0)
    # 用平滑目标训练，但保留原始目标用于IC评估
    etf_ret_train = np.nan_to_num(etf_ret_smooth, nan=0.0)
    
    logger.info(f"  Panel: [{T}, {N}, {F}], lookback={lookback}, d_model={FT_CFG.d_model}, fwd_weeks={FWD_WEEKS}")
    
    splitter = TimeSeriesSplitter(train_end="2022-12-31", val_end="2023-12-31")
    splits = splitter.split_index(dates)
    test_idx = splits["test"]
    test_start = test_idx[0] if len(test_idx) > 0 else T
    
    all_preds = np.full((T, N), np.nan)
    
    # Walk-forward: 每13周retrain一次
    retrain_points = list(range(test_start, T, 13))
    
    for qi, rp in enumerate(retrain_points):
        pred_end = min(rp + 13, T)
        val_weeks = 13  # 最近一季度作为验证
        val_start_idx = max(lookback + 1, rp - val_weeks)
        train_data_end = val_start_idx  # 训练到 val 开始前
        
        # 构建数据集 (使用平滑目标训练)
        train_ds = FactorTimingDataset(panel[:train_data_end], etf_ret_train[:train_data_end], lookback)
        val_ds = FactorTimingDataset(
            panel[max(0, val_start_idx - lookback):rp],
            etf_ret_train[max(0, val_start_idx - lookback):rp],
            lookback
        )
        
        if len(train_ds) < 20 or len(val_ds) < 3:
            logger.warning(f"  TFT Q{qi}: 数据不足 (train={len(train_ds)}, val={len(val_ds)}), 跳过")
            continue
        
        train_dl = DataLoader(train_ds, batch_size=FT_CFG.batch_size, shuffle=True)
        val_dl = DataLoader(val_ds, batch_size=64, shuffle=False)
        
        model = PanelTFT(cfg=FT_CFG, n_input_features=F, regime_dim=regime_dim).to(DEVICE)
        
        if qi == 0:
            n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            logger.info(f"  PanelTFT参数量: {n_params:,}")
        
        criterion = PanelTimingLoss(rank_weight=FT_CFG.rank_weight)
        optimizer = torch.optim.AdamW(model.parameters(), lr=FT_CFG.lr, weight_decay=FT_CFG.weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', factor=0.5, patience=10, min_lr=1e-6)
        
        best_val_ic = -float("inf")
        patience_counter = 0
        best_state = None
        max_epochs = 150  # Walk-forward用较少epoch
        
        for epoch in range(max_epochs):
            model.train()
            for batch in train_dl:
                x = batch["x"].to(DEVICE)
                y = batch["y"].to(DEVICE)
                loss = criterion(model(x), y)["total"]
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            
            # 验证
            model.eval()
            val_ics = []
            with torch.no_grad():
                for batch in val_dl:
                    x = batch["x"].to(DEVICE)
                    y = batch["y"].to(DEVICE)
                    scores = model(x)["scores"].cpu().numpy()
                    actual = y.cpu().numpy()
                    for b in range(scores.shape[0]):
                        m = np.isfinite(scores[b]) & np.isfinite(actual[b])
                        if m.sum() > 5:
                            ic, _ = spearmanr(scores[b][m], actual[b][m])
                            if np.isfinite(ic):
                                val_ics.append(ic)
            
            val_ic = np.nanmean(val_ics) if val_ics else 0.0
            scheduler.step(val_ic)
            
            if val_ic > best_val_ic:
                best_val_ic = val_ic
                patience_counter = 0
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                patience_counter += 1
                if patience_counter >= FT_CFG.patience:
                    break
        
        if best_state is not None:
            model.load_state_dict(best_state)
        
        # 预测 [rp, pred_end)
        model.eval()
        with torch.no_grad():
            for t in range(rp, pred_end):
                if t < lookback:
                    continue
                x = torch.FloatTensor(panel[t - lookback:t]).unsqueeze(0).to(DEVICE)
                all_preds[t] = model(x)["scores"].cpu().numpy()[0]
        
        logger.info(f"  TFT Q{qi}: weeks [{rp},{pred_end}) | "
                    f"val_ic={best_val_ic:.4f} | train={len(train_ds)} | "
                    f"stopped@ep{min(epoch+1, max_epochs)}")
    
    # 测试集IC汇总
    ics = []
    for t in test_idx:
        if t >= T or not np.isfinite(all_preds[t]).any():
            continue
        p, a = all_preds[t], etf_ret[t]
        m = np.isfinite(p) & np.isfinite(a) & (np.abs(a) > 1e-10)
        if m.sum() > 5:
            ic, _ = spearmanr(p[m], a[m])
            if np.isfinite(ic):
                ics.append(ic)
    
    mean_ic = np.nanmean(ics) if ics else 0
    icir = mean_ic / (np.nanstd(ics) + 1e-8) if ics else 0
    logger.info(f"  TFT测试集 IC: {mean_ic:.4f}, ICIR: {icir:.4f} ({len(ics)} weeks)")
    
    return all_preds

# ════════════════════ Step 5: Walk-forward GAT ════════════════════
def train_gat(features):
    logger.info("=" * 60)
    logger.info("Step 5: Walk-forward GAT Sector Rotation (季度retrain)")
    
    node_feat = features["sector_node_features_weekly"]
    sector_ret = features["sector_returns_weekly"]
    static_edges = features["sector_static_edges"]
    sector_dates = features["sector_dates"]
    
    node_feat = np.nan_to_num(np.array(node_feat, dtype=np.float32), nan=0.0)
    sector_ret = np.nan_to_num(np.array(sector_ret, dtype=np.float32), nan=0.0)
    
    # 宏观PCA拼接
    macro_pca = features.get("macro_pca_weekly")
    if macro_pca is not None:
        n_macro = macro_pca.shape[1]
        macro_for_gat = macro_pca[:node_feat.shape[0]]
        macro_broadcast = np.tile(macro_for_gat[:, np.newaxis, :], (1, node_feat.shape[1], 1))
        node_feat = np.concatenate([node_feat, macro_broadcast], axis=-1)
        logger.info(f"  GAT节点特征: 量价{node_feat.shape[2]-n_macro}维 + 宏观PCA{n_macro}维 = {node_feat.shape[2]}维")
    
    T, N_sec, F = node_feat.shape
    lookback = GAT_CFG.lookback_weeks
    logger.info(f"  GAT输入: T={T}, N={N_sec}行业, F={F}特征, lookback={lookback}")
    
    dynamic_corr = features["sector_dynamic_corr_weekly"]
    if hasattr(dynamic_corr, "values"):
        dynamic_corr = np.array(dynamic_corr)
    
    splitter = TimeSeriesSplitter(train_end="2022-12-31", val_end="2023-12-31")
    splits = splitter.split_index(sector_dates)
    test_idx = splits["test"]
    test_start = test_idx[0] if len(test_idx) > 0 else T
    
    all_preds = np.full((T, N_sec), np.nan)
    retrain_points = list(range(test_start, T, 13))
    
    def listmle_loss(scores, targets):
        sorted_idx = torch.argsort(targets, dim=-1, descending=True)
        sorted_scores = torch.gather(scores, -1, sorted_idx)
        max_score = sorted_scores.max(dim=-1, keepdim=True).values
        log_cumsumexp = torch.logcumsumexp(
            (sorted_scores - max_score).flip(dims=[-1]), dim=-1
        ).flip(dims=[-1])
        return -(sorted_scores - max_score - log_cumsumexp).mean()
    
    def build_edges(t_idx):
        """构建时间步t的动态+静态边"""
        if dynamic_corr is not None and t_idx < len(dynamic_corr):
            corr = dynamic_corr[t_idx]
            m = np.abs(corr) > GAT_CFG.dynamic_edge_threshold
            np.fill_diagonal(m, False)
            rows, cols = np.where(m)
            dyn = np.stack([rows, cols], axis=0) if len(rows) > 0 else np.zeros((2, 0), dtype=int)
            all_e = np.concatenate([static_edges, dyn], axis=1)
            all_e = np.unique(all_e, axis=1)
            return torch.LongTensor(all_e)
        return torch.LongTensor(static_edges)
    
    for qi, rp in enumerate(retrain_points):
        pred_end = min(rp + 13, T)
        val_weeks = 13
        val_start = max(lookback + 1, rp - val_weeks)
        
        train_ds = SectorRotationDataset(
            node_feat[:val_start], sector_ret[:val_start], static_edges,
            dynamic_corr[:val_start] if dynamic_corr is not None else None,
            lookback=lookback
        )
        val_ds = SectorRotationDataset(
            node_feat[max(0, val_start - lookback):rp],
            sector_ret[max(0, val_start - lookback):rp],
            static_edges,
            dynamic_corr[max(0, val_start - lookback):rp] if dynamic_corr is not None else None,
            lookback=lookback
        )
        
        if len(train_ds) < 10 or len(val_ds) < 3:
            logger.warning(f"  GAT Q{qi}: 数据不足, 跳过")
            continue
        
        train_dl = DataLoader(train_ds, batch_size=GAT_CFG.batch_size, shuffle=True,
                              collate_fn=sector_rotation_collate_fn)
        val_dl = DataLoader(val_ds, batch_size=32, shuffle=False,
                            collate_fn=sector_rotation_collate_fn)
        
        model = TemporalGAT(cfg=GAT_CFG, n_node_features=F).to(DEVICE)
        if qi == 0:
            n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            logger.info(f"  GAT参数量: {n_params:,}")
        
        optimizer = torch.optim.AdamW(model.parameters(), lr=GAT_CFG.lr, weight_decay=GAT_CFG.weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', factor=0.5, patience=6, min_lr=1e-6)
        
        best_val_ic = -float("inf")
        patience_counter = 0
        best_state = None
        max_epochs = 100  # Walk-forward用较少epoch
        
        for epoch in range(max_epochs):
            model.train()
            total_loss = 0
            n = 0
            for batch in train_dl:
                x = batch["x"].to(DEVICE)
                y_ret = batch["y_return"].to(DEVICE)
                edge_indices = batch["edge_index"]
                batch_loss = 0
                for i in range(x.shape[0]):
                    xi = x[i:i + 1]
                    ei = edge_indices[i].to(DEVICE)
                    out = model(xi, [ei])
                    batch_loss = batch_loss + listmle_loss(out["scores"].squeeze(0), y_ret[i])
                batch_loss = batch_loss / x.shape[0]
                optimizer.zero_grad()
                batch_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total_loss += batch_loss.item()
                n += 1
            
            # 每5个epoch验证
            if epoch % 5 == 0 or epoch == max_epochs - 1:
                model.eval()
                val_ics = []
                with torch.no_grad():
                    for batch in val_dl:
                        x = batch["x"].to(DEVICE)
                        y_ret = batch["y_return"].numpy()
                        edge_indices = batch["edge_index"]
                        for i in range(x.shape[0]):
                            xi = x[i:i + 1]
                            ei = edge_indices[i].to(DEVICE)
                            scores = model(xi, [ei])["scores"].squeeze(0).cpu().numpy()
                            actual = y_ret[i]
                            m = np.isfinite(scores) & np.isfinite(actual)
                            if m.sum() > 3:
                                ic, _ = spearmanr(scores[m], actual[m])
                                if np.isfinite(ic):
                                    val_ics.append(ic)
                
                val_ic = np.nanmean(val_ics) if val_ics else 0
                scheduler.step(val_ic)
                
                if val_ic > best_val_ic:
                    best_val_ic = val_ic
                    patience_counter = 0
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}
                else:
                    patience_counter += 1
                    if patience_counter >= 4:
                        break
        
        if best_state is not None:
            model.load_state_dict(best_state)
        
        # 预测 [rp, pred_end)
        model.eval()
        with torch.no_grad():
            for t in range(rp, pred_end):
                if t < lookback:
                    continue
                x = torch.FloatTensor(node_feat[t - lookback:t]).unsqueeze(0).to(DEVICE)
                ei = build_edges(t - 1).to(DEVICE)
                scores = model(x, [ei])["scores"].squeeze(0).cpu().numpy()
                all_preds[t] = scores
        
        logger.info(f"  GAT Q{qi}: weeks [{rp},{pred_end}) | val_ic={best_val_ic:.4f}")
    
    # 测试集IC
    ics = []
    for t in test_idx:
        if t >= T or not np.isfinite(all_preds[t]).any():
            continue
        p, a = all_preds[t], sector_ret[t]
        m = np.isfinite(p) & np.isfinite(a)
        if m.sum() > 3:
            ic, _ = spearmanr(p[m], a[m])
            if np.isfinite(ic):
                ics.append(ic)
    
    test_ic = np.nanmean(ics) if ics else 0
    test_icir = test_ic / (np.nanstd(ics) + 1e-8) if ics else 0
    logger.info(f"  GAT测试集 IC: {test_ic:.4f}, ICIR: {test_icir:.4f} ({len(ics)} weeks)")
    
    return all_preds

# ════════════════════ Step 6: 回测 (毒性模型剔除 + 信号加权) ════════════════════
def run_backtest(features, linear_preds, tft_preds, gat_preds):
    logger.info("=" * 60)
    logger.info("Step 6: 回测验证 (毒性模型自动剔除 + 信号强度加权)")
    
    weekly_return = DataProcessor.load_processed_etf("weekly_return")
    
    ft_codes = features["factor_codes"]
    ft_names = features["factor_names"]
    dates = features["dates"]
    etf_ret = np.nan_to_num(np.array(features["factor_returns_weekly"], dtype=np.float32), nan=0.0)
    sector_ret = np.nan_to_num(np.array(features["sector_returns_weekly"], dtype=np.float32), nan=0.0)
    
    sector_codes = [e["code"] for e in SECTOR_ETFS if e["code"] in weekly_return.columns]
    ft_code_to_idx = {c: i for i, c in enumerate(ft_codes)}
    sector_code_to_idx = {c: i for i, c in enumerate(sector_codes)}
    
    # 测试期
    splitter = TimeSeriesSplitter(train_end="2022-12-31", val_end="2023-12-31")
    splits = splitter.split_index(dates)
    test_idx = splits["test"]
    
    # GAT日期对齐映射
    sector_dates = features["sector_dates"]
    gat_date_to_idx = {d: i for i, d in enumerate(sector_dates)}
    
    n_top = 10
    strategy_returns = []
    benchmark_returns = []
    rebalance_dates = []
    prev_holdings = None
    
    # 滚动IC追踪 (用于自适应加权, 无look-ahead)
    ic_hist_linear = []
    ic_hist_tft = []
    ic_hist_gat = []
    lookback_ic = 26
    
    def zscore(arr):
        m, s = np.nanmean(arr), np.nanstd(arr) + 1e-8
        return (arr - m) / s
    
    for ti, t in enumerate(test_idx):
        date = dates[t]
        if date not in weekly_return.index:
            continue
        if t >= len(linear_preds) or t >= len(tft_preds):
            continue
        
        has_linear = np.isfinite(linear_preds[t]).any()
        has_tft = np.isfinite(tft_preds[t]).any()
        
        # 查找对应GAT时间索引
        gat_t = gat_date_to_idx.get(date, -1)
        has_gat = gat_t >= 0 and gat_t < len(gat_preds) and np.isfinite(gat_preds[gat_t]).any()
        
        if not has_tft and not has_linear:
            continue
        
        # ── 自适应权重: 基于过去IC, 毒性模型自动剔除 (IC<0 → 权重=0) ──
        n_hist = len(ic_hist_tft)
        if n_hist >= 4:
            lb = min(lookback_ic, n_hist)
            w_l = max(np.mean(ic_hist_linear[-lb:]), 0)  # IC<0自动剔除
            w_t = max(np.mean(ic_hist_tft[-lb:]), 0)
            w_g = max(np.mean(ic_hist_gat[-lb:]), 0)
        else:
            # 预热期: TFT主导, 其他等权
            w_l, w_t, w_g = 0.3, 1.0, 0.3
        
        w_sum = w_l + w_t + w_g + 1e-8
        w_l, w_t, w_g = w_l / w_sum, w_t / w_sum, w_g / w_sum
        
        # ── 融合信号: 统一归一化后加权 ──
        N = len(ft_codes)
        lin_z = zscore(linear_preds[t]) if has_linear else np.zeros(N)
        tft_z = zscore(tft_preds[t]) if has_tft else np.zeros(N)
        
        # 基础融合: 所有ETF用linear+TFT
        final_scores = w_l * lin_z + w_t * tft_z
        
        # GAT对行业ETF的增量贡献 (归一化后混合, 修复权重不一致bug)
        if has_gat and w_g > 0.01:
            gat_z = zscore(gat_preds[gat_t])
            for sc, si in sector_code_to_idx.items():
                if sc in ft_code_to_idx and si < len(gat_z):
                    ft_i = ft_code_to_idx[sc]
                    # 统一归一化: w_l + w_t + w_g = 1.0 (已在上面保证)
                    final_scores[ft_i] = w_l * lin_z[ft_i] + w_t * tft_z[ft_i] + w_g * gat_z[si]
        
        # ── 记录本周IC (用于未来自适应加权) ──
        actual = etf_ret[t]
        m = np.isfinite(actual) & (np.abs(actual) > 1e-10)
        
        if has_linear and m.sum() > 5:
            ic_l, _ = spearmanr(linear_preds[t][m], actual[m])
            ic_hist_linear.append(ic_l if np.isfinite(ic_l) else 0)
        else:
            ic_hist_linear.append(0)
        
        if has_tft and m.sum() > 5:
            ic_t, _ = spearmanr(tft_preds[t][m], actual[m])
            ic_hist_tft.append(ic_t if np.isfinite(ic_t) else 0)
        else:
            ic_hist_tft.append(0)
        
        if has_gat:
            gat_actual = sector_ret[gat_t] if gat_t < len(sector_ret) else np.zeros(len(sector_codes))
            m_g = np.isfinite(gat_preds[gat_t]) & np.isfinite(gat_actual)
            if m_g.sum() > 3:
                ic_g, _ = spearmanr(gat_preds[gat_t][m_g], gat_actual[m_g])
                ic_hist_gat.append(ic_g if np.isfinite(ic_g) else 0)
            else:
                ic_hist_gat.append(0)
        else:
            ic_hist_gat.append(0)
        
        # ── 选Top-K并计算收益 (信号强度加权) ──
        valid_codes = [c for c in ft_codes if c in weekly_return.columns]
        actual_rets = weekly_return.loc[date, valid_codes].values
        
        valid_mask = np.isfinite(final_scores[:len(valid_codes)]) & np.isfinite(actual_rets)
        if valid_mask.sum() < n_top:
            continue
        
        scores = np.where(valid_mask, final_scores[:len(valid_codes)], -np.inf)
        top_k = np.argsort(scores)[-n_top:]
        
        # 信号强度加权: softmax温度加权 (而非等权)
        top_scores = scores[top_k]
        top_scores_centered = top_scores - top_scores.mean()  # 中心化防溢出
        temperature = 1.0
        weights = np.exp(top_scores_centered / temperature)
        weights = weights / weights.sum()
        strat_ret = np.sum(actual_rets[top_k] * weights)
        
        bench_code = BT_CFG.benchmark
        if bench_code in weekly_return.columns and date in weekly_return.index:
            bench_ret = weekly_return.loc[date, bench_code]
            if not np.isfinite(bench_ret):
                bench_ret = 0.0
        else:
            bench_ret = np.nanmean(actual_rets[valid_mask])
        
        # 交易成本
        if prev_holdings is not None:
            turnover = len(set(top_k.tolist()) - set(prev_holdings.tolist())) / n_top
            strat_ret -= turnover * BT_CFG.transaction_cost * 2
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
    
    strat_cum = np.cumprod(1 + strategy_returns)
    bench_cum = np.cumprod(1 + benchmark_returns)
    
    n_weeks = len(strategy_returns)
    ann = 52
    
    strat_ann_ret = np.mean(strategy_returns) * ann
    strat_ann_vol = np.std(strategy_returns) * np.sqrt(ann)
    strat_sharpe = strat_ann_ret / (strat_ann_vol + 1e-8)
    
    bench_ann_ret = np.mean(benchmark_returns) * ann
    bench_sharpe = bench_ann_ret / (np.std(benchmark_returns) * np.sqrt(ann) + 1e-8)
    
    excess_ann_ret = np.mean(excess_returns) * ann
    excess_ir = excess_ann_ret / (np.std(excess_returns) * np.sqrt(ann) + 1e-8)
    
    def max_drawdown(cum):
        peak = np.maximum.accumulate(cum)
        return np.min((cum - peak) / peak)
    
    strat_mdd = max_drawdown(strat_cum)
    bench_mdd = max_drawdown(bench_cum)
    strat_calmar = strat_ann_ret / (abs(strat_mdd) + 1e-8)
    win_rate = (excess_returns > 0).mean()
    
    # 模型贡献度统计
    avg_ic_l = np.mean(ic_hist_linear) if ic_hist_linear else 0
    avg_ic_t = np.mean(ic_hist_tft) if ic_hist_tft else 0
    avg_ic_g = np.mean(ic_hist_gat) if ic_hist_gat else 0
    
    logger.info("=" * 60)
    logger.info("                    回测结果")
    logger.info("=" * 60)
    logger.info(f"  测试期: {rebalance_dates[0]} ~ {rebalance_dates[-1]} ({n_weeks}周)")
    logger.info(f"")
    logger.info(f"  模型IC贡献:")
    logger.info(f"    Linear  平均IC: {avg_ic_l:.4f}")
    logger.info(f"    TFT     平均IC: {avg_ic_t:.4f}")
    logger.info(f"    GAT     平均IC: {avg_ic_g:.4f}")
    logger.info(f"")
    logger.info(f"  Top-{n_top} 策略 (毒性剔除 + 信号加权):")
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
    logger.info("A股ETF量化研究框架 v5 - 多周期目标平滑 + 毒性剔除 + 信号加权")
    
    # Step 1: 特征
    features = load_features()
    
    # Step 2: Regime
    hmm, vae, hmm_states, regime_z, macro_arr = train_regime(features)
    
    # Step 3: 线性基线 (最快, 提供稳定IC地板)
    linear_preds = train_linear_baseline(features)
    
    # Step 4: Walk-forward TFT (季度retrain)
    tft_preds = train_factor_timing(features, regime_z)
    
    # Step 5: Walk-forward GAT (季度retrain)
    gat_preds = train_gat(features)
    
    # Step 6: 回测 (三模型自适应集成)
    results = run_backtest(features, linear_preds, tft_preds, gat_preds)
    
    logger.info("全流程完成!")

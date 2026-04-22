"""
Regime建模模块
- 方案1: Gaussian HMM (baseline)
- 方案2: VAE-based Regime Encoder (进阶)
- 输出连续的市场状态向量 z, 作为其他模型的conditioning variable
"""
import logging
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from config.settings import RegimeConfig

logger = logging.getLogger(__name__)


# ────────────── 方案1: HMM Baseline ──────────────

class GaussianHMM:
    """
    高斯隐马尔可夫模型 (使用hmmlearn)
    用于识别3个离散市场状态: 扩张/收缩/过渡
    """

    def __init__(self, cfg: RegimeConfig = RegimeConfig()):
        self.cfg = cfg
        self.model = None

    def fit(self, X: np.ndarray, n_init: int = 10, degenerate_threshold: float = 0.05) -> np.ndarray:
        """
        X: [T, n_features] 宏观因子时间序列
        返回: [T] 状态标签

        n_init: 多次随机初始化取最优 (解决HMM对初始值敏感的问题)
        degenerate_threshold: 任一状态占比低于此阈值则视为退化, 重新拟合
        """
        try:
            from hmmlearn.hmm import GaussianHMM as HMM
        except ImportError:
            logger.warning("hmmlearn未安装, 使用简单K-means替代HMM")
            return self._kmeans_fallback(X)

        # 清理数据
        X_clean = np.nan_to_num(X, nan=0.0)

        best_model = None
        best_score = -np.inf
        best_states = None

        for i in range(n_init):
            model = HMM(
                n_components=self.cfg.n_states,
                covariance_type=self.cfg.hmm_covariance_type,
                n_iter=self.cfg.hmm_n_iter,
                random_state=42 + i,
            )
            try:
                model.fit(X_clean)
                score = model.score(X_clean)
                states = model.predict(X_clean)

                # 检查状态退化: 任一状态占比 < threshold
                proportions = np.array([(states == s).sum() / len(states)
                                        for s in range(self.cfg.n_states)])
                is_degenerate = np.any(proportions < degenerate_threshold)

                if is_degenerate:
                    logger.debug(f"  HMM init {i}: score={score:.1f}, 退化 (占比={proportions}), 跳过")
                    continue

                if score > best_score:
                    best_score = score
                    best_model = model
                    best_states = states
                    logger.debug(f"  HMM init {i}: score={score:.1f}, 占比={proportions} ✓ (新最优)")
            except Exception as e:
                logger.debug(f"  HMM init {i}: 拟合失败 ({e})")
                continue

        # 如果所有非退化拟合都失败, 放宽约束取最高score
        if best_model is None:
            logger.warning("所有HMM初始化均退化, 放宽约束重试...")
            for i in range(n_init):
                model = HMM(
                    n_components=self.cfg.n_states,
                    covariance_type=self.cfg.hmm_covariance_type,
                    n_iter=self.cfg.hmm_n_iter,
                    random_state=42 + i,
                )
                try:
                    model.fit(X_clean)
                    score = model.score(X_clean)
                    if score > best_score:
                        best_score = score
                        best_model = model
                        best_states = model.predict(X_clean)
                except Exception:
                    continue

        if best_model is None:
            logger.warning("HMM完全失败, 回退到K-means")
            return self._kmeans_fallback(X)

        self.model = best_model
        states = best_states

        # 按均值排序状态 (确保一致性)
        state_means = [X_clean[states == s].mean() for s in range(self.cfg.n_states)]
        order = np.argsort(state_means)
        state_map = {old: new for new, old in enumerate(order)}
        states = np.array([state_map[s] for s in states])

        logger.info(f"HMM拟合完成: {self.cfg.n_states}个状态 (best score={best_score:.1f}, n_init={n_init})")
        for s in range(self.cfg.n_states):
            n = (states == s).sum()
            logger.info(f"  状态{s}: {n}个样本 ({n/len(states)*100:.1f}%)")

        return states

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """返回各状态的后验概率 [T, n_states]"""
        if self.model is None:
            raise RuntimeError("模型未训练")
        X_clean = np.nan_to_num(X, nan=0.0)
        return self.model.predict_proba(X_clean)

    def _kmeans_fallback(self, X: np.ndarray) -> np.ndarray:
        """K-means fallback"""
        from sklearn.cluster import KMeans
        X_clean = np.nan_to_num(X, nan=0.0)
        km = KMeans(n_clusters=self.cfg.n_states, random_state=42, n_init=10)
        states = km.fit_predict(X_clean)
        # 排序
        state_means = [X_clean[states == s].mean() for s in range(self.cfg.n_states)]
        order = np.argsort(state_means)
        state_map = {old: new for new, old in enumerate(order)}
        return np.array([state_map[s] for s in states])


# ────────────── 方案2: VAE Regime Encoder ──────────────

class RegimeVAE(nn.Module):
    """
    VAE-based Regime Encoder
    将过去N周的宏观+市场数据编码为低维连续状态向量 z
    z 作为 conditioning variable 传入因子择时模型和GAT模型
    """

    def __init__(self, cfg: RegimeConfig, n_features: int):
        super().__init__()
        self.cfg = cfg
        d = cfg.vae_hidden_dim
        z_dim = cfg.vae_latent_dim

        # Encoder: 时序输入 -> 隐变量
        self.encoder_rnn = nn.GRU(
            input_size=n_features,
            hidden_size=d,
            num_layers=2,
            batch_first=True,
            dropout=0.1,
        )
        self.fc_mu = nn.Linear(d, z_dim)
        self.fc_logvar = nn.Linear(d, z_dim)

        # Decoder: 隐变量 -> 重构输入
        self.decoder_proj = nn.Linear(z_dim, d)
        self.decoder_rnn = nn.GRU(
            input_size=d,
            hidden_size=d,
            num_layers=2,
            batch_first=True,
            dropout=0.1,
        )
        self.decoder_out = nn.Linear(d, n_features)

        # 半监督: 状态分类头 (可选, 用HMM标签监督)
        self.state_classifier = nn.Sequential(
            nn.Linear(z_dim, d),
            nn.GELU(),
            nn.Linear(d, cfg.n_states),
        )

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        x: [B, T, n_features]
        返回: z, mu, logvar
        """
        _, h = self.encoder_rnn(x)  # h: [2, B, d]
        h = h[-1]  # 取最后一层 [B, d]

        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)

        # Reparameterization trick
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            z = mu + eps * std
        else:
            z = mu

        return z, mu, logvar

    def decode(self, z: torch.Tensor, seq_len: int) -> torch.Tensor:
        """
        z: [B, z_dim]
        返回: [B, T, n_features]
        """
        h = self.decoder_proj(z)  # [B, d]
        # 复制到每个时间步
        h = h.unsqueeze(1).expand(-1, seq_len, -1)  # [B, T, d]
        out, _ = self.decoder_rnn(h)  # [B, T, d]
        return self.decoder_out(out)  # [B, T, n_features]

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        B, T, _ = x.shape
        z, mu, logvar = self.encode(x)
        recon = self.decode(z, T)
        state_logits = self.state_classifier(z)

        return {
            "z": z,           # [B, z_dim] 状态向量 (传入其他模型)
            "mu": mu,
            "logvar": logvar,
            "recon": recon,   # [B, T, n_features]
            "state_logits": state_logits,  # [B, n_states]
        }


class RegimeVAELoss(nn.Module):
    """VAE损失 = 重构损失 + KL散度 + (可选)分类损失"""

    def __init__(self, kl_weight: float = 0.1, cls_weight: float = 0.5):
        super().__init__()
        self.kl_weight = kl_weight
        self.cls_weight = cls_weight

    def forward(
        self,
        output: Dict[str, torch.Tensor],
        target_x: torch.Tensor,
        target_label: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        # 重构损失
        recon_loss = F.mse_loss(output["recon"], target_x)

        # KL散度
        mu, logvar = output["mu"], output["logvar"]
        kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

        total = recon_loss + self.kl_weight * kl_loss

        # 分类损失 (半监督)
        cls_loss = torch.tensor(0.0, device=target_x.device)
        if target_label is not None:
            cls_loss = F.cross_entropy(output["state_logits"], target_label)
            total = total + self.cls_weight * cls_loss

        return {
            "total": total,
            "recon": recon_loss,
            "kl": kl_loss,
            "cls": cls_loss,
        }


class RegimeTrainer:
    """Regime模型训练器: 先HMM得到伪标签, 再训练VAE"""

    def __init__(self, cfg: RegimeConfig, n_features: int):
        self.cfg = cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.hmm = GaussianHMM(cfg)
        self.vae = RegimeVAE(cfg, n_features).to(self.device)
        self.criterion = RegimeVAELoss(kl_weight=cfg.vae_kl_weight)
        self.optimizer = torch.optim.Adam(self.vae.parameters(), lr=cfg.vae_lr)

    def fit_hmm(self, macro_features: np.ndarray) -> np.ndarray:
        """第一步: 用HMM获取伪标签"""
        logger.info("Step 1: 训练HMM获取regime伪标签...")
        states = self.hmm.fit(macro_features)
        return states

    def fit_vae(self, dataloader: DataLoader) -> Dict:
        """第二步: 训练VAE"""
        logger.info("Step 2: 训练VAE Regime Encoder...")
        history = []

        for epoch in range(self.cfg.vae_epochs):
            self.vae.train()
            epoch_losses = {"total": 0, "recon": 0, "kl": 0, "cls": 0}
            n = 0

            for batch in dataloader:
                x = batch["x"].to(self.device)
                label = batch.get("label")
                if label is not None:
                    label = label.to(self.device)

                output = self.vae(x)
                losses = self.criterion(output, x, label)

                self.optimizer.zero_grad()
                losses["total"].backward()
                self.optimizer.step()

                for k in epoch_losses:
                    epoch_losses[k] += losses[k].item()
                n += 1

            epoch_losses = {k: v / max(n, 1) for k, v in epoch_losses.items()}
            history.append(epoch_losses)

            if epoch % 10 == 0:
                logger.info(
                    f"VAE Epoch {epoch:3d} | "
                    f"Total: {epoch_losses['total']:.4f} | "
                    f"Recon: {epoch_losses['recon']:.4f} | "
                    f"KL: {epoch_losses['kl']:.4f} | "
                    f"Cls: {epoch_losses['cls']:.4f}"
                )

        return {"history": history}

    @torch.no_grad()
    def encode(self, dataloader: DataLoader) -> np.ndarray:
        """获取所有样本的regime状态向量"""
        self.vae.eval()
        all_z = []
        for batch in dataloader:
            x = batch["x"].to(self.device)
            output = self.vae(x)
            all_z.append(output["z"].cpu())
        return torch.cat(all_z, dim=0).numpy()

    def fit(self, macro_features: np.ndarray, dataloader: DataLoader) -> Tuple[np.ndarray, Dict]:
        """完整训练流程"""
        hmm_states = self.fit_hmm(macro_features)
        vae_history = self.fit_vae(dataloader)
        regime_z = self.encode(dataloader)
        return regime_z, vae_history

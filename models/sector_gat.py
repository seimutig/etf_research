"""
GAT行业轮动模型 — Temporal Graph Attention Network
- 2层GAT + GRU时序聚合
- 静态产业链边 + 动态相关性边
- ListMLE ranking loss
- Attention权重可解释
"""
import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from config.settings import SectorGATConfig

logger = logging.getLogger(__name__)


class TemporalAttentionPool(nn.Module):
    """时序注意力池化"""
    def __init__(self, d_model: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = torch.softmax(self.attn(x), dim=1)
        return (w * x).sum(dim=1)


class GATLayer(nn.Module):
    """
    Graph Attention Layer (多头)
    手动实现, 不依赖 PyG (减少依赖)
    """

    def __init__(self, in_dim: int, out_dim: int, n_heads: int = 4, dropout: float = 0.1,
                 concat: bool = True):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = out_dim // n_heads if concat else out_dim
        self.concat = concat

        self.W = nn.Linear(in_dim, self.head_dim * n_heads, bias=False)
        self.a_src = nn.Parameter(torch.randn(n_heads, self.head_dim))
        self.a_dst = nn.Parameter(torch.randn(n_heads, self.head_dim))
        self.leaky_relu = nn.LeakyReLU(0.2)
        self.dropout = nn.Dropout(dropout)

        nn.init.xavier_uniform_(self.W.weight)
        nn.init.xavier_uniform_(self.a_src.unsqueeze(0))
        nn.init.xavier_uniform_(self.a_dst.unsqueeze(0))

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x: [N, in_dim]  节点特征
        edge_index: [2, E]  边索引
        返回: (out: [N, out_dim], attn_weights: [E, n_heads])
        """
        N = x.size(0)
        h = self.W(x)  # [N, head_dim * n_heads]
        h = h.view(N, self.n_heads, self.head_dim)  # [N, H, D]

        src, dst = edge_index[0], edge_index[1]

        # Attention scores
        e_src = (h[src] * self.a_src.unsqueeze(0)).sum(dim=-1)  # [E, H]
        e_dst = (h[dst] * self.a_dst.unsqueeze(0)).sum(dim=-1)  # [E, H]
        e = self.leaky_relu(e_src + e_dst)  # [E, H]

        # Softmax per destination node
        # 使用scatter实现稀疏softmax
        e_max = torch.zeros(N, self.n_heads, device=x.device)
        e_max.scatter_reduce_(0, dst.unsqueeze(1).expand_as(e), e, reduce="amax", include_self=False)
        e_norm = e - e_max[dst]
        e_exp = torch.exp(e_norm)

        e_sum = torch.zeros(N, self.n_heads, device=x.device)
        e_sum.scatter_add_(0, dst.unsqueeze(1).expand_as(e_exp), e_exp)
        e_sum = e_sum.clamp(min=1e-8)

        attn = e_exp / e_sum[dst]  # [E, H]
        attn = self.dropout(attn)

        # Message passing
        messages = h[src] * attn.unsqueeze(-1)  # [E, H, D]
        out = torch.zeros(N, self.n_heads, self.head_dim, device=x.device)
        out.scatter_add_(0, dst.unsqueeze(1).unsqueeze(2).expand_as(messages), messages)

        if self.concat:
            out = out.view(N, -1)  # [N, H * D]
        else:
            out = out.mean(dim=1)  # [N, D]

        return out, attn


class TemporalGAT(nn.Module):
    """
    时序GAT: 对每个时间步做GAT，然后用GRU聚合时序
    """

    def __init__(self, cfg: SectorGATConfig, n_node_features: int, regime_dim: int = 0):
        super().__init__()
        self.cfg = cfg
        d = cfg.hidden_dim

        # 节点特征投影
        self.node_proj = nn.Linear(n_node_features, d)

        # GAT layers
        self.gat_layers = nn.ModuleList()
        self.gat_norms = nn.ModuleList()
        for i in range(cfg.n_gat_layers):
            in_d = d
            out_d = d
            self.gat_layers.append(
                GATLayer(in_d, out_d, n_heads=cfg.n_heads, dropout=cfg.dropout, concat=True)
            )
            self.gat_norms.append(nn.LayerNorm(out_d))

        # 时序聚合: GRU + attention pooling
        self.gru = nn.GRU(
            input_size=d,
            hidden_size=cfg.gru_hidden,
            num_layers=2,
            batch_first=True,
            dropout=cfg.dropout,
        )
        self.temporal_pool = TemporalAttentionPool(cfg.gru_hidden)

        # Regime conditioning
        self.regime_dim = regime_dim
        if regime_dim > 0:
            self.regime_proj = nn.Linear(regime_dim, cfg.gru_hidden)

        # 输出头: 行业排序分数
        self.output_head = nn.Sequential(
            nn.Linear(cfg.gru_hidden + (regime_dim if regime_dim > 0 else 0), d),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d, 1),
        )

    def forward_single_graph(self, x: torch.Tensor, edge_index: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        单个时间步的GAT前向
        x: [N, feat_dim]
        edge_index: [2, E]
        返回: [N, hidden_dim], attention_weights
        """
        h = self.node_proj(x)
        all_attn = []

        for gat, norm in zip(self.gat_layers, self.gat_norms):
            h_new, attn = gat(h, edge_index)
            h = norm(h_new + h)  # 残差连接
            all_attn.append(attn)

        return h, all_attn[-1]  # 返回最后一层的attention

    def forward(
        self,
        x: torch.Tensor,                   # [B, T, N, feat_dim]
        edge_indices: List[torch.Tensor],   # list of [2, E_t] per sample
        regime_z: Optional[torch.Tensor] = None,  # [B, regime_dim]
    ) -> Dict[str, torch.Tensor]:
        B, T, N, F = x.shape

        # 对每个batch和时间步做GAT
        all_node_embeds = []  # [B, T, N, hidden]
        all_attns = []

        for b in range(B):
            time_embeds = []
            edge_idx = edge_indices[b] if isinstance(edge_indices, list) else edge_indices
            # 如果是统一边结构
            if isinstance(edge_idx, torch.Tensor) and edge_idx.dim() == 2:
                ei = edge_idx
            else:
                ei = edge_idx

            for t in range(T):
                node_feat = x[b, t]  # [N, F]
                h, attn = self.forward_single_graph(node_feat, ei.to(x.device))
                time_embeds.append(h)
                if t == T - 1:
                    all_attns.append(attn)

            time_embeds = torch.stack(time_embeds, dim=0)  # [T, N, hidden]
            all_node_embeds.append(time_embeds)

        node_embeds = torch.stack(all_node_embeds, dim=0)  # [B, T, N, hidden]

        # 对每个节点做时序聚合 (GRU)
        # reshape: [B*N, T, hidden]
        node_embeds_flat = node_embeds.permute(0, 2, 1, 3).reshape(B * N, T, -1)
        gru_out, _ = self.gru(node_embeds_flat)  # [B*N, T, gru_hidden]
        gru_last = self.temporal_pool(gru_out)  # attention pooling [B*N, gru_hidden]
        gru_last = gru_last.view(B, N, -1)  # [B, N, gru_hidden]

        # Regime conditioning
        if self.regime_dim > 0 and regime_z is not None:
            rz = regime_z.unsqueeze(1).expand(-1, N, -1)  # [B, N, regime_dim]
            gru_last = torch.cat([gru_last, rz], dim=-1)

        # 输出: 每个节点的排序分数
        scores = self.output_head(gru_last).squeeze(-1)  # [B, N]

        return {
            "scores": scores,
            "attention_weights": all_attns,  # 用于可解释性
        }


class SectorGATTrainer:
    """GAT行业轮动训练器"""

    def __init__(self, cfg: SectorGATConfig, n_node_features: int, regime_dim: int = 0):
        self.cfg = cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = TemporalGAT(cfg, n_node_features, regime_dim).to(self.device)
        self.criterion = ListMLELoss()
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=cfg.epochs
        )

    def train_epoch(self, dataloader: DataLoader) -> float:
        self.model.train()
        total_loss = 0
        n_batches = 0

        for batch in dataloader:
            x = batch["x"].to(self.device)
            edge_indices = batch["edge_index"]  # list of tensors
            y_return = batch["y_return"].to(self.device)

            output = self.model(x, edge_indices)
            loss = self.criterion(output["scores"], y_return)

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        self.scheduler.step()
        return total_loss / max(n_batches, 1)

    @torch.no_grad()
    def evaluate(self, dataloader: DataLoader) -> Dict[str, float]:
        self.model.eval()
        total_loss = 0
        all_preds = []
        all_targets = []
        n_batches = 0

        for batch in dataloader:
            x = batch["x"].to(self.device)
            edge_indices = batch["edge_index"]
            y_return = batch["y_return"].to(self.device)

            output = self.model(x, edge_indices)
            loss = self.criterion(output["scores"], y_return)

            all_preds.append(output["scores"].cpu())
            all_targets.append(y_return.cpu())
            total_loss += loss.item()
            n_batches += 1

        preds = torch.cat(all_preds).numpy()
        targets = torch.cat(all_targets).numpy()

        # Rank IC
        rank_ics = []
        for i in range(preds.shape[0]):
            from scipy.stats import spearmanr
            rho, _ = spearmanr(preds[i], targets[i])
            if not np.isnan(rho):
                rank_ics.append(rho)

        return {
            "loss": total_loss / max(n_batches, 1),
            "rank_ic": np.mean(rank_ics) if rank_ics else 0.0,
            "rank_icir": np.mean(rank_ics) / max(np.std(rank_ics), 1e-8) if rank_ics else 0.0,
        }

    def fit(self, train_loader: DataLoader, val_loader: DataLoader) -> Dict:
        best_val_loss = float("inf")
        patience_counter = 0
        history = {"train_loss": [], "val": []}

        for epoch in range(self.cfg.epochs):
            train_loss = self.train_epoch(train_loader)
            val_metrics = self.evaluate(val_loader)

            history["train_loss"].append(train_loss)
            history["val"].append(val_metrics)

            if val_metrics["loss"] < best_val_loss:
                best_val_loss = val_metrics["loss"]
                patience_counter = 0
                best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
            else:
                patience_counter += 1

            if epoch % 10 == 0:
                logger.info(
                    f"Epoch {epoch:3d} | "
                    f"Train Loss: {train_loss:.4f} | "
                    f"Val Loss: {val_metrics['loss']:.4f} | "
                    f"Rank IC: {val_metrics['rank_ic']:.4f} | "
                    f"ICIR: {val_metrics['rank_icir']:.4f}"
                )

            if patience_counter >= self.cfg.patience:
                logger.info(f"Early stopping at epoch {epoch}")
                break

        self.model.load_state_dict(best_state)
        return history


class ListMLELoss(nn.Module):
    """ListMLE ranking loss"""
    def forward(self, scores: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        sorted_idx = targets.argsort(dim=-1, descending=True)
        sorted_scores = scores.gather(1, sorted_idx)
        max_score = sorted_scores.max(dim=-1, keepdim=True).values
        shifted = sorted_scores - max_score
        cumsums = shifted.flip(dims=[-1]).logcumsumexp(dim=-1).flip(dims=[-1])
        loss = (cumsums - shifted).mean()
        return loss

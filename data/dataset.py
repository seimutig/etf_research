"""
PyTorch Dataset 封装
- FactorTimingDataset: 因子择时 (时序)
- SectorRotationDataset: GAT行业轮动 (图+时序)
- RegimeDataset: Regime建模
"""
import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


class TimeSeriesSplitter:
    """严格时间序列分割，避免 look-ahead bias"""

    def __init__(self, train_end: str, val_end: str):
        self.train_end = pd.Timestamp(train_end)
        self.val_end = pd.Timestamp(val_end)

    def split_index(self, dates: pd.DatetimeIndex) -> Dict[str, np.ndarray]:
        train_mask = dates <= self.train_end
        val_mask = (dates > self.train_end) & (dates <= self.val_end)
        test_mask = dates > self.val_end
        return {
            "train": np.where(train_mask)[0],
            "val": np.where(val_mask)[0],
            "test": np.where(test_mask)[0],
        }


class FactorTimingDataset(Dataset):
    """
    因子择时 Panel 数据集
    输入: [lookback, N_etf, F] 的 panel 时间序列
    目标: [N_etf] 下一周各ETF收益率
    """

    def __init__(
        self,
        panel_features: np.ndarray,    # [T, N, F]  周频panel特征
        etf_returns: np.ndarray,       # [T, N]     周频ETF收益率
        lookback: int = 12,
    ):
        super().__init__()
        assert len(panel_features) == len(etf_returns)
        self.features = torch.FloatTensor(panel_features)
        self.targets = torch.FloatTensor(etf_returns)
        self.lookback = lookback
        # 有效样本：从 lookback 开始，到倒数第二个（需要下一周的目标）
        self.valid_start = lookback
        self.valid_end = len(panel_features) - 1

    def __len__(self):
        return max(0, self.valid_end - self.valid_start)

    def __getitem__(self, idx):
        t = self.valid_start + idx
        x = self.features[t - self.lookback: t]  # [lookback, N, F]
        y = self.targets[t]  # [N] 下一周的ETF收益率
        return {"x": x, "y": y}


class SectorRotationDataset(Dataset):
    """
    GAT行业轮动数据集
    每个样本是一个时间窗口内的 graph sequence
    输入: 各行业节点特征序列 + 图结构
    目标: 下一周行业收益率排序
    """

    def __init__(
        self,
        node_features: np.ndarray,     # [T, n_sectors, n_features]  周频
        sector_returns: np.ndarray,    # [T, n_sectors]  周频行业收益率
        static_edge_index: np.ndarray, # [2, n_static_edges]
        dynamic_corr: Optional[np.ndarray] = None,  # [T, n_sectors, n_sectors]
        lookback: int = 26,
        dynamic_edge_threshold: float = 0.3,
    ):
        super().__init__()
        self.node_features = torch.FloatTensor(node_features)
        self.sector_returns = torch.FloatTensor(sector_returns)
        self.static_edge_index = torch.LongTensor(static_edge_index)
        self.dynamic_corr = dynamic_corr
        self.lookback = lookback
        self.threshold = dynamic_edge_threshold

        self.valid_start = lookback
        self.valid_end = len(node_features) - 1

    def __len__(self):
        return max(0, self.valid_end - self.valid_start)

    def _build_dynamic_edges(self, t: int) -> torch.LongTensor:
        """从相关性矩阵构建动态边"""
        if self.dynamic_corr is None:
            return self.static_edge_index

        corr = self.dynamic_corr[t]  # [n_sectors, n_sectors]
        # 阈值过滤
        mask = np.abs(corr) > self.threshold
        np.fill_diagonal(mask, False)
        rows, cols = np.where(mask)
        dynamic_edges = np.stack([rows, cols], axis=0)

        # 合并静态边和动态边
        all_edges = np.concatenate(
            [self.static_edge_index.numpy(), dynamic_edges], axis=1
        )
        # 去重
        all_edges = np.unique(all_edges, axis=1)
        return torch.LongTensor(all_edges)

    def __getitem__(self, idx):
        t = self.valid_start + idx
        # 时间窗口内的节点特征序列
        x = self.node_features[t - self.lookback: t]  # [lookback, n_sectors, n_feat]

        # 目标：下一周的行业收益率排序（转为排名）
        ret = self.sector_returns[t]  # [n_sectors]
        rank = torch.zeros_like(ret)
        sorted_idx = ret.argsort(descending=True)
        rank[sorted_idx] = torch.arange(len(ret), dtype=torch.float32)
        rank = rank / (len(ret) - 1)  # 归一化到 [0, 1]

        # 构建当前时间步的边
        edge_index = self._build_dynamic_edges(t - 1)

        return {
            "x": x,
            "edge_index": edge_index,
            "y_return": ret,
            "y_rank": rank,
        }


class RegimeDataset(Dataset):
    """
    Regime建模数据集
    输入: 过去N周的宏观+市场特征
    输出: 用于VAE重构 (无监督) 或 HMM状态标签 (半监督)
    """

    def __init__(
        self,
        macro_features: np.ndarray,  # [T, n_features]  周频
        lookback: int = 12,
        hmm_labels: Optional[np.ndarray] = None,  # [T] HMM预测的状态标签
    ):
        super().__init__()
        self.features = torch.FloatTensor(macro_features)
        self.lookback = lookback
        self.hmm_labels = (
            torch.LongTensor(hmm_labels) if hmm_labels is not None else None
        )

    def __len__(self):
        return max(0, len(self.features) - self.lookback)

    def __getitem__(self, idx):
        t = self.lookback + idx
        x = self.features[t - self.lookback: t]  # [lookback, n_features]
        sample = {"x": x}
        if self.hmm_labels is not None:
            sample["label"] = self.hmm_labels[t]
        return sample


def sector_rotation_collate_fn(batch: List[Dict]) -> Dict:
    """
    SectorRotationDataset 的自定义 collate_fn
    由于 edge_index 大小不同，需要特殊处理
    """
    x = torch.stack([s["x"] for s in batch])
    y_return = torch.stack([s["y_return"] for s in batch])
    y_rank = torch.stack([s["y_rank"] for s in batch])
    edge_indices = [s["edge_index"] for s in batch]

    return {
        "x": x,
        "edge_index": edge_indices,  # list of [2, E_i]
        "y_return": y_return,
        "y_rank": y_rank,
    }

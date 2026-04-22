"""
全局配置：ETF池定义、因子参数、模型超参、回测参数
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

# ──────────────────────────── 路径 ────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "storage"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODEL_DIR = PROJECT_ROOT / "outputs" / "models"
RESULT_DIR = PROJECT_ROOT / "outputs" / "results"

for _d in [RAW_DIR, PROCESSED_DIR, MODEL_DIR, RESULT_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

# ──────────────────────────── ETF池 ────────────────────────────
# 按大类分层定义，每支ETF: (代码, 名称, 类别, 子类别)
ETF_UNIVERSE: List[Dict] = [
    # === 宽基 ===
    {"code": "510300", "name": "沪深300ETF", "category": "broad", "sub": "hs300"},
    {"code": "510500", "name": "中证500ETF", "category": "broad", "sub": "zz500"},
    {"code": "512100", "name": "中证1000ETF", "category": "broad", "sub": "zz1000"},
    {"code": "159915", "name": "创业板ETF", "category": "broad", "sub": "cyb"},
    {"code": "588000", "name": "科创50ETF", "category": "broad", "sub": "kc50"},
    {"code": "510050", "name": "上证50ETF", "category": "broad", "sub": "sz50"},
    # === 行业 ===
    {"code": "159928", "name": "消费ETF", "category": "sector", "sub": "consumer"},
    {"code": "512010", "name": "医药ETF", "category": "sector", "sub": "pharma"},
    {"code": "512800", "name": "银行ETF", "category": "sector", "sub": "bank"},
    {"code": "512000", "name": "券商ETF", "category": "sector", "sub": "broker"},
    {"code": "512880", "name": "证券ETF", "category": "sector", "sub": "securities"},
    {"code": "515030", "name": "新能源ETF", "category": "sector", "sub": "newenergy"},
    {"code": "512660", "name": "军工ETF", "category": "sector", "sub": "military"},
    {"code": "512400", "name": "有色ETF", "category": "sector", "sub": "metals"},
    {"code": "515220", "name": "煤炭ETF", "category": "sector", "sub": "coal"},
    {"code": "512200", "name": "房地产ETF", "category": "sector", "sub": "realestate"},
    {"code": "516110", "name": "汽车ETF", "category": "sector", "sub": "auto"},
    {"code": "515700", "name": "新能车ETF", "category": "sector", "sub": "ev"},
    {"code": "159870", "name": "化工ETF", "category": "sector", "sub": "chemical"},
    {"code": "515210", "name": "钢铁ETF", "category": "sector", "sub": "steel"},
    {"code": "512980", "name": "传媒ETF", "category": "sector", "sub": "media"},
    {"code": "515050", "name": "5GETF", "category": "sector", "sub": "telecom5g"},
    {"code": "512480", "name": "半导体ETF", "category": "sector", "sub": "semiconductor"},
    {"code": "515230", "name": "软件ETF", "category": "sector", "sub": "software"},
    {"code": "159766", "name": "旅游ETF", "category": "sector", "sub": "tourism"},
    {"code": "516950", "name": "基建ETF", "category": "sector", "sub": "infra"},
    {"code": "159865", "name": "养殖ETF", "category": "sector", "sub": "farming"},
    {"code": "512170", "name": "医疗ETF", "category": "sector", "sub": "healthcare"},
    {"code": "159611", "name": "电力ETF", "category": "sector", "sub": "power"},
    {"code": "512690", "name": "酒ETF", "category": "sector", "sub": "liquor"},
    {"code": "159869", "name": "食品ETF", "category": "sector", "sub": "food"},
    # === 风格 ===
    {"code": "510880", "name": "红利ETF", "category": "style", "sub": "dividend"},
    {"code": "510030", "name": "价值ETF", "category": "style", "sub": "value"},
    {"code": "159967", "name": "成长ETF", "category": "style", "sub": "growth"},
    {"code": "512860", "name": "中证100ETF", "category": "style", "sub": "largecap"},
    # === 跨资产 ===
    {"code": "511010", "name": "国债ETF", "category": "cross_asset", "sub": "bond"},
    {"code": "511260", "name": "十年国债ETF", "category": "cross_asset", "sub": "bond10y"},
    {"code": "518880", "name": "黄金ETF", "category": "cross_asset", "sub": "gold"},
    {"code": "511880", "name": "银华日利ETF", "category": "cross_asset", "sub": "money"},
    {"code": "513100", "name": "纳指ETF", "category": "cross_asset", "sub": "nasdaq"},
    {"code": "159941", "name": "纳指100ETF", "category": "cross_asset", "sub": "nasdaq100"},
    {"code": "513500", "name": "标普500ETF", "category": "cross_asset", "sub": "sp500"},
]

# 行业ETF子集（用于GAT行业轮动）
SECTOR_ETFS = [e for e in ETF_UNIVERSE if e["category"] == "sector"]

# ETF分组索引（用于PanelTFT分层注意力）
# 根据 category 将ETF分为4组: broad, sector, style, cross_asset
# 运行时动态构建, 索引与实际加载的ETF对应
ETF_CATEGORY_GROUPS = {
    "broad": [e["code"] for e in ETF_UNIVERSE if e["category"] == "broad"],
    "sector": [e["code"] for e in ETF_UNIVERSE if e["category"] == "sector"],
    "style": [e["code"] for e in ETF_UNIVERSE if e["category"] == "style"],
    "cross_asset": [e["code"] for e in ETF_UNIVERSE if e["category"] == "cross_asset"],
}

# 产业链邻接关系 (上游 -> 下游)  用于GAT静态图
SUPPLY_CHAIN_EDGES = [
    ("metals", "steel"), ("metals", "chemical"), ("metals", "auto"),
    ("coal", "power"), ("coal", "steel"), ("coal", "chemical"),
    ("steel", "infra"), ("steel", "realestate"), ("steel", "auto"),
    ("chemical", "farming"), ("chemical", "newenergy"), ("chemical", "ev"),
    ("semiconductor", "telecom5g"), ("semiconductor", "software"),
    ("software", "media"), ("telecom5g", "media"),
    ("newenergy", "ev"), ("newenergy", "power"),
    ("pharma", "healthcare"),
    ("consumer", "liquor"), ("consumer", "food"), ("consumer", "tourism"),
    ("bank", "broker"), ("bank", "securities"), ("bank", "realestate"),
    ("realestate", "infra"),
]


# ──────────────────────────── 特征参数 ────────────────────────────
@dataclass
class FeatureConfig:
    # 量价因子回看窗口
    momentum_windows: List[int] = field(default_factory=lambda: [5, 10, 20, 60])
    volatility_window: int = 20
    liquidity_window: int = 20
    rsi_window: int = 14
    bollinger_window: int = 20

    # 宏观因子
    macro_rolling_window: int = 252  # 计算分位数的回看天数
    macro_diff_periods: List[int] = field(default_factory=lambda: [1, 5, 20])

    # 标准化
    zscore_window: int = 252
    missing_threshold: float = 0.3  # 缺失率阈值


# ──────────────────────────── 模型超参 ────────────────────────────
@dataclass
class FactorTimingConfig:
    lookback_weeks: int = 8
    n_factors: int = 42            # ETF数量, 运行时动态设置
    d_model: int = 16              # 隐层维度 (64→16 匹配小样本)
    n_heads: int = 2               # cross-asset attention heads
    n_encoder_layers: int = 1      # (reserved, GRU不用)
    d_ff: int = 32                 # FFN维度 (128→32)
    dropout: float = 0.5           # 更强正则化 (0.3→0.5)
    lr: float = 5e-4
    weight_decay: float = 1e-3
    epochs: int = 200
    batch_size: int = 16
    patience: int = 30
    rank_weight: float = 0.5       # ListMLE权重


@dataclass
class SectorGATConfig:
    n_sectors: int = 20
    node_feat_dim: int = 32
    hidden_dim: int = 32             # 64→32: 匹配小样本
    n_heads: int = 2                 # 4→2
    n_gat_layers: int = 1            # 2→1: 数据量不够多层
    gru_hidden: int = 32             # 64→32
    lookback_weeks: int = 8          # 12→8: 减少时序维度
    dropout: float = 0.4             # 0.3→0.4: 加强正则化
    dynamic_edge_threshold: float = 0.3
    dynamic_edge_window: int = 60
    lr: float = 5e-4                 # 1e-3→5e-4
    weight_decay: float = 1e-3       # 1e-4→1e-3
    epochs: int = 200                # 100→200
    batch_size: int = 16             # 32→16
    patience: int = 30               # 15→30


@dataclass
class RegimeConfig:
    # HMM
    n_states: int = 3
    hmm_covariance_type: str = "full"
    hmm_n_iter: int = 200
    # VAE
    vae_input_weeks: int = 12
    vae_latent_dim: int = 8
    vae_hidden_dim: int = 64
    vae_lr: float = 1e-3
    vae_epochs: int = 50
    vae_batch_size: int = 64
    vae_kl_weight: float = 0.1


@dataclass
class EnsembleConfig:
    n_experts: int = 3
    gating_hidden_dim: int = 32
    regime_dim: int = 8  # regime状态向量维度


# ──────────────────────────── 回测参数 ────────────────────────────
@dataclass
class BacktestConfig:
    train_start: str = "2018-01-01"
    train_end: str = "2022-12-31"
    val_start: str = "2023-01-01"
    val_end: str = "2023-12-31"
    test_start: str = "2024-01-01"
    test_end: str = "2025-12-31"
    rebalance_freq: str = "W"  # 周频
    retrain_freq: str = "Q"  # 每季度retrain
    expanding_window: bool = True
    max_weight_single: float = 0.20  # 单ETF权重上限
    max_weight_sector: float = 0.30  # 单行业暴露上限
    max_turnover: float = 0.30  # 周度换手率上限
    transaction_cost: float = 0.0003  # 单边万3
    slippage: float = 0.0001  # 滑点
    benchmark: str = "510300"  # 沪深300ETF作为benchmark

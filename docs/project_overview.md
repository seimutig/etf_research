# A股ETF量化研究框架 — 项目文档

## 1. 项目背景

本项目是一个面向A股ETF的多模型量化研究框架，覆盖42支宽基/行业/主题ETF，目标是通过深度学习模型实现**因子择时**和**行业轮动**的信号融合策略。

### 核心投资逻辑
- **宏观择时**: 利用宏观经济指标、跨资产信号判断市场环境
- **截面排序**: 在ETF层面做收益预测排序，选出Top-N持有
- **行业轮动**: 在25支行业ETF中做图神经网络驱动的轮动
- **Regime感知**: 通过HMM/VAE识别市场状态，条件化模型输出

### 数据频率
- 原始数据: 日频（ETF行情、宏观指标、跨资产价格）
- 模型输入: 周频（每周五收盘采样）
- 回测频率: 周频调仓

---

## 2. 系统架构

```
etf_research/
├── config/settings.py          # 全局配置（ETF池、模型超参、特征参数）
├── data/
│   ├── fetcher.py              # AKShare数据采集（ETF行情、宏观、跨资产）
│   ├── processor.py            # 数据清洗、存储、加载
│   └── dataset.py              # PyTorch Dataset（FactorTimingDataset, SectorRotationDataset）
├── features/
│   ├── price_volume.py         # 量价因子（22维/ETF）
│   ├── macro.py                # 宏观因子（65维 → PCA 10维）
│   ├── cross_asset.py          # 跨资产因子（10维）
│   └── builder.py              # 统一特征构建器（输出3D Panel）
├── models/
│   ├── factor_timing.py        # PanelTFT（择时+截面排序）
│   ├── sector_gat.py           # TemporalGAT（行业轮动）
│   ├── regime.py               # GaussianHMM + RegimeVAE
│   └── ensemble.py             # MoE融合（预留）
├── backtest/
│   ├── engine.py               # 回测引擎
│   ├── metrics.py              # 绩效指标
│   └── visualizer.py           # 可视化
├── portfolio/
│   ├── optimizer.py            # 组合优化
│   └── mapper.py               # ETF映射
├── research/experiments.py     # 实验管理
├── run_pipeline.py             # 端到端Pipeline入口
└── main.py                     # 原始入口（已被run_pipeline.py替代）
```

### 模型角色分工

| 模型 | 角色 | 输入 | 输出 | 覆盖范围 |
|------|------|------|------|----------|
| **PanelTFT** | 择时+截面排序 | `[B, T, N, F]` 3D Panel | `[B, N]` 每支ETF预测分数 | 全部42支ETF |
| **TemporalGAT** | 行业轮动 | 节点特征+行业图 | `[N_sector]` 行业排序分数 | 25支行业ETF |
| **HMM+VAE** | 市场状态识别 | 宏观+跨资产序列 | 3个离散状态 + 连续Z向量 | 全局 |

### 信号融合逻辑
- 行业ETF（25支）: `final_score = 0.5 * TFT_score + 0.5 * GAT_score`
- 非行业ETF（17支）: `final_score = TFT_score`
- 选Top-10持有，等权配置，含交易成本（单边20bp）

---

## 3. 核心模型设计

### 3.1 PanelTFT（`models/factor_timing.py`）

**设计动机**: 原始TFT的输入`[T, 121]`对所有42支ETF完全相同（仅含宏观/跨资产统计量），无法产生截面区分度。重构为Panel Model后，每支ETF有独立的个股量价特征。

**架构**:
```
输入: [B, T, N, F]  (B=batch, T=lookback=12周, N=42 ETFs, F=42维特征)
  ↓
input_proj: Linear(F, d_model) + GELU + Dropout
  ↓
对每支ETF独立做时序编码 (Shared GRU, 权重共享)
  reshape: [B*N, T, d] → GRU → [B*N, d] → reshape: [B, N, d]
  ↓
Cross-Asset Attention: MultiheadAttention(N维度)
  捕捉ETF间的关联关系，输出 [B, N, d]
  ↓
point_head: Linear → GELU → Dropout → Linear(d, 1) → squeeze
  输出: [B, N] 每支ETF的预测分数
```

**特征组成（42维/ETF）**:
- 个股量价因子: 22维（动量、波动率、换手率、成交量等）
- 宏观PCA: 10维（65维宏观因子的前10个主成分）
- 跨资产: 10维（商品动量、VIX信号、利率信号等）

**损失函数**: `PanelTimingLoss = MSE + rank_weight * ListMLE`
- MSE: 回归精度
- ListMLE: 排序能力（学习ETF间的相对排序）

### 3.2 TemporalGAT（`models/sector_gat.py`）

**架构**: 图注意力网络，节点=25支行业ETF，边=产业链关联+动态相关性
- 输入: 节点特征 `[T, N=25, F=22]` + 边索引 `[2, E]`
- Shared GRU时序编码 → GAT层（多头注意力）→ 输出 `[N]` 排序分数

### 3.3 HMM + VAE Regime（`models/regime.py`）

**HMM**: 3状态（扩张/过渡/收缩），多次初始化取最优（`n_init=10`），退化检测（任一状态<5%则跳过）

**VAE**: 将宏观序列编码为8维连续状态向量Z，作为其他模型的conditioning variable

---

## 4. 数据处理关键设计

### 4.1 数据源
- **ETF行情**: AKShare `fund_etf_hist_sina`接口，sh/sz前缀区分交易所
- **宏观指标**: 10年期国债收益率、Shibor、CPI、PPI、PMI、M2同比、期限利差
- **跨资产**: 
  - 商品: 铜(CU0) + 螺纹钢(RB0) 等权合成（替代南华工业品指数，因原始接口不可用）
  - VIX: 50ETF期权QVIX替代（A股无VIX）

### 4.2 特征工程（`features/`）

**宏观因子变换原则**: 不使用原始level值，全部使用变换后的信号
- 变化率: `pct_change(period)` 或 `diff(period)`（对接近零的序列如CPI）
- 滚动分位数: `rolling_percentile_rank(252)`
- 趋势方向: `sign(diff(20))`
- 加速度: 二阶差分
- Z-score: `(x - rolling_mean) / rolling_std`

**Panel构建**（`builder._build_factor_timing_data()`）:
1. 个股量价 `[T, N, 22]` — 每支ETF独立计算
2. 宏观PCA `[T, 10]` → broadcast到 `[T, N, 10]` — 所有ETF共享
3. 跨资产 `[T, 10]` → broadcast到 `[T, N, 10]` — 所有ETF共享
4. 拼接 → `[T, N, 42]`
5. 截面Z-score标准化

### 4.3 数据分割
- 训练集: 前62.5%（~261周）
- 验证集: 中间12.5%（~52周）
- 测试集: 后25%（~105周，约2年）

---

## 5. 问题排查与修复记录

### 5.1 数据泄露（严重 — 已修复）

**现象**: GAT Val IC = 0.71（异常高），TFT IC = 0.30

**根因**: `val_ds` 和 `test_ds` 的构建包含了训练数据
- `val_ds` 使用 `node_feat[:val_end]`（包含所有训练数据）
- `test_ds` 使用 `node_feat`（包含全部数据）

**修复**: 严格切分 + lookback窗口
```python
val_ds = SectorRotationDataset(node_feat[val_start:val_end], ...)
test_ds = SectorRotationDataset(node_feat[test_start:], ...)
```

**修复后**: TFT IC: 0.30 → -0.006, GAT Val IC: 0.71 → 0.001

### 5.2 TFT架构设计缺陷（根本性 — 已重构）

**现象**: 修复数据泄露后TFT IC≈0，模型完全无效

**根因**: 原始TFT输入 `X=[T, 121]` 是宏观/跨资产/量价截面统计量，对所有42支ETF**完全相同**。模型无法区分ETF好坏，截面IC无意义。

**修复**: 完整重构为Panel Model
- 输入从 `[B, T, 121]` 改为 `[B, T, N=42, F=42]`
- 每支ETF有独立的个股量价特征
- Shared GRU + Cross-Asset Attention架构

### 5.3 宏观因子PCA溢出（严重 — 已修复）

**现象**: `宏观因子PCA: explained_var=nan`，大量 `overflow encountered in matmul` 警告

**根因**: CPI原始数据有446个零值 → `pct_change()` 除以零产生78个 `inf` → 传播到PCA → matmul溢出 → 输出全NaN → Panel的10维macro特征全是垃圾

**修复**:
1. `macro.py`: 对绝对水平接近零的序列（median < 0.1）使用 `diff()` 替代 `pct_change()`
2. `builder.py`: PCA前用float64 + `nan_to_num(posinf=0, neginf=0)` + `clip(-10, 10)`

**修复后**: PCA explained_var: nan → 0.790

### 5.4 HMM状态退化（已修复）

**现象**: HMM拟合出95.6%/2.3%/2.1%的退化分布

**修复**: `regime.py` 的 `GaussianHMM.fit()` 添加:
- 多次随机初始化（`n_init=10`），取log-likelihood最高的
- 退化检测: 任一状态占比<5%则跳过该初始化
- 全部退化时放宽约束重试，最终兜底K-means

**修复后**: 状态分布 8.3%/70.7%/21.0%（稳定）

### 5.5 GAT返回值类型错误（已修复）

**现象**: `'dict' object has no attribute 'squeeze'`

**根因**: `TemporalGAT.forward()` 返回dict，Pipeline直接当tensor用

**修复**: `out = model(xi, [ei]); scores = out["scores"]`

---

## 6. 当前模型表现（修复数据质量后待重新评估）

最近一次完整运行结果（宏观PCA修复前）:

| 指标 | 值 |
|------|-----|
| TFT Test IC | 0.024 |
| TFT ICIR | 0.073 |
| GAT Test IC | -0.009 |
| 策略年化收益 | +10.87% |
| Sharpe | 0.734 |
| 最大回撤 | -11.04% |
| 沪深300年化 | +14.22% |
| 超额 | -3.35% |

**注**: 宏观因子PCA修复后（explained_var从nan→0.79），模型应能获得更好的信号质量，需重新运行评估。

---

## 7. Pipeline运行流程（`run_pipeline.py`）

```
Step 1: 加载/构建特征
  ├── 量价因子 (22维/ETF)
  ├── 宏观因子 (65维 → PCA 10维)
  ├── 跨资产因子 (10维)
  └── 拼接Panel [T, 42, 42]

Step 2: 训练Regime模型
  ├── HMM (n_init=10, 退化检测)
  └── VAE (50 epochs, 8维Z向量)

Step 3: 训练PanelTFT
  ├── 数据: Panel [T, 42, 42], 目标 [T, 42]
  ├── 模型: Shared GRU + Cross-Asset Attention
  ├── 损失: MSE + ListMLE
  ├── Early stopping (patience=20, 基于Val IC)
  └── 输出: 42支ETF的测试集预测分数

Step 4: 训练GAT
  ├── 数据: 节点特征 [T, 25, 22], 行业图
  ├── 模型: TemporalGAT
  ├── Early stopping (patience=20, 基于Val IC)
  └── 输出: 25支行业ETF的测试集预测分数

Step 5: 回测验证
  ├── TFT+GAT信号融合
  ├── Top-10等权持有
  ├── 含交易成本 (单边20bp)
  ├── Benchmark: 沪深300 ETF (510300)
  └── 输出: 年化收益、Sharpe、最大回撤、超额IR
```

---

## 8. 开发原则

- **拒绝打补丁**: 坚持从模型设计、系统架构层面进行根本性重构
- **最高标准**: 不以"跑通"为目标，以工程质量和研究严谨性为标准
- **数据质量优先**: 特征数据质量 > 模型架构，垃圾输入无法产出有效信号
- **严格防泄露**: 训练/验证/测试集严格分割，PCA只在训练集fit

---

## 9. 依赖环境

- Python 3.9+
- PyTorch, hmmlearn, scikit-learn
- AKShare (数据采集)
- pandas, numpy, scipy
- 详见 `requirements.txt`

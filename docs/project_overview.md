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

### 信号融合逻辑 (v5)
- 三模型自适应集成: Linear + TFT + GAT，滚动26周IC动态加权
- **毒性模型自动剔除**: 滚动IC < 0的模型权重自动归零
- 行业ETF: `final_score = w_l * Linear + w_t * TFT + w_g * GAT`
- 非行业ETF: `final_score = w_l * Linear + w_t * TFT`
- 选Top-10持有，**信号强度softmax加权**（而非等权），含交易成本（单边30bp）

---

## 3. 核心模型设计

### 3.1 PanelTFT（`models/factor_timing.py`）

**设计动机**: 原始TFT的输入`[T, 121]`对所有42支ETF完全相同（仅含宏观/跨资产统计量），无法产生截面区分度。重构为Panel Model后，每支ETF有独立的个股量价特征。

**架构 (v5 简化版)**:
```
输入: [B, T, N, F]  (B=batch, T=lookback=8周, N=42 ETFs, F=54维特征)
  ↓
input_proj: Linear(F, d_model=16) + GELU + Dropout(0.5)
  ↓
对每支ETF独立做时序编码 (Shared GRU, 权重共享)
  reshape: [B*N, T, d] → GRU → TemporalAttentionPool → [B, N, d]
  ↓
Cross-Asset Attention: MultiheadAttention(N维度, n_heads=2)
  简化全局注意力（去除分层架构），输出 [B, N, d]
  ↓
point_head: Linear → GELU → Dropout → Linear(d, 1) → squeeze
  输出: [B, N] 每支ETF的预测分数
```

**设计特点 (v5)**:
- 参数量: 6,354 (从v3的101,762大幅缩减，匹配小样本~250周)
- 目标变量: **4周前瞻均值收益** (而非单周, 信噪比更高)
- Walk-forward: 每13周(1季度)retrain，expanding window
- 损失函数: 纯ListMLE排序损失 (去除MSE，截面排序任务不需回归)

**特征组成 (54维/ETF)**:
- 个股量价因子: 30维 (22原始 + 5截面排名 + 4排名动量/反转 + 技术因子)
- 宏观PCA: 10维 (65维宏观因子的前10个主成分)
- 跨资产: 10维 (商品动量、VIX信号、利率信号等)
- **截面排名特征** (rank_accel, rank_reversal, rank_stability)
  → 天然[0,1]范围，不受z-score影响

### 3.2 TemporalGAT（`models/sector_gat.py`）

**架构 (v5 简化版)**: 图注意力网络，节点=25支行业ETF，边=产业链关联+动态相关性
- 输入: 节点特征 `[T, N=25, F=40]` (量价30维 + 宏观PCA 10维) + 边索引 `[2, E]`
- 1层GAT (n_heads=2, hidden=32) → GRU(2层, hidden=32) → TemporalAttentionPool → 输出 `[N]` 排序分数
- 参数量: 16,770 (从67,266缩减)
- Walk-forward: 同TFT，每季度retrain

### 3.3 HMM + VAE Regime（`models/regime.py`）

**HMM**: 3状态（扩张/过渡/收缩），多次初始化取最优（`n_init=10`），退化检测（任一状态<5%则跳过）

**VAE**: 将宏观序列编码为8维连续状态向量Z，作为其他模型的conditioning variable

---

## 4. 数据处理关键设计

### 4.1 数据源
- **ETF行情**: AKShare `fund_etf_hist_sina`接口，sh/sz前缀区分交易所
- **宏观指标**: 10年期国债收益率、Shibor、CPI、PPI、PMI、M2同比、期限利差
- **跨资产**: 
  - 商品: 铜(CU0) + 螺纹钢(RB0) 等权合成
  - VIX: 50ETF期权QVIX替代

### 4.2 特征工程（`features/`）

**宏观因子变换原则**: 不使用原始level值，全部使用变换后的信号
- 变化率: `pct_change(period)` 或 `diff(period)` (对接近零的序列如CPI)
- 滚动分位数: `rolling_percentile_rank(252)`
- 趋势方向: `sign(diff(20))`
- 加速度: 二阶差分
- Z-score: `(x - rolling_mean) / rolling_std`

**Panel构建**（`builder._build_factor_timing_data()`）:
1. 个股量价 `[T, N, 30+]` — 每支ETF独立计算 (含截面排名特征)
2. 宏观PCA `[T, 10]` → broadcast到 `[T, N, 10]` — 所有ETF共享
3. 跨资产 `[T, 10]` → broadcast到 `[T, N, 10]` — 所有ETF共享
4. 拼接 → `[T, N, 54]`
5. 标准化: 个股特征截面z-score，共享特征时序rolling z-score (避免共享特征被截面z-score清零)

### 4.3 数据分割 (v5)
- 训练期: 2018-01-01 ~ 2022-12-31
- 验证期: 2023-01-01 ~ 2023-12-31
- 测试期: 2024-01-01 ~ 2026-01-01 (~103周)
- **Walk-forward**: 每13周(1季度)retrain，expanding window，验证集始终是"最近一个季度"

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

### 5.6 截面z-score清零共享特征（严重 — 已修复）

**现象**: 宏观PCA和跨资产特征broadcast后，每支ETF值相同，截面z-score后全部变成0

**修复**: 共享特征用时序rolling z-score（而非截面z-score），在builder.py中分开处理

### 5.7 线性模型数据泄漏（严重 — 已修复）

**现象**: 线性模型IC=0.9625，异常高

**根因**: panel[t]包含close[t]计算的特征(如动量)，ret[t]也依赖close[t]。用panel[t]预测ret[t]=信息泄漏

**修复**: v4用panel[t-1]→ret[t]; v5进一步改为panel[t]→avg(ret[t+1:t+5])，既无泄漏又提升信噪比

### 5.8 参数/样本比失衡（根本性 — 已修复）

**现象**: TFT Val IC在固定验证期全为负，模型过拟合

**根因**: ~250周数据训练101,762参数DL模型，参数/样本比400:1

**修复**: 
- TFT: d_model 64→16, n_heads 4→2, d_ff 128→32, dropout 0.3→0.5 → 6,354参数 (25:1)
- GAT: hidden 64→32, layers 2→1 → 16,770参数
- Walk-forward替代固定分割，验证集始终是"最近一季度"
- 结果: TFT val IC从全负变为8/9季度为正

---

## 6. 模型表现追踪

### v3: IC关键修复与提升 (截面z-score修复 + 模型容量增加)

| 指标 | 值 |
|------|-----|
| TFT Test IC | 0.0387 |
| TFT ICIR | 0.1188 |
| GAT Test IC | 0.0127 |
| 策略年化收益 | +17.82% |
| Sharpe | **1.015** |
| 超额年化 | +4.08% |
| IR | 0.480 |

### v4: Walk-forward + 线性基线 + 自适应集成

| 指标 | 值 | vs v3 |
|------|-----|-------|
| Linear IC | 0.0009 | 新增 |
| TFT IC | 0.0259 | ↓ |
| GAT IC | -0.0280 | ↓↓ |
| 策略Sharpe | 0.996 | ≈ |
| 超额年化 | -0.57% | ↓↓ |
| IR | -0.056 | ↓↓ |
| 最大回撤 | -8.97% | ↑ |

**诊断**: GAT IC为负(毒性模型)，线性模型基本无效(IC≈0)，三模型集成反而稀释了TFT的alpha。

### v5: 多周期目标平滑 + 毒性剔除 + 信号加权 (待运行)

关键改动:
- 目标变量: 单周收益 → **4周前瞻均值**，提升信噪比
- 毒性模型自动剔除: 滚动IC<0的模型权重自动归零
- 信号强度softmax加权: 高信心标的获得更高权重
- 新增排名动量/反转特征: rank_accel, rank_reversal, rank_stability
- 目标: TFT IC > 0.04, 超额 > 3%, IR > 0.3

---

## 7. Pipeline运行流程（`run_pipeline.py` v5）

```
Step 1: 加载/构建特征
  ├── 量价因子 (34维/ETF, 含截面排名+排名动量特征)
  ├── 宏观因子 (65维 → PCA 10维)
  ├── 跨资产因子 (10维)
  └── 拼接Panel [T, 42, 54]

Step 2: 训练Regime模型
  ├── HMM (n_init=10, 退化检测)
  └── VAE (50 epochs, 8维Z向量)

Step 3: 训练线性截面基线 (Walk-forward RidgeCV)
  ├── 目标: 4周前瞻均值收益的截面排名
  ├── 每季度retrain, expanding window
  └── 输出: 42支ETF预测分数

Step 4: Walk-forward PanelTFT (季度retrain)
  ├── 数据: Panel [T, 42, 54], 目标=4周前瞻均值收益
  ├── 模型: Shared GRU + 简化全局Attention (6,354参数)
  ├── 损失: 纯ListMLE排序损失
  ├── 每13周retrain, expanding window, ReduceLROnPlateau
  └── 输出: 42支ETF预测分数

Step 5: Walk-forward GAT (季度retrain)
  ├── 数据: 节点特征 [T, 25, 40], 行业图
  ├── 模型: 1层GAT + GRU (16,770参数)
  └── 输出: 25支行业ETF预测分数

Step 6: 回测验证
  ├── 三模型自适应集成 (滚动IC加权, 毒性自动剔除)
  ├── Top-10 信号强度softmax加权
  ├── 含交易成本 (单边30bp)
  ├── Benchmark: 沪深300 ETF (510300)
  └── 输出: 年化收益、Sharpe、最大回撤、超额IR
```

---

## 8. 开发原则

- **拒绝打补丁**: 坚持从模型设计、系统架构层面进行根本性重构
- **最高标准**: 不以"跑通"为目标，以工程质量和研究严谨性为标准
- **数据质量优先**: 特征数据质量 > 模型架构，垃圾输入无法产出有效信号
- **严格防泄漯**: Walk-forward + 数据偏移保护 (panel[t]预测ret[t+1:t+5])
- **小样本意识**: ~250周数据训练10万参数DL=过拟合，必须大幅缩减模型复杂度

---

## 9. 依赖环境

- Python 3.9+
- PyTorch, hmmlearn, scikit-learn
- AKShare (数据采集)
- pandas, numpy, scipy
- 详见 `requirements.txt`

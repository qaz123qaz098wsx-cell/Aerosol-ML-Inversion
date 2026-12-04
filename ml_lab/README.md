# 📊 Aerosol-ML-Inversion：双波长气溶胶光学反演与 SHAP 可解释性平台

基于 **双波长光声光谱–腔衰荡光谱（PAS–CRD, 405 nm & 662 nm）** 联用观测机理构建的端到端数据分析、可解释机器学习（XGBoost + SHAP）与在线交互反演系统。

---

## 🎯 项目背景与核心痛点

核壳结构碳质气溶胶（黑碳核 BC + 有机/无机外壳）在大气辐射强迫评估中存在两大典型耦合难题：
1. **光学非线性高度耦合**：“透明外壳的物理透镜增强效应”与“棕碳（BrC）外壳在 405 nm 的短波化学吸收”共同影响吸收与散射信号，传统单参数线性经验公式难以解耦核壳比 $R_{\text{sc}}$ 与棕碳吸收虚部 $k_{\text{BrC,405}}$。
2. **复杂实验干扰**：实验室与外场观测中，PAS 声学通道易受机械振动噪声及高湿（$\text{RH} > 70\%$）液态水微界面潜热蒸发负偏差干扰。

本项目完整打通了 **数据清洗 $\rightarrow$ 物理特征工程 $\rightarrow$ 防泄露交叉验证建模 $\rightarrow$ SHAP 博弈论可解释性分析 $\rightarrow$ 抗噪数据增强压力测试 $\rightarrow$ SQL 多表分析与 Streamlit 在线部署** 全链路闭环。

---

## ✨ 核心技术亮点与实测指标

| 模块阶段 | 核心方法与工程规范 | 关键量化结果（独立测试集 $N=369$，严格零数据泄露） |
| :--- | :--- | :--- |
| **Day 1 · 数据清洗与 EDA** | 缺失值分层处理 + 能量守恒物理约束（$b_{\text{ext}} > b_{\text{abs}} > 0$）+ $2.5\times\text{IQR}$ 异常尖峰剔除 | 从 2,000 组含噪观测中清洗保留 **1,843** 组高质量自洽样本（保留率 **92.2%**） |
| **Day 2 · 物理特征工程** | 构造 $\Delta\text{SSA}$、双波长吸收/消光比、纯散射 $b_{\text{sca,662}}$、高湿门控 $\max(0, \text{RH}-70)$，配合 `Pipeline` 防泄露 | 相比线性基线 Ridge，$k_{\text{BrC,405}}$ 测试集 $R^2$ 从 `0.8773` 提升至树模型 **`0.9278`**，RMSE 下降 **23.3%** |
| **Day 3 · XGBoost 5 折调优** | `RandomizedSearchCV` + 5-Fold CV 联合优化树深、采样率与 L1/L2 正则化 | 核壳比 $R_{\text{sc}}$ 测试集 **$R^2 = 0.9857$**（RMSE = `0.02884`，过拟合差距仅 `0.0062`）；$k_{\text{BrC,405}}$ 5 折 CV RMSE 降至 `0.01150` |
| **Day 4 · SHAP 可解释性** | `TreeExplainer` 全局蜂群图、双特征交互依赖图与单颗粒瀑布图拆解 | 验证模型自动锚定高信噪比 `AEE`（贡献 **28.9%**）、`ext_ratio`（**20.5%**）与 `SSA_405`（**17.3%**）协同剥离粒径与高湿干扰 |
| **Day 5 · 抗噪数据增强** | 仅对训练集执行物理自洽的 4 倍多梯度 PAS 噪声增强（+6%/12%/18%） | 在 **+20% 极端额外 PAS 噪声**下，$k_{\text{BrC,405}}$ 反演 RMSE 降低 **21.0%**（$R^2$ 从 `0.7003` 稳守至 **`0.8127`**），$R_{\text{sc}}$ RMSE 降低 **16.2%** |
| **Day 6–7 · SQL 与看板部署** | 内置 SQLite 双表（`LEFT JOIN`、`CTE + CASE WHEN`、窗口函数 `ROW_NUMBER`）+ Streamlit 三栏交互看板 | 秒级在线反演、300 dpi 全图鉴浏览与 SQL 在线查询导出 CSV |

---

## 🖼️ 核心分析图鉴预览

- **XGBoost 双目标测试集回归表现**：`day3_xgboost_regression.png`
- **SHAP 全局特征贡献蜂群图**：`day4_shap_beeswarm_k_brc.png`
- **PAS 通道 0%–20% 噪声压力测试对比**：`day5_robustness_comparison.png`

---

## 🚀 快速运行与云端部署指南

### 1. 本地运行看板
```bash
pip install -r requirements.txt
streamlit run app.py
```

### 2. 一键免费部署到 Streamlit Community Cloud
1. 将本目录推送至 GitHub 公开仓库（确保包含 `app.py`、`requirements.txt`、`xgb_*.json`、`aerosol_lab.db` 及 `day*.png`）。
2. 登录 [share.streamlit.io](https://share.streamlit.io/)，点击 **Create app**。
3. 选择对应 GitHub 仓库与分支，**Main file path** 填写 `app.py`，点击 **Deploy** 即可生成公开在线作品链接。

---

## 📂 目录结构说明

```text
.
├── app.py                         # Streamlit 线上部署主入口（整合实时反演 / SHAP 图鉴 / SQL 探索器）
├── requirements.txt               # 线上轻量推理依赖清单（numpy, pandas, xgboost, streamlit）
├── xgb_k_brc.json                 # 标准调优版 XGBoost 模型（棕碳吸收虚部 k_BrC_405）
├── xgb_r_sc.json                  # 标准调优版 XGBoost 模型（核壳比 R_sc）
├── xgb_k_brc_robust.json          # 抗噪数据增强版 XGBoost 模型（k_BrC_405）
├── xgb_r_sc_robust.json           # 抗噪数据增强版 XGBoost 模型（R_sc）
├── aerosol_lab.db                 # SQLite 本地数据库（含观测事实表与化学试剂维度表）
├── day1_eda.py                    # Day 1：物理仿真造数、Pandas 清洗与 EDA 可视化
├── day_2_baseline.py              # Day 2：物理特征工程与防数据泄露 Pipeline 打擂台
├── day_3_xgboost_5.py             # Day 3：XGBoost 5 折交叉验证超参数调优
├── day_4_shap.py                  # Day 4：SHAP 蜂群图、交互依赖图与单样本瀑布拆解
├── day_5.py                       # Day 5：PAS 噪声压力测试与抗噪数据增强
├── day_6_sqlite_5_sql.py          # Day 6：企业高频 5 大 SQL 题型实战
└── day*.png                       # 全流程 300 dpi 科研级结果图表
```

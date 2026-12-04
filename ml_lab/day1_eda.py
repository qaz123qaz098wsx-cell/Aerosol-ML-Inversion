"""
数据分析与机器学习（XGBoost + SHAP） - Day 1 实战脚本
今日目标：掌握数据分析师最核心的“造/看/洗/画”四步曲（EDA 探索性数据分析）

本脚本会自动完成以下 4 件事：
  1. 物理仿真造数：生成 2,000 组双波长（405 nm & 662 nm）核壳碳质气溶胶数据集，
     模拟真实 PAS–CRD 联用观测（包含物理透镜效应、棕碳 405 nm 吸收、高湿 PAS 潜热负偏差），
     并刻意注入 2% CRD 噪声、5% PAS 噪声、随机缺失值和仪器异常尖峰，存为 aerosol_ml_dataset.csv。
  2. Pandas 数据体检：统计缺失值、物理非法值与数值分布（df.describe）。
  3. 标准清洗流水线：物理约束过滤 + IQR（四分位距）异常尖峰剔除，输出干净的 clean_dataset.csv
     （供 Day 2–Day 6 机器学习建模与 SQL 实战直接复用）。
  4. 论文级可视化：自动保存 300 dpi 的相关性热力图（day1_correlation_heatmap.png）与
     关键特征分布图（day1_distributions.png）。

运行前准备（在 D:\\ml_lab 目录下执行）：
  1. 安装依赖（一次性装齐本周所有库）：
     pip install numpy pandas matplotlib seaborn scikit-learn xgboost shap
  2. 运行脚本：
     python day1_eda.py
"""

import os
import sys

# 1. 依赖检查与导入（给出清晰的缺失提示）
try:
    import numpy as np
    import pandas as pd
    import matplotlib

    # 使用非交互式后端，确保脚本在终端运行后直接保存高清图，不会卡在弹窗界面
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
except ImportError as e:
    print(f"[错误] 缺少必要的第三方库：{e}")
    print("请先在终端运行以下命令安装依赖：")
    print("pip install numpy pandas matplotlib seaborn scikit-learn xgboost shap")
    sys.exit(1)

# 配置中文字体（优先适配 Windows 微软雅黑 / 黑体，防乱码与负号方块）
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# =========================================================================
# 模块 1：生成贴近真实 PAS–CRD 物理规律的 2,000 组“脏数据集”
# =========================================================================
def generate_aerosol_dataset(n_samples: int = 2000, seed: int = 42) -> pd.DataFrame:
    """
    构造双波长（405 nm & 662 nm）核壳碳质气溶胶模拟观测数据。
    隐藏真值（后续机器学习的预测目标 y）：
      - R_sc: 核壳比 Dp / Dc，范围 [1.05, 1.95]
      - k_BrC_405: 棕碳外壳在 405 nm 处的复折射率虚部，范围 [0.00, 0.14]
    观测特征（仪器直接测得或派生的输入 X）：
      - b_ext_405, b_ext_662 (Mm^-1): CRD 测得双波长消光系数（含 2% 相对噪声）
      - b_abs_405, b_abs_662 (Mm^-1): PAS 测得双波长吸收系数（含 5% 相对噪声 + 高湿负偏差）
      - SSA_405, SSA_662: 双波长单次散射反照率
      - AAE, AEE: 吸收与消光 Angstrom 指数
      - RH_pct (%): 气路相对湿度
    """
    rng = np.random.default_rng(seed)

    # 1) 随机采样颗粒物理/化学真值
    # 设定 3 种常见实验化学体系标签（留给 Day 6 SQL 分组统计用）
    chem_systems = rng.choice(
        ["BC+硫酸铵(透明壳)", "BC+4-硝基酚(中棕碳)", "BC+腐殖酸(强棕碳)"],
        size=n_samples,
        p=[0.30, 0.40, 0.30],
    )

    # 黑碳内核粒径 Dc (nm) 与 核壳比 R_sc
    dc_nm = rng.uniform(110.0, 190.0, size=n_samples)
    r_sc = rng.uniform(1.05, 1.95, size=n_samples)
    rh_pct = rng.uniform(10.0, 85.0, size=n_samples)

    # 不同化学体系对应不同的 k_BrC_405 分布（透明壳接近 0，棕碳壳逐渐增强）
    k_brc_405 = np.zeros(n_samples)
    for i, sys_name in enumerate(chem_systems):
        if "透明壳" in sys_name:
            k_brc_405[i] = rng.uniform(0.000, 0.008)
        elif "4-硝基酚" in sys_name:
            k_brc_405[i] = rng.uniform(0.020, 0.085)
        else:
            k_brc_405[i] = rng.uniform(0.065, 0.140)

    # 2) 物理启发式前向光学模型（非线性耦合：透镜效应 + 棕碳吸收 + 粒径散射 + 高湿传质偏差）
    # 颗粒数浓度波动因子（模拟雾化器输出浓度变化）
    conc_factor = rng.uniform(0.75, 1.35, size=n_samples)
    core_vol_scale = (dc_nm / 150.0) ** 3 * conc_factor
    shell_vol_ratio = (r_sc ** 3) - 1.0

    # 物理透镜增强因子 E_abs（随 R_sc 非线性上升并逐渐饱和）
    e_abs_lensing = 1.0 + 0.85 * (1.0 - np.exp(-2.2 * (r_sc - 1.0)))

    # 高湿下（RH > 70%）液态水微界面潜热蒸发导致的 PAS 负偏差（最高约 -22%）
    rh_pas_bias = np.where(rh_pct > 70.0, 1.0 - 0.014 * (rh_pct - 70.0), 1.0)
    # 高湿吸湿增长对散射的轻微增强
    rh_sca_growth = np.where(rh_pct > 70.0, 1.0 + 0.012 * (rh_pct - 70.0), 1.0)

    # 真实吸收系数（Mm^-1）
    # 662 nm：主要由黑碳核 + 透镜效应贡献，棕碳吸收极微弱
    b_abs_662_true = (42.0 * core_vol_scale * e_abs_lensing + 6.0 * core_vol_scale * shell_vol_ratio * k_brc_405) * rh_pas_bias
    # 405 nm：黑碳吸收按 (662/405)^1.05 增强 + 棕碳外壳体积与 k_BrC_405 的强非线性贡献
    b_abs_405_true = (
        42.0 * ((662.0 / 405.0) ** 1.05) * core_vol_scale * e_abs_lensing
        + 480.0 * core_vol_scale * shell_vol_ratio * (k_brc_405 ** 0.92)
    ) * rh_pas_bias

    # 真实散射系数（Mm^-1）：对总粒径 Dp = Dc * R_sc 高度敏感
    dp_scale = (dc_nm * r_sc / 220.0) ** 3.2 * conc_factor
    b_sca_662_true = 65.0 * dp_scale * (1.0 + 0.35 * shell_vol_ratio) * rh_sca_growth
    # 405 nm 散射更强（细模态波长依赖），但强吸光棕碳会略微削弱散射
    b_sca_405_true = b_sca_662_true * (1.75 + 0.35 * np.exp(-0.8 * (r_sc - 1.0))) * (1.0 - 0.85 * k_brc_405)

    # 真实消光系数 = 真实吸收 + 真实散射
    b_ext_662_true = b_abs_662_true + b_sca_662_true
    b_ext_405_true = b_abs_405_true + b_sca_405_true

    # 3) 注入真实仪器随机噪声（CRD 2%，PAS 5%，RH ±1.2%）
    b_ext_405_obs = b_ext_405_true * rng.normal(1.0, 0.02, size=n_samples)
    b_ext_662_obs = b_ext_662_true * rng.normal(1.0, 0.02, size=n_samples)
    b_abs_405_obs = b_abs_405_true * rng.normal(1.0, 0.05, size=n_samples)
    b_abs_662_obs = b_abs_662_true * rng.normal(1.0, 0.05, size=n_samples)
    rh_obs = np.clip(rh_pct + rng.normal(0.0, 1.2, size=n_samples), 5.0, 95.0)

    # 计算联用光学派生量
    ln_lam = np.log(405.0 / 662.0)  # 约 -0.4914
    ssa_405 = (b_ext_405_obs - b_abs_405_obs) / b_ext_405_obs
    ssa_662 = (b_ext_662_obs - b_abs_662_obs) / b_ext_662_obs
    aae = -np.log(np.maximum(b_abs_405_obs, 1e-3) / np.maximum(b_abs_662_obs, 1e-3)) / ln_lam
    aee = -np.log(np.maximum(b_ext_405_obs, 1e-3) / np.maximum(b_ext_662_obs, 1e-3)) / ln_lam

    df = pd.DataFrame(
        {
            "sample_id": [f"RUN_{i:04d}" for i in range(1, n_samples + 1)],
            "chem_system": chem_systems,
            "b_ext_405": np.round(b_ext_405_obs, 2),
            "b_ext_662": np.round(b_ext_662_obs, 2),
            "b_abs_405": np.round(b_abs_405_obs, 2),
            "b_abs_662": np.round(b_abs_662_obs, 2),
            "SSA_405": np.round(ssa_405, 4),
            "SSA_662": np.round(ssa_662, 4),
            "AAE": np.round(aae, 3),
            "AEE": np.round(aee, 3),
            "RH_pct": np.round(rh_obs, 1),
            # 目标真值列（待反演）
            "Dc_nm": np.round(dc_nm, 1),
            "R_sc": np.round(r_sc, 4),
            "k_BrC_405": np.round(k_brc_405, 4),
        }
    )

    # 4) 刻意注入现实实验室常见“脏数据”：缺失值 + 仪器异常尖峰
    # (a) 随机注入 ~2% 缺失值（模拟采集卡偶发丢包）
    for col in ["b_abs_405", "b_ext_662", "RH_pct"]:
        miss_idx = rng.choice(n_samples, size=int(n_samples * 0.015), replace=False)
        df.loc[miss_idx, col] = np.nan

    # (b) 随机注入 25 条异常离群尖峰（模拟激光跳模、电路干扰或气路进气泡）
    spike_idx = rng.choice(n_samples, size=25, replace=False)
    df.loc[spike_idx[:15], "b_abs_405"] = df.loc[spike_idx[:15], "b_abs_405"] * rng.uniform(5.0, 9.0, size=15)
    df.loc[spike_idx[15:20], "b_abs_662"] = -rng.uniform(5.0, 20.0, size=5)  # 负吸收物理非法值
    df.loc[spike_idx[20:], "AAE"] = rng.uniform(12.0, 18.0, size=5)  # 极端离群 AAE

    return df


# =========================================================================
# 模块 2：Pandas 数据体检与标准清洗（物理约束 + IQR 离群点剔除）
# =========================================================================
def clean_aerosol_data(df_raw: pd.DataFrame) -> pd.DataFrame:
    """执行工业级表格数据清洗，并逐步打印清洗日志"""
    print("\n" + "=" * 64)
    print("【STEP 2】Pandas 数据体检（清洗前）")
    print("=" * 64)
    print(f"原始数据维度：{df_raw.shape[0]} 行 × {df_raw.shape[1]} 列")

    missing_summary = df_raw.isna().sum()
    missing_cols = missing_summary[missing_summary > 0]
    print("\n各列缺失值统计：")
    for col, cnt in missing_cols.items():
        print(f"  - {col}: {cnt} 条 ({cnt / len(df_raw) * 100:.2f}%)")

    df = df_raw.copy()

    # 1. 缺失值处理：
    #    - 湿度 RH_pct 属于缓慢变化环境量，用中位数填补（保留样本）
    #    - 核心光学信号缺失（b_abs / b_ext）无法凭空捏造，直接删除对应行
    rh_median = df["RH_pct"].median()
    df["RH_pct"] = df["RH_pct"].fillna(rh_median)
    before_drop = len(df)
    df = df.dropna(subset=["b_ext_405", "b_ext_662", "b_abs_405", "b_abs_662"])
    print(f"\n[清洗 1] 缺失值处理：RH 用中位数 ({rh_median:.1f}%) 填补；剔除光学信号缺失行 {before_drop - len(df)} 条。")

    # 2. 物理合法性过滤（领域知识清洗，比纯统计更硬核）：
    #    吸收与消光必须 > 0，且总消光必须大于吸收（否则 SSA < 0 违背能量守恒）
    before_phys = len(df)
    phys_mask = (
        (df["b_ext_405"] > 0)
        & (df["b_ext_662"] > 0)
        & (df["b_abs_405"] > 0)
        & (df["b_abs_662"] > 0)
        & (df["b_ext_405"] > df["b_abs_405"])
        & (df["b_ext_662"] > df["b_abs_662"])
    )
    df = df[phys_mask].copy()
    print(f"[清洗 2] 物理约束过滤：剔除负值或 b_abs >= b_ext 的非法记录 {before_phys - len(df)} 条。")

    # 3. IQR（四分位距）异常离群点剔除：
    #    规则：落在 [Q1 - 2.5*IQR, Q3 + 2.5*IQR] 之外的极端尖峰视为仪器故障
    #    （科研数据常用 2.0~3.0 倍 IQR，既能抓尖峰又不会误杀真实的高浓度长尾样本）
    iqr_cols = ["b_ext_405", "b_abs_405", "AAE", "AEE"]
    before_iqr = len(df)
    iqr_mask = pd.Series(True, index=df.index)
    for col in iqr_cols:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 2.5 * iqr, q3 + 2.5 * iqr
        iqr_mask &= (df[col] >= lower) & (df[col] <= upper)

    df = df[iqr_mask].copy()
    print(f"[清洗 3] IQR 异常尖峰剔除：移除极端离群点 {before_iqr - len(df)} 条。")

    # 4. 清洗完成后重新校验派生光学指标，确保内部严格自洽
    ln_lam = np.log(405.0 / 662.0)
    df["SSA_405"] = np.round((df["b_ext_405"] - df["b_abs_405"]) / df["b_ext_405"], 4)
    df["SSA_662"] = np.round((df["b_ext_662"] - df["b_abs_662"]) / df["b_ext_662"], 4)
    df["AAE"] = np.round(-np.log(df["b_abs_405"] / df["b_abs_662"]) / ln_lam, 3)
    df["AEE"] = np.round(-np.log(df["b_ext_405"] / df["b_ext_662"]) / ln_lam, 3)

    df = df.reset_index(drop=True)
    print(f"\n[清洗完成] 最终保留干净样本：{len(df)} 条（保留率 {len(df) / len(df_raw) * 100:.1f}%）")
    return df


# =========================================================================
# 模块 3：EDA 统计洞察与 300 dpi 科研级可视化
# =========================================================================
def plot_eda_figures(df: pd.DataFrame) -> None:
    """绘制相关性热力图与关键变量分布图"""
    numeric_cols = [
        "b_ext_405",
        "b_ext_662",
        "b_abs_405",
        "b_abs_662",
        "SSA_405",
        "SSA_662",
        "AAE",
        "AEE",
        "RH_pct",
        "R_sc",
        "k_BrC_405",
    ]
    corr = df[numeric_cols].corr()

    # 打印最核心的业务/物理相关性洞察
    print("\n" + "=" * 64)
    print("【STEP 3】EDA 核心相关性洞察（皮尔逊相关系数 r）")
    print("=" * 64)
    print("1. 与目标 [核壳比 R_sc] 相关性最强的前 4 个观测特征：")
    r_sc_corr = corr["R_sc"].drop(["R_sc", "k_BrC_405"]).reindex(
        corr["R_sc"].drop(["R_sc", "k_BrC_405"]).abs().sort_values(ascending=False).index
    )
    for feat, val in r_sc_corr.head(4).items():
        print(f"   {feat:<12s} : r = {val:+.3f}")

    print("\n2. 与目标 [棕碳吸收虚部 k_BrC_405] 相关性最强的前 4 个观测特征：")
    k_corr = corr["k_BrC_405"].drop(["R_sc", "k_BrC_405"]).reindex(
        corr["k_BrC_405"].drop(["R_sc", "k_BrC_405"]).abs().sort_values(ascending=False).index
    )
    for feat, val in k_corr.head(4).items():
        print(f"   {feat:<12s} : r = {val:+.3f}")

    # 图 1：相关性热力图（300 dpi）
    try:
        fig, ax = plt.subplots(figsize=(10.5, 8.5), dpi=300)
        mask = np.triu(np.ones_like(corr, dtype=bool), k=1)  # 隐藏上三角，排版更干净
        sns.heatmap(
            corr,
            mask=mask,
            annot=True,
            fmt=".2f",
            cmap="RdBu_r",
            vmin=-1.0,
            vmax=1.0,
            center=0.0,
            square=True,
            linewidths=0.6,
            cbar_kws={"shrink": 0.82, "label": "Pearson 相关系数 r"},
            annot_kws={"size": 9},
            ax=ax,
        )
        ax.set_title("双波长 PAS–CRD 光学观测特征与核壳/化学真值相关性热力图", fontsize=13, fontweight="bold", pad=14)
        plt.xticks(rotation=35, ha="right", fontsize=9.5)
        plt.yticks(rotation=0, fontsize=9.5)
        plt.tight_layout()
        fig.savefig("day1_correlation_heatmap.png", dpi=300)
        plt.close(fig)
        print("\n[出图 1] 已保存相关性热力图：day1_correlation_heatmap.png")
    except Exception as e:
        print(f"[警告] 绘制相关性热力图失败：{e}")

    # 图 2：关键特征与目标变量分布直方图（2×3 网格，300 dpi）
    try:
        plot_cols = [
            ("R_sc", "目标 1：核壳比 R_sc", "#1D4ED8"),
            ("k_BrC_405", "目标 2：棕碳吸收虚部 k_BrC(405nm)", "#E11D48"),
            ("SSA_405", "观测特征：SSA_405", "#059669"),
            ("AAE", "观测特征：吸收 Angstrom 指数 AAE", "#D97706"),
            ("AEE", "观测特征：消光 Angstrom 指数 AEE", "#7C3AED"),
            ("RH_pct", "环境特征：相对湿度 RH (%)", "#0284C7"),
        ]
        fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), dpi=300)
        for ax, (col, title, color) in zip(axes.flat, plot_cols):
            sns.histplot(df[col], bins=30, kde=True, color=color, alpha=0.35, edgecolor="white", ax=ax)
            ax.set_title(title, fontsize=10.5, fontweight="bold")
            ax.set_xlabel(col, fontsize=9.5)
            ax.set_ylabel("样本数", fontsize=9.5)
            ax.grid(alpha=0.25, linestyle="--")
        fig.suptitle("清洗后气溶胶数据集核心特征分布直方图 (N = {})".format(len(df)), fontsize=13, fontweight="bold", y=0.98)
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig("day1_distributions.png", dpi=300)
        plt.close(fig)
        print("[出图 2] 已保存特征分布图：day1_distributions.png")
    except Exception as e:
        print(f"[警告] 绘制分布图失败：{e}")


# =========================================================================
# 主程序入口
# =========================================================================
def main():
    print("=" * 64)
    print("Day 1：气溶胶双波长数据集生成 + Pandas 清洗 + EDA 可视化")
    print("=" * 64)

    # 1. 生成并保存原始“脏数据”
    raw_path = "aerosol_ml_dataset.csv"
    clean_path = "clean_dataset.csv"

    df_raw = generate_aerosol_dataset(n_samples=2000, seed=42)
    try:
        df_raw.to_csv(raw_path, index=False, encoding="utf-8-sig")
        print(f"【STEP 1】已生成原始模拟数据集（含噪声/缺失/尖峰）：{os.path.abspath(raw_path)}")
    except OSError as e:
        print(f"[错误] 保存原始 CSV 失败：{e}")
        return

    # 2. 执行数据清洗并保存干净数据
    df_clean = clean_aerosol_data(df_raw)
    try:
        df_clean.to_csv(clean_path, index=False, encoding="utf-8-sig")
        print(f"已导出清洗后的标准数据集：{os.path.abspath(clean_path)}")
    except OSError as e:
        print(f"[错误] 保存清洗后 CSV 失败：{e}")
        return

    # 打印清洗后的核心统计摘要（均值、标准差、最小/最大值）
    print("\n清洗后核心列统计摘要（df.describe）：")
    summary_cols = ["b_ext_405", "b_abs_405", "SSA_405", "AAE", "AEE", "R_sc", "k_BrC_405"]
    print(df_clean[summary_cols].describe().round(3).loc[["count", "mean", "std", "min", "50%", "max"]])

    # 3. 相关性分析与出图
    plot_eda_figures(df_clean)

    print("\n" + "=" * 64)
    print("Day 1 全部完成！你可以打开生成的两张 PNG 图片查看物理规律。")
    print("明天 Day 2 我们将直接读取 clean_dataset.csv，训练第一批机器学习模型！")
    print("=" * 64)


if __name__ == "__main__":
    main()

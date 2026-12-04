"""
数据分析与机器学习（XGBoost + SHAP） - Day 5 实战脚本
今日目标：做一次极具说服力的工程压力测试（Stress Test）与抗噪数据增强（Data Augmentation）！

现实痛点：
  研二真正上仪器测数据时，PAS 声学通道容易受环境振动、气路波动或高湿潜热影响，
  噪声可能从 5% 飙升到 15%~20%。直接拿干净数据训出来的模型去预测，会不会瞬间崩盘？

本脚本会自动完成以下 4 件事：
  1. 加载 Day 2 的 fe_dataset.csv 与 Day 3 保存的标准模型（xgb_k_brc.json、xgb_r_sc.json），
     严格复现 80% 训练 / 20% 测试切分（全程零数据泄露）。
  2. 物理自洽的噪声注入引擎：向 PAS 吸收信号（b_abs_405, b_abs_662）逐步叠加
     0% -> 20% 的额外高斯相对噪声，并同步按光学定义重算 SSA_405、SSA_662、AAE、
     delta_SSA、abs_ratio_405_662、b_sca_662（确保特征间严格满足物理约束）。
  3. 抗噪数据增强（Data Augmentation）：仅对 80% 训练集生成多份带随机噪声的增强副本，
     训练“抗噪增强版 XGBoost”，并保存为 xgb_k_brc_robust.json。
  4. 在 6 个噪声梯度（每个梯度重复 5 次随机种子取均值±标准差）上横向 PK：
     「标准 XGBoost vs. 抗噪增强 XGBoost」，输出完整成绩表与 300 dpi 鲁棒性对比图
     （day5_robustness_comparison.png）。

运行方式（在 D:\\ml_lab 目录下执行）：
  python day5_noise_robustness.py
"""

import os
import sys
import warnings

warnings.filterwarnings("ignore")

try:
    import numpy as np
    import pandas as pd
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import mean_squared_error, r2_score
    from sklearn.model_selection import train_test_split
    from xgboost import XGBRegressor
except ImportError as e:
    print(f"[错误] 缺少必要的第三方库：{e}")
    print("请先运行：pip install numpy pandas matplotlib scikit-learn xgboost")
    sys.exit(1)

# 配置中文字体，防止图表中文字和负号乱码
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

FEATURE_COLS = [
    "b_ext_405",
    "b_ext_662",
    "b_abs_405",
    "b_abs_662",
    "SSA_405",
    "SSA_662",
    "AAE",
    "AEE",
    "RH_pct",
    "delta_SSA",
    "abs_ratio_405_662",
    "ext_ratio_405_662",
    "b_sca_662",
    "rh_excess_70",
]


# =========================================================================
# 模块 1：物理自洽的 PAS 噪声注入与衍生特征重算
# =========================================================================
def inject_pas_noise_physically(df_in: pd.DataFrame, extra_noise_std: float, rng: np.random.Generator) -> pd.DataFrame:
    """
    向 PAS 双波长吸收通道（b_abs_405, b_abs_662）注入额外相对高斯噪声，
    并严格按照光学物理公式重新计算所有受影响的派生特征，避免特征间自相矛盾。
    """
    df_p = df_in.copy()
    if extra_noise_std <= 0.0:
        return df_p

    n = len(df_p)
    # 1) 对 PAS 吸收信号叠加相对高斯噪声，并施加物理边界保护（0 < b_abs < 0.98 * b_ext）
    noise_405 = rng.normal(1.0, extra_noise_std, size=n)
    noise_662 = rng.normal(1.0, extra_noise_std, size=n)

    b_abs_405_new = np.clip(df_p["b_abs_405"].values * noise_405, 1.0, df_p["b_ext_405"].values * 0.98)
    b_abs_662_new = np.clip(df_p["b_abs_662"].values * noise_662, 1.0, df_p["b_ext_662"].values * 0.98)

    df_p["b_abs_405"] = b_abs_405_new
    df_p["b_abs_662"] = b_abs_662_new

    # 2) 同步重算所有依赖 b_abs 的光学指标与 Day 2 物理衍生特征
    ln_lam = np.log(405.0 / 662.0)
    df_p["SSA_405"] = (df_p["b_ext_405"] - df_p["b_abs_405"]) / df_p["b_ext_405"]
    df_p["SSA_662"] = (df_p["b_ext_662"] - df_p["b_abs_662"]) / df_p["b_ext_662"]
    df_p["AAE"] = -np.log(df_p["b_abs_405"] / df_p["b_abs_662"]) / ln_lam

    df_p["delta_SSA"] = df_p["SSA_662"] - df_p["SSA_405"]
    df_p["abs_ratio_405_662"] = df_p["b_abs_405"] / np.maximum(df_p["b_abs_662"], 1e-6)
    df_p["b_sca_662"] = df_p["b_ext_662"] - df_p["b_abs_662"]

    return df_p


# =========================================================================
# 模块 2：训练集抗噪数据增强（Data Augmentation，严格不碰测试集）
# =========================================================================
def train_robust_xgboost(
    df_train: pd.DataFrame,
    target_col: str,
    save_path: str,
    aug_noise_levels: tuple = (0.06, 0.12, 0.18),
    seed: int = 2026,
) -> XGBRegressor:
    """
    将原始干净训练集与 3 份不同噪声等级（6%、12%、18%）的增强副本拼接，
    训练具备强抗噪能力的鲁棒版 XGBoost 模型。
    """
    rng = np.random.default_rng(seed)
    frames_X = [df_train[FEATURE_COLS].copy()]
    frames_y = [df_train[target_col].values]

    for sigma in aug_noise_levels:
        df_aug = inject_pas_noise_physically(df_train, sigma, rng)
        frames_X.append(df_aug[FEATURE_COLS])
        frames_y.append(df_train[target_col].values)

    X_aug = pd.concat(frames_X, axis=0, ignore_index=True).values
    y_aug = np.concatenate(frames_y, axis=0)

    # 采用带强 L2 正则化与适中树深的稳健配置，防止模型去拟合注入的随机噪声
    robust_model = XGBRegressor(
        objective="reg:squarederror",
        n_estimators=450,
        max_depth=5 if target_col == "k_BrC_405" else 4,
        learning_rate=0.03,
        subsample=0.80,
        colsample_bytree=0.80,
        min_child_weight=5,
        reg_alpha=0.1,
        reg_lambda=3.0,
        random_state=42,
        n_jobs=-1,
    )
    robust_model.fit(X_aug, y_aug)

    try:
        robust_model.save_model(save_path)
    except Exception as e:
        print(f"[警告] 保存抗噪模型 {save_path} 失败：{e}")

    return robust_model


# =========================================================================
# 模块 3：多梯度噪声压力测试（每个噪声点重复 5 次取均值 ± 标准差）
# =========================================================================
def run_stress_sweep(
    df_test: pd.DataFrame,
    target_col: str,
    std_model: XGBRegressor,
    rob_model: XGBRegressor,
    noise_grid: list,
    n_repeats: int = 5,
) -> dict:
    """在测试集上扫描额外 PAS 噪声强度，评估标准模型 vs. 抗噪增强模型的衰减曲线"""
    y_true = df_test[target_col].values
    summary = {
        "noise_pct": [int(round(s * 100)) for s in noise_grid],
        "std_rmse_mean": [],
        "std_rmse_std": [],
        "std_r2_mean": [],
        "rob_rmse_mean": [],
        "rob_rmse_std": [],
        "rob_r2_mean": [],
    }

    print("\n" + "=" * 82)
    print(f"【抗噪压力测试结果 - {target_col}】（测试集 N={len(df_test)}，每档重复 {n_repeats} 次）")
    print("=" * 82)
    print(
        f"{'额外PAS噪声':<10s} | {'标准XGB RMSE':>14s} | {'增强XGB RMSE':>14s} | "
        f"{'RMSE改善':>9s} | {'标准 R²':>8s} | {'增强 R²':>8s}"
    )
    print("-" * 82)

    for sigma in noise_grid:
        std_rmses, std_r2s = [], []
        rob_rmses, rob_r2s = [], []

        repeats = 1 if sigma == 0.0 else n_repeats
        for r in range(repeats):
            rng = np.random.default_rng(1000 + int(sigma * 1000) + r * 37)
            df_noisy = inject_pas_noise_physically(df_test, sigma, rng)
            X_noisy = df_noisy[FEATURE_COLS].values

            p_std = std_model.predict(X_noisy)
            p_rob = rob_model.predict(X_noisy)

            std_rmses.append(float(np.sqrt(mean_squared_error(y_true, p_std))))
            std_r2s.append(float(r2_score(y_true, p_std)))
            rob_rmses.append(float(np.sqrt(mean_squared_error(y_true, p_rob))))
            rob_r2s.append(float(r2_score(y_true, p_rob)))

        s_rm, s_rs, s_r2 = float(np.mean(std_rmses)), float(np.std(std_rmses)), float(np.mean(std_r2s))
        r_rm, r_rs, r_r2 = float(np.mean(rob_rmses)), float(np.std(rob_rmses)), float(np.mean(rob_r2s))
        gain_pct = (s_rm - r_rm) / (s_rm + 1e-12) * 100.0

        summary["std_rmse_mean"].append(s_rm)
        summary["std_rmse_std"].append(s_rs)
        summary["std_r2_mean"].append(s_r2)
        summary["rob_rmse_mean"].append(r_rm)
        summary["rob_rmse_std"].append(r_rs)
        summary["rob_r2_mean"].append(r_r2)

        sign_str = f"{gain_pct:+.1f}%"
        print(
            f"+{int(round(sigma * 100)):2d}% 噪声   | {s_rm:14.5f} | {r_rm:14.5f} | "
            f"{sign_str:>9s} | {s_r2:8.4f} | {r_r2:8.4f}"
        )

    return summary


# =========================================================================
# 模块 4：绘制 300 dpi 抗噪鲁棒性对比曲线图
# =========================================================================
def plot_robustness_curves(res_k: dict, res_r: dict) -> None:
    """绘制左图 k_BrC_405 与右图 R_sc 的抗噪性能衰减对比图"""
    try:
        fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=300)

        panels = [
            (
                axes[0],
                res_k,
                "棕碳吸收虚部 k_BrC_405 抗噪压力测试",
                "测试集反演误差 RMSE（越低越好）",
            ),
            (
                axes[1],
                res_r,
                "核壳比 R_sc 抗噪压力测试",
                "测试集反演误差 RMSE（越低越好）",
            ),
        ]

        for ax, res, title, ylabel in panels:
            x = np.array(res["noise_pct"])
            s_m, s_s = np.array(res["std_rmse_mean"]), np.array(res["std_rmse_std"])
            r_m, r_s = np.array(res["rob_rmse_mean"]), np.array(res["rob_rmse_std"])

            # 标准 XGBoost（红色虚线）
            ax.plot(x, s_m, "o--", color="#E11D48", linewidth=2.2, markersize=6, label="标准 XGBoost（Day 3 原始训练）")
            ax.fill_between(x, s_m - s_s, s_m + s_s, color="#E11D48", alpha=0.14)

            # 抗噪增强 XGBoost（蓝色实线）
            ax.plot(x, r_m, "s-", color="#1D4ED8", linewidth=2.4, markersize=6, label="抗噪增强 XGBoost（Data Augmentation）")
            ax.fill_between(x, r_m - r_s, r_m + r_s, color="#1D4ED8", alpha=0.16)

            # 在最高噪声点 (+20%) 标注误差降幅箭头与百分比
            gain_20 = (s_m[-1] - r_m[-1]) / (s_m[-1] + 1e-12) * 100.0
            ax.annotate(
                f"极端 +20% 噪声下\n误差降低 {gain_20:.1f}%",
                xy=(x[-1], r_m[-1]),
                xytext=(x[-1] - 7.5, (s_m[-1] + r_m[-1]) * 0.52),
                fontsize=8.8,
                fontweight="bold",
                color="#0F172A",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#EFF6FF", edgecolor="#3B82F6", alpha=0.92),
                arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=1.5),
            )

            ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
            ax.set_xlabel("额外注入的 PAS 相对噪声水平 (%)", fontsize=10)
            ax.set_ylabel(ylabel, fontsize=10)
            ax.set_xticks(x)
            ax.set_xticklabels([f"+{v}%" for v in x])
            ax.legend(loc="upper left", fontsize=8.8, frameon=True)
            ax.grid(alpha=0.25, linestyle="--")

        fig.suptitle(
            "Day 5：PAS 通道噪声压力测试 — 标准模型 vs. 抗噪数据增强模型鲁棒性对比",
            fontsize=12.8,
            fontweight="bold",
            y=0.98,
        )
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig("day5_robustness_comparison.png", dpi=300)
        plt.close(fig)
        print("\n[出图完成] 已保存 300 dpi 抗噪鲁棒性对比图：day5_robustness_comparison.png")
    except Exception as e:
        print(f"[警告] 绘制抗噪对比图失败：{e}")


def main():
    print("=" * 82)
    print("Day 5：PAS 仪器抗噪压力测试 + 抗噪数据增强（Data Augmentation）实战")
    print("=" * 82)

    csv_path = "fe_dataset.csv"
    if not os.path.isfile(csv_path):
        print(f"[错误] 找不到 {csv_path}，请先运行 day2_baseline_fe.py！")
        sys.exit(1)
    if not (os.path.isfile("xgb_k_brc.json") and os.path.isfile("xgb_r_sc.json")):
        print("[错误] 找不到 Day 3 保存的 xgb_k_brc.json 或 xgb_r_sc.json，请先运行 day3_xgboost_cv.py！")
        sys.exit(1)

    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    # 严格复现 Day 2/3/4 的 80% 训练 / 20% 测试划分，确保测试集从未泄露
    df_train, df_test = train_test_split(df, test_size=0.20, random_state=42)
    print(f"【STEP 1】成功复现零泄露数据切分：训练集 {len(df_train)} 条 | 测试集 {len(df_test)} 条")

    # 加载 Day 3 标准模型
    std_k = XGBRegressor()
    std_k.load_model("xgb_k_brc.json")
    std_r = XGBRegressor()
    std_r.load_model("xgb_r_sc.json")

    # 仅使用训练集做抗噪数据增强，训练鲁棒版 XGBoost
    print("【STEP 2】正在对训练集执行 4x 抗噪数据增强（原始 + 6%/12%/18% PAS 噪声）并训练鲁棒模型...")
    rob_k = train_robust_xgboost(df_train, "k_BrC_405", "xgb_k_brc_robust.json")
    rob_r = train_robust_xgboost(df_train, "R_sc", "xgb_r_sc_robust.json")
    print("         抗噪增强模型已保存：xgb_k_brc_robust.json, xgb_r_sc_robust.json")

    # 在测试集上执行 0% -> 20% 噪声压力扫描
    noise_grid = [0.00, 0.04, 0.08, 0.12, 0.16, 0.20]
    res_k = run_stress_sweep(df_test, "k_BrC_405", std_k, rob_k, noise_grid, n_repeats=5)
    res_r = run_stress_sweep(df_test, "R_sc", std_r, rob_r, noise_grid, n_repeats=5)

    # 输出 300 dpi 对比图
    plot_robustness_curves(res_k, res_r)

    print("\n" + "=" * 82)
    print("Day 5 全部完成！快对比看看：")
    print("  1. 在干净工况 (+0%) 下，抗噪模型是否几乎没有牺牲精度？")
    print("  2. 在恶劣工况 (+16% / +20% PAS 噪声) 下，抗噪数据增强把误差拉低了多少？")
    print("明天 Day 6 我们将用 Python 内置 sqlite3 30 分钟速通面试必考 SQL 实战！")
    print("=" * 82)


if __name__ == "__main__":
    main()
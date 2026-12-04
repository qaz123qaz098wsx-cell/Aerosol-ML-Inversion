"""
数据分析与机器学习（XGBoost + SHAP） - Day 2 实战脚本
今日目标：
  1. 建立防数据泄露（Data Leakage）铁律：严格先切分 80% 训练集 / 20% 测试集，
     并用 sklearn Pipeline 确保 StandardScaler 标准化只在训练集上 fit。
  2. 物理特征工程（Feature Engineering）：基于 PAS-CRD 光学物理构造衍生特征
     （如 ΔSSA、双波长吸收比、散射系数与高湿标记），验证领域知识对模型的增益。
  3. Baseline 打擂台：针对核心难点目标 k_BrC_405 与 R_sc，横向对比
     「Ridge 线性回归 vs. RandomForest 随机森林」以及「原始特征 vs. 物理特征工程」的
     R²、RMSE 与 MAE，并自动输出 300 dpi 对比图（day2_baseline_comparison.png）。

运行方式（在 D:\\ml_lab 目录下执行）：
  python day2_baseline_fe.py
"""

import os
import sys

try:
    import numpy as np
    import pandas as pd
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Ridge
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
except ImportError as e:
    print(f"[错误] 缺少必要的第三方库：{e}")
    print("请先运行：pip install numpy pandas matplotlib scikit-learn")
    sys.exit(1)

# 配置中文字体，防止图表中文字和负号乱码
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# =========================================================================
# 模块 1：加载 Day 1 清洗后的标准数据集
# =========================================================================
def load_clean_data(csv_path: str = "clean_dataset.csv") -> pd.DataFrame:
    """读取 Day 1 输出的干净数据集"""
    if not os.path.isfile(csv_path):
        print(f"[错误] 找不到 {csv_path}，请确认已在当前目录运行过 day1_eda.py！")
        sys.exit(1)
    try:
        df = pd.read_csv(csv_path, encoding="utf-8-sig")
    except Exception as e:
        print(f"[错误] 读取 {csv_path} 失败：{e}")
        sys.exit(1)
    print(f"【STEP 1】成功加载清洗后数据集：{df.shape[0]} 行 × {df.shape[1]} 列")
    return df


# =========================================================================
# 模块 2：领域知识物理特征工程（Feature Engineering）
# =========================================================================
def add_physics_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    构造 5 个贴合双波长 PAS-CRD 光学机理的物理衍生特征：
      1. delta_SSA      : SSA_662 - SSA_405（棕碳在 405 nm 强吸收会显著拉低 SSA_405，差值越大棕碳越强）
      2. abs_ratio_405_662 : b_abs_405 / b_abs_662（直观反映短波吸收陡增程度）
      3. ext_ratio_405_662 : b_ext_405 / b_ext_662（反映细模态粒径与壳层厚度）
      4. b_sca_662      : b_ext_662 - b_abs_662（长波纯散射信号，对总粒径敏感）
      5. rh_excess_70   : max(0, RH_pct - 70)（高湿潜热蒸发负偏差的分段线性门控特征）
    注意：这些特征均为逐行确定性物理计算，不依赖数据集全局均值/方差，因此不会引起数据泄露。
    """
    df_fe = df.copy()
    df_fe["delta_SSA"] = df_fe["SSA_662"] - df_fe["SSA_405"]
    df_fe["abs_ratio_405_662"] = df_fe["b_abs_405"] / np.maximum(df_fe["b_abs_662"], 1e-6)
    df_fe["ext_ratio_405_662"] = df_fe["b_ext_405"] / np.maximum(df_fe["b_ext_662"], 1e-6)
    df_fe["b_sca_662"] = df_fe["b_ext_662"] - df_fe["b_abs_662"]
    df_fe["rh_excess_70"] = np.maximum(0.0, df_fe["RH_pct"] - 70.0)
    return df_fe


# =========================================================================
# 模块 3：防数据泄露训练与多模型打擂台
# =========================================================================
def evaluate_models(df: pd.DataFrame, target_col: str, raw_cols: list, fe_cols: list) -> list:
    """
    严格先切分 80% 训练集 / 20% 测试集，再用 Pipeline 封装标准化与模型，
    对比 4 组实验配置在测试集上的真实泛化指标（R² / RMSE / MAE）。
    """
    y = df[target_col].values

    # 关键铁律：所有对比实验使用完全相同的 random_state 切分索引，保证公平对比且零泄露
    train_idx, test_idx = train_test_split(
        np.arange(len(df)), test_size=0.20, random_state=42
    )

    experiments = [
        (
            "Ridge (原始特征)",
            raw_cols,
            Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))]),
        ),
        (
            "Ridge (+物理特征工程)",
            fe_cols,
            Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))]),
        ),
        (
            "RandomForest (原始特征)",
            raw_cols,
            # 树模型本身对特征缩放不敏感，但保留 Pipeline 规范便于后续统一部署
            Pipeline(
                [
                    (
                        "model",
                        RandomForestRegressor(
                            n_estimators=200, max_depth=14, random_state=42, n_jobs=-1
                        ),
                    )
                ]
            ),
        ),
        (
            "RandomForest (+物理特征工程)",
            fe_cols,
            Pipeline(
                [
                    (
                        "model",
                        RandomForestRegressor(
                            n_estimators=200, max_depth=14, random_state=42, n_jobs=-1
                        ),
                    )
                ]
            ),
        ),
    ]

    results = []
    print("\n" + "=" * 72)
    print(f"【目标变量：{target_col}】 测试集（N={len(test_idx)}）打擂台结果")
    print("=" * 72)
    print(f"{'模型与特征配置':<28s} | {'Train R²':>8s} | {'Test R²':>8s} | {'Test RMSE':>9s} | {'Test MAE':>8s}")
    print("-" * 72)

    for exp_name, cols, pipe in experiments:
        X_train = df.iloc[train_idx][cols].values
        X_test = df.iloc[test_idx][cols].values
        y_train = y[train_idx]
        y_test = y[test_idx]

        # 仅在训练集上 fit（Scaler 的均值与标准差绝不偷看测试集！）
        pipe.fit(X_train, y_train)
        pred_train = pipe.predict(X_train)
        pred_test = pipe.predict(X_test)

        r2_tr = r2_score(y_train, pred_train)
        r2_te = r2_score(y_test, pred_test)
        rmse_te = float(np.sqrt(mean_squared_error(y_test, pred_test)))
        mae_te = float(mean_absolute_error(y_test, pred_test))

        print(f"{exp_name:<28s} | {r2_tr:8.4f} | {r2_te:8.4f} | {rmse_te:9.5f} | {mae_te:8.5f}")

        results.append(
            {
                "target": target_col,
                "name": exp_name,
                "r2_train": r2_tr,
                "r2_test": r2_te,
                "rmse_test": rmse_te,
                "mae_test": mae_te,
                "y_test": y_test,
                "y_pred": pred_test,
                "pipeline": pipe,
                "cols": cols,
            }
        )

    # 打印随机森林(+物理特征工程)的前 5 大特征重要性，验证物理直觉
    best_rf = results[-1]
    importances = best_rf["pipeline"].named_steps["model"].feature_importances_
    top_idx = np.argsort(importances)[::-1][:5]
    print(f"\n[特征重要性 Top 5 - {target_col}]（RandomForest + 物理特征工程）：")
    for rank, idx in enumerate(top_idx, start=1):
        print(f"  Top {rank}: {best_rf['cols'][idx]:<20s} -> 重要性权重 = {importances[idx]:.3f}")

    return results


# =========================================================================
# 模块 4：绘制 300 dpi Baseline 对比与预测散点图
# =========================================================================
def plot_comparison(res_k: list, res_r: list) -> None:
    """绘制左图 RMSE 柱状对比 + 右图 k_BrC_405 线性 vs 非线性预测散点对比"""
    try:
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=300)

        # 左图：k_BrC_405 四组配置的测试集 RMSE 对比（越低越好）
        ax1 = axes[0]
        labels = [r["name"].replace(" ", "\n") for r in res_k]
        rmses = [r["rmse_test"] for r in res_k]
        r2s = [r["r2_test"] for r in res_k]
        colors = ["#94A3B8", "#64748B", "#3B82F6", "#1D4ED8"]

        bars = ax1.bar(labels, rmses, color=colors, width=0.55, edgecolor="white", linewidth=1.2)
        for bar, rmse, r2 in zip(bars, rmses, r2s):
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(rmses) * 0.025,
                f"RMSE={rmse:.4f}\n(R²={r2:.3f})",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color="#1E293B",
            )
        ax1.set_title("棕碳虚部 k_BrC_405 测试集误差对比 (越低越好)", fontsize=11.5, fontweight="bold", pad=12)
        ax1.set_ylabel("测试集 RMSE", fontsize=10)
        ax1.set_ylim(0, max(rmses) * 1.25)
        ax1.grid(axis="y", alpha=0.25, linestyle="--")

        # 右图：k_BrC_405 预测效果直观对比（Ridge 原始 vs. RandomForest + 物理特征）
        ax2 = axes[1]
        ridge_raw = res_k[0]
        rf_fe = res_k[-1]

        ax2.scatter(
            ridge_raw["y_test"],
            ridge_raw["y_pred"],
            s=18,
            alpha=0.35,
            color="#94A3B8",
            label=f"Ridge 原始特征 (R²={ridge_raw['r2_test']:.3f})",
        )
        ax2.scatter(
            rf_fe["y_test"],
            rf_fe["y_pred"],
            s=20,
            alpha=0.55,
            color="#1D4ED8",
            label=f"RandomForest + 物理特征 (R²={rf_fe['r2_test']:.3f})",
        )
        lim_min, lim_max = 0.0, 0.145
        ax2.plot([lim_min, lim_max], [lim_min, lim_max], "r--", linewidth=1.6, label="1:1 理想参考线")
        ax2.set_xlim(lim_min, lim_max)
        ax2.set_ylim(lim_min, lim_max)
        ax2.set_title("k_BrC_405 测试集真值 vs. 模型预测值对比", fontsize=11.5, fontweight="bold", pad=12)
        ax2.set_xlabel("真实 k_BrC_405", fontsize=10)
        ax2.set_ylabel("模型预测 k_BrC_405", fontsize=10)
        ax2.legend(frameon=True, fontsize=8.5, loc="upper left")
        ax2.grid(alpha=0.25, linestyle="--")

        # 副标题补充 R_sc 的最优测试集表现
        best_r_sc = res_r[-1]
        fig.suptitle(
            f"Day 2 Baseline 对比实验  |  核壳比 R_sc 最优测试集 R² = {best_r_sc['r2_test']:.4f}, RMSE = {best_r_sc['rmse_test']:.4f}",
            fontsize=12.5,
            fontweight="bold",
            y=0.98,
        )
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig("day2_baseline_comparison.png", dpi=300)
        plt.close(fig)
        print("\n[出图完成] 已保存 300 dpi 对比图：day2_baseline_comparison.png")
    except Exception as e:
        print(f"[警告] 绘制对比图失败：{e}")


def main():
    print("=" * 72)
    print("Day 2：物理特征工程 + 防数据泄露 Pipeline + Baseline 模型打擂台")
    print("=" * 72)

    df = load_clean_data("clean_dataset.csv")
    df_fe = add_physics_features(df)

    # 原始观测特征 vs. 原始 + 5 个物理衍生特征
    raw_features = [
        "b_ext_405",
        "b_ext_662",
        "b_abs_405",
        "b_abs_662",
        "SSA_405",
        "SSA_662",
        "AAE",
        "AEE",
        "RH_pct",
    ]
    fe_features = raw_features + [
        "delta_SSA",
        "abs_ratio_405_662",
        "ext_ratio_405_662",
        "b_sca_662",
        "rh_excess_70",
    ]

    # 同步保存带物理特征的升级版数据集，供 Day 3 XGBoost 与 Day 4 SHAP 直接复用
    df_fe.to_csv("fe_dataset.csv", index=False, encoding="utf-8-sig")
    print(f"【STEP 2】已构造 5 个物理衍生特征，并导出升级版数据集：{os.path.abspath('fe_dataset.csv')}")

    # 分别针对核心目标 k_BrC_405 与 R_sc 进行打擂台
    res_k = evaluate_models(df_fe, "k_BrC_405", raw_features, fe_features)
    res_r = evaluate_models(df_fe, "R_sc", raw_features, fe_features)

    # 输出可视化对比图
    plot_comparison(res_k, res_r)

    print("\n" + "=" * 72)
    print("Day 2 完成！重点观察两个现象：")
    print("  1. 加入物理特征工程（如 ΔSSA、吸收比）后，线性与树模型的 RMSE 是否双双下降？")
    print("  2. Train R² vs. Test R² 的差距——这就是明天 Day 3 用 XGBoost + 交叉验证要重点攻克的！")
    print("=" * 72)


if __name__ == "__main__":
    main()
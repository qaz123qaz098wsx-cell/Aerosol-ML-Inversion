"""
数据分析与机器学习（XGBoost + SHAP） - Day 3 实战脚本
今日目标：
  1. 掌握表格数据之王 XGBoost（梯度提升决策树），正面挑战 Day 2 随机森林的成绩
     （Day 2 RandomForest 测试集基准：k_BrC_405 R²=0.9278, RMSE=0.01076）。
  2. 引入 5 折交叉验证（5-Fold CV）+ 超参数搜索（RandomizedSearchCV），系统调节
     max_depth、learning_rate、subsample、colsample_bytree 与 L1/L2 正则化，
     在提升测试集精度的同时压缩 Train/Test 过拟合差距。
  3. 导出最优模型文件（xgb_k_brc.json、xgb_r_sc.json），供 Day 4 SHAP 解释与
     Day 5 抗噪压力测试直接加载复用。
  4. 绘制 300 dpi 论文级“真值 vs. 预测值”双目标散点回归图（day3_xgboost_regression.png）。

运行方式（在 D:\\ml_lab 目录下执行）：
  python day3_xgboost_cv.py
"""

import os
import sys
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

try:
    import numpy as np
    import pandas as pd
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.model_selection import KFold, RandomizedSearchCV, cross_val_score, train_test_split
    from xgboost import XGBRegressor
except ImportError as e:
    print(f"[错误] 缺少必要的第三方库：{e}")
    print("请先运行：pip install numpy pandas matplotlib scikit-learn xgboost")
    sys.exit(1)

# 配置中文字体，防止图表中文字和负号乱码
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# 与 Day 2 保持完全一致的 14 个特征列（9 原始观测 + 5 物理衍生）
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
# 模块 1：加载 Day 2 导出的特征工程数据集
# =========================================================================
def load_fe_data(csv_path: str = "fe_dataset.csv") -> pd.DataFrame:
    """读取包含 5 个物理衍生特征的数据集"""
    if not os.path.isfile(csv_path):
        print(f"[错误] 找不到 {csv_path}，请先运行 day2_baseline_fe.py！")
        sys.exit(1)
    try:
        df = pd.read_csv(csv_path, encoding="utf-8-sig")
    except Exception as e:
        print(f"[错误] 读取 {csv_path} 失败：{e}")
        sys.exit(1)
    print(f"【STEP 1】成功加载特征工程数据集：{df.shape[0]} 行 × {df.shape[1]} 列")
    return df


# =========================================================================
# 模块 2：XGBoost 5 折交叉验证与超参数调优
# =========================================================================
def train_and_tune_xgboost(df: pd.DataFrame, target_col: str, model_save_path: str) -> dict:
    """
    对比「默认参数 XGBoost」与「5 折交叉验证调优 XGBoost」：
      - 严格使用与 Day 2 相同的 random_state=42 切分 80% 训练 / 20% 测试集，
        保证成绩可直接与 Day 2 的 Ridge / RandomForest 横向对比。
      - 所有超参数搜索只在 80% 训练集内部做 5 折交叉验证，测试集全程封存零泄露。
    """
    X = df[FEATURE_COLS].values
    y = df[target_col].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    cv = KFold(n_splits=5, shuffle=True, random_state=42)

    # 1) 默认参数 XGBoost（未调参 Baseline）
    default_model = XGBRegressor(
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1,
    )
    cv_default = -cross_val_score(
        default_model, X_train, y_train, cv=cv, scoring="neg_root_mean_squared_error"
    )
    default_model.fit(X_train, y_train)
    def_tr_r2 = r2_score(y_train, default_model.predict(X_train))
    def_te_pred = default_model.predict(X_test)
    def_te_r2 = r2_score(y_test, def_te_pred)
    def_te_rmse = float(np.sqrt(mean_squared_error(y_test, def_te_pred)))
    def_te_mae = float(mean_absolute_error(y_test, def_te_pred))

    # 2) 5 折交叉验证超参数搜索（重点通过树深、采样率与 L1/L2 正则化抑制过拟合）
    param_distributions = {
        "n_estimators": [250, 400, 600, 800],
        "max_depth": [3, 4, 5, 6],
        "learning_rate": [0.02, 0.03, 0.05, 0.08],
        "subsample": [0.75, 0.85, 0.95],
        "colsample_bytree": [0.75, 0.85, 1.0],
        "min_child_weight": [1, 3, 5],
        "reg_alpha": [0.0, 0.05, 0.2, 0.5],
        "reg_lambda": [0.5, 1.0, 2.0, 5.0],
    }

    search = RandomizedSearchCV(
        estimator=XGBRegressor(
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1,
        ),
        param_distributions=param_distributions,
        n_iter=30,  # 采样 30 组高质量候选组合 × 5 折 = 150 次训练，兼顾精度与速度
        scoring="neg_root_mean_squared_error",
        cv=cv,
        random_state=42,
        n_jobs=-1,
        verbose=0,
    )
    search.fit(X_train, y_train)

    best_model = search.best_estimator_
    best_cv_rmse = float(-search.best_score_)
    best_cv_std = float(search.cv_results_["std_test_score"][search.best_index_])

    tuned_tr_r2 = r2_score(y_train, best_model.predict(X_train))
    tuned_te_pred = best_model.predict(X_test)
    tuned_te_r2 = r2_score(y_test, tuned_te_pred)
    tuned_te_rmse = float(np.sqrt(mean_squared_error(y_test, tuned_te_pred)))
    tuned_te_mae = float(mean_absolute_error(y_test, tuned_te_pred))

    # 保存最优模型（JSON 格式跨平台稳定，供 Day 4 SHAP & Day 5 抗噪测试直接读取）
    try:
        best_model.save_model(model_save_path)
    except Exception as e:
        print(f"[警告] 保存模型 {model_save_path} 失败：{e}")

    # 打印清晰对比表格
    print("\n" + "=" * 78)
    print(f"【目标变量：{target_col}】 XGBoost 5 折交叉验证与测试集评估（N_test={len(y_test)}）")
    print("=" * 78)
    print(
        f"{'模型配置':<24s} | {'5-Fold CV RMSE':>16s} | {'Train R²':>8s} | {'Test R²':>8s} | {'Test RMSE':>9s} | {'Test MAE':>8s}"
    )
    print("-" * 78)
    print(
        f"{'XGBoost (默认参数)':<24s} | {cv_default.mean():7.5f}±{cv_default.std():7.5f} | "
        f"{def_tr_r2:8.4f} | {def_te_r2:8.4f} | {def_te_rmse:9.5f} | {def_te_mae:8.5f}"
    )
    print(
        f"{'XGBoost (5折CV调优)':<24s} | {best_cv_rmse:7.5f}±{best_cv_std:7.5f} | "
        f"{tuned_tr_r2:8.4f} | {tuned_te_r2:8.4f} | {tuned_te_rmse:9.5f} | {tuned_te_mae:8.5f}"
    )
    print("-" * 78)
    print(f"[最优超参数] {search.best_params_}")
    print(f"[过拟合诊断] Train R² - Test R² = {tuned_tr_r2 - tuned_te_r2:.4f} | 模型已保存：{model_save_path}")

    return {
        "target": target_col,
        "y_test": y_test,
        "y_pred": tuned_te_pred,
        "r2_train": tuned_tr_r2,
        "r2_test": tuned_te_r2,
        "rmse_test": tuned_te_rmse,
        "mae_test": tuned_te_mae,
        "cv_rmse": best_cv_rmse,
        "cv_std": best_cv_std,
        "best_params": search.best_params_,
        "rh_test": df.loc[
            train_test_split(df.index, test_size=0.20, random_state=42)[1], "RH_pct"
        ].values,
    }


# =========================================================================
# 模块 3：绘制 300 dpi 论文级双目标散点回归图
# =========================================================================
def plot_regression_results(res_k: dict, res_r: dict) -> None:
    """绘制 k_BrC_405 与 R_sc 测试集真值 vs. XGBoost 预测值散点回归图（按 RH 着色）"""
    try:
        fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.6), dpi=300)

        configs = [
            (
                axes[0],
                res_k,
                "棕碳吸收虚部 k_BrC_405 反演精度 (XGBoost 调优)",
                "真实 k_BrC_405",
                "XGBoost 预测 k_BrC_405",
                (0.0, 0.145),
                0.015,
            ),
            (
                axes[1],
                res_r,
                "核壳比 R_sc 反演精度 (XGBoost 调优)",
                "真实核壳比 R_sc",
                "XGBoost 预测 R_sc",
                (1.02, 1.98),
                0.06,
            ),
        ]

        scatter_handle = None
        for ax, res, title, xlabel, ylabel, lims, band in configs:
            y_t = res["y_test"]
            y_p = res["y_pred"]
            rh = res["rh_test"]

            # 绘制 ±band 误差参考带与 1:1 理想线
            x_line = np.linspace(lims[0], lims[1], 100)
            ax.fill_between(
                x_line,
                x_line - band,
                x_line + band,
                color="#94A3B8",
                alpha=0.18,
                label=f"±{band} 误差参考带",
            )
            ax.plot(x_line, x_line, "r--", linewidth=1.6, label="1:1 理想线")

            # 按相对湿度 RH 着色，直观检查高湿样本是否出现系统偏离
            scatter_handle = ax.scatter(
                y_t,
                y_p,
                c=rh,
                cmap="viridis",
                s=22,
                alpha=0.78,
                edgecolors="white",
                linewidths=0.3,
            )

            # 左上角核心指标文本框
            stats_text = (
                f"Test R²   = {res['r2_test']:.4f}\n"
                f"Test RMSE = {res['rmse_test']:.5f}\n"
                f"Test MAE  = {res['mae_test']:.5f}\n"
                f"5-Fold CV = {res['cv_rmse']:.5f} ± {res['cv_std']:.5f}"
            )
            ax.text(
                0.04,
                0.95,
                stats_text,
                transform=ax.transAxes,
                fontsize=8.8,
                fontfamily="monospace",
                verticalalignment="top",
                bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="#CBD5E1", alpha=0.92),
            )

            ax.set_xlim(lims)
            ax.set_ylim(lims)
            ax.set_aspect("equal", adjustable="box")
            ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
            ax.set_xlabel(xlabel, fontsize=10)
            ax.set_ylabel(ylabel, fontsize=10)
            ax.legend(loc="lower right", fontsize=8.5, frameon=True)
            ax.grid(alpha=0.25, linestyle="--")

        # 右侧共享色条显示 RH (%)
        cbar = fig.colorbar(scatter_handle, ax=axes.ravel().tolist(), shrink=0.86, pad=0.025)
        cbar.set_label("气路相对湿度 RH (%)", fontsize=10)

        fig.suptitle(
            "Day 3：XGBoost + 5 折交叉验证双波长气溶胶光学反演测试集表现",
            fontsize=13,
            fontweight="bold",
            y=0.98,
        )
        fig.savefig("day3_xgboost_regression.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
        print("\n[出图完成] 已保存 300 dpi 散点回归图：day3_xgboost_regression.png")
    except Exception as e:
        print(f"[警告] 绘制回归散点图失败：{e}")


def main():
    print("=" * 78)
    print("Day 3：XGBoost 梯度提升树 + 5 折交叉验证超参数调优 + 模型保存")
    print("=" * 78)

    df = load_fe_data("fe_dataset.csv")

    res_k = train_and_tune_xgboost(df, "k_BrC_405", "xgb_k_brc.json")
    res_r = train_and_tune_xgboost(df, "R_sc", "xgb_r_sc.json")

    plot_regression_results(res_k, res_r)

    print("\n" + "=" * 78)
    print("Day 3 全部完成！重点对比以下两项：")
    print("  1. 相比 Day 2 随机森林（k_BrC_405 Test R²=0.9278, RMSE=0.01076），XGBoost 提升了多少？")
    print("  2. 模型已保存为 xgb_k_brc.json 和 xgb_r_sc.json，明天 Day 4 直接用 SHAP 打开黑盒！")
    print("=" * 78)


if __name__ == "__main__":
    main()
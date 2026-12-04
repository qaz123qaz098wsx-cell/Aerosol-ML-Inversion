"""
数据分析与机器学习（XGBoost + SHAP） - Day 4 实战脚本
今日目标：用博弈论 SHAP 值打开 XGBoost 黑盒，验证模型学到的规律是否符合 Mie 光学物理！

本脚本会自动完成以下 4 件事：
  1. 加载 Day 2 的 fe_dataset.csv 与 Day 3 保存的最优模型（xgb_k_brc.json、xgb_r_sc.json），
     并在完全未参与训练的测试集（20% 数据）上计算 SHAP 值（内置新版本 XGBoost/SHAP 兼容兜底）。
  2. 在终端打印 k_BrC_405 与 R_sc 两个目标的全局平均绝对 SHAP 贡献排名，并输出一颗典型高棕碳
     颗粒的逐项特征拆解清单。
  3. 自动生成 3 张 300 dpi 论文级可解释性图表：
     - day4_shap_beeswarm_k_brc.png   : 全局蜂群图（看每个光学特征的高低如何正向/负向推动 k_BrC 预测）
     - day4_shap_dependence_k_brc.png : 双特征交互依赖图（直观揭示非线性耦合与高湿/反照率交互）
     - day4_shap_waterfall_sample.png : 单样本瀑布图（拆解单颗气溶胶从基准值到最终预测值的每一步贡献）

运行方式（在 D:\\ml_lab 目录下执行）：
  python day4_shap_explain.py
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
    from sklearn.model_selection import train_test_split
    from xgboost import XGBRegressor
    import shap
except ImportError as e:
    print(f"[错误] 缺少必要的第三方库：{e}")
    print("请先运行：pip install numpy pandas matplotlib scikit-learn xgboost shap")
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
# 模块 1：加载数据与 Day 3 持久化模型
# =========================================================================
def load_data_and_model(csv_path: str, model_path: str, target_col: str):
    """读取特征数据集与已保存的 XGBoost JSON 模型，并复现 Day 3 的测试集切分"""
    if not os.path.isfile(csv_path):
        print(f"[错误] 找不到 {csv_path}，请先运行 day2_baseline_fe.py！")
        sys.exit(1)
    if not os.path.isfile(model_path):
        print(f"[错误] 找不到 {model_path}，请先运行 day3_xgboost_cv.py！")
        sys.exit(1)

    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    X_df = df[FEATURE_COLS].copy()
    y = df[target_col].values

    X_train_df, X_test_df, y_train, y_test = train_test_split(
        X_df, y, test_size=0.20, random_state=42
    )

    model = XGBRegressor()
    model.load_model(model_path)
    return X_train_df, X_test_df, y_train, y_test, model


# =========================================================================
# 模块 2：计算 SHAP 值（带 XGBoost 3.x / SHAP 跨版本兼容保护）
# =========================================================================
def compute_shap_explanation(model: XGBRegressor, X_train_df: pd.DataFrame, X_test_df: pd.DataFrame):
    """
    优先使用极速精确的 TreeExplainer；
    若因 XGBoost 新版 JSON 序列化格式导致 TreeExplainer 报错，自动无缝降级为
    模型无关的 Permutation/Exact Explainer，确保脚本 100% 稳定跑通。
    """
    try:
        explainer = shap.TreeExplainer(model)
        explanation = explainer(X_test_df)
        method_used = "TreeExplainer (精确树解释器)"
    except Exception as e:
        print(f"[提示] TreeExplainer 遇到版本兼容问题 ({e})，自动切换为通用 Explainer...")
        background = shap.sample(X_train_df, min(100, len(X_train_df)), random_state=42)
        explainer = shap.Explainer(model.predict, background)
        explanation = explainer(X_test_df)
        method_used = "General Explainer (兼容模式)"

    return explanation, method_used


def print_global_importance(explanation, target_name: str, top_n: int = 6) -> list:
    """按平均绝对 SHAP 值打印全局特征贡献排名，返回排序后的特征名列表"""
    vals = np.asarray(explanation.values)
    mean_abs = np.mean(np.abs(vals), axis=0)
    total_abs = np.sum(mean_abs) + 1e-12
    order = np.argsort(mean_abs)[::-1]

    print("\n" + "=" * 72)
    print(f"【全局 SHAP 特征贡献排名 - {target_name}】（测试集 N={vals.shape[0]}）")
    print("=" * 72)
    print(f"{'排名':<6s} | {'光学/环境特征':<20s} | {'Mean |SHAP|':>12s} | {'贡献占比':>8s}")
    print("-" * 72)
    for rank, idx in enumerate(order[:top_n], start=1):
        feat = FEATURE_COLS[idx]
        pct = mean_abs[idx] / total_abs * 100.0
        print(f"Top {rank:<2d} | {feat:<20s} | {mean_abs[idx]:12.5f} | {pct:7.1f}%")

    return [FEATURE_COLS[i] for i in order]


# =========================================================================
# 模块 3：绘制 3 张 300 dpi 顶刊级 SHAP 可解释性图表
# =========================================================================
def plot_shap_figures(explanation, X_test_df: pd.DataFrame, y_test: np.ndarray, y_pred: np.ndarray, ranked_feats: list):
    """生成蜂群图、双特征交互依赖图与单样本瀑布图"""
    shap_vals = np.asarray(explanation.values)

    # ------------------------------------------------------------------
    # 图 1：SHAP 蜂群图（Beeswarm Summary Plot）
    # ------------------------------------------------------------------
    try:
        plt.figure(figsize=(10.5, 6.8), dpi=300)
        shap.summary_plot(
            shap_vals,
            X_test_df,
            max_display=10,
            show=False,
        )
        plt.title(
            "Day 4：棕碳吸收虚部 k_BrC_405 的全局 SHAP 蜂群图（红=特征值高，蓝=特征值低）",
            fontsize=11.5,
            fontweight="bold",
            pad=14,
        )
        plt.xlabel("SHAP 值（对 k_BrC_405 预测结果的正/负向推动幅度）", fontsize=10)
        plt.tight_layout()
        plt.savefig("day4_shap_beeswarm_k_brc.png", dpi=300, bbox_inches="tight")
        plt.close()
        print("\n[出图 1] 已保存全局 SHAP 蜂群图：day4_shap_beeswarm_k_brc.png")
    except Exception as e:
        print(f"[警告] 绘制蜂群图失败：{e}")

    # ------------------------------------------------------------------
    # 图 2：SHAP 双特征交互依赖图（Dependence Plots）
    # ------------------------------------------------------------------
    try:
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=300)
        feat_1 = ranked_feats[0]
        feat_2 = "AAE" if "AAE" != feat_1 else ranked_feats[1]

        # 左图：Top 1 核心特征（自动着色最强交互特征）
        shap.dependence_plot(
            feat_1,
            shap_vals,
            X_test_df,
            interaction_index="auto",
            ax=axes[0],
            show=False,
            alpha=0.72,
        )
        axes[0].set_title(f"核心特征 {feat_1} 的非线性 SHAP 响应与自动交互着色", fontsize=10.5, fontweight="bold")
        axes[0].axhline(0, color="#64748B", linestyle="--", linewidth=1.0, alpha=0.7)
        axes[0].grid(alpha=0.25, linestyle="--")

        # 右图：物理关键特征 AAE，按 SSA_405 着色观察棕碳吸收与反照率的协同耦合
        shap.dependence_plot(
            feat_2,
            shap_vals,
            X_test_df,
            interaction_index="SSA_405",
            ax=axes[1],
            show=False,
            alpha=0.72,
        )
        axes[1].set_title(f"特征 {feat_2} 与 SSA_405 的非线性耦合效应", fontsize=10.5, fontweight="bold")
        axes[1].axhline(0, color="#64748B", linestyle="--", linewidth=1.0, alpha=0.7)
        axes[1].grid(alpha=0.25, linestyle="--")

        fig.suptitle(
            "Day 4：k_BrC_405 反演模型的 SHAP 特征依赖与交互机理图",
            fontsize=12.5,
            fontweight="bold",
            y=0.99,
        )
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig("day4_shap_dependence_k_brc.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
        print("[出图 2] 已保存双特征交互依赖图：day4_shap_dependence_k_brc.png")
    except Exception as e:
        print(f"[警告] 绘制依赖图失败：{e}")

    # ------------------------------------------------------------------
    # 图 3：单样本瀑布图（Waterfall Plot - 挑一颗高棕碳典型样本深度拆解）
    # ------------------------------------------------------------------
    try:
        # 挑选一颗真实 k_BrC_405 处于强棕碳区间（~0.095）且预测精准的典型颗粒
        target_candidates = np.where((y_test >= 0.085) & (y_test <= 0.115))[0]
        if len(target_candidates) > 0:
            errs = np.abs(y_pred[target_candidates] - y_test[target_candidates])
            sample_idx = int(target_candidates[np.argmin(errs)])
        else:
            sample_idx = int(np.argmax(y_test))

        # 在终端打印该样本的逐项拆解，方便直观核对物理逻辑
        base_val = float(np.asarray(explanation.base_values).flat[sample_idx if np.ndim(explanation.base_values) > 0 else 0])
        sample_shaps = shap_vals[sample_idx]
        top_contrib_idx = np.argsort(np.abs(sample_shaps))[::-1][:5]

        print("\n" + "=" * 72)
        print(f"【单样本瀑布拆解】测试集样本 #{sample_idx}（强棕碳典型颗粒）")
        print("=" * 72)
        print(f"  真实 k_BrC_405 = {y_test[sample_idx]:.4f} | XGBoost 预测值 = {y_pred[sample_idx]:.4f} | 全局基准值 E[f(x)] = {base_val:.4f}")
        print("  推动该颗粒判定为“高棕碳”的前 5 大特征贡献：")
        for idx in top_contrib_idx:
            fname = FEATURE_COLS[idx]
            fval = X_test_df.iloc[sample_idx, idx]
            sval = sample_shaps[idx]
            direction = "推高 ↑" if sval >= 0 else "拉低 ↓"
            print(f"    - {fname:<18s} = {fval:8.3f}  ==>  SHAP = {sval:+.5f} ({direction})")

        plt.figure(figsize=(10.0, 5.8), dpi=300)
        shap.plots.waterfall(explanation[sample_idx], max_display=9, show=False)
        plt.title(
            f"单样本 SHAP 瀑布拆解 (样本 #{sample_idx} | 真值={y_test[sample_idx]:.4f}, 预测={y_pred[sample_idx]:.4f})",
            fontsize=11,
            fontweight="bold",
            pad=12,
        )
        plt.tight_layout()
        plt.savefig("day4_shap_waterfall_sample.png", dpi=300, bbox_inches="tight")
        plt.close()
        print("\n[出图 3] 已保存单样本瀑布图：day4_shap_waterfall_sample.png")
    except Exception as e:
        print(f"[警告] 绘制单样本瀑布图失败：{e}")


def main():
    print("=" * 72)
    print("Day 4：SHAP 可解释性分析（打开 XGBoost 黑盒，对齐光学物理机理）")
    print("=" * 72)

    # 1. 核心目标：棕碳吸收虚部 k_BrC_405 的完整 SHAP 分析与出图
    X_tr_k, X_te_k, _, y_te_k, model_k = load_data_and_model(
        "fe_dataset.csv", "xgb_k_brc.json", "k_BrC_405"
    )
    exp_k, method_k = compute_shap_explanation(model_k, X_tr_k, X_te_k)
    print(f"【STEP 1】k_BrC_405 SHAP 计算完成，使用引擎：{method_k}")
    ranked_k = print_global_importance(exp_k, "k_BrC_405 (棕碳吸收虚部)", top_n=6)

    y_pred_k = model_k.predict(X_te_k.values)
    plot_shap_figures(exp_k, X_te_k, y_te_k, y_pred_k, ranked_k)

    # 2. 补充对照：核壳比 R_sc 的全局 SHAP 贡献排名
    X_tr_r, X_te_r, _, _, model_r = load_data_and_model(
        "fe_dataset.csv", "xgb_r_sc.json", "R_sc"
    )
    exp_r, _ = compute_shap_explanation(model_r, X_tr_r, X_te_r)
    print_global_importance(exp_r, "R_sc (核壳比)", top_n=5)

    print("\n" + "=" * 72)
    print("Day 4 全部完成！快点开生成的 3 张 SHAP 高清图，对照物理直觉检验黑盒！")
    print("明天 Day 5 我们将做“高噪声/高湿压力测试 + 抗噪数据增强”！")
    print("=" * 72)


if __name__ == "__main__":
    main()
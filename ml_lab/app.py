"""
数据分析与机器学习（XGBoost + SHAP） - Day 7 终极收官应用
作品名称：Aerosol-ML-Inversion — 双波长 PAS–CRD 气溶胶光学反演与可解释性看板

功能整合（把 Day 1–6 的全部成果封装为一个可交互 Web 应用）：
  - Tab 1 [实时光学反演]：输入双波长 PAS–CRD 实测消光/吸收与湿度，自动计算 5 个物理衍生特征，
    一键对比「标准 XGBoost」与「抗噪增强 XGBoost」对核壳比 R_sc 和棕碳虚部 k_BrC_405 的秒级反演结果。
  - Tab 2 [模型与 SHAP 图鉴]：集中展示 Day 1–5 生成的 300 dpi 相关性热力图、Baseline 对比、
    XGBoost 回归散点图、SHAP 蜂群/依赖/瀑布图及抗噪压力测试曲线。
  - Tab 3 [SQL 在线探索器]：直连 Day 6 的本地 SQLite 数据库（aerosol_lab.db），支持一键运行
    企业高频 SQL 模板或自由编写 SQL 查询并导出 CSV。

启动方式（在 D:\\ml_lab 目录下执行）：
  streamlit run day7_ml_dashboard.py
"""

import os
import sqlite3
import numpy as np
import pandas as pd
import streamlit as st
from xgboost import XGBRegressor

# =========================================================================
# 1. 页面配置与核心特征列表（与 Day 2–5 严格一致）
# =========================================================================
st.set_page_config(
    page_title="Aerosol-ML — 气溶胶光学反演与 SHAP 看板",
    page_icon="📊",
    layout="wide",
)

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

# 4 组典型 PAS–CRD 观测工况预设（一键点击体验不同化学体系反演）
PRESETS = {
    "透明壳对照 (BC+硫酸铵, 干燥)": {
        "b_ext_405": 420.0,
        "b_ext_662": 225.0,
        "b_abs_405": 108.0,
        "b_abs_662": 64.0,
        "RH_pct": 25.0,
    },
    "中棕碳体系 (BC+4-硝基酚, 干燥)": {
        "b_ext_405": 540.0,
        "b_ext_662": 265.0,
        "b_abs_405": 215.0,
        "b_abs_662": 76.0,
        "RH_pct": 30.0,
    },
    "强棕碳体系 (BC+腐殖酸, 干燥)": {
        "b_ext_405": 680.0,
        "b_ext_662": 310.0,
        "b_abs_405": 355.0,
        "b_abs_662": 88.0,
        "RH_pct": 28.0,
    },
    "高湿潜热工况 (强棕碳, RH=82%)": {
        "b_ext_405": 710.0,
        "b_ext_662": 345.0,
        "b_abs_405": 285.0,
        "b_abs_662": 72.0,
        "RH_pct": 82.0,
    },
}

# Day 6 高频 SQL 预设模板
SQL_TEMPLATES = {
    "1. 各化学体系光学均值 (GROUP BY + LEFT JOIN)": """
SELECT
    r.chem_system,
    c.shell_reagent,
    COUNT(*) AS n_runs,
    ROUND(AVG(r.k_BrC_405), 4) AS avg_k_brc,
    ROUND(AVG(r.AAE), 3) AS avg_aae,
    ROUND(AVG(r.SSA_662 - r.SSA_405), 4) AS avg_delta_ssa
FROM aerosol_runs AS r
LEFT JOIN reagent_catalog AS c ON r.chem_system = c.chem_system
GROUP BY r.chem_system, c.shell_reagent
ORDER BY avg_k_brc DESC;
""".strip(),
    "2. 高湿潜热偏差分箱诊断 (WITH CTE + CASE WHEN)": """
WITH rh_bucketed AS (
    SELECT
        b_abs_405,
        b_ext_405,
        SSA_405,
        CASE
            WHEN RH_pct < 40.0 THEN '1_干燥区 (RH<40%)'
            WHEN RH_pct <= 70.0 THEN '2_中湿区 (40%-70%)'
            ELSE '3_高湿潜热区 (RH>70%)'
        END AS rh_regime
    FROM aerosol_runs
    WHERE chem_system = 'BC+腐殖酸(强棕碳)'
)
SELECT
    rh_regime,
    COUNT(*) AS sample_cnt,
    ROUND(AVG(b_abs_405), 2) AS avg_b_abs_405,
    ROUND(AVG(b_ext_405), 2) AS avg_b_ext_405,
    ROUND(AVG(SSA_405), 4) AS avg_ssa_405
FROM rh_bucketed
GROUP BY rh_regime
ORDER BY rh_regime;
""".strip(),
    "3. 分组取吸光最强 Top 3 (窗口函数 ROW_NUMBER)": """
WITH ranked AS (
    SELECT
        chem_system,
        sample_id,
        R_sc,
        k_BrC_405,
        AAE,
        ROUND(AVG(k_BrC_405) OVER (PARTITION BY chem_system), 4) AS group_avg_k,
        ROW_NUMBER() OVER (PARTITION BY chem_system ORDER BY k_BrC_405 DESC) AS rk
    FROM aerosol_runs
)
SELECT chem_system, rk AS 组内排名, sample_id, R_sc, k_BrC_405, group_avg_k
FROM ranked
WHERE rk <= 3
ORDER BY chem_system, rk;
""".strip(),
}


# =========================================================================
# 2. 模型加载（带缓存与文件存在性保护）
# =========================================================================
@st.cache_resource
def load_xgb_models():
    """加载 Day 3 标准模型与 Day 5 抗噪增强模型"""
    paths = {
        "std_k": "xgb_k_brc.json",
        "std_r": "xgb_r_sc.json",
        "rob_k": "xgb_k_brc_robust.json",
        "rob_r": "xgb_r_sc_robust.json",
    }
    models = {}
    for key, path in paths.items():
        if os.path.isfile(path):
            try:
                m = XGBRegressor()
                m.load_model(path)
                models[key] = m
            except Exception as e:
                st.warning(f"加载模型 {path} 失败：{e}")
                models[key] = None
        else:
            models[key] = None
    return models


def build_feature_row(b_ext_405: float, b_ext_662: float, b_abs_405: float, b_abs_662: float, rh_pct: float) -> pd.DataFrame:
    """由 5 个原始仪器观测值自动派生全部 14 个模型输入特征"""
    ln_lam = np.log(405.0 / 662.0)
    ssa_405 = (b_ext_405 - b_abs_405) / max(b_ext_405, 1e-6)
    ssa_662 = (b_ext_662 - b_abs_662) / max(b_ext_662, 1e-6)
    aae = -np.log(max(b_abs_405, 1e-6) / max(b_abs_662, 1e-6)) / ln_lam
    aee = -np.log(max(b_ext_405, 1e-6) / max(b_ext_662, 1e-6)) / ln_lam

    row = {
        "b_ext_405": b_ext_405,
        "b_ext_662": b_ext_662,
        "b_abs_405": b_abs_405,
        "b_abs_662": b_abs_662,
        "SSA_405": ssa_405,
        "SSA_662": ssa_662,
        "AAE": aae,
        "AEE": aee,
        "RH_pct": rh_pct,
        "delta_SSA": ssa_662 - ssa_405,
        "abs_ratio_405_662": b_abs_405 / max(b_abs_662, 1e-6),
        "ext_ratio_405_662": b_ext_405 / max(b_ext_662, 1e-6),
        "b_sca_662": b_ext_662 - b_abs_662,
        "rh_excess_70": max(0.0, rh_pct - 70.0),
    }
    return pd.DataFrame([row])[FEATURE_COLS]


# =========================================================================
# 3. 主界面逻辑
# =========================================================================
def main():
    models = load_xgb_models()

    # 左侧边栏：项目总览与状态体检
    with st.sidebar:
        st.title("📊 Aerosol-ML")
        st.caption("双波长 PAS–CRD 光学反演与可解释性平台")
        st.divider()

        st.subheader("本地资产就绪状态")
        st.write(f"- 标准 XGBoost：`{'✅ 已加载' if models['std_k'] and models['std_r'] else '⚠️ 缺失'}`")
        st.write(f"- 抗噪增强 XGBoost：`{'✅ 已加载' if models['rob_k'] and models['rob_r'] else '⚠️ 缺失'}`")
        st.write(f"- SQLite 数据库：`{'✅ 已就绪' if os.path.isfile('aerosol_lab.db') else '⚠️ 缺失'}`")

        st.divider()
        st.markdown(
            "**技术栈亮点**\n"
            "- Pandas 清洗 + 物理特征工程\n"
            "- XGBoost + 5 折交叉验证调参\n"
            "- SHAP 博弈论可解释性分析\n"
            "- PAS 抗噪数据增强压力测试\n"
            "- SQLite 窗口函数与多表查询"
        )

    st.header("双波长碳质气溶胶机器学习反演与分析看板")
    tab1, tab2, tab3 = st.tabs(
        ["🎯 实时光学反演工作台", "📈 模型评估与 SHAP 图鉴", "🗄️ SQL 数据探索器"]
    )

    # ---------------------------------------------------------------------
    # TAB 1: 实时光学反演工作台
    # ---------------------------------------------------------------------
    with tab1:
        st.subheader("1. 选择典型工况预设或手动调节 PAS–CRD 观测值")
        preset_name = st.selectbox("一键加载典型实验工况：", list(PRESETS.keys()))
        preset = PRESETS[preset_name]

        c1, c2, c3, c4, c5 = st.columns(5)
        b_ext_405 = c1.number_input("b_ext_405 (Mm⁻¹)", min_value=10.0, max_value=2000.0, value=preset["b_ext_405"], step=10.0)
        b_ext_662 = c2.number_input("b_ext_662 (Mm⁻¹)", min_value=10.0, max_value=2000.0, value=preset["b_ext_662"], step=10.0)
        b_abs_405 = c3.number_input("b_abs_405 (Mm⁻¹)", min_value=1.0, max_value=1800.0, value=preset["b_abs_405"], step=5.0)
        b_abs_662 = c4.number_input("b_abs_662 (Mm⁻¹)", min_value=1.0, max_value=1800.0, value=preset["b_abs_662"], step=5.0)
        rh_pct = c5.slider("相对湿度 RH (%)", min_value=5.0, max_value=95.0, value=preset["RH_pct"], step=1.0)

        # 物理合法性即时检查
        if b_abs_405 >= b_ext_405 or b_abs_662 >= b_ext_662:
            st.error("物理约束异常：吸收系数 b_abs 必须严格小于总消光系数 b_ext，请重新输入！")
        else:
            X_input = build_feature_row(b_ext_405, b_ext_662, b_abs_405, b_abs_662, rh_pct)

            model_choice = st.radio(
                "选择推理引擎：",
                ["抗噪增强 XGBoost (Day 5 推荐 · 应对仪器高噪声)", "标准调优 XGBoost (Day 3 基准)"],
                horizontal=True,
            )
            use_robust = "抗噪增强" in model_choice
            mk = models["rob_k"] if (use_robust and models["rob_k"]) else models["std_k"]
            mr = models["rob_r"] if (use_robust and models["rob_r"]) else models["std_r"]

            if mk is None or mr is None:
                st.warning("未检测到已训练的 XGBoost 模型文件（.json），请先在当前目录运行 day3_xgboost_cv.py 和 day5_noise_robustness.py。")
            else:
                pred_k = float(np.clip(mk.predict(X_input.values)[0], 0.0, 0.25))
                pred_r = float(np.clip(mr.predict(X_input.values)[0], 1.0, 2.5))

                st.divider()
                st.subheader("2. 秒级反演结果与物理诊断")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("反演核壳比 R_sc", f"{pred_r:.3f}", delta="黄金窗口 [1.30, 1.80]" if 1.30 <= pred_r <= 1.80 else "窗口外")
                m2.metric("反演棕碳虚部 k_BrC_405", f"{pred_k:.4f}")
                m3.metric("派生吸收指数 AAE", f"{X_input['AAE'].iloc[0]:.2f}")
                m4.metric("派生反照率差 ΔSSA", f"{X_input['delta_SSA'].iloc[0]:+.3f}")

                # 化学类型快速判别
                if pred_k < 0.015:
                    chem_hint = "🟢 判定为 **透明包裹层主导**（如硫酸铵/无吸光有机物），吸收增强主要来自物理透镜效应。"
                elif pred_k < 0.065:
                    chem_hint = "🟡 判定为 **中等吸光棕碳 (BrC) 包裹**（如 4-硝基酚类发色团），405 nm 出现明显化学吸收叠加。"
                else:
                    chem_hint = "🔴 判定为 **强吸光棕碳 (BrC) 包裹**（如腐殖酸/高共轭发色团），短波吸收虚部显著升高。"
                st.info(chem_hint)

                if rh_pct > 70.0:
                    st.warning(f"当前 RH = {rh_pct:.1f}% > 70%，已触发高湿潜热特征 `rh_excess_70 = {rh_pct - 70.0:.1f}`，模型已自动补偿 PAS 水微界面蒸发负偏差。")

                with st.expander("查看自动构造的 14 维模型输入特征向量"):
                    st.dataframe(X_input.round(4), use_container_width=True)

    # ---------------------------------------------------------------------
    # TAB 2: 模型评估与 SHAP 可解释性图鉴
    # ---------------------------------------------------------------------
    with tab2:
        st.subheader("Week 2 全流程 300 dpi 科研级分析图鉴")
        gallery = [
            ("Day 1 · 特征相关性热力图", "day1_correlation_heatmap.png", "揭示 R_sc 与 SSA_662 的强线性相关，以及 k_BrC_405 的非线性耦合特性。"),
            ("Day 2 · Baseline 对比与物理特征工程增益", "day2_baseline_comparison.png", "定量对比 Ridge vs. RandomForest 以及加入 5 个物理衍生特征后的 RMSE 下降。"),
            ("Day 3 · XGBoost 5 折交叉验证回归散点图", "day3_xgboost_regression.png", "展示调优后 XGBoost 在测试集上的 R²、RMSE 与高湿样本分布。"),
            ("Day 4 · SHAP 全局蜂群图（打开黑盒）", "day4_shap_beeswarm_k_brc.png", "全局展示每个光学特征值的高低如何正向或负向推动 k_BrC_405 反演。"),
            ("Day 4 · SHAP 双特征交互依赖图", "day4_shap_dependence_k_brc.png", "揭示 AAE 与 SSA_405 之间的非线性光学耦合效应。"),
            ("Day 4 · 单样本 SHAP 瀑布拆解图", "day4_shap_waterfall_sample.png", "逐项拆解单颗强棕碳颗粒从全局基准值到最终预测值的每一步特征贡献。"),
            ("Day 5 · PAS 通道抗噪压力测试对比", "day5_robustness_comparison.png", "对比标准模型 vs. 抗噪数据增强模型在 0%–20% 额外噪声下的误差衰减曲线。"),
        ]

        found_any = False
        for title, img_path, caption in gallery:
            if os.path.isfile(img_path):
                found_any = True
                with st.expander(f"🖼️ {title}", expanded=("SHAP 全局" in title or "抗噪" in title)):
                    st.image(img_path, caption=caption, use_container_width=True)

        if not found_any:
            st.info("当前目录下未找到 Day 1–5 生成的 PNG 图片，请确保在 D:\\ml_lab 目录下启动本看板。")

    # ---------------------------------------------------------------------
    # TAB 3: SQL 在线探索器
    # ---------------------------------------------------------------------
    with tab3:
        st.subheader("本地 SQLite 数据库（aerosol_lab.db）在线查询")
        db_path = "aerosol_lab.db"
        if not os.path.isfile(db_path):
            st.warning("未找到 aerosol_lab.db，请先运行 day6_sql_mastery.py 生成本地数据库。")
        else:
            tpl_choice = st.selectbox("快速加载企业面试高频 SQL 模板：", list(SQL_TEMPLATES.keys()))
            sql_text = st.text_area("编辑或直接执行 SQL 查询（仅支持 SELECT 读查询）：", value=SQL_TEMPLATES[tpl_choice], height=180)

            if st.button("▶ 执行 SQL 查询", type="primary"):
                cleaned_sql = sql_text.strip().lower()
                if not (cleaned_sql.startswith("select") or cleaned_sql.startswith("with")):
                    st.error("安全限制：仅允许执行 SELECT 或 WITH (CTE) 查询语句。")
                else:
                    try:
                        with sqlite3.connect(db_path) as conn:
                            res_df = pd.read_sql_query(sql_text, conn)
                        st.success(f"查询成功，共返回 {len(res_df)} 条记录。")
                        st.dataframe(res_df, use_container_width=True)
                        csv_bytes = res_df.to_csv(index=False).encode("utf-8-sig")
                        st.download_button(
                            "📥 导出查询结果为 Excel CSV",
                            data=csv_bytes,
                            file_name="sql_query_result.csv",
                            mime="text/csv",
                        )
                    except Exception as e:
                        st.error(f"SQL 执行报错：{e}")


if __name__ == "__main__":
    main()
"""
数据分析与机器学习（XGBoost + SHAP） - Day 6 实战脚本
今日目标：零安装速通企业数据分析/算法岗面试覆盖率 90% 的 5 大核心 SQL 题型！

本脚本使用 Python 标准库内置的 sqlite3（无需安装 MySQL/PostgreSQL），自动完成：
  1. 建库建表：将 Day 1 清洗后的 clean_dataset.csv 导入本地数据库 aerosol_lab.db
     的主表 `aerosol_runs`，并新建一张配套维度表 `reagent_catalog`（化学试剂元数据表）。
  2. 实战跑通 5 类面试必考 SQL 查询（每题均打印完整 SQL 语句 + 表格化查询结果）：
     - 题型 1 [基础筛选与排序]：SELECT / WHERE / BETWEEN / ORDER BY / LIMIT
     - 题型 2 [分组聚合统计]  ：GROUP BY / AVG / COUNT / HAVING
     - 题型 3 [多表关联查询]  ：LEFT JOIN（把光学测量表与试剂化学属性表拼起来）
     - 题型 4 [分箱与公用表]  ：WITH (CTE) + CASE WHEN（按湿度分箱，用 SQL 揪出高湿 PAS 负偏差）
     - 题型 5 [窗口函数压轴]  ：ROW_NUMBER() / AVG() OVER (PARTITION BY ...)（分组取 Top 3）

运行方式（在 D:\\ml_lab 目录下执行）：
  python day6_sql_mastery.py
"""

import os
import sqlite3
import sys

try:
    import pandas as pd
except ImportError as e:
    print(f"[错误] 缺少 pandas 库：{e}")
    print("请先运行：pip install pandas")
    sys.exit(1)

# 让 Pandas 在终端打印表格时对齐更美观、不轻易折叠列
pd.set_option("display.max_columns", 15)
pd.set_option("display.width", 120)
pd.set_option("display.unicode.ambiguous_as_wide", True)
pd.set_option("display.unicode.east_asian_width", True)


# =========================================================================
# 模块 1：初始化本地 SQLite 数据库并写入两张业务表
# =========================================================================
def init_database(csv_path: str = "clean_dataset.csv", db_path: str = "aerosol_lab.db") -> sqlite3.Connection:
    """读取 clean_dataset.csv 并构建包含主事实表与试剂维度表的 SQLite 数据库"""
    if not os.path.isfile(csv_path):
        print(f"[错误] 找不到 {csv_path}，请先运行 day1_eda.py！")
        sys.exit(1)

    try:
        df_runs = pd.read_csv(csv_path, encoding="utf-8-sig")
    except Exception as e:
        print(f"[错误] 读取 {csv_path} 失败：{e}")
        sys.exit(1)

    # 构造一张“化学试剂属性维度表”（模拟企业里常见的商品表/物料表，用于练习 LEFT JOIN）
    reagent_meta = pd.DataFrame(
        [
            {
                "chem_system": "BC+硫酸铵(透明壳)",
                "shell_reagent": "Ammonium Sulfate (NH4)2SO4",
                "density_g_cm3": 1.77,
                "is_absorbing_brc": 0,
                "price_rmb_500g": 45.0,
            },
            {
                "chem_system": "BC+4-硝基酚(中棕碳)",
                "shell_reagent": "4-Nitrophenol (C6H5NO3)",
                "density_g_cm3": 1.48,
                "is_absorbing_brc": 1,
                "price_rmb_500g": 168.0,
            },
            {
                "chem_system": "BC+腐殖酸(强棕碳)",
                "shell_reagent": "Humic Acid Sodium Salt",
                "density_g_cm3": 1.55,
                "is_absorbing_brc": 1,
                "price_rmb_500g": 220.0,
            },
        ]
    )

    try:
        conn = sqlite3.connect(db_path)
        df_runs.to_sql("aerosol_runs", conn, if_exists="replace", index=False)
        reagent_meta.to_sql("reagent_catalog", conn, if_exists="replace", index=False)
    except sqlite3.Error as e:
        print(f"[错误] 创建 SQLite 数据库表失败：{e}")
        sys.exit(1)

    print(f"【STEP 1】本地 SQLite 数据库已就绪：{os.path.abspath(db_path)}")
    print(f"          - 事实表 `aerosol_runs`    : {len(df_runs)} 条实验观测记录")
    print(f"          - 维度表 `reagent_catalog` : {len(reagent_meta)} 种化学体系属性")
    return conn


# =========================================================================
# 模块 2：统一执行并打印 SQL 语句与结果表格
# =========================================================================
def run_sql_demo(conn: sqlite3.Connection, title: str, interview_tip: str, sql: str) -> pd.DataFrame:
    """执行单条 SQL 查询，打印考点说明、SQL 原文与查询结果"""
    print("\n" + "=" * 86)
    print(f"【{title}】")
    print(f"面试高频考点：{interview_tip}")
    print("-" * 86)
    print(sql.strip())
    print("-" * 86)
    try:
        res_df = pd.read_sql_query(sql, conn)
        print(res_df.to_string(index=False))
        return res_df
    except Exception as e:
        print(f"[SQL 执行失败] {e}")
        return pd.DataFrame()


# =========================================================================
# 模块 3：5 大企业面试必考 SQL 实战题
# =========================================================================
def main():
    print("=" * 86)
    print("Day 6：零安装 SQLite 实战 — 30 分钟速通企业面试 5 大核心 SQL 题型")
    print("=" * 86)

    conn = init_database("clean_dataset.csv", "aerosol_lab.db")

    # ---------------------------------------------------------------------
    # 题型 1：基础条件筛选、区间过滤与排序（WHERE + BETWEEN + ORDER BY + LIMIT）
    # ---------------------------------------------------------------------
    sql_1 = """
    SELECT
        sample_id,
        chem_system,
        R_sc,
        k_BrC_405,
        AAE,
        RH_pct
    FROM aerosol_runs
    WHERE R_sc BETWEEN 1.30 AND 1.80
      AND RH_pct < 40.0
      AND k_BrC_405 >= 0.08
    ORDER BY AAE DESC
    LIMIT 5;
    """
    run_sql_demo(
        conn,
        "题型 1：条件筛选与排序 (WHERE / BETWEEN / ORDER BY / LIMIT)",
        "筛出落在黄金核壳窗口 [1.30, 1.80]、干燥工况 (RH<40%) 且强棕碳样本中 AAE 最高的 Top 5",
        sql_1,
    )

    # ---------------------------------------------------------------------
    # 题型 2：分组聚合统计与组后过滤（GROUP BY + 聚合函数 + HAVING）
    # ---------------------------------------------------------------------
    sql_2 = """
    SELECT
        chem_system,
        COUNT(*)                         AS sample_cnt,
        ROUND(AVG(k_BrC_405), 4)         AS avg_k_brc,
        ROUND(AVG(SSA_405), 4)           AS avg_ssa_405,
        ROUND(AVG(AAE), 3)               AS avg_aae,
        ROUND(MAX(b_abs_405), 2)         AS max_b_abs_405
    FROM aerosol_runs
    GROUP BY chem_system
    HAVING COUNT(*) >= 100
    ORDER BY avg_k_brc DESC;
    """
    run_sql_demo(
        conn,
        "题型 2：分组聚合统计 (GROUP BY + AVG/COUNT/MAX + HAVING)",
        "区分 WHERE（分组前过滤行）与 HAVING（分组后过滤汇总结果），对比各化学体系光学均值",
        sql_2,
    )

    # ---------------------------------------------------------------------
    # 题型 3：多表关联查询（LEFT JOIN）
    # ---------------------------------------------------------------------
    sql_3 = """
    SELECT
        r.chem_system,
        c.shell_reagent,
        c.density_g_cm3,
        c.is_absorbing_brc,
        COUNT(r.sample_id)               AS n_runs,
        ROUND(AVG(r.AAE), 3)             AS avg_aae,
        ROUND(AVG(r.SSA_662 - r.SSA_405), 4) AS avg_delta_ssa
    FROM aerosol_runs AS r
    LEFT JOIN reagent_catalog AS c
        ON r.chem_system = c.chem_system
    GROUP BY r.chem_system, c.shell_reagent, c.density_g_cm3, c.is_absorbing_brc
    ORDER BY avg_delta_ssa DESC;
    """
    run_sql_demo(
        conn,
        "题型 3：多表关联查询 (LEFT JOIN)",
        "将实验观测事实表与化学试剂维度表按 chem_system 拼接，同步核算 ΔSSA 物理指标",
        sql_3,
    )

    # ---------------------------------------------------------------------
    # 题型 4：CTE 公用表表达式 + CASE WHEN 条件分箱（业务分析最常用！）
    # ---------------------------------------------------------------------
    sql_4 = """
    WITH rh_bucketed AS (
        SELECT
            sample_id,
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
        COUNT(*)                         AS sample_cnt,
        ROUND(AVG(b_abs_405), 2)         AS avg_b_abs_405,
        ROUND(AVG(b_ext_405), 2)         AS avg_b_ext_405,
        ROUND(AVG(SSA_405), 4)           AS avg_ssa_405
    FROM rh_bucketed
    GROUP BY rh_regime
    ORDER BY rh_regime ASC;
    """
    run_sql_demo(
        conn,
        "题型 4：公用表表达式 (WITH CTE) + 条件分箱 (CASE WHEN)",
        "大厂数据分析必考套路：用 CASE WHEN 划分湿度区间，直接从 SQL 看出高湿区 PAS 吸收下降",
        sql_4,
    )

    # ---------------------------------------------------------------------
    # 题型 5：窗口函数压轴题（ROW_NUMBER / AVG OVER PARTITION BY）
    # ---------------------------------------------------------------------
    sql_5 = """
    WITH ranked_samples AS (
        SELECT
            chem_system,
            sample_id,
            R_sc,
            k_BrC_405,
            AAE,
            ROUND(AVG(k_BrC_405) OVER (PARTITION BY chem_system), 4) AS group_avg_k,
            ROW_NUMBER() OVER (
                PARTITION BY chem_system
                ORDER BY k_BrC_405 DESC, AAE DESC
            ) AS rk_in_group
        FROM aerosol_runs
    )
    SELECT
        chem_system,
        rk_in_group                      AS 组内排名,
        sample_id,
        R_sc,
        k_BrC_405,
        group_avg_k                      AS 组内均值k,
        ROUND(k_BrC_405 - group_avg_k, 4) AS 高于均值幅度
    FROM ranked_samples
    WHERE rk_in_group <= 3
    ORDER BY chem_system, rk_in_group;
    """
    run_sql_demo(
        conn,
        "题型 5：窗口函数压轴题 (ROW_NUMBER / AVG OVER PARTITION BY)",
        "面试区分初级与中高级分析师的分水岭：不折叠原表行数，分组取出每种化学体系吸光最强 Top 3",
        sql_5,
    )

    conn.close()

    print("\n" + "=" * 86)
    print("Day 6 全部完成！你刚刚已经亲手跑通了大厂 SQL 笔试 90% 的高频题型。")
    print("最后一步 Day 7：把这周的 XGBoost + SHAP + 抗噪测试成果打包成在线作品 & GitHub 仓库！")
    print("=" * 86)


if __name__ == "__main__":
    main()
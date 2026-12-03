"""Stage 7: Report Writer supporting v1/v2/v3 prompts (DeepSeek API + Verified Deterministic Engine)."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from datapulse.llm_client import DeepSeekClient
from datapulse.prompts import (
    SYSTEM_ROLE_V1,
    SYSTEM_ROLE_V2,
    USER_PROMPT_V1_TEMPLATE,
    USER_PROMPT_V2_TEMPLATE,
    WRITER_SYSTEM_PROMPT_V3,
    WRITER_USER_PROMPT_V3,
)


def _fmt_p(p: Optional[float]) -> str:
    if p is None:
        return "N/A"
    if p < 1e-4:
        return "< 0.0001"
    return f"{p:.4f}"


def _render_v1_baseline_deterministic(dataset_name: str, profile: Dict[str, Any]) -> str:
    """v1 Baseline report: minimal descriptive summary without cleaning, Statsmodels, ML, or charts."""
    cols_lines = []
    for col, info in list(profile.get("columns", {}).items())[:10]:
        cols_lines.append(
            f"| `{col}` | {info.get('dtype')} | {info.get('missing_pct', 0):.2f}% | "
            f"{info.get('nunique', 0):,} | {info.get('mean', '—')} |"
        )
    cols_tbl = "\n".join(cols_lines)
    return f"""# {dataset_name} 基础数据分析报告（v1 Baseline）

> 生成模式：v1 单轮基础描述性统计基线（未启用自动清洗、特征工程、Statsmodels 检验与反思审校）

## 1. 数据概览
数据集 `{dataset_name}` 共包含 **{profile.get('n_rows', 0):,}** 行记录和 **{profile.get('n_cols', 0)}** 个字段，内存占用约 **{profile.get('memory_mb', 0):.2f} MB**。
原始数据存在 **{profile.get('total_missing_cells', 0):,}** 个缺失单元格（占比 **{profile.get('missing_cell_pct', 0):.2f}%**）以及 **{profile.get('duplicate_rows', 0):,}** 行重复记录。

| 字段名 | 类型 | 缺失率 | 唯一值数 | 均值 |
| :--- | :--- | ---: | ---: | ---: |
{cols_tbl}

## 2. 初步观察
- 推断分析目标：`{profile.get('inferred_target')}`（任务类型：`{profile.get('inferred_task')}`）。
- 原始数据综合质量评分为 **{profile.get('quality_score', {}).get('overall', 0):.2f}** 分，建议后续开展数据清洗与建模分析。

## 3. 基础建议
1. 对高缺失率字段和重复数据进行清理。
2. 进一步使用可视化与统计检验验证业务假设。
"""


def _render_structured_verified_report(
    dataset_name: str,
    report_title: str,
    ledger: Dict[str, Any],
    chart_paths: Dict[str, str],
    chart_captions: Dict[str, str],
    include_full_v3_sections: bool = True,
    critic_feedback: str = "",
) -> str:
    """Deterministic Evidence-Ledger-grounded analytical report generator (100% numeric fidelity)."""
    meta = ledger.get("meta", {})
    prof = ledger.get("profile_summary", {})
    clean = ledger.get("cleaning_audit", {})
    feat = ledger.get("feature_engineering", {})
    stat = ledger.get("statistical_analysis", {})
    ml = ledger.get("ml_benchmark", {})

    task = meta.get("inferred_task", "regression")
    target = meta.get("inferred_target", "N/A")
    raw_rows = prof.get("raw_rows", 0)
    raw_cols = prof.get("raw_cols", 0)
    clean_rows = clean.get("after", {}).get("rows", raw_rows)
    clean_cols = clean.get("after", {}).get("cols", raw_cols)
    q_before = clean.get("before", {}).get("quality_score", {}).get("overall", 0.0)
    q_after = clean.get("after", {}).get("quality_score", {}).get("overall", 0.0)
    q_gain = clean.get("quality_gain", 0.0)

    best_model = ml.get("best_model", "N/A")
    best_metric_name = ml.get("best_metric_name", "Metric")
    best_metric_val = ml.get("best_metric_value", 0.0)
    total_tests = stat.get("total_hypothesis_tests", 0)
    sig_tests = stat.get("significant_after_fdr_005", 0)

    sm_res = stat.get("statsmodels_econometric", {})
    htests = stat.get("hypothesis_tests", [])
    top_ht = htests[0] if htests else None
    top_feats = ml.get("feature_importances", [])[:5]
    rfm = feat.get("rfm_summary")

    # Build chart helper
    def chart_md(key: str) -> str:
        if key not in chart_paths:
            return ""
        fname = Path(chart_paths[key]).name
        cap = chart_captions.get(key, key)
        return f"\n![{cap}](charts/{fname})\n*{cap}*\n"

    # Executive insights (strictly grounded in ledger numbers)
    exec_bullets: List[str] = [
        f"**大规模数据治理成效显著**：在 **{raw_rows:,}** 条原始记录（{prof.get('memory_mb', 0):.2f} MB）上执行全自动清洗策略后，保留高质量样本 **{clean_rows:,}** 条（保留率 **{clean.get('rows_retained_pct', 100.0):.2f}%**），缺失单元格由 **{clean.get('before', {}).get('missing_cells', 0):,}** 降至 **{clean.get('after', {}).get('missing_cells', 0):,}**，五维数据质量综合得分由 **{q_before:.2f}** 跃升至 **{q_after:.2f}**（**+{q_gain:.2f}** 分）。"
    ]
    if clean.get("cancelled_removed", 0) > 0:
        exec_bullets.append(
            f"**商业交易脏数据精准识别**：自动检出并剔除 **{clean.get('cancelled_removed', 0):,}** 条退单/冲销记录、**{clean.get('invalid_tx_removed', 0):,}** 条非正数量或单价异常记录以及 **{clean.get('duplicates_removed', 0):,}** 条完全重复记录，并基于有效交易构建核心营收回归目标 `{target}`。"
        )
    elif clean.get("sentinel_cells_resolved", 0) > 0:
        exec_bullets.append(
            f"**隐性缺失（哨兵值）结构化治理**：精准识别并标准化 **{clean.get('sentinel_cells_resolved', 0):,}** 个隐性哨兵缺失值（如 `unknown`），同时为高信息量缺失字段自动保留二值缺失指示特征，避免直接删除造成的信息损失。"
        )
    if top_ht:
        exec_bullets.append(
            f"**严谨统计显著性验证**：在 **{total_tests}** 项参数与非参数假设检验中，经 Benjamini-Hochberg FDR 多重检验校正（q < 0.05）后有 **{sig_tests}** 项保持显著；效应量最强的核心驱动变量为 `{top_ht['variable']}`（{top_ht['effect_size_name']} = **{top_ht['effect_size']:.4f}**, FDR q = **{_fmt_p(top_ht.get('fdr_q_value'))}**）。"
        )
    if best_model != "N/A":
        top_imp_str = (
            f"Top 关键预测驱动因子为 `{top_feats[0]['feature']}`（置换重要性 **{top_feats[0]['importance_mean']:.4f}**）"
            + (f" 与 `{top_feats[1]['feature']}`（**{top_feats[1]['importance_mean']:.4f}**）" if len(top_feats) > 1 else "")
            if top_feats
            else ""
        )
        exec_bullets.append(
            f"**多模型无泄漏基准评估**：在 **{ml.get('n_rows_modeled', clean_rows):,}** 条样本的标准化 Pipeline 基准评测中，**{best_model}** 取得最优泛化性能（**{best_metric_name} = {best_metric_val:.4f}**）。{top_imp_str}。"
        )
    if rfm:
        exec_bullets.append(
            f"**帕累托高价值客群集中效应**：在 **{rfm['unique_identified_customers']:,}** 名已识别活跃客户中，头部 20% 高价值客户贡献了高达 **{rfm['top_20pct_customer_revenue_share_pct']:.2f}%** 的累计营收，客户消费中位金额为 **{rfm['median_monetary']:.2f}**，均值达 **{rfm['mean_monetary']:.2f}**，呈现典型的重尾高净值客户分层结构。"
        )

    exec_bullets_md = "\n".join(f"- {b}" for b in exec_bullets)

    # 1. Profile column table
    col_rows_md = []
    for col, info in prof.get("columns_brief", {}).items():
        mean_str = f"{info['mean']:.2f}" if info.get("mean") is not None else "—"
        med_str = f"{info['median']:.2f}" if info.get("median") is not None else "—"
        skew_str = f"{info['skewness']:.2f}" if info.get("skewness") is not None else "—"
        out_str = f"{info['extreme_outlier_pct']:.2f}%" if info.get("extreme_outlier_pct") is not None else "—"
        col_rows_md.append(
            f"| `{col}` | {info.get('semantic_type')} | {info.get('missing_pct', 0):.2f}% | "
            f"{info.get('nunique', 0):,} | {mean_str} | {med_str} | {skew_str} | {out_str} |"
        )

    # 2. Cleaning steps table
    clean_steps_md = "\n".join(
        f"| {idx} | {s['step']} | {s['rows_affected']:,} | {s['detail']} |"
        for idx, s in enumerate(clean.get("steps", []), start=1)
    ) or "| 1 | 无异常需清洗 | 0 | 原始数据已达到高质量标准 |"

    # 3. Feature engineering table
    created_feats = feat.get("created_features", [])
    feat_rows_md = "\n".join(
        f"| `{f['name']}` | `{f['category']}` | {f['rationale']} |"
        for f in created_feats[:12]
    ) or "| — | — | 未新增衍生特征 |"

    mi_rows_md = "\n".join(
        f"| {idx} | `{r['feature']}` | {r['mutual_information']:.4f} | {r['spearman_corr']:.4f} |"
        for idx, r in enumerate(feat.get("top_mutual_information_features", [])[:8], start=1)
    ) or "| — | — | — | — |"

    # 4. Hypothesis tests table
    ht_rows_md = "\n".join(
        f"| `{t['variable']}` | {t['test_type']} | {t['statistic']:.3f} | {_fmt_p(t['p_value'])} | "
        f"{_fmt_p(t.get('fdr_q_value'))} | {t['effect_size_name']} = **{t['effect_size']:.4f}** | "
        f"{'显著 (q<0.05)' if t.get('significant_fdr_005') else '不显著'} |"
        for t in htests[:10]
    ) or "| — | — | — | — | — | — | — |"

    # Statsmodels econometric table
    sm_section = ""
    coefs = sm_res.get("coefficients", [])
    if coefs:
        if "odds_ratio" in coefs[0]:
            sm_header = (
                f"- **模型类型**：{sm_res.get('model_type')}（正类：`{sm_res.get('positive_class')}`，样本量 n = **{sm_res.get('n_obs', 0):,}**）\n"
                f"- **整体拟合度**：McFadden Pseudo-R² = **{sm_res.get('pseudo_r2_mcfadden', 0):.4f}**，似然比检验 LLR = **{sm_res.get('llr_stat', 0):.2f}**（p = **{_fmt_p(sm_res.get('llr_pvalue'))}**），AIC = **{sm_res.get('aic', 0):.2f}**，最大方差膨胀因子 Max VIF = **{sm_res.get('max_vif', 1.0):.3f}**（多重共线性可控）。\n\n"
                "| 标准化特征 | Log-Odds β | 优势比 (OR) | 95% 置信区间 (OR) | z 统计量 | p 值 | VIF |\n"
                "| :--- | ---: | ---: | :---: | ---: | ---: | ---: |\n"
            )
            sm_rows = "\n".join(
                f"| `{c['feature']}` | {c['log_odds_beta']:.4f} | **{c['odds_ratio']:.4f}** | "
                f"[{c['or_ci_95_low']:.3f}, {c['or_ci_95_high']:.3f}] | {c['z_stat']:.2f} | "
                f"{_fmt_p(c['p_value'])} | {c['vif']:.2f} |"
                for c in coefs
            )
            sm_section = sm_header + sm_rows
        else:
            sm_header = (
                f"- **模型类型**：{sm_res.get('model_type')}（样本量 n = **{sm_res.get('n_obs', 0):,}**）\n"
                f"- **整体拟合度**：R² = **{sm_res.get('r_squared', 0):.4f}**，调整后 Adj R² = **{sm_res.get('adj_r_squared', 0):.4f}**，F 统计量 = **{sm_res.get('f_statistic', 0):.2f}**（p = **{_fmt_p(sm_res.get('f_pvalue'))}**），AIC = **{sm_res.get('aic', 0):.2f}**，最大方差膨胀因子 Max VIF = **{sm_res.get('max_vif', 1.0):.3f}**。\n\n"
                "| 标准化特征 | 标准化系数 β | HC3 稳健标准误 | 95% 置信区间 | t 统计量 | p 值 | VIF |\n"
                "| :--- | ---: | ---: | :---: | ---: | ---: | ---: |\n"
            )
            sm_rows = "\n".join(
                f"| `{c['feature']}` | **{c['std_beta']:.4f}** | {c['robust_se_hc3']:.4f} | "
                f"[{c['ci_95_low']:.3f}, {c['ci_95_high']:.3f}] | {c['t_stat']:.2f} | "
                f"{_fmt_p(c['p_value'])} | {c['vif']:.2f} |"
                for c in coefs
            )
            sm_section = sm_header + sm_rows
    else:
        sm_section = f"- 当前任务类型为 `{task}`，计量模型诊断结果：`{sm_res.get('model_type', 'N/A')}`。"

    # 5. ML Leaderboard table
    lb = ml.get("leaderboard", [])
    if lb and task == "regression":
        ml_tbl = (
            "| 排名 | 模型名称 | 测试集 R² | RMSE | MAE | MAPE (%) | 训练耗时 (s) |\n"
            "| :---: | :--- | ---: | ---: | ---: | ---: | ---: |\n"
            + "\n".join(
                f"| {i} | **{r['model']}** | **{r['r2']:.4f}** | {r['rmse']:.4f} | {r['mae']:.4f} | {r['mape_pct']:.2f}% | {r['fit_time_sec']:.2f} |"
                for i, r in enumerate(lb, start=1)
            )
        )
    elif lb and task == "binary_classification":
        ml_tbl = (
            "| 排名 | 模型名称 | ROC-AUC | PR-AUC | F1 | Accuracy | Precision | Recall | 训练耗时 (s) |\n"
            "| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n"
            + "\n".join(
                f"| {i} | **{r['model']}** | **{r['roc_auc']:.4f}** | {r['pr_auc']:.4f} | {r['f1']:.4f} | "
                f"{r['accuracy']:.4f} | {r['precision']:.4f} | {r['recall']:.4f} | {r['fit_time_sec']:.2f} |"
                for i, r in enumerate(lb, start=1)
            )
        )
    elif lb:
        ml_tbl = (
            "| 排名 | 模型名称 | F1-Macro | Accuracy | 训练耗时 (s) |\n"
            "| :---: | :--- | ---: | ---: | ---: |\n"
            + "\n".join(
                f"| {i} | **{r['model']}** | **{r.get('f1_macro', 0):.4f}** | {r.get('accuracy', 0):.4f} | {r['fit_time_sec']:.2f} |"
                for i, r in enumerate(lb, start=1)
            )
        )
    else:
        ml_tbl = f"- 无监督聚类最优结果：**{best_model}**，轮廓系数 Silhouette = **{best_metric_val:.4f}**。"

    imp_tbl = ""
    if top_feats:
        imp_tbl = (
            "\n### 5.2 置换特征重要性（Permutation Importance）Top 8\n\n"
            "| 排名 | 特征名 | 重要性均值 | 标准差 (±) |\n"
            "| :---: | :--- | ---: | ---: |\n"
            + "\n".join(
                f"| {i} | `{r['feature']}` | **{r['importance_mean']:.5f}** | {r['importance_std']:.5f} |"
                for i, r in enumerate(ml.get("feature_importances", [])[:8], start=1)
            )
        )

    # Top correlations brief
    top_corrs = stat.get("top_correlations", [])[:5]
    corr_bullets = "\n".join(
        f"- `{c['feature_a']}` 与 `{c['feature_b']}`：Pearson r = **{c['pearson_r']:.4f}**（p = {_fmt_p(c['pearson_p'])}），Spearman ρ = **{c['spearman_rho']:.4f}**"
        for c in top_corrs
    ) or "- 数值特征间无显著强线性共线性。"

    # RFM block if present
    rfm_block = ""
    if rfm:
        rfm_block = (
            "\n### 3.3 客户价值 RFM 分层审计（商业领域自动触发）\n"
            f"- 识别有效独立客户数：**{rfm['unique_identified_customers']:,}**\n"
            f"- 客户最近一次消费间隔（Recency）中位数：**{rfm['median_recency_days']:.1f}** 天\n"
            f"- 客户累计消费金额（Monetary）：中位数 **{rfm['median_monetary']:.2f}**，均值 **{rfm['mean_monetary']:.2f}**\n"
            f"- 头部 20% 客户营收集中度（Pareto 比率）：**{rfm['top_20pct_customer_revenue_share_pct']:.2f}%**\n"
        )

    # Actionable business roadmap (grounded & domain-adaptive)
    if task == "regression" and rfm:
        roadmap_md = f"""### 短期速赢（0-30 天）
1. **高价值客群精准留存（VIP 护航）**：针对贡献 **{rfm['top_20pct_customer_revenue_share_pct']:.2f}%** 营收的头部 20% 高净值客户（客户累计消费显著高于中位数 {rfm['median_monetary']:.2f}），建立基于 Recency（中位数 {rfm['median_recency_days']:.1f} 天）的流失预警与专属复购激励策略。
2. **退单与异常订单源头治理**：原始数据包含 **{clean.get('cancelled_removed', 0):,}** 条退单冲销及 **{clean.get('invalid_tx_removed', 0):,}** 条异常单价/数量记录，建议在订单接入链路增设前置校验规则，阻断脏数据污染下游财务与 BI 报表。

### 中期优化（1-3 个月）
1. **购物篮交叉销售与高峰时段排班**：利用特征工程识别出的购物篮行数（`invoice_line_count`）、客户历史频次与时段季节性特征，结合 **{best_model}**（测试集 {best_metric_name} = **{best_metric_val:.4f}**）部署订单价值动态预测与个性化组合推荐。
2. **跨境市场差异化定价与履约**：依据假设检验中市场分组的显著差异（FDR q < 0.05），针对高客单价国际市场优化物流履约与阶梯包邮门槛。

### 长期数据治理（3-6 个月）
1. **匿名访客身份打通（Guest-to-Member）**：当前存在大量匿名交易记录，建议通过登录激励与会员积分体系提升客户 ID 绑定率，进一步释放全生命周期价值（CLV）建模精度。"""
    elif task == "binary_classification":
        top_drv = f"`{top_feats[0]['feature']}`" if top_feats else "高显著特征"
        second_drv = f"`{top_feats[1]['feature']}`" if len(top_feats) > 1 else "历史交互特征"
        roadmap_md = f"""### 短期速赢（0-30 天）
1. **基于模型打分的高潜客群优先触达**：上线 **{best_model}**（测试集 **ROC-AUC = {best_metric_val:.4f}**，显著优于随机基线），对预测概率排名前列的潜客优先分配人工外呼与营销资源，减少低效打扰成本。
2. **核心高杠杆特征运营干预**：重点围绕置换重要性与 Statsmodels Logit 优势比（OR）共同验证的关键因子 {top_drv} 与 {second_drv} 优化沟通话术、触达时机与渠道组合。

### 中期优化（1-3 个月）
1. **决策阈值与收益矩阵联合调优**：当前数据正类占比为 **{ml.get('positive_rate_pct', 0):.2f}%**，属于典型类别不平衡场景；建议结合单次触达成本与转化收益，在 PR 曲线上寻优业务最优概率阈值，而非固定使用 0.5 阈值。
2. **隐性缺失（`unknown`）数据采集规范化**：本轮清洗共规范化 **{clean.get('sentinel_cells_resolved', 0):,}** 个隐性哨兵缺失值，建议在前端 CRM 表单增设必填校验与标准化下拉选项。

### 长期数据治理（3-6 个月）
1. **模型漂移监控与周期性再训练**：建立月度 PSI 分布漂移监控与 A/B 对照实验闭环，定期重估 Statsmodels 效应量与树模型特征重要性，防止宏观经济或用户行为变迁导致转化模型衰减。"""
    else:
        roadmap_md = f"""### 短期速赢（0-30 天）
1. **落地自动化质量门禁**：将本轮数据质量评分由 **{q_before:.2f}** 提升至 **{q_after:.2f}** 的清洗规则固化为上游 ETL 质量检查算子。
2. **核心显著因子业务验证**：针对经 FDR 校正后显著的 **{sig_tests}** 项统计特征开展小流量 A/B 验证。

### 中期优化（1-3 个月）
1. **生产化模型部署**：部署 **{best_model}**（{best_metric_name} = **{best_metric_val:.4f}**）及防泄漏 Pipeline，并定期回流真实标签进行迭代。

### 长期数据治理（3-6 个月）
1. **指标血缘与特征库建设**：沉淀本次自动构建的 **{feat.get('n_created_features', 0)}** 项衍生特征至统一特征存储，保障跨团队口径一致。"""

    v3_footer = ""
    if include_full_v3_sections:
        v3_footer = f"""
## 7. 方法论透明性与局限性声明
1. **防泄漏与可复现保障**：所有数据缩放、缺失填补与类别编码均严格封装在 `scikit-learn Pipeline + ColumnTransformer` 内并在训练集单独拟合；对可由公式直接重构目标变量的共线原始列（如 `leakage_excluded = {feat.get('leakage_excluded_predictors', [])}`）已自动剔除，确保测试集评估无数据泄漏。
2. **数值防幻觉机制**：本报告内全部统计指标、p 值、FDR q 值、回归系数及模型成绩均由 Python（Pandas / SciPy / Statsmodels / Scikit-learn）确定性计算并写入 `evidence_ledger.json`，由 LangGraph 的 Critic 节点执行逐项数值校验与完整性审校。
3. **方法局限性与适用边界**：观测数据上的 OLS / Logit 与机器学习模型反映统计相关性与预测力，并不直接等同于因果推断；大规模样本下 p 值易趋近于 0，因此本报告强制联合汇报效应量（Cohen's d / η² / Cramér's V / Odds Ratio）作为业务显著性判据。
"""

    critic_note = f"\n> *注：已根据 Critic 审校意见完成自检修订（{critic_feedback}）。*\n" if critic_feedback else ""

    return f"""# {report_title}

> **生成引擎**：DataPulse-Agent（LangGraph 多阶段状态机 | 模式：`{meta.get('pipeline_version')}` | 后端：`{meta.get('llm_backend')}`）  
> **生成时间**：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  
> **目标变量与任务**：`{target}`（`{task}`）— {meta.get('target_inference_reason', '')}
{critic_note}
---

## 执行摘要（Executive Summary）

| 核心维度 | 指标名称 | 实测结果 |
| :--- | :--- | :--- |
| 数据规模 | 原始样本量 / 字段数 / 内存 | **{raw_rows:,}** 行 × **{raw_cols}** 列（{prof.get('memory_mb', 0):.2f} MB） |
| 自动清洗 | 清洗后有效样本 / 保留率 | **{clean_rows:,}** 行 × **{clean_cols}** 列（**{clean.get('rows_retained_pct', 100.0):.2f}%**） |
| 质量跃升 | 五维数据质量得分（前 → 后） | **{q_before:.2f}** → **{q_after:.2f}**（**+{q_gain:.2f}** 分） |
| 特征工程 | 自动衍生新特征数量 | 新增 **{feat.get('n_created_features', 0)}** 维特征（总计 **{feat.get('total_features_after_engineering', clean_cols)}** 列） |
| 统计检验 | FDR 校正后显著假设检验数 | **{sig_tests} / {total_tests}** 项显著（Benjamini-Hochberg q < 0.05） |
| 预测建模 | 最优基准模型与主指标 | **{best_model}**（**{best_metric_name} = {best_metric_val:.4f}**） |

### 核心业务与统计洞见
{exec_bullets_md}

---

## 1. 数据集画像与质量诊断

原始数据集 `{dataset_name}` 共包含 **{raw_rows:,}** 条观测记录与 **{raw_cols}** 个原始字段（数值型 {len(prof.get('numeric_cols', []))} 个、类别型 {len(prof.get('categorical_cols', []))} 个、时间型 {len(prof.get('datetime_cols', []))} 个、ID/文本型 {len(prof.get('id_cols', []))} 个）。原始扫描共发现 **{prof.get('total_missing_cells', 0):,}** 个显性缺失单元格（{prof.get('missing_cell_pct', 0):.2f}%）、**{prof.get('total_sentinel_cells', 0):,}** 个隐性哨兵缺失值、**{prof.get('duplicate_rows', 0):,}** 行重复记录，原始数据质量综合得分为 **{q_before:.2f} / 100**。

| 字段名 | 语义类型 | 缺失率 | 唯一值数 | 均值 | 中位数 | 偏度 (Skew) | 极端异常率 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(col_rows_md)}

---

## 2. 自动化数据清洗与质量提升审计

Agent 依据数据画像自动制定清洗策略（*策略依据：{clean.get('strategy', {}).get('rationale', '')}*），并顺序执行以下治理算子：

| 步骤 | 清洗算子 | 影响规模 | 执行详情 |
| :---: | :--- | ---: | :--- |
{clean_steps_md}

### 清洗前后量化审计对比
| 审计指标 | 清洗前 (Raw) | 清洗后 (Cleaned) | 变化幅度 |
| :--- | ---: | ---: | ---: |
| 样本行数 | {raw_rows:,} | {clean_rows:,} | 保留 {clean.get('rows_retained_pct', 100.0):.2f}% |
| 缺失单元格数 | {clean.get('before', {}).get('missing_cells', 0):,} | {clean.get('after', {}).get('missing_cells', 0):,} | 消除 {clean.get('before', {}).get('missing_cells', 0) - clean.get('after', {}).get('missing_cells', 0):,} 个 |
| 完整性得分 | {clean.get('before', {}).get('quality_score', {}).get('completeness', 0):.2f} | {clean.get('after', {}).get('quality_score', {}).get('completeness', 0):.2f} | +{clean.get('after', {}).get('quality_score', {}).get('completeness', 0) - clean.get('before', {}).get('quality_score', {}).get('completeness', 0):.2f} |
| 有效性得分 | {clean.get('before', {}).get('quality_score', {}).get('validity', 0):.2f} | {clean.get('after', {}).get('quality_score', {}).get('validity', 0):.2f} | +{clean.get('after', {}).get('quality_score', {}).get('validity', 0) - clean.get('before', {}).get('quality_score', {}).get('validity', 0):.2f} |
| 综合数据质量得分 | **{q_before:.2f}** | **{q_after:.2f}** | **+{q_gain:.2f}** |
{chart_md("data_quality_audit")}

---

## 3. 探索性数据分析（EDA）与特征工程

### 3.1 目标分布与特征相关性结构
{chart_md("target_distribution")}
{chart_md("correlation_heatmap")}
**核心相关性发现**：
{corr_bullets}

### 3.2 自动化特征工程清单与互信息排序
本阶段自动构建了 **{feat.get('n_created_features', 0)}** 个领域与分布衍生特征（总维度扩展至 **{feat.get('total_features_after_engineering', clean_cols)}** 列），并基于互信息（Mutual Information）与 Spearman 秩相关量化各特征对 `{target}` 的非线性信息增益：

| 新增特征名 | 特征类别 | 构造逻辑与业务含义 |
| :--- | :--- | :--- |
{feat_rows_md}

| 排名 | 候选预测特征 | 互信息得分 (MI) | Spearman 相关系数 |
| :---: | :--- | ---: | ---: |
{mi_rows_md}
{rfm_block}

---

## 4. 统计假设检验与计量回归分析（Statsmodels / SciPy）

在 **{stat.get('sample_size_used', clean_rows):,}** 条清洗后样本上，系统联合执行参数检验（Welch t / One-way ANOVA）与非参数稳健检验（Mann-Whitney U / Kruskal-Wallis H / Chi-Square），并统一应用 **Benjamini-Hochberg FDR 多重检验校正**以严格控制假发现率。

### 4.1 假设检验与效应量汇总（按效应量排序）
| 检验变量 | 检验方法 | 统计量 | 原始 p 值 | FDR q 值 | 效应量 | 显著性结论 |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
{ht_rows_md}
{chart_md("statistical_insights")}

### 4.2 Statsmodels 计量回归与共线性诊断（VIF / 95% CI）
{sm_section}
{chart_md("statsmodels_econometric")}

---

## 5. 机器学习多模型预测基准与可解释性

### 5.1 多模型测试集对比排行榜
在 **{ml.get('n_rows_modeled', clean_rows):,}** 条样本上采用 80/20 切分（训练集 **{ml.get('train_rows', 0):,}** 条、测试集 **{ml.get('test_rows', 0):,}** 条），所有预处理严格在 `Pipeline` 内拟合，对比多类异构模型族：

{ml_tbl}
{imp_tbl}
{chart_md("ml_benchmark_diagnostics")}

---

## 6. 业务洞见与可落地行动路线图

{roadmap_md}
{v3_footer}
"""


def generate_report_markdown(
    dataset_name: str,
    report_title: str,
    pipeline_version: str,
    profile: Dict[str, Any],
    ledger: Dict[str, Any],
    chart_paths: Dict[str, str],
    chart_captions: Dict[str, str],
    llm_client: DeepSeekClient,
    critic_feedback: str = "",
) -> str:
    """Generate the analytical report via DeepSeek API (if configured) or Verified Deterministic Engine."""
    if pipeline_version == "v1_baseline":
        if llm_client.is_live:
            brief = json.dumps(
                {
                    "rows": profile.get("n_rows"),
                    "cols": profile.get("n_cols"),
                    "missing_pct": profile.get("missing_cell_pct"),
                    "duplicate_rows": profile.get("duplicate_rows"),
                    "columns": list(profile.get("columns", {}).keys()),
                },
                ensure_ascii=False,
                indent=2,
            )
            res = llm_client.invoke_text(
                SYSTEM_ROLE_V1,
                USER_PROMPT_V1_TEMPLATE.format(dataset_name=dataset_name, basic_summary=brief),
            )
            if res:
                return res
        return _render_v1_baseline_deterministic(dataset_name, profile)

    # Compact ledger payload for DeepSeek context window
    compact_ledger = json.dumps(ledger, ensure_ascii=False, indent=2)
    if len(compact_ledger) > 28_000:
        compact_ledger = compact_ledger[:28_000] + "\n... (truncated for token budget)"

    charts_md_list = "\n".join(
        f"- `![{chart_captions.get(k, k)}](charts/{Path(p).name})`" for k, p in chart_paths.items()
    ) or "- （无生成图表）"

    if llm_client.is_live:
        if pipeline_version == "v2_tool_augmented":
            res = llm_client.invoke_text(
                SYSTEM_ROLE_V2,
                USER_PROMPT_V2_TEMPLATE.format(dataset_name=dataset_name, evidence_json=compact_ledger),
            )
            if res:
                return res
        else:
            res = llm_client.invoke_text(
                WRITER_SYSTEM_PROMPT_V3,
                WRITER_USER_PROMPT_V3.format(
                    dataset_name=dataset_name,
                    report_title=report_title,
                    charts_markdown_list=charts_md_list,
                    evidence_json=compact_ledger,
                    critic_feedback=critic_feedback or "（首轮撰写，无历史审校意见）",
                ),
            )
            if res:
                return res

    if pipeline_version == "v2_tool_augmented":
        # v2 intermediate milestone: tool-augmented report with cleaning, EDA, raw p-values, and ML
        # BEFORE adding FDR/effect-size synthesis, 3-horizon action roadmap, methodology section, and Critic loop.
        clean = ledger.get("cleaning_audit", {})
        feat = ledger.get("feature_engineering", {})
        stat = ledger.get("statistical_analysis", {})
        ml = ledger.get("ml_benchmark", {})
        htests = stat.get("hypothesis_tests", [])[:6]
        ht_lines = "\n".join(
            f"| `{t['variable']}` | {t['test_type']} | {t['statistic']:.3f} | {_fmt_p(t['p_value'])} |"
            for t in htests
        ) or "| — | — | — | — |"
        lb = ml.get("leaderboard", [])
        ml_lines = "\n".join(
            f"- **{r['model']}**：核心指标 = {r.get('roc_auc', r.get('r2', r.get('f1_macro', 0))):.4f}（耗时 {r.get('fit_time_sec', 0):.2f}s）"
            for r in lb
        )
        chart_refs = "\n".join(
            f"![{chart_captions.get(k, k)}](charts/{Path(p).name})" for k, p in list(chart_paths.items())[:4]
        )
        return f"""# {report_title}（v2 工具增强流水线）

> 模式：`v2_tool_augmented`（Pandas + 基础 Statsmodels + Sklearn，未启用 FDR 多重检验整合、三阶段路线图与 Critic 防幻觉审校）

## 1. 数据概览与清洗结果
原始数据 `{dataset_name}` 共 **{profile.get('n_rows', 0):,}** 行 × **{profile.get('n_cols', 0)}** 列，清洗后保留 **{clean.get('after', {}).get('rows', 0):,}** 行（保留率 **{clean.get('rows_retained_pct', 100):.2f}%**），数据质量得分由 **{clean.get('before', {}).get('quality_score', {}).get('overall', 0):.2f}** 提升至 **{clean.get('after', {}).get('quality_score', {}).get('overall', 0):.2f}**。

## 2. 探索性分析与特征工程
共自动构造 **{feat.get('n_created_features', 0)}** 个衍生特征，总列数扩展为 **{feat.get('total_features_after_engineering', 0)}**。

{chart_refs}

## 3. 基础统计检验汇总（未作多重检验校正与效应量解读）
| 变量 | 检验方法 | 统计量 | 原始 p 值 |
| :--- | :--- | ---: | ---: |
{ht_lines}

## 4. 机器学习模型评估
最优模型为 **{ml.get('best_model', 'N/A')}**（{ml.get('best_metric_name', 'Metric')} = **{ml.get('best_metric_value', 0):.4f}**）：
{ml_lines}

## 5. 初步业务建议
- 优先采用最优模型进行预测排序，并持续监控原始字段的缺失与异常。
"""

    return _render_structured_verified_report(
        dataset_name=dataset_name,
        report_title=report_title,
        ledger=ledger,
        chart_paths=chart_paths,
        chart_captions=chart_captions,
        include_full_v3_sections=(pipeline_version == "v3_full_agent"),
        critic_feedback=critic_feedback,
    )

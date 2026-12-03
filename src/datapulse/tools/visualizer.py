"""Stage 6: Publication-quality automated visualization suite with CJK font support."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
import seaborn as sns


PALETTE = ["#1B4F72", "#2E86C1", "#17A589", "#D4AC0D", "#CA6F1E", "#A93226", "#7D3C98"]


def configure_matplotlib_fonts(font_path: Optional[str]) -> None:
    """Configure crisp publication theme and CJK font fallback."""
    sns.set_theme(style="whitegrid", context="notebook")
    if font_path and Path(font_path).exists():
        try:
            font_manager.fontManager.addfont(font_path)
            prop = font_manager.FontProperties(fname=font_path)
            plt.rcParams["font.sans-serif"] = [prop.get_name(), "DejaVu Sans"]
        except Exception:
            plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "Heiti TC", "SimHei", "DejaVu Sans"]
    else:
        plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "Heiti TC", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "#FAFAFC"
    plt.rcParams["axes.edgecolor"] = "#D5D8DC"


def generate_all_charts(
    df: pd.DataFrame,
    profile: Dict[str, Any],
    cleaning_audit: Dict[str, Any],
    stats_report: Dict[str, Any],
    ml_report: Dict[str, Any],
    ml_diagnostics: Dict[str, Any],
    target_column: Optional[str],
    task: str,
    charts_dir: Path,
    font_path: Optional[str] = None,
) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Generate 6 high-DPI analytical charts and return (chart_paths, chart_captions)."""
    configure_matplotlib_fonts(font_path)
    charts_dir.mkdir(parents=True, exist_ok=True)

    chart_paths: Dict[str, str] = {}
    chart_captions: Dict[str, str] = {}

    # ------------------------------------------------------------------
    # Chart 1: Data Quality & Cleaning Audit (Before vs After Radar/Bar + Missingness)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=200)
    dims = ["completeness", "uniqueness", "validity", "consistency", "overall"]
    dim_labels = ["完整性", "唯一性", "有效性", "一致性", "综合评分"]
    before_q = [cleaning_audit["before"]["quality_score"][d] for d in dims]
    after_q = [cleaning_audit["after"]["quality_score"][d] for d in dims]

    x = np.arange(len(dims))
    w = 0.36
    b1 = axes[0].bar(x - w / 2, before_q, width=w, label="清洗前 (Raw)", color="#95A5A6", edgecolor="white")
    b2 = axes[0].bar(x + w / 2, after_q, width=w, label="清洗后 (Cleaned)", color="#1B4F72", edgecolor="white")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(dim_labels, fontsize=10)
    axes[0].set_ylim(0, 114)
    axes[0].set_ylabel("数据质量得分 (0-100)", fontsize=10)
    axes[0].set_title("自动清洗前后数据质量多维评分对比", fontsize=12, fontweight="bold", pad=10)
    axes[0].legend(frameon=True, loc="lower right")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}", ha="center", va="bottom", fontsize=8.5)

    # Right subplot: Top Raw Missing/Sentinel Columns or Cleaning Step Impact
    col_issues = []
    for cname, cinfo in profile.get("columns", {}).items():
        issue_pct = cinfo.get("missing_pct", 0.0) + cinfo.get("sentinel_pct", 0.0)
        if issue_pct > 0:
            col_issues.append((cname, issue_pct))
    col_issues.sort(key=lambda t: t[1], reverse=True)

    if col_issues:
        top_iss = col_issues[:8]
        labels = [t[0] for t in reversed(top_iss)]
        vals = [t[1] for t in reversed(top_iss)]
        bars = axes[1].barh(labels, vals, height=0.48, color="#CA6F1E", alpha=0.88)
        axes[1].set_ylim(-0.7, max(len(labels) - 0.3, 2.2))
        axes[1].set_xlabel("原始缺失 + 哨兵值占比 (%)", fontsize=10)
        axes[1].set_title("原始数据高缺陷字段诊断 (Top Fields)", fontsize=12, fontweight="bold", pad=10)
        for bar, v in zip(bars, vals):
            axes[1].text(v + max(vals) * 0.02, bar.get_y() + bar.get_height() / 2, f"{v:.2f}%", va="center", fontsize=8.5)
        axes[1].set_xlim(0, max(vals) * 1.24)
    else:
        step_names = [s["step"] for s in cleaning_audit.get("steps", [])][:6]
        step_vals = [s["rows_affected"] for s in cleaning_audit.get("steps", [])][:6]
        if step_names:
            axes[1].barh(list(reversed(step_names)), list(reversed(step_vals)), color="#17A589")
            axes[1].set_xlabel("影响记录/单元格数", fontsize=10)
            axes[1].set_title("各自动清洗算子影响规模", fontsize=12, fontweight="bold", pad=10)
        else:
            axes[1].text(0.5, 0.5, "原始数据无显著缺失字段", ha="center", va="center", fontsize=11)
            axes[1].axis("off")

    plt.tight_layout()
    p1 = charts_dir / "01_data_quality_audit.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    chart_paths["data_quality_audit"] = str(p1)
    chart_captions["data_quality_audit"] = "图 1：自动数据清洗前后五维数据质量得分提升与原始字段缺陷诊断"

    # ------------------------------------------------------------------
    # Chart 2: Target Variable Distribution & Key Skewness Profile
    # ------------------------------------------------------------------
    if target_column and target_column in df.columns:
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=200)
        if task == "regression":
            vals = df[target_column].dropna().astype(float)
            sub_vals = vals.sample(min(len(vals), 50_000), random_state=42)
            sns.histplot(sub_vals, bins=45, kde=True, ax=axes[0], color="#2E86C1", alpha=0.75)
            axes[0].axvline(vals.mean(), color="#A93226", linestyle="--", linewidth=1.6, label=f"均值={vals.mean():.2f}")
            axes[0].axvline(vals.median(), color="#17A589", linestyle="-.", linewidth=1.6, label=f"中位数={vals.median():.2f}")
            axes[0].set_title(f"目标变量 `{target_column}` 原始分布", fontsize=12, fontweight="bold")
            axes[0].set_xlabel(target_column)
            axes[0].set_ylabel("频数")
            axes[0].legend()

            if vals.min() >= 0:
                log_v = np.log1p(sub_vals)
                sns.histplot(log_v, bins=40, kde=True, ax=axes[1], color="#17A589", alpha=0.75)
                axes[1].set_title(f"`log1p({target_column})` 对数平滑分布（偏度={float(log_v.skew()):.2f}）", fontsize=12, fontweight="bold")
                axes[1].set_xlabel(f"log1p({target_column})")
                axes[1].set_ylabel("频数")
            else:
                sns.boxplot(x=sub_vals, ax=axes[1], color="#2E86C1")
                axes[1].set_title(f"`{target_column}` 箱线图分位结构", fontsize=12, fontweight="bold")
        else:
            vc = df[target_column].astype(str).value_counts().head(10)
            pcts = vc / vc.sum() * 100.0
            bars = axes[0].bar(vc.index.astype(str), vc.values, color=PALETTE[: len(vc)], edgecolor="white")
            axes[0].set_title(f"目标变量 `{target_column}` 类别分布", fontsize=12, fontweight="bold")
            axes[0].set_ylabel("样本数")
            axes[0].tick_params(axis="x", rotation=15)
            for bar, pct in zip(bars, pcts):
                axes[0].text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + vc.max() * 0.02,
                    f"{int(bar.get_height()):,}\n({pct:.1f}%)",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                )
            axes[0].set_ylim(0, vc.max() * 1.18)

            # Right subplot: Top continuous predictor distribution split by target
            top_num_test = next(
                (t for t in stats_report.get("hypothesis_tests", []) if "Welch" in t.get("test_type", "")),
                None,
            )
            if top_num_test and top_num_test["variable"] in df.columns:
                vcol = top_num_test["variable"]
                sub = df[[vcol, target_column]].dropna()
                if len(sub) > 30_000:
                    sub = sub.sample(30_000, random_state=42)
                sns.boxplot(data=sub, x=target_column, y=vcol, hue=target_column, palette=PALETTE[:2], legend=False, ax=axes[1], showfliers=False)
                axes[1].set_title(
                    f"核心显著特征 `{vcol}` 分组对比 (Cohen's d={top_num_test['effect_size']:.2f})",
                    fontsize=11.5,
                    fontweight="bold",
                )
            else:
                axes[1].pie(vc.values, labels=vc.index.astype(str), autopct="%1.1f%%", colors=PALETTE[: len(vc)])
                axes[1].set_title(f"`{target_column}` 占比结构", fontsize=12, fontweight="bold")

        plt.tight_layout()
        p2 = charts_dir / "02_target_distribution.png"
        fig.savefig(p2, bbox_inches="tight")
        plt.close(fig)
        chart_paths["target_distribution"] = str(p2)
        chart_captions["target_distribution"] = f"图 2：目标变量 `{target_column}` 分布形态与关键对比分析"

    # ------------------------------------------------------------------
    # Chart 3: Correlation Heatmap
    # ------------------------------------------------------------------
    corr_dict = stats_report.get("correlation_matrix", {})
    if len(corr_dict) >= 2:
        corr_df = pd.DataFrame(corr_dict)
        n_c = len(corr_df)
        fig, ax = plt.subplots(figsize=(max(7.5, n_c * 0.85), max(6.0, n_c * 0.72)), dpi=200)
        mask = np.triu(np.ones_like(corr_df, dtype=bool), k=1)
        sns.heatmap(
            corr_df,
            mask=mask,
            annot=True,
            fmt=".2f",
            cmap="RdBu_r",
            center=0,
            vmin=-1,
            vmax=1,
            linewidths=0.6,
            annot_kws={"size": 8.5},
            ax=ax,
        )
        ax.set_title("数值特征 Pearson 相关系数矩阵（下三角）", fontsize=12.5, fontweight="bold", pad=12)
        plt.xticks(rotation=35, ha="right", fontsize=9)
        plt.yticks(rotation=0, fontsize=9)
        plt.tight_layout()
        p3 = charts_dir / "03_correlation_heatmap.png"
        fig.savefig(p3, bbox_inches="tight")
        plt.close(fig)
        chart_paths["correlation_heatmap"] = str(p3)
        chart_captions["correlation_heatmap"] = "图 3：核心数值特征与衍生特征相关性热力图"

    # ------------------------------------------------------------------
    # Chart 4: Statistical Effect Sizes & Top Group/Temporal Dynamics
    # ------------------------------------------------------------------
    htests = stats_report.get("hypothesis_tests", [])
    dt_cols = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8), dpi=200)

    if htests:
        top_ht = htests[:8]
        labels = [f"{t['variable']}\n({t['effect_size_name']})" for t in reversed(top_ht)]
        effs = [t["effect_size"] for t in reversed(top_ht)]
        colors = ["#1B4F72" if t.get("significant_fdr_005") else "#AEB6BF" for t in reversed(top_ht)]
        bars = axes[0].barh(labels, effs, color=colors)
        axes[0].set_xlabel("效应量大小 (Effect Size)", fontsize=10)
        axes[0].set_title("统计假设检验效应量排序（深蓝：FDR q<0.05 显著）", fontsize=11.5, fontweight="bold")
        for bar, v in zip(bars, effs):
            axes[0].text(v + max(effs + [0.01]) * 0.02, bar.get_y() + bar.get_height() / 2, f"{v:.3f}", va="center", fontsize=8.5)
        axes[0].set_xlim(0, max(effs + [0.1]) * 1.22)
    else:
        axes[0].text(0.5, 0.5, "无可用分组假设检验", ha="center", va="center")
        axes[0].axis("off")

    # Right panel: Monthly temporal trend if datetime exists, else top categorical target rate/mean
    if dt_cols and target_column and target_column in df.columns and task == "regression":
        dt_c = dt_cols[0]
        tmp = df[[dt_c, target_column]].dropna().copy()
        tmp["ym"] = tmp[dt_c].dt.to_period("M").astype(str)
        monthly = tmp.groupby("ym")[target_column].agg(["sum", "count"]).reset_index()
        axes[1].plot(monthly["ym"], monthly["sum"] / 1000.0, marker="o", linewidth=2.2, color="#17A589", label="月度总额 (千)")
        axes[1].fill_between(monthly["ym"], monthly["sum"] / 1000.0, alpha=0.15, color="#17A589")
        axes[1].set_title(f"`{target_column}` 月度时间序列动态趋势", fontsize=11.5, fontweight="bold")
        axes[1].set_ylabel(f"月度累计 {target_column} (千)", fontsize=10)
        axes[1].tick_params(axis="x", rotation=40)
        axes[1].grid(True, linestyle="--", alpha=0.5)
    elif htests:
        # Plot top categorical variable's group means / positive rates
        top_cat = next((t for t in htests if len(t.get("group_means", {})) >= 2), htests[0])
        gm = top_cat["group_means"]
        k_list = list(gm.keys())[:7]
        v_list = [gm[k] for k in k_list]
        bars = axes[1].bar(k_list, v_list, color=PALETTE[: len(k_list)], edgecolor="white")
        ylabel = "正类转化率 (%)" if task == "binary_classification" and "Chi-Square" in top_cat["test_type"] else f"{target_column} 均值"
        axes[1].set_title(f"高显著分组变量 `{top_cat['variable']}` 分层对比", fontsize=11.5, fontweight="bold")
        axes[1].set_ylabel(ylabel, fontsize=10)
        axes[1].tick_params(axis="x", rotation=25)
        for bar, v in zip(bars, v_list):
            axes[1].text(bar.get_x() + bar.get_width() / 2, v + max(v_list + [1]) * 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5)
        axes[1].set_ylim(0, max(v_list + [1]) * 1.18)
    else:
        axes[1].axis("off")

    plt.tight_layout()
    p4 = charts_dir / "04_statistical_insights.png"
    fig.savefig(p4, bbox_inches="tight")
    plt.close(fig)
    chart_paths["statistical_insights"] = str(p4)
    chart_captions["statistical_insights"] = "图 4：FDR 多重检验校正效应量排序与核心时序/分组动态分析"

    # ------------------------------------------------------------------
    # Chart 5: Statsmodels Econometric Coefficients (Beta / Odds Ratio with 95% CI)
    # ------------------------------------------------------------------
    sm_res = stats_report.get("statsmodels_econometric", {})
    coefs = sm_res.get("coefficients", [])
    if coefs:
        fig, ax = plt.subplots(figsize=(9.5, max(4.2, len(coefs) * 0.58)), dpi=200)
        rev_coefs = list(reversed(coefs))
        feats = [c["feature"] for c in rev_coefs]
        y_pos = np.arange(len(feats))
        if "odds_ratio" in rev_coefs[0]:
            est = [c["odds_ratio"] for c in rev_coefs]
            low = [max(c["odds_ratio"] - c["or_ci_95_low"], 0) for c in rev_coefs]
            high = [max(c["or_ci_95_high"] - c["odds_ratio"], 0) for c in rev_coefs]
            ax.errorbar(est, y_pos, xerr=[low, high], fmt="o", color="#1B4F72", ecolor="#5DADE2", elinewidth=2.2, capsize=4, markersize=7)
            ax.axvline(1.0, color="#A93226", linestyle="--", linewidth=1.4, label="无效应基线 (OR=1.0)")
            ax.set_xlabel("标准化优势比 Odds Ratio (95% CI)", fontsize=10)
            ax.set_title(
                f"Statsmodels Logit 回归优势比森林图 (McFadden Pseudo-R²={sm_res.get('pseudo_r2_mcfadden', 0):.4f})",
                fontsize=11.2,
                fontweight="bold",
                pad=24,
            )
            for yi, val, cinfo in zip(y_pos, est, rev_coefs):
                sig = "***" if cinfo["p_value"] < 0.001 else ("**" if cinfo["p_value"] < 0.01 else ("*" if cinfo["p_value"] < 0.05 else "ns"))
                ax.text(cinfo["or_ci_95_high"] + 0.04, yi, f"OR={val:.2f} ({sig})", va="center", fontsize=8.5)
        else:
            est = [c["std_beta"] for c in rev_coefs]
            low = [max(c["std_beta"] - c["ci_95_low"], 0) for c in rev_coefs]
            high = [max(c["ci_95_high"] - c["std_beta"], 0) for c in rev_coefs]
            ax.errorbar(est, y_pos, xerr=[low, high], fmt="o", color="#1B4F72", ecolor="#5DADE2", elinewidth=2.2, capsize=4, markersize=7)
            ax.axvline(0.0, color="#A93226", linestyle="--", linewidth=1.4, label="零效应基线 (β=0)")
            ax.set_xlabel("标准化 OLS 回归系数 β (HC3 稳健 95% CI)", fontsize=10)
            ax.set_title(
                f"Statsmodels OLS (HC3 稳健标准误) 标准化系数森林图 (Adj R²={sm_res.get('adj_r_squared', 0):.4f})",
                fontsize=11.2,
                fontweight="bold",
                pad=24,
            )
            span = max(abs(max(est)), abs(min(est)), 1.0)
            for yi, val, cinfo in zip(y_pos, est, rev_coefs):
                sig = "***" if cinfo["p_value"] < 0.001 else ("**" if cinfo["p_value"] < 0.01 else ("*" if cinfo["p_value"] < 0.05 else "ns"))
                ax.text(cinfo["ci_95_high"] + span * 0.03, yi, f"β={val:.2f} ({sig})", va="center", fontsize=8.5)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(feats, fontsize=9.5)
        x_lo, x_hi = ax.get_xlim()
        ax.set_xlim(x_lo, x_hi + (x_hi - x_lo) * 0.28)
        ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.01), frameon=True, fontsize=8.8)
        plt.tight_layout()
        p5 = charts_dir / "05_statsmodels_econometric.png"
        fig.savefig(p5, bbox_inches="tight")
        plt.close(fig)
        chart_paths["statsmodels_econometric"] = str(p5)
        chart_captions["statsmodels_econometric"] = "图 5：Statsmodels 计量回归标准化系数/优势比及 95% 置信区间森林图"

    # ------------------------------------------------------------------
    # Chart 6: ML Multi-Model Leaderboard, Feature Importance & Diagnostic Plot
    # ------------------------------------------------------------------
    lb = ml_report.get("leaderboard", [])
    imps = ml_report.get("feature_importances", [])
    if lb:
        fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9), dpi=200)
        # Left: Feature Importance (or Model Leaderboard if no feature importance)
        if imps:
            top_imp = imps[:10]
            f_names = [r["feature"] for r in reversed(top_imp)]
            f_vals = [r["importance_mean"] for r in reversed(top_imp)]
            f_errs = [r["importance_std"] for r in reversed(top_imp)]
            axes[0].barh(f_names, f_vals, xerr=f_errs, color="#2E86C1", ecolor="#1B4F72", capsize=3, alpha=0.9)
            axes[0].set_title(f"最优模型 ({ml_report.get('best_model', '')}) 置换特征重要性 Top 10", fontsize=11, fontweight="bold")
            axes[0].set_xlabel("Permutation Importance (性能下降幅度)", fontsize=9.5)
        else:
            m_names = [r["model"] for r in lb]
            metric_key = "roc_auc" if "roc_auc" in lb[0] else ("r2" if "r2" in lb[0] else "f1_macro")
            m_vals = [r[metric_key] for r in lb]
            axes[0].barh(m_names, m_vals, color="#2E86C1")
            axes[0].set_title("多模型验证性能对比", fontsize=11.5, fontweight="bold")

        # Right: ROC Curves (Binary Classification) OR Predicted vs Actual (Regression) OR Leaderboard Bar
        if ml_diagnostics.get("task") == "binary_classification" and ml_diagnostics.get("roc_curves"):
            for idx, (mname, curve) in enumerate(ml_diagnostics["roc_curves"].items()):
                axes[1].plot(
                    curve["fpr"],
                    curve["tpr"],
                    linewidth=2.0,
                    color=PALETTE[idx % len(PALETTE)],
                    label=f"{mname} (AUC={curve['auc']:.4f})",
                )
            axes[1].plot([0, 1], [0, 1], "k--", alpha=0.5, label="随机基线 (AUC=0.50)")
            axes[1].set_xlabel("假阳性率 (False Positive Rate)", fontsize=10)
            axes[1].set_ylabel("真阳性率 (True Positive Rate)", fontsize=10)
            axes[1].set_title("多模型测试集 ROC 曲线对比", fontsize=11.5, fontweight="bold")
            axes[1].legend(loc="lower right", fontsize=8.5)
        elif ml_diagnostics.get("task") == "regression" and ml_diagnostics.get("y_true"):
            yt = np.array(ml_diagnostics["y_true"])
            yp = np.array(ml_diagnostics["y_pred"])
            axes[1].scatter(yt, yp, alpha=0.35, s=14, color="#17A589", edgecolors="none")
            lo, hi = float(min(yt.min(), yp.min())), float(max(yt.max(), yp.max()))
            axes[1].plot([lo, hi], [lo, hi], "r--", linewidth=1.6, label="理想预测线 (y=ŷ)")
            axes[1].set_xlabel("真实值 (Actual)", fontsize=10)
            axes[1].set_ylabel("预测值 (Predicted)", fontsize=10)
            axes[1].set_title(
                f"最优模型测试集预测诊断 (R²={ml_report.get('best_metric_value', 0):.4f})",
                fontsize=11.5,
                fontweight="bold",
            )
            axes[1].legend(loc="upper left")
        else:
            m_names = [r["model"] for r in reversed(lb)]
            metric_key = "roc_auc" if "roc_auc" in lb[0] else ("r2" if "r2" in lb[0] else "f1_macro")
            m_vals = [r[metric_key] for r in reversed(lb)]
            axes[1].barh(m_names, m_vals, color="#17A589")
            axes[1].set_title(f"多模型性能对比 ({metric_key})", fontsize=11.5, fontweight="bold")

        plt.tight_layout()
        p6 = charts_dir / "06_ml_benchmark_diagnostics.png"
        fig.savefig(p6, bbox_inches="tight")
        plt.close(fig)
        chart_paths["ml_benchmark_diagnostics"] = str(p6)
        chart_captions["ml_benchmark_diagnostics"] = "图 6：机器学习多模型性能评估、特征重要性与测试集预测诊断"

    return chart_paths, chart_captions

"""Reproducible 3-Stage Iterative Ablation & Hallucination-Guard Benchmark.

Evaluates DataPulse-Agent across:
  1. UCI Online Retail (541,909 rows, Regression / E-Commerce Transactional)
  2. UCI Bank Marketing Full (45,211 rows, Binary Classification / Financial Campaign)

Compares three iterative system versions:
  - v1_baseline       : Basic descriptive profile + single-pass narrative (no cleaning/Statsmodels/ML/charts/critic)
  - v2_tool_augmented : Full Pandas cleaning + Feature Engineering + Statsmodels + ML + 6 Charts (no Critic loop)
  - v3_full_agent     : Full LangGraph Agent + Evidence Ledger Grounding + Critic Self-Reflection Loop + PDF Export

Also benchmarks:
  - Raw vs. Cleaned+Engineered ML downstream performance (measuring real feature/cleaning gain)
  - Hallucination Injection Stress Test (injecting synthetic fabricated numbers into a draft to prove Critic interception)
"""

from __future__ import annotations

import json
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from datapulse.config import AgentConfig, detect_cjk_font
from datapulse.graph import DataPulseAgent
from datapulse.report.ledger import evaluate_report_quality
from datapulse.tools.profiler import load_dataframe
from datapulse.tools.visualizer import configure_matplotlib_fonts


def evaluate_raw_ml_baseline(csv_path: Path, target: str, task: str) -> Dict[str, Any]:
    """Measure raw uncleaned ML performance (no cleaning, no feature engineering) for fair ablation."""
    df = load_dataframe(csv_path)
    if target == "TotalAmount" and "TotalAmount" not in df.columns:
        df["TotalAmount"] = pd.to_numeric(df["Quantity"], errors="coerce") * pd.to_numeric(df["UnitPrice"], errors="coerce")
        df = df.dropna(subset=["TotalAmount"])
        # Keep non-leakage raw features only
        drop_cols = {"Quantity", "UnitPrice", "InvoiceNo", "StockCode", "Description", "CustomerID", "InvoiceDate", target}
    else:
        df = df.dropna(subset=[target])
        drop_cols = {target}

    if len(df) > 80_000:
        if task == "binary_classification":
            df, _ = train_test_split(df, train_size=80_000, stratify=df[target].astype(str), random_state=42)
        else:
            df = df.sample(n=80_000, random_state=42)

    feat_cols = [c for c in df.columns if c not in drop_cols]
    num_cols = [c for c in feat_cols if pd.api.types.is_numeric_dtype(df[c])]
    cat_cols = [c for c in feat_cols if c not in num_cols]
    X = df[num_cols + cat_cols].copy()
    for c in cat_cols:
        X[c] = X[c].astype(str)

    pre = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), num_cols),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ord", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))]), cat_cols),
        ],
        remainder="drop",
    )

    if task == "regression":
        y = df[target].astype(float).values
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=42)
        pipe = Pipeline([("pre", pre), ("m", HistGradientBoostingRegressor(max_iter=150, max_depth=8, random_state=42))])
        pipe.fit(X_tr, y_tr)
        score = float(r2_score(y_te, pipe.predict(X_te)))
        return {"metric": "R2", "raw_score": round(score, 4), "raw_features": len(feat_cols)}

    y = (df[target].astype(str).str.lower() == "yes").astype(int).values
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)
    pipe = Pipeline([("pre", pre), ("m", HistGradientBoostingClassifier(max_iter=150, max_depth=8, random_state=42))])
    pipe.fit(X_tr, y_tr)
    score = float(roc_auc_score(y_te, pipe.predict_proba(X_te)[:, 1]))
    return {"metric": "ROC-AUC", "raw_score": round(score, 4), "raw_features": len(feat_cols)}


def run_ablation() -> Dict[str, Any]:
    raw_dir = ROOT_DIR / "data" / "raw"
    out_root = ROOT_DIR / "outputs"
    ablation_dir = out_root / "ablation"
    ablation_dir.mkdir(parents=True, exist_ok=True)

    datasets = [
        {
            "key": "bank_marketing",
            "name": "UCI Bank Marketing Full",
            "path": raw_dir / "bank_marketing_full.csv",
            "target": "y",
            "task": "binary_classification",
        },
        {
            "key": "online_retail",
            "name": "UCI Online Retail",
            "path": raw_dir / "online_retail.csv",
            "target": None,  # Auto-inferred TotalAmount
            "task": "regression",
        },
    ]

    versions = ["v1_baseline", "v2_tool_augmented", "v3_full_agent"]
    records: List[Dict[str, Any]] = []
    hallucination_tests: List[Dict[str, Any]] = []
    raw_vs_clean_ml: List[Dict[str, Any]] = []

    for ds in datasets:
        if not ds["path"].exists():
            print(f"[warn] Missing {ds['path']}, skipping.")
            continue

        raw_target = ds["target"] or "TotalAmount"
        raw_ml = evaluate_raw_ml_baseline(ds["path"], raw_target, ds["task"])
        v3_ml_score = None

        for ver in versions:
            run_dir = out_root / ds["key"] if ver == "v3_full_agent" else ablation_dir / f"{ds['key']}_{ver}"
            cfg = AgentConfig(
                use_llm=False,  # Deterministic reproducible benchmark
                pipeline_version=ver,
                target_column=ds["target"],
                output_dir=run_dir,
                export_pdf=(ver == "v3_full_agent"),
            )
            print(f"\n>>> Running {ds['name']} | {ver} ...")
            tracemalloc.start()
            t0 = time.perf_counter()
            agent = DataPulseAgent(config=cfg)
            res = agent.run(ds["path"], dataset_name=ds["name"])
            elapsed = round(time.perf_counter() - t0, 2)
            _, peak_mem = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            peak_mb = round(peak_mem / (1024 * 1024), 1)

            # Evaluate every version with the EXACT same Critic rubric for apples-to-apples comparison
            critic = evaluate_report_quality(
                report_md=res["report_markdown"],
                ledger=res["evidence_ledger"],
                profile=res["profile"],
                stats_report=res.get("stats_report"),
                chart_paths=res.get("chart_paths", {}),
            )

            ml_rep = res.get("ml_report", {})
            clean_rep = res.get("cleaning_audit", {})
            stat_rep = res.get("stats_report", {})
            if ver == "v3_full_agent":
                v3_ml_score = ml_rep.get("best_metric_value")

                # Hallucination injection stress test on v3 draft
                injected = res["report_markdown"] + (
                    "\n\n### 注入幻觉测试段\n"
                    "模型在测试集上取得了惊人的 99.87% 准确率，样本平均收益为 48,721.35 元，"
                    "异常转化率达到 73.42%，F 统计量为 9123.45。\n"
                )
                halluc_eval = evaluate_report_quality(
                    report_md=injected,
                    ledger=res["evidence_ledger"],
                    profile=res["profile"],
                    stats_report=res.get("stats_report"),
                    chart_paths=res.get("chart_paths", {}),
                )
                hallucination_tests.append(
                    {
                        "dataset": ds["name"],
                        "clean_grounding_rate": critic.grounding_rate,
                        "clean_passed": critic.passed,
                        "injected_grounding_rate": halluc_eval.grounding_rate,
                        "injected_passed": halluc_eval.passed,
                        "flagged_fabricated_numbers": halluc_eval.unverified_numbers,
                    }
                )

            rec = {
                "dataset_key": ds["key"],
                "dataset_name": ds["name"],
                "raw_rows": res["profile"]["n_rows"],
                "version": ver,
                "elapsed_sec": elapsed,
                "peak_mem_mb": peak_mb,
                "quality_before": res["profile"]["quality_score"]["overall"],
                "quality_after": clean_rep.get("after", {}).get("quality_score", {}).get("overall", res["profile"]["quality_score"]["overall"]),
                "n_created_features": res.get("feature_report", {}).get("n_created_features", 0),
                "n_hypothesis_tests": stat_rep.get("total_hypothesis_tests", 0),
                "n_fdr_significant": stat_rep.get("significant_after_fdr_005", 0),
                "n_charts": len(res.get("chart_paths", {})),
                "ml_metric_name": ml_rep.get("best_metric_name", "None"),
                "ml_best_score": ml_rep.get("best_metric_value", 0.0),
                "grounding_rate": critic.grounding_rate,
                "section_completeness": critic.section_completeness,
                "statistical_rigor": critic.statistical_rigor,
                "insight_depth": critic.insight_depth,
                "overall_rubric_score": critic.overall_score,
                "critic_passed": critic.passed,
                "report_chars": len(res["report_markdown"]),
            }
            records.append(rec)
            print(
                f"    done in {elapsed}s | peak={peak_mb}MB | rubric={critic.overall_score:.1f}/100 "
                f"| rigor={critic.statistical_rigor*100:.0f}% | charts={rec['n_charts']} | ML={rec['ml_best_score']}"
            )

        raw_vs_clean_ml.append(
            {
                "dataset": ds["name"],
                "metric": raw_ml["metric"],
                "raw_uncleaned_score": raw_ml["raw_score"],
                "v3_cleaned_engineered_score": v3_ml_score,
                "delta": round((v3_ml_score or 0.0) - raw_ml["raw_score"], 4),
            }
        )

    summary = {
        "iteration_ablation": records,
        "raw_vs_clean_ml": raw_vs_clean_ml,
        "hallucination_stress_test": hallucination_tests,
    }
    with open(ablation_dir / "ablation_results.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    # Render clean ablation chart
    if records:
        _plot_ablation_chart(records, raw_vs_clean_ml, ablation_dir / "ablation_comparison.png")

    print(f"\n=== Benchmark saved to {ablation_dir} ===")
    return summary


def _plot_ablation_chart(
    records: List[Dict[str, Any]],
    raw_vs_clean_ml: List[Dict[str, Any]],
    out_path: Path,
) -> None:
    configure_matplotlib_fonts(detect_cjk_font())
    df = pd.DataFrame(records)
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=200)

    # Left: Overall Rubric Score progression across v1 -> v2 -> v3
    ver_labels = ["v1 Baseline\n(单轮基础描述)", "v2 Tool-Augmented\n(工具增强流水线)", "v3 Full LangGraph\n(反思审校完整代理)"]
    ver_order = ["v1_baseline", "v2_tool_augmented", "v3_full_agent"]
    ds_names = df["dataset_name"].unique().tolist()
    x = np.arange(len(ver_order))
    w = 0.34
    palette = ["#1B4F72", "#17A589"]

    for idx, dname in enumerate(ds_names):
        sub = df[df["dataset_name"] == dname].set_index("version")
        vals = [float(sub.loc[v, "overall_rubric_score"]) if v in sub.index else 0.0 for v in ver_order]
        offset = (idx - (len(ds_names) - 1) / 2.0) * w
        bars = axes[0].bar(x + offset, vals, width=w, label=dname, color=palette[idx % len(palette)], edgecolor="white")
        for bar, val in zip(bars, vals):
            axes[0].text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(ver_labels, fontsize=9.5)
    axes[0].set_ylim(0, 114)
    axes[0].set_ylabel("综合质量评估得分 (0-100)", fontsize=10)
    axes[0].set_title("三阶段迭代（v1 → v2 → v3）报告综合质量跃升", fontsize=12, fontweight="bold", pad=10)
    axes[0].legend(loc="lower right")

    # Right: Multi-dimension breakdown on v1 vs v2 vs v3 (averaged across both datasets)
    dims = ["section_completeness", "statistical_rigor", "insight_depth", "grounding_rate"]
    dim_labels = ["章节完整性", "统计严谨度", "洞见深度", "数值核验率"]
    x2 = np.arange(len(dims))
    w2 = 0.25
    v_colors = ["#95A5A6", "#2E86C1", "#1B4F72"]
    v_short = ["v1 Baseline", "v2 Tool-Aug", "v3 Full Agent"]

    for idx, ver in enumerate(ver_order):
        sub = df[df["version"] == ver]
        vals = [float(sub[d].mean() * 100.0) for d in dims]
        bars = axes[1].bar(x2 + (idx - 1) * w2, vals, width=w2, label=v_short[idx], color=v_colors[idx], edgecolor="white")
        for bar, val in zip(bars, vals):
            axes[1].text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.0f}%", ha="center", va="bottom", fontsize=8)

    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(dim_labels, fontsize=9.5)
    axes[1].set_ylim(0, 116)
    axes[1].set_ylabel("维度得分 (%)", fontsize=10)
    axes[1].set_title("跨数据集四维指标消融对比（平均）", fontsize=12, fontweight="bold", pad=10)
    axes[1].legend(loc="lower right")

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    run_ablation()

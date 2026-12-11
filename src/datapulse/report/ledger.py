"""Verified Numeric Evidence Ledger & Hallucination-Guard Critic Evaluator."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from datapulse.state import CriticAssessment


STANDARD_STAT_CONSTANTS: Set[float] = {
    0.0,
    0.0001,
    0.001,
    0.01,
    0.05,
    0.1,
    0.2,
    0.25,
    0.5,
    0.75,
    0.8,
    0.9,
    0.95,
    0.99,
    1.0,
    2.0,
    3.0,
    4.0,
    5.0,
    6.0,
    7.0,
    8.0,
    9.0,
    10.0,
    12.0,
    15.0,
    20.0,
    24.0,
    25.0,
    30.0,
    50.0,
    60.0,
    80.0,
    90.0,
    95.0,
    99.0,
    100.0,
    2024.0,
    2025.0,
    2026.0,
}


def _collect_numbers_recursive(obj: Any, bucket: Set[float]) -> None:
    """Recursively harvest all finite numeric values from tool output dictionaries."""
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        val = float(obj)
        if math.isfinite(val):
            bucket.add(val)
            bucket.add(abs(val))
            # Also allow common percentage/thousand/million scaled forms
            if 0 < abs(val) < 1:
                bucket.add(round(val * 100.0, 4))
            if abs(val) >= 1000:
                bucket.add(round(val / 1000.0, 4))
            if abs(val) >= 1_000_000:
                bucket.add(round(val / 1_000_000.0, 4))
    elif isinstance(obj, dict):
        for v in obj.values():
            _collect_numbers_recursive(v, bucket)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _collect_numbers_recursive(item, bucket)


_NUMERIC_TOKEN_RE = re.compile(
    r"(?<![A-Za-z_])(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?%?|\d+\.\d+e[+-]?\d+|\d+\.\d+%?|\d+%)"
)


def _collect_numbers_from_text(text: str, bucket: Set[float]) -> None:
    """Extract numeric literals embedded in deterministic tool audit/rationale strings."""
    if not text:
        return
    for tok in _NUMERIC_TOKEN_RE.findall(text):
        raw_num = tok.rstrip("%").replace(",", "")
        try:
            val = float(raw_num)
        except ValueError:
            continue
        if math.isfinite(val):
            bucket.add(val)
            bucket.add(abs(val))


def _collect_audit_text_numbers(ledger: Dict[str, Any], bucket: Set[float]) -> None:
    """Ground numeric literals written into deterministic cleaning/feature audit descriptions."""
    for step in ledger.get("cleaning_audit", {}).get("steps", []):
        if isinstance(step, dict):
            _collect_numbers_from_text(str(step.get("detail", "")), bucket)
    for feat in ledger.get("feature_engineering", {}).get("created_features", []):
        if isinstance(feat, dict):
            _collect_numbers_from_text(str(feat.get("rationale", "")), bucket)


def build_evidence_ledger(
    dataset_name: str,
    profile: Dict[str, Any],
    cleaning_audit: Optional[Dict[str, Any]],
    feature_report: Optional[Dict[str, Any]],
    stats_report: Optional[Dict[str, Any]],
    ml_report: Optional[Dict[str, Any]],
    chart_paths: Dict[str, str],
    chart_captions: Dict[str, str],
    pipeline_version: str,
    llm_backend: str,
) -> Dict[str, Any]:
    """Assemble the canonical verified Evidence Ledger from deterministic Python tool outputs."""
    ledger: Dict[str, Any] = {
        "meta": {
            "dataset_name": dataset_name,
            "pipeline_version": pipeline_version,
            "llm_backend": llm_backend,
            "inferred_task": profile.get("inferred_task"),
            "inferred_target": profile.get("inferred_target"),
            "target_inference_reason": profile.get("target_inference_reason"),
        },
        "profile_summary": {
            "raw_rows": profile.get("n_rows", 0),
            "raw_cols": profile.get("n_cols", 0),
            "memory_mb": profile.get("memory_mb", 0.0),
            "duplicate_rows": profile.get("duplicate_rows", 0),
            "duplicate_pct": profile.get("duplicate_pct", 0.0),
            "total_missing_cells": profile.get("total_missing_cells", 0),
            "missing_cell_pct": profile.get("missing_cell_pct", 0.0),
            "total_sentinel_cells": profile.get("total_sentinel_cells", 0),
            "cancelled_invoice_rows": profile.get("cancelled_invoice_rows", 0),
            "raw_quality_score": profile.get("quality_score", {}),
            "numeric_cols": profile.get("numeric_cols", []),
            "categorical_cols": profile.get("categorical_cols", []),
            "datetime_cols": profile.get("datetime_cols", []),
            "id_cols": profile.get("id_cols", []),
            "columns_brief": {
                col: {
                    "semantic_type": info.get("semantic_type"),
                    "missing_pct": info.get("missing_pct"),
                    "nunique": info.get("nunique"),
                    "mean": info.get("mean"),
                    "median": info.get("median"),
                    "std": info.get("std"),
                    "skewness": info.get("skewness"),
                    "extreme_outlier_pct": info.get("extreme_outlier_pct"),
                    "sentinel_pct": info.get("sentinel_pct"),
                    "min_date": info.get("min_date"),
                    "max_date": info.get("max_date"),
                    "span_days": info.get("span_days"),
                }
                for col, info in list(profile.get("columns", {}).items())[:25]
            },
        },
        "cleaning_audit": cleaning_audit or {},
        "feature_engineering": feature_report or {},
        "statistical_analysis": {
            k: v
            for k, v in (stats_report or {}).items()
            if k != "correlation_matrix"  # Keep ledger compact for LLM context
        },
        "ml_benchmark": ml_report or {},
        "charts": [
            {
                "key": key,
                "filename": Path(path).name,
                "rel_path": f"charts/{Path(path).name}",
                "caption": chart_captions.get(key, key),
            }
            for key, path in chart_paths.items()
        ],
    }

    # Pre-harvest verified numeric pool
    num_pool: Set[float] = set(STANDARD_STAT_CONSTANTS)
    _collect_numbers_recursive(ledger, num_pool)
    _collect_audit_text_numbers(ledger, num_pool)
    # Also harvest from full profile & full correlation matrix
    _collect_numbers_recursive(profile, num_pool)
    if stats_report:
        _collect_numbers_recursive(stats_report.get("correlation_matrix", {}), num_pool)
    # Add derived integer counts (e.g., total charts, total steps)
    num_pool.add(float(len(chart_paths)))
    if cleaning_audit:
        num_pool.add(float(len(cleaning_audit.get("steps", []))))
    if ml_report:
        num_pool.add(float(len(ml_report.get("leaderboard", []))))

    ledger["_verified_number_count"] = len(num_pool)
    ledger["_verified_numbers_sample"] = sorted(list(num_pool))[:25]
    return ledger


def _compute_rounding_tolerance(val: float, raw_token: Optional[str] = None) -> float:
    """Compute rounding tolerance scaled to the displayed decimal precision of a numeric token."""
    if raw_token is not None:
        cleaned = raw_token.strip().rstrip("%").replace(",", "").lower()
        if "e" in cleaned:
            return max(abs(val) * 0.01, 1e-12)
        if "." in cleaned:
            decimals = len(cleaned.split(".", 1)[1])
            half_ulp = 0.55 * (10.0 ** (-decimals))
            return max(half_ulp, abs(val) * 1e-4)
        return 0.55
    if abs(val) < 1.0:
        return max(0.0055, abs(val) * 0.005)
    return max(0.055, abs(val) * 0.0025)


def _is_number_verified(val: float, ledger_pool: Set[float], raw_token: Optional[str] = None) -> bool:
    # Exact match against standard statistical thresholds (e.g. 0.0001, 0.05, 95, 100) — never fuzzy-match constants!
    if val in STANDARD_STAT_CONSTANTS or abs(val) in STANDARD_STAT_CONSTANTS:
        return True
    if val in ledger_pool or abs(val) in ledger_pool:
        return True
    # Decimal-precision-aware rounding tolerance (e.g., 0.9317 -> 0.93 passes, while fake 0.9612 or 0.0321 is caught)
    tol = _compute_rounding_tolerance(val, raw_token)
    for ref in ledger_pool:
        if abs(val - ref) <= tol or abs(abs(val) - ref) <= tol:
            return True
    return False


def evaluate_report_quality(
    report_md: str,
    ledger: Dict[str, Any],
    profile: Dict[str, Any],
    stats_report: Optional[Dict[str, Any]],
    chart_paths: Dict[str, str],
) -> CriticAssessment:
    """Programmatic Hallucination-Guard & Quality Rubric Critic."""
    # Rebuild numeric pool strictly from deterministic Evidence Ledger outputs
    pool: Set[float] = set()
    _collect_numbers_recursive(ledger, pool)
    _collect_audit_text_numbers(ledger, pool)
    _collect_numbers_recursive(profile, pool)
    if stats_report:
        _collect_numbers_recursive(stats_report.get("correlation_matrix", {}), pool)
    pool.add(float(len(chart_paths)))
    if ledger.get("cleaning_audit"):
        pool.add(float(len(ledger["cleaning_audit"].get("steps", []))))
        # Allow before/after row, missing, and quality sub-score differences
        b_info = ledger["cleaning_audit"].get("before", {})
        a_info = ledger["cleaning_audit"].get("after", {})
        pool.add(float(abs(b_info.get("rows", 0) - a_info.get("rows", 0))))
        pool.add(float(abs(b_info.get("missing_cells", 0) - a_info.get("missing_cells", 0))))
        bq = b_info.get("quality_score", {})
        aq = a_info.get("quality_score", {})
        for k in bq:
            if k in aq:
                pool.add(round(abs(float(aq[k]) - float(bq[k])), 4))
    if ledger.get("ml_benchmark"):
        pool.add(float(len(ledger["ml_benchmark"].get("leaderboard", []))))
        cm = ledger["ml_benchmark"].get("confusion_matrix")
        if cm:
            _collect_numbers_recursive(cm, pool)

    # Strip code blocks, image filenames, markdown headings, and dates before number auditing
    cleaned_text = re.sub(r"```.*?```", " ", report_md, flags=re.DOTALL)
    cleaned_text = re.sub(r"!\[[^\]]*\]\([^)]+\)", " ", cleaned_text)
    cleaned_text = re.sub(r"^#{1,6}\s+.*$", " ", cleaned_text, flags=re.MULTILINE)
    cleaned_text = re.sub(r"\b\d{4}-\d{2}-\d{2}(?:\s+\d{2}:\d{2}:\d{2})?\b", " ", cleaned_text)
    cleaned_text = re.sub(r"SZ\d+|SX\d+|v\d+(?:\.\d+)?|图\s*\d+|表\s*\d+|Top\s*\d+|HC3|L1|L2|RFM", " ", cleaned_text)
    # Remove numbered list prefixes at line start
    cleaned_text = re.sub(r"^\s*\d+\.\s+", " ", cleaned_text, flags=re.MULTILINE)

    # Extract meaningful numeric tokens (comma numbers with optional decimals, floats, percentages, scientific)
    tokens = _NUMERIC_TOKEN_RE.findall(cleaned_text)
    verified_cnt = 0
    unverified: List[str] = []
    for tok in tokens:
        raw_num = tok.rstrip("%").replace(",", "")
        try:
            val = float(raw_num)
        except ValueError:
            continue
        if _is_number_verified(val, pool, raw_token=tok):
            verified_cnt += 1
        else:
            if tok not in unverified:
                unverified.append(tok)

    total_checked = verified_cnt + len(unverified)
    grounding_rate = round(verified_cnt / total_checked, 4) if total_checked > 0 else 1.0

    # 1. Section completeness (7 expected analytical pillars)
    section_patterns = [
        ("执行摘要", r"执行摘要|核心摘要|Executive Summary"),
        ("数据画像与质量诊断", r"数据.*画像|质量诊断|数据概览"),
        ("自动数据清洗审计", r"清洗|Cleaning"),
        ("EDA与特征工程", r"特征工程|探索性|EDA"),
        ("统计假设检验与Statsmodels", r"Statsmodels|假设检验|OLS|Logit|FDR|效应量"),
        ("机器学习多模型评估", r"机器学习|模型.*评估|模型对比|ROC-AUC|R²|RMSE"),
        ("行动建议与局限性", r"建议|行动路线|局限性|方法论"),
    ]
    matched_sections = [name for name, pat in section_patterns if re.search(pat, report_md, flags=re.IGNORECASE)]
    missing_sections = [name for name, _ in section_patterns if name not in matched_sections]
    section_completeness = round(len(matched_sections) / len(section_patterns), 4)

    # 2. Statistical rigor checks
    rigor_hits = 0
    rigor_checks = [
        r"p\s*[=<]|p-value|p\s*值",
        r"FDR|q\s*[=<]|Benjamini",
        r"Cohen|η²|Eta|Cramér|Odds Ratio|OR\s*=|效应量",
        r"Statsmodels|HC3|VIF|Logit|OLS|置信区间|95%",
        r"R²|RMSE|ROC-AUC|PR-AUC|F1|Silhouette",
    ]
    for pat in rigor_checks:
        if re.search(pat, report_md, flags=re.IGNORECASE):
            rigor_hits += 1
    statistical_rigor = round(rigor_hits / len(rigor_checks), 4)

    # 3. Chart embedding coverage & insight depth
    embedded_charts = 0
    for path in chart_paths.values():
        if Path(path).name in report_md:
            embedded_charts += 1
    chart_cov = (embedded_charts / len(chart_paths)) if chart_paths else 1.0

    has_tables = len(re.findall(r"^\|.*\|$", report_md, flags=re.MULTILINE)) >= 6
    has_roadmap = bool(re.search(r"短期|中期|长期|优先级|落地|路线图", report_md))
    word_len = len(report_md)
    depth_score = (
        0.35 * chart_cov
        + 0.25 * (1.0 if has_tables else 0.3)
        + 0.20 * (1.0 if has_roadmap else 0.3)
        + 0.20 * min(word_len / 2800.0, 1.0)
    )
    insight_depth = round(min(depth_score, 1.0), 4)

    overall_score = round(
        100.0
        * (
            0.35 * grounding_rate
            + 0.25 * section_completeness
            + 0.20 * statistical_rigor
            + 0.20 * insight_depth
        ),
        2,
    )

    issues: List[str] = []
    if len(unverified) > 1 or grounding_rate < 0.98:
        issues.append(f"存在 {len(unverified)} 个未在 Evidence Ledger 中匹配到的数值: {unverified[:8]}")
    if missing_sections:
        issues.append(f"缺失核心章节: {', '.join(missing_sections)}")
    if chart_paths and embedded_charts < len(chart_paths):
        issues.append(f"仅嵌入 {embedded_charts}/{len(chart_paths)} 张生成图表，请补全全部图表引用与解读。")
    if statistical_rigor < 0.80:
        issues.append("统计严谨性不足：请补充 FDR 校正、效应量指标及 Statsmodels 回归/置信区间诊断。")

    passed = (
        grounding_rate >= 0.98
        and len(unverified) <= 1
        and section_completeness >= 0.85
        and statistical_rigor >= 0.80
        and chart_cov >= 0.99
    )
    revision_instructions = (
        "所有质量与防幻觉审校指标均已通过。"
        if passed
        else "请按以下审校意见修订报告：" + "；".join(issues)
    )

    return CriticAssessment(
        passed=passed,
        grounding_rate=grounding_rate,
        section_completeness=section_completeness,
        statistical_rigor=statistical_rigor,
        insight_depth=insight_depth,
        overall_score=overall_score,
        unverified_numbers=unverified[:12],
        issues=issues,
        revision_instructions=revision_instructions,
    )

"""Automated unit and end-to-end integration tests for DataPulse-Agent."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from datapulse.config import AgentConfig
from datapulse.graph import DataPulseAgent
from datapulse.llm_client import DeepSeekClient
from datapulse.report.ledger import evaluate_report_quality
from datapulse.tools.profiler import load_dataframe


def _make_synthetic_commerce_csv(path: Path, n: int = 800) -> Path:
    rng = np.random.default_rng(42)
    dates = pd.date_range("2025-01-01", periods=n, freq="2h")
    qty = rng.integers(1, 25, size=n).astype(float)
    price = np.round(rng.lognormal(mean=2.0, sigma=0.6, size=n), 2)
    inv = [f"INV{10000 + i // 3}" for i in range(n)]
    # Inject dirty data: cancellations, negative qty, duplicates, missing customer IDs, extreme outliers
    for idx in range(0, 30):
        inv[idx] = f"C{10000 + idx}"
        qty[idx] = -abs(qty[idx])
    qty[40] = 5000.0
    cust = [f"CUST{rng.integers(1, 120)}" if rng.random() > 0.2 else None for _ in range(n)]
    countries = rng.choice(["United Kingdom", "Germany", "France", "Netherlands"], size=n, p=[0.75, 0.1, 0.1, 0.05])
    df = pd.DataFrame(
        {
            "InvoiceNo": inv,
            "StockCode": [f"SKU{rng.integers(100, 300)}" for _ in range(n)],
            "Quantity": qty,
            "InvoiceDate": dates.astype(str),
            "UnitPrice": price,
            "CustomerID": cust,
            "Country": countries,
        }
    )
    # Add 15 exact duplicates
    df = pd.concat([df, df.iloc[:15]], ignore_index=True)
    df.to_csv(path, index=False)
    return path


def _make_synthetic_classification_csv(path: Path, n: int = 900) -> Path:
    rng = np.random.default_rng(7)
    age = rng.integers(20, 75, size=n)
    balance = np.round(rng.normal(1500, 1200, size=n), 2)
    duration = np.round(rng.exponential(220, size=n), 1)
    campaign = rng.integers(1, 10, size=n)
    job = rng.choice(["admin", "technician", "management", "blue-collar", "unknown"], size=n, p=[0.25, 0.25, 0.2, 0.2, 0.1])
    contact = rng.choice(["cellular", "telephone", "unknown"], size=n, p=[0.6, 0.2, 0.2])
    logits = -2.6 + 0.006 * duration + 0.0003 * balance - 0.12 * campaign + (contact == "cellular") * 0.8
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = np.where(rng.random(n) < probs, "yes", "no")
    df = pd.DataFrame(
        {
            "age": age,
            "job": job,
            "balance": balance,
            "contact": contact,
            "duration": duration,
            "campaign": campaign,
            "y": y,
        }
    )
    df.to_csv(path, index=False)
    return path


def test_end_to_end_commerce_regression_v3(tmp_path: Path) -> None:
    csv_path = _make_synthetic_commerce_csv(tmp_path / "commerce.csv")
    out_dir = tmp_path / "out_commerce"
    cfg = AgentConfig(use_llm=False, pipeline_version="v3_full_agent", output_dir=out_dir, export_pdf=True)
    agent = DataPulseAgent(config=cfg)
    res = agent.run(csv_path, dataset_name="Synthetic Commerce")

    assert res["inferred_task"] == "regression"
    assert res["inferred_target"] == "TotalAmount"
    assert res["cleaning_audit"]["cancelled_removed"] >= 30
    assert res["cleaning_audit"]["duplicates_removed"] >= 15
    assert res["cleaning_audit"]["after"]["quality_score"]["overall"] > res["cleaning_audit"]["before"]["quality_score"]["overall"]
    assert res["stats_report"]["statsmodels_econometric"]["model_type"].startswith("Statsmodels OLS")
    assert len(res["ml_report"]["leaderboard"]) >= 3
    assert len(res["chart_paths"]) >= 5
    assert res["critic_result"]["passed"] is True
    assert res["critic_result"]["grounding_rate"] >= 0.95
    assert Path(res["markdown_report_path"]).exists()
    assert Path(res["pdf_report_path"]).exists()
    assert Path(res["pdf_report_path"]).stat().st_size > 10_000


def test_end_to_end_binary_classification_v3(tmp_path: Path) -> None:
    csv_path = _make_synthetic_classification_csv(tmp_path / "bank.csv")
    out_dir = tmp_path / "out_bank"
    cfg = AgentConfig(use_llm=False, pipeline_version="v3_full_agent", target_column="y", output_dir=out_dir, export_pdf=True)
    agent = DataPulseAgent(config=cfg)
    res = agent.run(csv_path, dataset_name="Synthetic Bank")

    assert res["inferred_task"] == "binary_classification"
    assert res["cleaning_audit"]["sentinel_cells_resolved"] > 50
    assert res["stats_report"]["significant_after_fdr_005"] >= 1
    assert "Logit" in res["stats_report"]["statsmodels_econometric"]["model_type"]
    assert res["ml_report"]["best_metric_name"] == "ROC-AUC"
    assert res["ml_report"]["best_metric_value"] > 0.65
    assert res["critic_result"]["passed"] is True


def test_v1_baseline_vs_v3_and_hallucination_guard(tmp_path: Path) -> None:
    csv_path = _make_synthetic_classification_csv(tmp_path / "bank.csv")
    res_v1 = DataPulseAgent(
        config=AgentConfig(use_llm=False, pipeline_version="v1_baseline", target_column="y", output_dir=tmp_path / "v1", export_pdf=False)
    ).run(csv_path)
    res_v3 = DataPulseAgent(
        config=AgentConfig(use_llm=False, pipeline_version="v3_full_agent", target_column="y", output_dir=tmp_path / "v3", export_pdf=False)
    ).run(csv_path)

    eval_v1 = evaluate_report_quality(res_v1["report_markdown"], res_v1["evidence_ledger"], res_v1["profile"], None, {})
    eval_v3 = res_v3["critic_result"]
    assert eval_v3["overall_score"] > eval_v1.overall_score + 15.0

    # Inject fabricated numbers -> Critic must detect them
    fabricated = res_v3["report_markdown"] + "\n虚假测试：模型准确率达到 99.91%，收益提升 87,654.32 元。\n"
    halluc_check = evaluate_report_quality(
        fabricated, res_v3["evidence_ledger"], res_v3["profile"], res_v3["stats_report"], res_v3["chart_paths"]
    )
    assert any("99.91" in n or "87,654.32" in n for n in halluc_check.unverified_numbers)


def test_critic_precision_aware_hallucination_guard() -> None:
    """Critic should accept legitimate rounding & audit-string numbers while catching subtle decimal hallucinations."""
    ledger = {
        "cleaning_audit": {
            "steps": [{"step": "Exact Deduplication", "detail": "Removed 5,268 exact duplicate rows (0.97%)."}]
        },
        "feature_engineering": {
            "created_features": [
                {"name": "log1p_x", "rationale": "Log1p stabilization for heavy-tailed `x` (raw skewness=2.47)"}
            ]
        },
        "statistical_analysis": {"hypothesis_tests": [{"p_value": 1.2e-20, "effect_size": 0.4123}]},
        "ml_benchmark": {"best_metric_value": 0.9317, "leaderboard": [{"roc_auc": 0.9317}]},
    }
    valid_md = (
        "## 执行摘要\n数据清洗剔除 5,268 行重复（占比 0.97%），原始偏度为 2.47。\n"
        "## 数据画像与质量诊断\n## 自动数据清洗审计\n## 探索性分析与特征工程\n"
        "## 统计假设检验与Statsmodels\n假设检验 p < 0.0001（FDR 校正，Cohen's d = 0.41，Statsmodels 95% 置信区间）。\n"
        "## 机器学习多模型评估\n最优模型 ROC-AUC = 0.93（精确值 0.9317）。\n"
        "## 行动建议与局限性\n短期与中期落地路线图。\n"
    )
    ok = evaluate_report_quality(valid_md, ledger, {}, ledger["statistical_analysis"], {})
    assert ok.unverified_numbers == []
    assert ok.grounding_rate == 1.0

    # Subtle small-decimal hallucinations that would slip past a coarse ±0.055 tolerance must be caught
    subtle_fake = valid_md + "\n补充结论：子群 ROC-AUC 达 0.9612，次要检验 p = 0.0321，基线误差 0.0042。\n"
    bad = evaluate_report_quality(subtle_fake, ledger, {}, ledger["statistical_analysis"], {})
    assert "0.9612" in bad.unverified_numbers
    assert "0.0321" in bad.unverified_numbers
    assert "0.0042" in bad.unverified_numbers
    assert bad.passed is False


def test_deepseek_client_resilience_and_content_normalization() -> None:
    """DeepSeekClient should strip reasoning traces, handle structured content, and fall back safely on API errors."""
    client = DeepSeekClient(AgentConfig(use_llm=False))

    class _FakeResponse:
        def __init__(self, content):
            self.content = content

    class _FakeBackend:
        def __init__(self, responses):
            self._responses = list(responses)

        def invoke(self, _messages):
            item = self._responses.pop(0)
            if isinstance(item, Exception):
                raise item
            return _FakeResponse(item)

    client._client = _FakeBackend(
        [
            RuntimeError("rate limit exceeded"),
            [
                {"type": "reasoning", "text": "internal scratchpad 99.99%"},
                {"type": "text", "text": "<think>hidden thought</think>\nFinal verified summary."},
            ],
            "```json\n{\"drop_duplicates\": true, \"iqr_multiplier\": 2.5}\n```",
            "[1, 2, 3]",
        ]
    )

    assert client.invoke_text("sys", "usr") is None
    assert client.last_error == "RuntimeError: rate limit exceeded"
    assert client.invoke_text("sys", "usr") == "Final verified summary."
    assert client.last_error is None
    assert client.invoke_json("sys", "usr") == {"drop_duplicates": True, "iqr_multiplier": 2.5}
    assert client.invoke_json("sys", "usr") is None
    assert client.calls_count == 4


def _make_synthetic_multiclass_edge_csv(path: Path, n: int = 600) -> Path:
    rng = np.random.default_rng(123)
    tier = rng.choice(["low", "medium", "high"], size=n, p=[0.4, 0.35, 0.25])
    base = np.where(tier == "low", 20.0, np.where(tier == "medium", 55.0, 90.0))
    score = np.round(base + rng.normal(0.0, 8.0, size=n), 2)
    tenure = np.where(tier == "low", rng.integers(1, 12, size=n), np.where(tier == "medium", rng.integers(8, 28, size=n), rng.integers(20, 60, size=n)))
    channel = np.where(
        tier == "high",
        rng.choice(["enterprise", "partner", "web"], size=n, p=[0.7, 0.2, 0.1]),
        np.where(
            tier == "medium",
            rng.choice(["enterprise", "partner", "web"], size=n, p=[0.2, 0.6, 0.2]),
            rng.choice(["enterprise", "partner", "web"], size=n, p=[0.1, 0.2, 0.7]),
        ),
    )
    df = pd.DataFrame(
        {
            "score": score,
            "tenure_months": tenure,
            "channel": channel,
            "all_null_col": [np.nan] * n,
            "all_sentinel_col": ["unknown"] * n,
            "zero_var_num": [42.0] * n,
            "zero_var_cat": ["FIXED"] * n,
            "tier": tier,
        }
    )
    df.to_csv(path, index=False)
    return path


def test_edge_cases_all_null_zero_variance_and_multiclass(tmp_path: Path) -> None:
    """Pipeline should drop all-null/all-sentinel/zero-variance columns and run multiclass stats & ML explainability."""
    csv_path = _make_synthetic_multiclass_edge_csv(tmp_path / "multiclass_edge.csv")
    out_dir = tmp_path / "out_mc"
    cfg = AgentConfig(use_llm=False, pipeline_version="v3_full_agent", target_column="tier", output_dir=out_dir, export_pdf=False)
    agent = DataPulseAgent(config=cfg)
    res = agent.run(csv_path, dataset_name="Synthetic Multiclass Edge")

    assert res["inferred_task"] == "multiclass_classification"
    assert "all_null_col" in res["cleaning_audit"]["dropped_columns"]
    assert "all_sentinel_col" in res["cleaning_audit"]["dropped_columns"]
    assert "zero_var_num" in res["cleaning_audit"]["constant_columns_dropped"]
    assert "zero_var_cat" in res["cleaning_audit"]["constant_columns_dropped"]
    assert res["stats_report"]["total_hypothesis_tests"] >= 2
    assert res["stats_report"]["significant_after_fdr_005"] >= 1
    assert res["ml_report"]["n_classes"] == 3
    assert res["ml_report"]["best_metric_name"] == "F1-Macro"
    assert res["ml_report"]["best_metric_value"] > 0.65
    assert len(res["ml_report"]["feature_importances"]) >= 2
    assert res["critic_result"]["passed"] is True


def test_load_dataframe_gbk_tsv_pipe_and_quoted_delimiters(tmp_path: Path) -> None:
    """load_dataframe should decode GBK/GB18030 Chinese CSVs and sniff TSV, pipe, and quoted-header delimiters."""
    # 1. GBK-encoded Chinese CSV (previously corrupted by latin1 before gbk)
    gbk_csv = tmp_path / "chinese_gbk.csv"
    gbk_csv.write_bytes("编号,城市,金额\n1,北京,128.5\n2,上海,256.0\n3,深圳,310.2\n".encode("gbk"))
    df_gbk = load_dataframe(gbk_csv)
    assert list(df_gbk.columns) == ["编号", "城市", "金额"]
    assert df_gbk["城市"].tolist() == ["北京", "上海", "深圳"]

    # 2. GBK CSV with pure-ASCII header and Chinese body rows
    gbk_ascii_hdr = tmp_path / "ascii_header_gbk.csv"
    gbk_ascii_hdr.write_bytes("id,region,amount\n1,华东,100\n2,华南,200\n".encode("gbk"))
    df_gbk2 = load_dataframe(gbk_ascii_hdr)
    assert df_gbk2["region"].tolist() == ["华东", "华南"]

    # 3. Tab-delimited TSV with embedded commas inside text values
    tsv_path = tmp_path / "metrics.tsv"
    tsv_path.write_text('id\tdesc\tscore\n1\t"alpha, beta, gamma"\t91.5\n2\t"delta, epsilon"\t84.0\n', encoding="utf-8")
    df_tsv = load_dataframe(tsv_path)
    assert list(df_tsv.columns) == ["id", "desc", "score"]
    assert len(df_tsv) == 2
    assert df_tsv.loc[0, "desc"] == "alpha, beta, gamma"

    # 4. Pipe-delimited file
    pipe_path = tmp_path / "records.csv"
    pipe_path.write_text("id|category|value\n1|A|10\n2|B|20\n", encoding="utf-8")
    df_pipe = load_dataframe(pipe_path)
    assert list(df_pipe.columns) == ["id", "category", "value"]
    assert df_pipe["value"].tolist() == [10, 20]

    # 5. Semicolon CSV whose quoted header contains more commas than semicolons
    semi_path = tmp_path / "quoted_semi.csv"
    semi_path.write_text('"Sales, Q1, Total";Region;Amount\n100;North;500\n200;South;600\n', encoding="utf-8")
    df_semi = load_dataframe(semi_path)
    assert list(df_semi.columns) == ["Sales, Q1, Total", "Region", "Amount"]
    assert df_semi["Amount"].tolist() == [500, 600]

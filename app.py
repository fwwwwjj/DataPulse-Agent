"""Streamlit Interactive Web Deployment for DataPulse-Agent.

Upload any CSV (or select a preloaded benchmark dataset), run the LangGraph + DeepSeek
multi-stage data analysis agent, inspect interactive audit panels, and download
publication-ready Markdown & PDF reports with one click.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from datapulse.config import AgentConfig
from datapulse.graph import DataPulseAgent


ROOT_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="DataPulse-Agent | AI 大规模数据分析代理",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main-header {
        background: linear-gradient(120deg, #102A43 0%, #1B4F72 55%, #17A589 100%);
        padding: 1.4rem 1.8rem;
        border-radius: 12px;
        color: white;
        margin-bottom: 1.2rem;
    }
    .main-header h1 { color: white; margin: 0 0 0.35rem 0; font-size: 1.85rem; }
    .main-header p { color: #E6F2FA; margin: 0; font-size: 0.96rem; }
    .metric-card {
        background: #F7FAFC;
        border-left: 4px solid #1B4F72;
        padding: 0.8rem 1rem;
        border-radius: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="main-header">
        <h1>📊 DataPulse-Agent：AI 驱动的大规模数据分析代理</h1>
        <p>LangGraph 多阶段状态机 × DeepSeek 大模型 × Pandas / SciPy / Statsmodels / Scikit-learn × 数值防幻觉自检反思 × Markdown & PDF 一键导出</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# Sidebar Configuration
# ------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ 运行配置")
    data_source = st.radio(
        "选择数据来源",
        ["上传自定义 CSV 文件", "内置示例 / 基准数据集"],
        index=0,
    )

    uploaded_file = None
    selected_builtin = None
    if data_source == "上传自定义 CSV 文件":
        uploaded_file = st.file_uploader(
            "上传 CSV / TSV / Excel / Parquet 文件（支持大规模表格）",
            type=["csv", "tsv", "xlsx", "parquet"],
        )
    else:
        candidates = {}
        for label, rel in [
            ("UCI Bank Marketing Full (45,211 行)", "data/raw/bank_marketing_full.csv"),
            ("UCI Online Retail (541,909 行)", "data/raw/online_retail.csv"),
            ("内置电商演示集 (sample_ecommerce.csv)", "data/sample_ecommerce.csv"),
        ]:
            p = ROOT_DIR / rel
            if p.exists():
                candidates[label] = p
        if candidates:
            choice = st.selectbox("选择本地数据集", list(candidates.keys()))
            selected_builtin = candidates[choice]
        else:
            st.warning("本地暂无基准数据集，请先上传 CSV 或运行 scripts/download_datasets.py。")

    st.divider()
    st.subheader("🤖 DeepSeek Agent 配置")
    pipeline_version = st.selectbox(
        "Pipeline 迭代版本",
        ["v3_full_agent", "v2_tool_augmented", "v1_baseline"],
        index=0,
        help="v3 启用完整 LangGraph 清洗 + 特征工程 + Statsmodels + ML + 数值防幻觉 Critic 反思闭环",
    )
    deepseek_model = st.selectbox(
        "DeepSeek 模型",
        ["deepseek-chat", "deepseek-reasoner"],
        index=0,
    )
    api_key_input = st.text_input(
        "DEEPSEEK_API_KEY（可选，留空自动使用离线核验引擎）",
        type="password",
        placeholder="sk-...",
    )
    target_col_input = st.text_input(
        "目标分析列（可选，留空由 Agent 自动推断）",
        placeholder="例如 y / TotalAmount / churn",
    )
    export_pdf = st.checkbox("同步生成出版级中文 PDF 报告", value=True)
    run_btn = st.button("🚀 启动全自动分析代理", type="primary", use_container_width=True)

    st.divider()
    st.caption("《大模型原理与技术》2026 方向 06：数据处理及统计\n作者：SZ2608016 樊伟杰 & SZ2608026 王宏远")

# ------------------------------------------------------------------
# Main Execution Flow
# ------------------------------------------------------------------
if run_btn:
    dataset_path: Path | None = None
    dataset_name = "UploadedDataset"
    tmp_dir = Path(tempfile.mkdtemp(prefix="datapulse_"))

    if uploaded_file is not None:
        dataset_path = tmp_dir / uploaded_file.name
        dataset_path.write_bytes(uploaded_file.getvalue())
        dataset_name = Path(uploaded_file.name).stem
    elif selected_builtin is not None:
        dataset_path = selected_builtin
        dataset_name = selected_builtin.stem

    if dataset_path is None:
        st.error("请先上传 CSV 文件或在左侧选择一个基准数据集。")
    else:
        out_dir = tmp_dir / "output"
        cfg = AgentConfig(
            deepseek_api_key=api_key_input.strip() if api_key_input.strip() else AgentConfig().deepseek_api_key,
            deepseek_model=deepseek_model,
            pipeline_version=pipeline_version,
            target_column=target_col_input.strip() or None,
            output_dir=out_dir,
            export_pdf=export_pdf,
        )

        status_box = st.status("正在运行 LangGraph 多阶段数据分析代理...", expanded=True)
        trace_log = []

        def _on_progress(node: str, summary: str, elapsed: float) -> None:
            trace_log.append((node, summary, elapsed))
            status_box.write(f"✅ **`{node}`** ({elapsed:.2f}s) — {summary}")

        agent = DataPulseAgent(config=cfg, progress_callback=_on_progress)
        result = agent.run(dataset_path, dataset_name=dataset_name)
        status_box.update(label="🎉 全流程自动分析与报告生成完成！", state="complete", expanded=False)
        st.session_state["last_result"] = result

if "last_result" in st.session_state:
    res = st.session_state["last_result"]
    prof = res.get("profile", {})
    clean = res.get("cleaning_audit", {})
    stat = res.get("stats_report", {})
    ml = res.get("ml_report", {})
    critic = res.get("critic_result", {})

    # KPI Metric Row
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("原始样本量", f"{prof.get('n_rows', 0):,}", f"{prof.get('n_cols', 0)} 列")
    c2.metric(
        "数据质量得分",
        f"{clean.get('after', {}).get('quality_score', {}).get('overall', prof.get('quality_score', {}).get('overall', 0)):.1f}",
        f"+{clean.get('quality_gain', 0):.1f}" if clean else "Raw",
    )
    c3.metric(
        "FDR 显著假设检验",
        f"{stat.get('significant_after_fdr_005', 0)}/{stat.get('total_hypothesis_tests', 0)}" if stat else "—",
        "q < 0.05",
    )
    c4.metric(
        f"最优模型 ({ml.get('best_metric_name', 'Metric')})" if ml else "预测模型",
        f"{ml.get('best_metric_value', 0):.4f}" if ml else "—",
        ml.get("best_model", "")[:22] if ml else "",
    )
    c5.metric(
        "Critic 审校得分",
        f"{critic.get('overall_score', 0):.1f}/100" if critic else "N/A",
        f"核验率 {critic.get('grounding_rate', 0)*100:.1f}%" if critic else "",
    )

    # One-click Download Bar
    dl1, dl2, dl3 = st.columns(3)
    md_path = Path(res["markdown_report_path"])
    dl1.download_button(
        "⬇️ 下载 Markdown 报告 (.md)",
        data=md_path.read_bytes(),
        file_name=f"{res['dataset_name']}_report.md",
        mime="text/markdown",
        use_container_width=True,
    )
    if res.get("pdf_report_path") and Path(res["pdf_report_path"]).exists():
        pdf_path = Path(res["pdf_report_path"])
        dl2.download_button(
            "⬇️ 下载出版级 PDF 报告 (.pdf)",
            data=pdf_path.read_bytes(),
            file_name=f"{res['dataset_name']}_report.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
    ledger_path = Path(res["ledger_json_path"])
    dl3.download_button(
        "⬇️ 下载核验证据账本 (.json)",
        data=ledger_path.read_bytes(),
        file_name=f"{res['dataset_name']}_evidence_ledger.json",
        mime="application/json",
        use_container_width=True,
    )

    # Detailed Inspection Tabs
    tab_report, tab_charts, tab_stats, tab_ml, tab_trace = st.tabs(
        ["📄 完整分析报告", "📈 可视化图廊", "📐 统计检验与 Statsmodels", "🤖 机器学习基准", "🔍 LangGraph 轨迹与 Critic 审计"]
    )

    with tab_report:
        st.markdown(res["report_markdown"])

    with tab_charts:
        charts = res.get("chart_paths", {})
        captions = res.get("chart_captions", {})
        if not charts:
            st.info("当前运行模式未生成图表（v1 Baseline 不含可视化模块）。")
        else:
            for key, path_str in charts.items():
                if Path(path_str).exists():
                    st.image(path_str, caption=captions.get(key, key), use_container_width=True)

    with tab_stats:
        if stat:
            st.subheader("SciPy 参数 / 非参数假设检验（含 Benjamini-Hochberg FDR 校正）")
            if stat.get("hypothesis_tests"):
                st.dataframe(pd.DataFrame(stat["hypothesis_tests"]), use_container_width=True)
            st.subheader("Statsmodels 计量回归系数与 VIF 共线性诊断")
            sm_res = stat.get("statsmodels_econometric", {})
            if sm_res.get("coefficients"):
                st.dataframe(pd.DataFrame(sm_res["coefficients"]), use_container_width=True)
            else:
                st.json(sm_res)
        else:
            st.info("未运行统计检验模块。")

    with tab_ml:
        if ml and ml.get("leaderboard"):
            st.subheader("多模型无泄漏 Pipeline 基准排行榜")
            st.dataframe(pd.DataFrame(ml["leaderboard"]), use_container_width=True)
            if ml.get("feature_importances"):
                st.subheader("置换特征重要性（Permutation Importance）")
                st.dataframe(pd.DataFrame(ml["feature_importances"]), use_container_width=True)
        else:
            st.info("未运行机器学习建模模块。")

    with tab_trace:
        st.subheader("LangGraph StateGraph 节点执行追踪")
        st.dataframe(pd.DataFrame(res.get("execution_trace", [])), use_container_width=True)
        if critic:
            st.subheader("Critic 防幻觉与质量审校详情")
            st.json(critic)
else:
    st.info("👈 请在左侧边栏上传任意 CSV 文件或选择内置大规模基准数据集，然后点击 **“🚀 启动全自动分析代理”**。")
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.markdown("### 🧹 自动治理与特征工程\n自动检测缺失值、哨兵字符串、退单异常与 3×IQR 极端值，构造时间周期、对数平滑与 RFM 行为特征。")
    with col_b:
        st.markdown("### 📐 Statsmodels 计量与检验\n自动执行 Welch t、Mann-Whitney、ANOVA、Kruskal-Wallis、卡方检验（统一 BH-FDR 校正）及 HC3 稳健 OLS / Logit 回归。")
    with col_c:
        st.markdown("### 🛡️ 数值防幻觉 Critic 闭环\n基于 LangGraph 条件回边构建 Evidence Ledger 核验机制，自动拦截编造数值，一键导出高颜值 Markdown & PDF 报告。")

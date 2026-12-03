"""LangGraph StateGraph Orchestrator for DataPulse-Agent.

Architecture (v3_full_agent):
  profile_data -> plan_and_clean -> engineer_features -> statistical_analysis
               -> ml_modeling -> generate_visualizations -> write_report
               -> critic_verify --(revise if issues & rev < max)--> write_report
                                --(pass / max reached)------------> export_artifacts -> END

Supports v1_baseline & v2_tool_augmented routing for controlled iterative ablation experiments.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from langgraph.graph import END, StateGraph
import pandas as pd

from datapulse.config import AgentConfig
from datapulse.llm_client import DeepSeekClient
from datapulse.prompts import PLANNER_SYSTEM_PROMPT_V3, PLANNER_USER_PROMPT_V3
from datapulse.report.exporter import export_markdown_to_pdf
from datapulse.report.ledger import build_evidence_ledger, evaluate_report_quality
from datapulse.report.writer import generate_report_markdown
from datapulse.state import AnalysisState, CleaningStrategy
from datapulse.tools.cleaner import build_heuristic_strategy, clean_dataset
from datapulse.tools.feature_engineer import engineer_features
from datapulse.tools.ml_engine import run_ml_benchmark
from datapulse.tools.profiler import load_dataframe, profile_dataset
from datapulse.tools.stats_engine import run_statistical_analysis
from datapulse.tools.visualizer import generate_all_charts


class DataPulseAgent:
    """High-level facade wrapping the compiled LangGraph StateGraph."""

    def __init__(
        self,
        config: Optional[AgentConfig] = None,
        progress_callback: Optional[Callable[[str, str, float], None]] = None,
    ) -> None:
        self.config = config or AgentConfig()
        self.llm = DeepSeekClient(self.config)
        self.progress_callback = progress_callback
        # Transient in-memory cache (avoids duplicating large DataFrames inside LangGraph state snapshots)
        self._raw_df: Optional[pd.DataFrame] = None
        self._clean_df: Optional[pd.DataFrame] = None
        self._feat_df: Optional[pd.DataFrame] = None
        self._ml_diagnostics: Dict[str, Any] = {}
        self.graph = self._build_graph()

    def _emit(self, node: str, summary: str, elapsed: float) -> Dict[str, Any]:
        entry = {"node": node, "summary": summary, "elapsed_sec": round(elapsed, 2)}
        if self.progress_callback:
            self.progress_callback(node, summary, entry["elapsed_sec"])
        return entry

    # ------------------------------------------------------------------
    # LangGraph Nodes
    # ------------------------------------------------------------------

    def _node_profile_data(self, state: AnalysisState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        df = load_dataframe(state["dataset_path"])
        self._raw_df = df
        profile = profile_dataset(
            df,
            dataset_name=state["dataset_name"],
            user_target=state.get("target_column"),
        )
        elapsed = time.perf_counter() - t0
        trace = list(state.get("execution_trace", []))
        trace.append(
            self._emit(
                "profile_data",
                f"Scanned {profile['n_rows']:,} rows × {profile['n_cols']} cols; "
                f"raw quality={profile['quality_score']['overall']:.1f}/100; "
                f"task={profile['inferred_task']} (target={profile['inferred_target']})",
                elapsed,
            )
        )
        return {
            "profile": profile,
            "inferred_task": profile["inferred_task"],
            "inferred_target": profile["inferred_target"],
            "execution_trace": trace,
            "llm_backend_used": self.llm.backend_label,
        }

    def _node_plan_and_clean(self, state: AnalysisState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        profile = state["profile"]
        strategy = build_heuristic_strategy(profile)

        # In v3 with live DeepSeek API, invoke DeepSeek Planner Prompt to refine cleaning policy
        if state.get("pipeline_version") == "v3_full_agent" and self.llm.is_live:
            compact_prof = {
                "n_rows": profile["n_rows"],
                "n_cols": profile["n_cols"],
                "missing_cell_pct": profile["missing_cell_pct"],
                "duplicate_pct": profile["duplicate_pct"],
                "sentinel_cell_pct": profile["sentinel_cell_pct"],
                "cancelled_invoice_rows": profile["cancelled_invoice_rows"],
                "commerce_schema": profile["commerce_schema"],
                "inferred_task": profile["inferred_task"],
                "inferred_target": profile["inferred_target"],
            }
            plan_json = self.llm.invoke_json(
                PLANNER_SYSTEM_PROMPT_V3,
                PLANNER_USER_PROMPT_V3.format(profile_json=json.dumps(compact_prof, ensure_ascii=False)),
            )
            if plan_json:
                try:
                    strategy = CleaningStrategy(**plan_json)
                except Exception:
                    pass

        assert self._raw_df is not None
        cleaned_df, audit = clean_dataset(
            self._raw_df,
            profile=profile,
            strategy=strategy,
            target_column=state.get("inferred_target"),
        )
        self._clean_df = cleaned_df
        elapsed = time.perf_counter() - t0
        trace = list(state.get("execution_trace", []))
        trace.append(
            self._emit(
                "plan_and_clean",
                f"Retained {audit['after']['rows']:,}/{audit['before']['rows']:,} rows "
                f"({audit['rows_retained_pct']:.1f}%); quality {audit['before']['quality_score']['overall']:.1f} "
                f"-> {audit['after']['quality_score']['overall']:.1f} (+{audit['quality_gain']:.1f})",
                elapsed,
            )
        )
        return {
            "cleaning_strategy": strategy.model_dump(),
            "cleaning_audit": audit,
            "execution_trace": trace,
            "llm_calls_count": self.llm.calls_count,
        }

    def _node_engineer_features(self, state: AnalysisState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        assert self._clean_df is not None
        feat_df, feat_report = engineer_features(
            self._clean_df,
            profile=state["profile"],
            target_column=state.get("inferred_target"),
            task=state.get("inferred_task", "regression"),
            max_sample_rows=min(self.config.max_stat_rows, 60_000),
            random_state=self.config.random_state,
        )
        self._feat_df = feat_df
        elapsed = time.perf_counter() - t0
        trace = list(state.get("execution_trace", []))
        trace.append(
            self._emit(
                "engineer_features",
                f"Created {feat_report['n_created_features']} engineered features -> "
                f"{feat_report['total_features_after_engineering']} total columns",
                elapsed,
            )
        )
        return {"feature_report": feat_report, "execution_trace": trace}

    def _node_statistical_analysis(self, state: AnalysisState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        assert self._feat_df is not None
        stats_report = run_statistical_analysis(
            self._feat_df,
            profile=state["profile"],
            feature_report=state.get("feature_report", {}),
            target_column=state.get("inferred_target"),
            task=state.get("inferred_task", "regression"),
            max_rows=self.config.max_stat_rows,
            random_state=self.config.random_state,
        )
        elapsed = time.perf_counter() - t0
        trace = list(state.get("execution_trace", []))
        trace.append(
            self._emit(
                "statistical_analysis",
                f"Executed {stats_report['total_hypothesis_tests']} hypothesis tests "
                f"({stats_report['significant_after_fdr_005']} FDR-significant) + "
                f"{stats_report['statsmodels_econometric'].get('model_type', 'None')}",
                elapsed,
            )
        )
        return {"stats_report": stats_report, "execution_trace": trace}

    def _node_ml_modeling(self, state: AnalysisState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        assert self._feat_df is not None
        ml_report, ml_diag = run_ml_benchmark(
            self._feat_df,
            profile=state["profile"],
            feature_report=state.get("feature_report", {}),
            target_column=state.get("inferred_target"),
            task=state.get("inferred_task", "regression"),
            max_rows=self.config.max_ml_rows,
            random_state=self.config.random_state,
        )
        self._ml_diagnostics = ml_diag
        elapsed = time.perf_counter() - t0
        trace = list(state.get("execution_trace", []))
        trace.append(
            self._emit(
                "ml_modeling",
                f"Benchmarked {len(ml_report.get('leaderboard', []))} models; "
                f"best={ml_report.get('best_model')} "
                f"({ml_report.get('best_metric_name')}={ml_report.get('best_metric_value')})",
                elapsed,
            )
        )
        return {"ml_report": ml_report, "execution_trace": trace}

    def _node_generate_visualizations(self, state: AnalysisState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        assert self._feat_df is not None
        charts_dir = Path(state["output_dir"]) / "charts"
        chart_paths, chart_captions = generate_all_charts(
            df=self._feat_df,
            profile=state["profile"],
            cleaning_audit=state.get("cleaning_audit", {}),
            stats_report=state.get("stats_report", {}),
            ml_report=state.get("ml_report", {}),
            ml_diagnostics=self._ml_diagnostics,
            target_column=state.get("inferred_target"),
            task=state.get("inferred_task", "regression"),
            charts_dir=charts_dir,
            font_path=self.config.cjk_font_path,
        )
        elapsed = time.perf_counter() - t0
        trace = list(state.get("execution_trace", []))
        trace.append(
            self._emit(
                "generate_visualizations",
                f"Rendered {len(chart_paths)} publication-quality charts to {charts_dir}",
                elapsed,
            )
        )
        return {
            "chart_paths": chart_paths,
            "chart_captions": chart_captions,
            "execution_trace": trace,
        }

    def _node_write_report(self, state: AnalysisState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        chart_paths = state.get("chart_paths", {})
        chart_captions = state.get("chart_captions", {})
        ledger = build_evidence_ledger(
            dataset_name=state["dataset_name"],
            profile=state["profile"],
            cleaning_audit=state.get("cleaning_audit"),
            feature_report=state.get("feature_report"),
            stats_report=state.get("stats_report"),
            ml_report=state.get("ml_report"),
            chart_paths=chart_paths,
            chart_captions=chart_captions,
            pipeline_version=state.get("pipeline_version", "v3_full_agent"),
            llm_backend=self.llm.backend_label,
        )
        prev_critic = state.get("critic_result", {})
        feedback = prev_critic.get("revision_instructions", "") if state.get("revision_count", 0) > 0 else ""
        title = self.config.report_title or f"{state['dataset_name']} 全自动化深度数据分析报告"

        md = generate_report_markdown(
            dataset_name=state["dataset_name"],
            report_title=title,
            pipeline_version=state.get("pipeline_version", "v3_full_agent"),
            profile=state["profile"],
            ledger=ledger,
            chart_paths=chart_paths,
            chart_captions=chart_captions,
            llm_client=self.llm,
            critic_feedback=feedback,
        )
        elapsed = time.perf_counter() - t0
        trace = list(state.get("execution_trace", []))
        rev_idx = state.get("revision_count", 0)
        trace.append(
            self._emit(
                "write_report",
                f"Generated report draft (rev={rev_idx}, {len(md):,} chars, backend={self.llm.backend_label})",
                elapsed,
            )
        )
        return {
            "evidence_ledger": ledger,
            "report_markdown": md,
            "execution_trace": trace,
            "llm_calls_count": self.llm.calls_count,
        }

    def _node_critic_verify(self, state: AnalysisState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        assessment = evaluate_report_quality(
            report_md=state["report_markdown"],
            ledger=state["evidence_ledger"],
            profile=state["profile"],
            stats_report=state.get("stats_report"),
            chart_paths=state.get("chart_paths", {}),
        )
        rev_count = state.get("revision_count", 0)
        history = list(state.get("critic_history", []))
        history.append({"revision": rev_count, **assessment.model_dump()})

        elapsed = time.perf_counter() - t0
        trace = list(state.get("execution_trace", []))
        trace.append(
            self._emit(
                "critic_verify",
                f"Critic passed={assessment.passed} | score={assessment.overall_score:.1f}/100 | "
                f"grounding={assessment.grounding_rate * 100:.1f}% | rigor={assessment.statistical_rigor * 100:.0f}%",
                elapsed,
            )
        )
        return {
            "critic_result": assessment.model_dump(),
            "critic_history": history,
            "revision_count": rev_count + 1,
            "execution_trace": trace,
        }

    def _node_export_artifacts(self, state: AnalysisState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        out_dir = Path(state["output_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)

        # Save Evidence Ledger JSON
        ledger_path = out_dir / "evidence_ledger.json"
        with open(ledger_path, "w", encoding="utf-8") as fh:
            json.dump(state.get("evidence_ledger", {}), fh, ensure_ascii=False, indent=2, default=str)

        # Save Markdown report
        md_path = out_dir / "report.md"
        with open(md_path, "w", encoding="utf-8") as fh:
            fh.write(state["report_markdown"])

        # Export styled PDF if enabled
        pdf_path_str: Optional[str] = None
        if state.get("export_pdf", True):
            pdf_file = out_dir / "report.pdf"
            export_markdown_to_pdf(
                markdown_text=state["report_markdown"],
                pdf_path=pdf_file,
                base_dir=out_dir,
                font_path=self.config.cjk_font_path,
            )
            pdf_path_str = str(pdf_file)

        elapsed = time.perf_counter() - t0
        trace = list(state.get("execution_trace", []))
        trace.append(
            self._emit(
                "export_artifacts",
                f"Exported report.md" + (" & report.pdf" if pdf_path_str else "") + " + evidence_ledger.json",
                elapsed,
            )
        )
        return {
            "markdown_report_path": str(md_path),
            "pdf_report_path": pdf_path_str,
            "ledger_json_path": str(ledger_path),
            "execution_trace": trace,
        }

    # ------------------------------------------------------------------
    # Conditional Edges
    # ------------------------------------------------------------------

    @staticmethod
    def _route_after_profile(state: AnalysisState) -> str:
        if state.get("pipeline_version") == "v1_baseline":
            return "write_report"
        return "plan_and_clean"

    @staticmethod
    def _route_after_write(state: AnalysisState) -> str:
        if state.get("pipeline_version") == "v3_full_agent":
            return "critic_verify"
        return "export_artifacts"

    @staticmethod
    def _route_after_critic(state: AnalysisState) -> str:
        critic = state.get("critic_result", {})
        if not critic.get("passed", True) and state.get("revision_count", 0) < state.get("max_revisions", 2):
            return "write_report"
        return "export_artifacts"

    def _build_graph(self):
        builder = StateGraph(AnalysisState)
        builder.add_node("profile_data", self._node_profile_data)
        builder.add_node("plan_and_clean", self._node_plan_and_clean)
        builder.add_node("engineer_features", self._node_engineer_features)
        builder.add_node("statistical_analysis", self._node_statistical_analysis)
        builder.add_node("ml_modeling", self._node_ml_modeling)
        builder.add_node("generate_visualizations", self._node_generate_visualizations)
        builder.add_node("write_report", self._node_write_report)
        builder.add_node("critic_verify", self._node_critic_verify)
        builder.add_node("export_artifacts", self._node_export_artifacts)

        builder.set_entry_point("profile_data")
        builder.add_conditional_edges(
            "profile_data",
            self._route_after_profile,
            {"write_report": "write_report", "plan_and_clean": "plan_and_clean"},
        )
        builder.add_edge("plan_and_clean", "engineer_features")
        builder.add_edge("engineer_features", "statistical_analysis")
        builder.add_edge("statistical_analysis", "ml_modeling")
        builder.add_edge("ml_modeling", "generate_visualizations")
        builder.add_edge("generate_visualizations", "write_report")
        builder.add_conditional_edges(
            "write_report",
            self._route_after_write,
            {"critic_verify": "critic_verify", "export_artifacts": "export_artifacts"},
        )
        builder.add_conditional_edges(
            "critic_verify",
            self._route_after_critic,
            {"write_report": "write_report", "export_artifacts": "export_artifacts"},
        )
        builder.add_edge("export_artifacts", END)
        return builder.compile()

    def run(
        self,
        dataset_path: str | Path,
        dataset_name: Optional[str] = None,
    ) -> AnalysisState:
        """Execute the full LangGraph analysis workflow end-to-end."""
        dpath = Path(dataset_path)
        dname = dataset_name or dpath.stem
        out_dir = Path(self.config.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        initial_state: AnalysisState = {
            "dataset_path": str(dpath),
            "dataset_name": dname,
            "target_column": self.config.target_column,
            "pipeline_version": self.config.pipeline_version,
            "output_dir": str(out_dir),
            "export_pdf": self.config.export_pdf,
            "config_dict": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(self.config).items() if "key" not in k},
            "execution_trace": [],
            "revision_count": 0,
            "max_revisions": self.config.max_revisions,
            "critic_history": [],
            "llm_calls_count": 0,
            "errors": [],
        }
        return self.graph.invoke(initial_state)

"""Typed LangGraph state and structured schemas for DataPulse-Agent."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, TypedDict
from pydantic import BaseModel, Field


class CleaningStrategy(BaseModel):
    """Structured cleaning plan produced by the DeepSeek planning prompt or heuristic policy."""

    drop_duplicates: bool = True
    missing_col_drop_threshold: float = Field(default=0.60, ge=0.1, le=0.99)
    remove_negative_target: bool = False
    winsorize_outliers: bool = True
    iqr_multiplier: float = Field(default=3.0, ge=1.5, le=10.0)
    parse_datetimes: bool = True
    sentinel_strings: List[str] = Field(
        default_factory=lambda: ["unknown", "Unknown", "UNKNOWN", "N/A", "na", "null", "None", "?", "-"]
    )
    rationale: str = "Standard schema-aware data quality remediation strategy."


class CriticAssessment(BaseModel):
    """Structured output from the Critic verification & hallucination-guard node."""

    passed: bool
    grounding_rate: float = Field(ge=0.0, le=1.0)
    section_completeness: float = Field(ge=0.0, le=1.0)
    statistical_rigor: float = Field(ge=0.0, le=1.0)
    insight_depth: float = Field(ge=0.0, le=1.0)
    overall_score: float = Field(ge=0.0, le=100.0)
    unverified_numbers: List[str] = Field(default_factory=list)
    issues: List[str] = Field(default_factory=list)
    revision_instructions: str = ""


class AnalysisState(TypedDict, total=False):
    """Shared state passed across nodes in the LangGraph StateGraph."""

    # Inputs & configuration
    dataset_path: str
    dataset_name: str
    target_column: Optional[str]
    pipeline_version: str
    output_dir: str
    export_pdf: bool
    config_dict: Dict[str, Any]

    # Runtime bookkeeping & execution trace
    execution_trace: List[Dict[str, Any]]
    llm_backend_used: str
    llm_calls_count: int
    errors: List[str]

    # In-memory DataFrame handles stored via workspace cache paths (JSON-safe state)
    cleaned_data_path: str
    engineered_data_path: str

    # Stage 1: Schema Profiling
    profile: Dict[str, Any]
    inferred_task: str  # "regression", "binary_classification", "multiclass_classification", "unsupervised"
    inferred_target: Optional[str]

    # Stage 2: Automated Cleaning
    cleaning_strategy: Dict[str, Any]
    cleaning_audit: Dict[str, Any]

    # Stage 3: Feature Engineering
    feature_report: Dict[str, Any]

    # Stage 4: Statistical Testing & Econometric Modeling (Statsmodels / SciPy)
    stats_report: Dict[str, Any]

    # Stage 5: ML Modeling & Evaluation
    ml_report: Dict[str, Any]

    # Stage 6: Visualizations
    chart_paths: Dict[str, str]
    chart_captions: Dict[str, str]

    # Stage 7: Verified Evidence Ledger, Report Writing & Critic Reflection Loop
    evidence_ledger: Dict[str, Any]
    report_markdown: str
    revision_count: int
    max_revisions: int
    critic_result: Dict[str, Any]
    critic_history: List[Dict[str, Any]]

    # Stage 8: Final Artifacts
    markdown_report_path: str
    pdf_report_path: Optional[str]
    ledger_json_path: str

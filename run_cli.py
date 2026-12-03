"""Command-line entry point for DataPulse-Agent."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from datapulse.config import AgentConfig
from datapulse.graph import DataPulseAgent


def main() -> None:
    parser = argparse.ArgumentParser(
        description="DataPulse-Agent: LangGraph + DeepSeek Large-Scale Automated Data Analysis Agent"
    )
    parser.add_argument("--data", type=Path, required=True, help="Path to CSV / Parquet / Excel dataset")
    parser.add_argument("--name", type=str, default=None, help="Display name for the dataset")
    parser.add_argument("--target", type=str, default=None, help="Optional target column name (auto-inferred if omitted)")
    parser.add_argument(
        "--version",
        choices=["v1_baseline", "v2_tool_augmented", "v3_full_agent"],
        default="v3_full_agent",
        help="Pipeline / Prompt iteration version",
    )
    parser.add_argument("--model", type=str, default="deepseek-chat", help="DeepSeek model (deepseek-chat or deepseek-reasoner)")
    parser.add_argument("--no-llm", action="store_true", help="Force deterministic verified engine without external API calls")
    parser.add_argument("--no-pdf", action="store_true", help="Skip PDF export")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/cli_run"), help="Output directory")
    args = parser.parse_args()

    cfg = AgentConfig(
        deepseek_model=args.model,
        use_llm=not args.no_llm,
        pipeline_version=args.version,
        target_column=args.target,
        output_dir=args.out_dir,
        export_pdf=not args.no_pdf,
    )

    def _on_progress(node: str, summary: str, elapsed: float) -> None:
        print(f"  [{node:<24}] ({elapsed:5.2f}s) {summary}")

    print(f"=== DataPulse-Agent ({cfg.pipeline_version}) ===")
    print(f"Dataset : {args.data}")
    print(f"Backend : {'DeepSeek API (' + cfg.deepseek_model + ')' if cfg.has_live_llm else 'Deterministic Verified Engine (Offline Mode)'}")
    agent = DataPulseAgent(config=cfg, progress_callback=_on_progress)
    result = agent.run(args.data, dataset_name=args.name)

    print("\n=== Artifacts Exported ===")
    print(f"Markdown : {result.get('markdown_report_path')}")
    if result.get("pdf_report_path"):
        print(f"PDF      : {result.get('pdf_report_path')}")
    print(f"Ledger   : {result.get('ledger_json_path')}")
    if result.get("critic_result"):
        cr = result["critic_result"]
        print(
            f"Critic   : passed={cr['passed']} | score={cr['overall_score']:.2f}/100 | "
            f"grounding={cr['grounding_rate']*100:.2f}% | rigor={cr['statistical_rigor']*100:.0f}%"
        )


if __name__ == "__main__":
    main()

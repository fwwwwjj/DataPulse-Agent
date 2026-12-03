"""Configuration management for DataPulse-Agent."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional

from dotenv import load_dotenv

load_dotenv()


def detect_cjk_font() -> Optional[str]:
    """Locate a reliable TrueType/TTC CJK font on macOS, Linux, or Windows."""
    candidates = [
        # macOS system fonts (Arial Unicode.ttf is ideal for both Matplotlib and ReportLab)
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/Library/Fonts/Arial Unicode.ttf",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        # Linux common CJK fonts
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        # Windows common CJK fonts
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return path
    return None


@dataclass
class AgentConfig:
    """Runtime configuration for a DataPulse-Agent analysis run."""

    # LLM / DeepSeek settings
    deepseek_api_key: str = field(default_factory=lambda: os.getenv("DEEPSEEK_API_KEY", ""))
    deepseek_base_url: str = field(
        default_factory=lambda: os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    )
    deepseek_model: str = field(
        default_factory=lambda: os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
    )
    llm_temperature: float = 0.2
    llm_timeout: int = 90
    use_llm: bool = True  # Automatically falls back to deterministic engine if API key is absent

    # Prompt & architecture iteration version: "v1_baseline", "v2_tool_augmented", "v3_full_agent"
    pipeline_version: Literal["v1_baseline", "v2_tool_augmented", "v3_full_agent"] = "v3_full_agent"

    # Analysis settings
    target_column: Optional[str] = None
    max_ml_rows: int = 80_000  # Stratified/random cap for ML model fitting speed while profiling/cleaning runs on 100% rows
    max_stat_rows: int = 120_000
    random_state: int = 42
    max_revisions: int = 2  # Max Critic -> Writer reflection iterations in LangGraph

    # Output settings
    output_dir: Path = field(default_factory=lambda: Path("outputs/latest"))
    report_title: Optional[str] = None
    export_pdf: bool = True
    cjk_font_path: Optional[str] = field(default_factory=detect_cjk_font)

    @property
    def has_live_llm(self) -> bool:
        key = (self.deepseek_api_key or "").strip()
        return self.use_llm and bool(key) and not key.startswith("your_")

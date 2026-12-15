"""DeepSeek LLM Client (OpenAI-compatible via LangChain) with graceful offline fallback."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, Optional

from datapulse.config import AgentConfig

logger = logging.getLogger(__name__)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)


def _extract_text_content(content: Any) -> str:
    """Normalize LangChain message content (str or structured block list) to clean text."""
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict):
                if part.get("type") in {"thinking", "reasoning"}:
                    continue
                if "text" in part:
                    parts.append(str(part["text"]))
                elif "content" in part:
                    parts.append(str(part["content"]))
            elif part is not None:
                parts.append(str(part))
        text = "\n".join(parts)
    else:
        text = "" if content is None else str(content)
    return _THINK_BLOCK_RE.sub("", text).strip()


class DeepSeekClient:
    """Thin wrapper over DeepSeek OpenAI-compatible API via langchain-openai.

    Supports both `deepseek-chat` (DeepSeek-V3) and `deepseek-reasoner` (DeepSeek-R1).
    When no valid DEEPSEEK_API_KEY is configured, calls cleanly report unavailable so
    the deterministic statistical synthesis engine takes over seamlessly.
    """

    def __init__(self, config: AgentConfig) -> None:
        self.config = config
        self.calls_count: int = 0
        self.last_error: Optional[str] = None
        self._client = None

        if self.config.has_live_llm:
            from langchain_openai import ChatOpenAI

            kwargs: Dict[str, Any] = {
                "model": self.config.deepseek_model,
                "api_key": self.config.deepseek_api_key,
                "base_url": self.config.deepseek_base_url,
                "timeout": self.config.llm_timeout,
                "max_retries": 2,
            }
            # deepseek-reasoner ignores/rejects temperature in some API versions
            if "reasoner" not in self.config.deepseek_model.lower():
                kwargs["temperature"] = self.config.llm_temperature
            self._client = ChatOpenAI(**kwargs)

    @property
    def is_live(self) -> bool:
        return self._client is not None

    @property
    def backend_label(self) -> str:
        if self.is_live:
            return f"DeepSeek API ({self.config.deepseek_model})"
        return f"Deterministic Verified Engine (DeepSeek-compatible: {self.config.deepseek_model})"

    def invoke_text(self, system_prompt: str, user_prompt: str) -> Optional[str]:
        """Invoke DeepSeek chat model and return text content, or None if offline/failed."""
        if not self.is_live:
            return None
        from langchain_core.messages import HumanMessage, SystemMessage

        self.calls_count += 1
        self.last_error = None
        try:
            response = self._client.invoke(
                [
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=user_prompt),
                ]
            )
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            logger.warning("DeepSeek API call failed; falling back to deterministic engine (%s)", self.last_error)
            return None

        cleaned = _extract_text_content(getattr(response, "content", ""))
        return cleaned or None

    def invoke_json(self, system_prompt: str, user_prompt: str) -> Optional[Dict[str, Any]]:
        """Invoke DeepSeek and robustly extract a JSON object from its response."""
        raw = self.invoke_text(system_prompt, user_prompt)
        if not raw:
            return None
        cleaned = raw.strip()
        # Extract JSON fenced block if present
        match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
        if match:
            cleaned = match.group(1)
        else:
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start != -1 and end != -1 and end > start:
                cleaned = cleaned[start : end + 1]
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError:
            return None
        return parsed if isinstance(parsed, dict) else None

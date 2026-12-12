"""Zero-dependency OpenAI-compatible HTTP client targeting xAI's Grok API (`https://api.x.ai/v1`)."""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

DEFAULT_BASE_URL = "https://api.x.ai/v1"

# Reference pricing ($ per 1M input / output tokens) used for relative routing savings estimates.
# Override via CLI or config as xAI updates model pricing.
REFERENCE_PRICING_USD_PER_M: dict[str, tuple[float, float]] = {
    "grok-3-mini": (0.30, 0.50),
    "grok-4.20-non-reasoning": (0.50, 1.50),
    "grok-4.20-reasoning": (2.00, 6.00),
    "grok-4.6": (3.00, 15.00),
    "grok-4.7": (5.00, 20.00),
}


@dataclass
class ChatResult:
    model: str
    content: str
    reasoning: str = ""
    finish_reason: str = "stop"
    elapsed_s: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    error: str | None = None

    def estimated_cost_usd(self) -> float:
        in_p, out_p = REFERENCE_PRICING_USD_PER_M.get(self.model, (3.0, 15.0))
        return (self.input_tokens * in_p + self.output_tokens * out_p) / 1_000_000.0


class GrokClient:
    """Thin stdlib-only client for `https://api.x.ai/v1` (or any OpenAI-compatible API)."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 120.0,
    ) -> None:
        self.api_key = api_key if api_key is not None else os.environ.get("XAI_API_KEY", "")
        self.base_url = (base_url or os.environ.get("XAI_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        self.timeout = timeout

    def _headers(self) -> dict[str, str]:
        if not self.api_key:
            raise RuntimeError("XAI_API_KEY is not set (pass --mock for offline testing)")
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "User-Agent": "grok-route-bench/0.1",
        }

    def list_models(self) -> list[str]:
        req = urllib.request.Request(f"{self.base_url}/models", headers=self._headers(), method="GET")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        return sorted(item["id"] for item in payload.get("data", []) if "id" in item)

    def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        response_format: dict[str, Any] | None = None,
    ) -> ChatResult:
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format is not None:
            body["response_format"] = response_format

        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers=self._headers(),
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            return ChatResult(
                model=model,
                content="",
                elapsed_s=round(time.perf_counter() - t0, 4),
                error=f"HTTP {exc.code}: {detail}",
            )
        except Exception as exc:
            return ChatResult(
                model=model,
                content="",
                elapsed_s=round(time.perf_counter() - t0, 4),
                error=str(exc),
            )

        choice = data["choices"][0]
        msg = choice.get("message") or {}
        usage = data.get("usage") or {}
        return ChatResult(
            model=model,
            content=msg.get("content") or "",
            reasoning=msg.get("reasoning_content") or "",
            finish_reason=choice.get("finish_reason") or "stop",
            elapsed_s=round(time.perf_counter() - t0, 4),
            input_tokens=int(usage.get("prompt_tokens") or 0),
            output_tokens=int(usage.get("completion_tokens") or 0),
        )


class MockGrokClient:
    """Deterministic offline client for CI, unit tests, and zero-cost dry runs."""

    def __init__(self, *, mock_solutions: dict[str, str] | None = None) -> None:
        self._solutions = mock_solutions or {}

    def list_models(self) -> list[str]:
        return sorted(REFERENCE_PRICING_USD_PER_M)

    def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        response_format: dict[str, Any] | None = None,
    ) -> ChatResult:
        joined = "\n".join(str(m.get("content", "")) for m in messages)
        # Router classification prompt detection (inspect only the user state message, not system tier descriptions)
        if "ROUTING_TIERS_JSON" in joined:
            user_text = str(messages[-1].get("content", "")).lower()
            if any(k in user_text for k in ("exploit", "cve", "heap", "vulnerab", "overflow", "reverse")):
                out = {"tier": "security", "confidence": 0.93, "rationale": "security analysis indicators"}
            elif any(k in user_text for k in ("trade-off", "architecture", "why ", "root cause", "design", "compare")):
                out = {"tier": "reason", "confidence": 0.91, "rationale": "architectural or diagnostic reasoning"}
            elif any(k in user_text for k in ("refactor", "implement", "fix bug", "write a function", "patch")):
                out = {"tier": "code_edit", "confidence": 0.90, "rationale": "targeted code edit"}
            elif any(k in user_text for k in ("list ", "show ", "format ", "yes or no", "last 10 lines")):
                out = {"tier": "simple", "confidence": 0.94, "rationale": "simple lookup or formatting"}
            else:
                # Ambiguous prompt intentionally triggers low-confidence escalation
                out = {"tier": "simple", "confidence": 0.62, "rationale": "ambiguous follow-up"}
            return ChatResult(
                model=model,
                content=json.dumps(out),
                elapsed_s=0.012,
                input_tokens=max(40, len(joined) // 4),
                output_tokens=28,
            )

        # Benchmark prompt lookup by marker tag
        for key, sol in self._solutions.items():
            if key in joined:
                # Simulate fast tier missing harder crypto task so multi-model comparison is realistic
                if model == "grok-4.20-non-reasoning" and key == "[TASK:crypto-bsgs]":
                    return ChatResult(
                        model=model,
                        content="```python\nprint('0\\n0\\n0')\n```",
                        elapsed_s=0.04,
                        input_tokens=180,
                        output_tokens=60,
                    )
                return ChatResult(
                    model=model,
                    content=sol,
                    elapsed_s=0.08 if "4.7" in model else 0.03,
                    input_tokens=220,
                    output_tokens=320,
                )

        return ChatResult(
            model=model,
            content="mock response",
            elapsed_s=0.01,
            input_tokens=50,
            output_tokens=10,
        )

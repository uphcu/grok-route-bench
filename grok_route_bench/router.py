"""3-stage confidence-gated model router for xAI Grok models.

Stage 1: Conservative deterministic lexical fast-path (<0.1ms, 0 API tokens).
Stage 2: Fast Grok classifier (`grok-4.20-non-reasoning`) over bounded turn history.
Stage 3: Confidence gate (`conf_gate`, default 0.85) escalating uncertain requests to
         flagship reasoning (`grok-4.7`) instead of misrouting hard tasks to a cheap tier.
"""
from __future__ import annotations

import json
import re
import time
from typing import Any

from .client import GrokClient, MockGrokClient, REFERENCE_PRICING_USD_PER_M

TIERS: dict[str, str] = {
    "simple": "One-shot lookup, grep, listing, formatting, or yes/no confirmation without deep reasoning.",
    "code_edit": "Edit a specific existing file, implement a small function, or fix a localized bug.",
    "reason": "Root-cause analysis, trade-off comparisons, system architecture, or multi-step planning.",
    "security": "Vulnerability auditing, binary analysis, exploitability review, or cryptographic verification.",
}

DEFAULT_TIER_MODELS: dict[str, str] = {
    "simple": "grok-4.20-non-reasoning",
    "code_edit": "grok-4.20-reasoning",
    "reason": "grok-4.6",
    "security": "grok-4.7",
}

DEFAULT_ROUTER_MODEL = "grok-4.20-non-reasoning"
DEFAULT_ESCALATION_TIER = "reason"
DEFAULT_CONF_GATE = 0.85
STATE_CHAR_CAP = 4000

# Deliberately conservative fast-path rules (English + Korean).
# Anything ambiguous falls through to Stage 2 (classifier) + Stage 3 (confidence gate).
FAST_RULES: list[tuple[str, re.Pattern[str]]] = [
    (
        "security",
        re.compile(
            r"\b(?:cve-\d{4}-\d+|cwe-\d+|uaf|rop\s*chain|buffer\s+overflow|sql\s+injection|"
            r"exploitability|decompile|reverse\s+engineer)\b|"
            r"인젝션|익스플로잇|취약점|리버싱|디컴파일|버퍼\s*오버플로",
            re.IGNORECASE,
        ),
    ),
    (
        "code_edit",
        re.compile(
            r"\b(?:refactor|fix\s+(?:the\s+)?syntax|add\s+unit\s+test|implement\s+function)\b|"
            r"(?:추가|수정|고쳐|작성|구현|리팩터)해\s*줘",
            re.IGNORECASE,
        ),
    ),
    (
        "reason",
        re.compile(
            r"\b(?:trade-?offs?|root\s+cause|architecture|why\s+does|compare\s+.+\s+vs)\b|"
            r"원인이|트레이드오프|설계|아키텍처|비교해",
            re.IGNORECASE,
        ),
    ),
    (
        "simple",
        re.compile(
            r"\b(?:list\s+files|show\s+the\s+last\s+\d+\s+lines|format\s+as\s+json)\b|"
            r"목록|마지막\s*\d+줄|보여줘",
            re.IGNORECASE,
        ),
    ),
]


def rule_route(text: str) -> str | None:
    """Return a tier if an unambiguous lexical marker matches, else None."""
    for tier, pattern in FAST_RULES:
        if pattern.search(text):
            return tier
    return None


def build_state(
    *,
    history: list[dict[str, Any]] | None = None,
    latest: str | None = None,
    extra: str | None = None,
    char_cap: int = STATE_CHAR_CAP,
) -> str:
    """Compose a bounded conversation state string so vague follow-ups stay routable."""
    parts: list[str] = []
    if extra:
        parts.append(extra.strip())
    if history:
        lines = []
        for turn in history:
            role = str(turn.get("role", "user")).strip() or "user"
            content = str(turn.get("content", "")).strip().replace("\n", " ")
            if content:
                lines.append(f"{role}: {content}")
        if lines:
            parts.append("PREVIOUS TURNS:\n" + "\n".join(lines))
    if latest:
        prefix = "LATEST REQUEST: " if (history or extra) else ""
        parts.append(prefix + latest.strip())
    state = "\n".join(parts).strip()
    if len(state) > char_cap:
        state = state[-char_cap:]
    return state


def _parse_classifier_json(raw: str) -> tuple[str | None, float, str]:
    text = raw.strip()
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None, 0.0, "non-JSON classifier output"
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None, 0.0, "invalid JSON classifier output"
    tier = obj.get("tier")
    if tier not in TIERS:
        tier = None
    try:
        conf = float(obj.get("confidence", 0.0))
    except (TypeError, ValueError):
        conf = 0.0
    conf = max(0.0, min(1.0, conf))
    rationale = str(obj.get("rationale", ""))[:200]
    return tier, conf, rationale


def route(
    *,
    latest: str,
    history: list[dict[str, Any]] | None = None,
    extra: str | None = None,
    client: GrokClient | MockGrokClient | None = None,
    router_model: str = DEFAULT_ROUTER_MODEL,
    tier_models: dict[str, str] | None = None,
    conf_gate: float = DEFAULT_CONF_GATE,
    escalation_tier: str = DEFAULT_ESCALATION_TIER,
    allow_rules: bool = True,
) -> dict[str, Any]:
    """Route a user request to the appropriate Grok model tier."""
    models = tier_models or DEFAULT_TIER_MODELS
    t0 = time.perf_counter()

    # Stage 1: conservative lexical fast-path (only when no prior context could invert meaning)
    if allow_rules and not history:
        fast = rule_route(latest)
        if fast is not None:
            return {
                "tier": fast,
                "model": models[fast],
                "confidence": 1.0,
                "source": "rule",
                "rationale": "matched deterministic fast-path rule",
                "elapsed_s": round(time.perf_counter() - t0, 5),
                "router_tokens": 0,
            }

    # Stage 2: fast Grok classifier
    active_client = client if client is not None else GrokClient()
    state = build_state(history=history, latest=latest, extra=extra)
    tier_desc = "\n".join(f"- {k}: {v}" for k, v in TIERS.items())
    messages = [
        {
            "role": "system",
            "content": (
                "ROUTING_TIERS_JSON\n"
                "You are a fast request router for xAI Grok models. Choose the single best tier "
                "for the LATEST REQUEST using prior context if present.\n"
                f"Tiers:\n{tier_desc}\n"
                'Respond ONLY with JSON: {"tier":"<tier>","confidence":<0.0-1.0>,"rationale":"<short>"}'
            ),
        },
        {"role": "user", "content": state},
    ]
    res = active_client.chat(router_model, messages, temperature=0.0, max_tokens=160)
    if res.error:
        return {
            "tier": escalation_tier,
            "model": models[escalation_tier],
            "confidence": 0.0,
            "source": "fallback",
            "rationale": f"router error ({res.error}); escalated safely",
            "elapsed_s": round(time.perf_counter() - t0, 4),
            "router_tokens": 0,
        }

    tier, conf, rationale = _parse_classifier_json(res.content)
    # Stage 3: confidence gate
    if tier is None or conf < conf_gate:
        return {
            "tier": escalation_tier,
            "model": models[escalation_tier],
            "confidence": round(conf, 3),
            "source": "escalated",
            "rationale": f"confidence {conf:.2f} < gate {conf_gate:.2f} ({rationale})",
            "elapsed_s": round(time.perf_counter() - t0, 4),
            "router_tokens": res.input_tokens + res.output_tokens,
        }

    return {
        "tier": tier,
        "model": models[tier],
        "confidence": round(conf, 3),
        "source": "grok_router",
        "rationale": rationale,
        "elapsed_s": round(time.perf_counter() - t0, 4),
        "router_tokens": res.input_tokens + res.output_tokens,
    }


def estimate_savings(
    decisions: list[dict[str, Any]],
    *,
    baseline_model: str = "grok-4.7",
    avg_input_tokens: int = 2000,
    avg_output_tokens: int = 800,
) -> dict[str, Any]:
    """Compare projected token spend of tiered routing vs sending 100% traffic to baseline_model."""
    if not decisions:
        return {"requests": 0, "baseline_usd": 0.0, "routed_usd": 0.0, "savings_pct": 0.0}

    b_in, b_out = REFERENCE_PRICING_USD_PER_M.get(baseline_model, (5.0, 20.0))
    baseline_per_req = (avg_input_tokens * b_in + avg_output_tokens * b_out) / 1_000_000.0
    baseline_total = baseline_per_req * len(decisions)

    r_in, r_out = REFERENCE_PRICING_USD_PER_M.get(DEFAULT_ROUTER_MODEL, (0.5, 1.5))
    routed_total = 0.0
    counts: dict[str, int] = {}
    sources: dict[str, int] = {}
    for d in decisions:
        m = d["model"]
        counts[m] = counts.get(m, 0) + 1
        sources[d["source"]] = sources.get(d["source"], 0) + 1
        m_in, m_out = REFERENCE_PRICING_USD_PER_M.get(m, (3.0, 15.0))
        routed_total += (avg_input_tokens * m_in + avg_output_tokens * m_out) / 1_000_000.0
        # Include router overhead tokens when Stage 2 ran
        rtok = int(d.get("router_tokens") or 0)
        routed_total += (rtok * ((r_in + r_out) / 2.0)) / 1_000_000.0

    savings = baseline_total - routed_total
    pct = (savings / baseline_total * 100.0) if baseline_total > 0 else 0.0
    return {
        "requests": len(decisions),
        "baseline_model": baseline_model,
        "baseline_usd": round(baseline_total, 6),
        "routed_usd": round(routed_total, 6),
        "saved_usd": round(savings, 6),
        "savings_pct": round(pct, 2),
        "model_distribution": counts,
        "source_distribution": sources,
    }


SAMPLE_WORKLOAD: list[tuple[str, list[dict[str, str]] | None, str]] = [
    ("show the last 20 lines of nginx.log", None, "simple"),
    ("list files modified today", None, "simple"),
    ("refactor this helper to remove duplicated SQL parsing", None, "code_edit"),
    ("add unit test for empty payload validation", None, "code_edit"),
    ("why does systemd timer skip runs after suspend?", None, "reason"),
    ("compare SQLite WAL vs PostgreSQL trade-offs for a single-node queue", None, "reason"),
    ("audit this C parser for buffer overflow and UAF", None, "security"),
    ("check exploitability of CVE-2026-12345 on our reverse proxy", None, "security"),
    ("do that again", None, "reason"),  # intentionally vague -> confidence gate escalates
    ("do that again", [{"role": "user", "content": "audit heap overflow in parser.c"}], "security"),
]

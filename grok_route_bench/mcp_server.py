#!/usr/bin/env python3
"""Zero-dependency MCP stdio server for grok-route-bench (Grok Build compatible)."""
from __future__ import annotations

import json
import os
import sys
from typing import Any

from .bench import TASKS, format_markdown, run_benchmark
from .client import GrokClient, MockGrokClient
from .router import SAMPLE_WORKLOAD, estimate_savings, route

SERVER_INFO = {"name": "grok-route-bench-mcp", "version": "0.1.0"}
SUPPORTED_PROTOCOL_VERSIONS = ("2025-03-26", "2024-11-05")

TOOLS: list[dict[str, Any]] = [
    {
        "name": "grok_route_prompt",
        "description": (
            "Route a prompt (and optional conversation history) to the optimal xAI Grok model "
            "tier using lexical fast-path -> fast Grok classifier -> confidence gate."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "message": {"type": "string", "description": "Latest user request."},
                "history": {
                    "type": "array",
                    "description": "Optional prior turns [{role, content}].",
                    "items": {"type": "object"},
                },
                "conf_gate": {"type": "number", "default": 0.85},
                "mock": {"type": "boolean", "default": False},
            },
            "required": ["message"],
        },
    },
    {
        "name": "grok_list_bench_tasks",
        "description": "List all deterministic, execution-verified benchmark tasks.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "grok_run_bench",
        "description": (
            "Run execution-verified coding/SQL/crypto/systems benchmarks against xAI Grok models "
            "(or offline deterministic mock mode if mock=true or XAI_API_KEY is unset)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "models": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": ["grok-4.20-non-reasoning", "grok-4.7"],
                },
                "task_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "mock": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "grok_estimate_savings",
        "description": (
            "Evaluate the sample mixed workload through the 3-stage router and estimate "
            "cost savings vs sending 100% of traffic to a flagship Grok model."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "baseline_model": {"type": "string", "default": "grok-4.7"},
                "avg_input_tokens": {"type": "integer", "default": 2000},
                "avg_output_tokens": {"type": "integer", "default": 800},
                "mock": {"type": "boolean", "default": True},
            },
        },
    },
]


def _use_mock(arguments: dict[str, Any]) -> bool:
    return bool(arguments.get("mock")) or not os.environ.get("XAI_API_KEY")


def _tool_route(arguments: dict[str, Any]) -> dict[str, Any]:
    client = MockGrokClient() if _use_mock(arguments) else GrokClient()
    return route(
        latest=str(arguments["message"]),
        history=arguments.get("history"),
        client=client,
        conf_gate=float(arguments.get("conf_gate", 0.85)),
    )


def _tool_list_tasks(_arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        "count": len(TASKS),
        "tasks": [{"task_id": t.task_id, "category": t.category} for t in TASKS],
    }


def _tool_run_bench(arguments: dict[str, Any]) -> dict[str, Any]:
    models = list(arguments.get("models") or ["grok-4.20-non-reasoning", "grok-4.7"])
    task_ids = arguments.get("task_ids")
    mock = _use_mock(arguments)
    report = run_benchmark(models=models, task_ids=task_ids, mock=mock)
    report["mode"] = "mock" if mock else "live"
    report["markdown"] = format_markdown(report)
    return report


def _tool_estimate_savings(arguments: dict[str, Any]) -> dict[str, Any]:
    mock = _use_mock(arguments)
    client = MockGrokClient() if mock else GrokClient()
    decisions = [route(latest=m, history=h, client=client) for m, h, _ in SAMPLE_WORKLOAD]
    out = estimate_savings(
        decisions,
        baseline_model=str(arguments.get("baseline_model", "grok-4.7")),
        avg_input_tokens=int(arguments.get("avg_input_tokens", 2000)),
        avg_output_tokens=int(arguments.get("avg_output_tokens", 800)),
    )
    out["mode"] = "mock" if mock else "live"
    return out


DISPATCH = {
    "grok_route_prompt": _tool_route,
    "grok_list_bench_tasks": _tool_list_tasks,
    "grok_run_bench": _tool_run_bench,
    "grok_estimate_savings": _tool_estimate_savings,
}


def handle_request(message: dict[str, Any]) -> dict[str, Any] | None:
    msg_id = message.get("id")
    method = message.get("method")
    params = message.get("params") or {}
    if msg_id is None:
        return None
    if method == "initialize":
        req_ver = params.get("protocolVersion")
        ver = req_ver if req_ver in SUPPORTED_PROTOCOL_VERSIONS else SUPPORTED_PROTOCOL_VERSIONS[0]
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "protocolVersion": ver,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": SERVER_INFO,
            },
        }
    if method == "ping":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        name = params.get("name")
        arguments = params.get("arguments") or {}
        handler = DISPATCH.get(name)
        if handler is None:
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32602, "message": f"unknown tool: {name}"},
            }
        try:
            payload = handler(arguments)
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False, indent=2)}],
                    "isError": False,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": f"error: {exc}"}],
                    "isError": True,
                },
            }
    return {
        "jsonrpc": "2.0",
        "id": msg_id,
        "error": {"code": -32601, "message": f"method not found: {method}"},
    }


def serve_stdio(stdin=None, stdout=None) -> int:
    in_stream = stdin or sys.stdin
    out_stream = stdout or sys.stdout
    for raw_line in in_stream:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
            if not isinstance(msg, dict):
                raise ValueError("JSON-RPC message must be an object")
        except Exception as exc:
            err = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"parse error: {exc}"}}
            out_stream.write(json.dumps(err, separators=(",", ":")) + "\n")
            out_stream.flush()
            continue
        resp = handle_request(msg)
        if resp is not None:
            out_stream.write(json.dumps(resp, ensure_ascii=False, separators=(",", ":")) + "\n")
            out_stream.flush()
    return 0


def main() -> int:
    return serve_stdio()


if __name__ == "__main__":
    raise SystemExit(main())

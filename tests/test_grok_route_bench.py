"""Unit, CLI, benchmark verification, and MCP stdio tests for grok-route-bench."""
from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from grok_route_bench.bench import TASKS, format_markdown, run_benchmark  # noqa: E402
from grok_route_bench.client import MockGrokClient  # noqa: E402
from grok_route_bench.router import SAMPLE_WORKLOAD, estimate_savings, route  # noqa: E402


class RouterTests(unittest.TestCase):
    def test_fast_path_rule_routing(self):
        r = route(latest="audit this C parser for buffer overflow", client=MockGrokClient())
        self.assertEqual(r["tier"], "security")
        self.assertEqual(r["source"], "rule")
        self.assertEqual(r["router_tokens"], 0)

    def test_context_overrides_vague_followup(self):
        r_no_ctx = route(latest="do that again", client=MockGrokClient())
        self.assertEqual(r_no_ctx["source"], "escalated")
        self.assertEqual(r_no_ctx["tier"], "reason")

        r_ctx = route(
            latest="do that again",
            history=[{"role": "user", "content": "check CVE-2026-9999 heap overflow"}],
            client=MockGrokClient(),
        )
        self.assertEqual(r_ctx["source"], "grok_router")
        self.assertEqual(r_ctx["tier"], "security")

    def test_sample_workload_accuracy_and_savings(self):
        client = MockGrokClient()
        decisions = []
        correct = 0
        for msg, hist, gold in SAMPLE_WORKLOAD:
            d = route(latest=msg, history=hist, client=client)
            decisions.append(d)
            if d["tier"] == gold:
                correct += 1
        self.assertEqual(correct, len(SAMPLE_WORKLOAD))
        sav = estimate_savings(decisions)
        self.assertGreater(sav["savings_pct"], 25.0)
        self.assertLess(sav["routed_usd"], sav["baseline_usd"])


class BenchTests(unittest.TestCase):
    def test_all_seven_tasks_execute_and_verify(self):
        report = run_benchmark(
            models=["grok-4.20-non-reasoning", "grok-4.7"],
            mock=True,
            jobs=4,
        )
        self.assertEqual(len(report["tasks"]), len(TASKS))
        self.assertEqual(report["summary"]["grok-4.7"]["passed"], len(TASKS))
        self.assertEqual(report["summary"]["grok-4.20-non-reasoning"]["passed"], len(TASKS) - 1)
        md = format_markdown(report)
        self.assertIn("`crypto-crc32-patch`", md)
        self.assertIn("`crypto-bsgs`", md)
        self.assertIn("`proto-frame-parser`", md)


class McpAndCliTests(unittest.TestCase):
    def test_cli_savings_and_bench_mock(self):
        p1 = subprocess.run(
            [sys.executable, "-m", "grok_route_bench", "savings", "--mock"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(p1.stdout)
        self.assertIn("savings_pct", data)
        self.assertGreater(data["savings_pct"], 0)

    def test_mcp_stdio_roundtrip(self):
        messages = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "grok_route_prompt", "arguments": {"message": "compare WAL vs journal trade-offs", "mock": True}},
            },
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "grok_run_bench",
                    "arguments": {"models": ["grok-4.7"], "task_ids": ["code-lis", "sql-top3", "strict-json-schema"], "mock": True},
                },
            },
        ]
        proc = subprocess.run(
            [sys.executable, "-m", "grok_route_bench.mcp_server"],
            input="\n".join(json.dumps(m) for m in messages) + "\n",
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        resps = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
        self.assertEqual(len(resps), 4)
        self.assertEqual(resps[0]["result"]["serverInfo"]["name"], "grok-route-bench-mcp")
        routed = json.loads(resps[2]["result"]["content"][0]["text"])
        self.assertEqual(routed["tier"], "reason")
        bench = json.loads(resps[3]["result"]["content"][0]["text"])
        self.assertEqual(bench["summary"]["grok-4.7"]["passed"], 3)


if __name__ == "__main__":
    unittest.main()

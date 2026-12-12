"""Unified CLI for grok-route-bench (`route`, `bench`, `savings`, `models`)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .bench import MOCK_SOLUTIONS, TASKS, format_markdown, run_benchmark
from .client import GrokClient, MockGrokClient
from .router import SAMPLE_WORKLOAD, estimate_savings, route


def cmd_route(args: argparse.Namespace) -> int:
    history = []
    for item in args.ctx:
        role, _, content = item.partition(":")
        history.append({"role": role.strip() or "user", "content": content.strip()})
    client = MockGrokClient() if args.mock else GrokClient()
    res = route(
        latest=args.message,
        history=history or None,
        client=client,
        conf_gate=args.conf_gate,
        allow_rules=not args.no_rules,
    )
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print(
            f"tier={res['tier']} model={res['model']} conf={res['confidence']:.2f} "
            f"source={res['source']} elapsed={res['elapsed_s']}s"
        )
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    task_ids = [t.strip() for t in args.tasks.split(",") if t.strip()] if args.tasks else None
    report = run_benchmark(models=models, task_ids=task_ids, mock=args.mock, jobs=args.jobs)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            for row in report["results"]:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    md = format_markdown(report)
    if args.markdown:
        Path(args.markdown).write_text(md, encoding="utf-8")
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(md)
    return 0


def cmd_savings(args: argparse.Namespace) -> int:
    client = MockGrokClient() if args.mock else GrokClient()
    decisions = []
    correct = 0
    for msg, hist, gold in SAMPLE_WORKLOAD:
        d = route(latest=msg, history=hist, client=client, conf_gate=args.conf_gate)
        decisions.append(d)
        if d["tier"] == gold:
            correct += 1
    summary = estimate_savings(
        decisions,
        baseline_model=args.baseline,
        avg_input_tokens=args.in_tokens,
        avg_output_tokens=args.out_tokens,
    )
    summary["routing_accuracy"] = f"{correct}/{len(SAMPLE_WORKLOAD)} ({correct/len(SAMPLE_WORKLOAD):.0%})"
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def cmd_models(args: argparse.Namespace) -> int:
    client = MockGrokClient() if args.mock else GrokClient()
    for mid in client.list_models():
        print(mid)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="grok-rb",
        description="Confidence-gated model router and execution-verified benchmark harness for xAI's Grok API.",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_route = sub.add_parser("route", help="Route a request to a Grok model tier")
    p_route.add_argument("message", help="Latest user request")
    p_route.add_argument("--ctx", action="append", default=[], help="Prior turn ('user: ...' or 'assistant: ...')")
    p_route.add_argument("--conf-gate", type=float, default=0.85)
    p_route.add_argument("--no-rules", action="store_true")
    p_route.add_argument("--mock", action="store_true", help="Run offline with deterministic mock client")
    p_route.add_argument("--json", action="store_true")
    p_route.set_defaults(func=cmd_route)

    p_bench = sub.add_parser("bench", help="Run execution-verified benchmarks against Grok models")
    p_bench.add_argument("--models", default="grok-4.20-non-reasoning,grok-4.7")
    p_bench.add_argument("--tasks", help=f"Comma-separated task IDs (available: {','.join(t.task_id for t in TASKS)})")
    p_bench.add_argument("--jobs", type=int, default=4)
    p_bench.add_argument("--out", help="Write per-task JSONL results")
    p_bench.add_argument("--markdown", help="Write Markdown report")
    p_bench.add_argument("--mock", action="store_true", help="Run offline with deterministic mock client")
    p_bench.add_argument("--json", action="store_true")
    p_bench.set_defaults(func=cmd_bench)

    p_sav = sub.add_parser("savings", help="Evaluate sample routing workload and estimate token savings")
    p_sav.add_argument("--baseline", default="grok-4.7")
    p_sav.add_argument("--in-tokens", type=int, default=2000)
    p_sav.add_argument("--out-tokens", type=int, default=800)
    p_sav.add_argument("--conf-gate", type=float, default=0.85)
    p_sav.add_argument("--mock", action="store_true")
    p_sav.set_defaults(func=cmd_savings)

    p_mod = sub.add_parser("models", help="List available xAI models from GET /v1/models")
    p_mod.add_argument("--mock", action="store_true")
    p_mod.set_defaults(func=cmd_models)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

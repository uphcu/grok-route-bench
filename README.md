# grok-route-bench

A **zero-dependency**, confidence-gated model router and execution-verified benchmark harness built specifically for **xAI's Grok API (`https://api.x.ai/v1`)** and **Grok Build (`xai-org/grok-build`)**.

## Why This Exists

When building production coding and security agents on top of the Grok model family (`grok-4.20-non-reasoning`, `grok-4.20-reasoning`, `grok-4.6`, `grok-4.7`), two engineering problems come up immediately:

1. **Routing cost vs. reliability:** Sending every grep/format/lookup prompt to a flagship reasoning model wastes latency and quota, while naively routing hard debugging/security tasks to a fast tier silently degrades accuracy.
2. **Deterministic evaluation:** Vibe-checking model upgrades is noisy. You want reproducible, **execution-verified** tasks (running generated code, SQLite queries, GF(2) CRC32 math, discrete-log BSGS, binary frame parsing, strict JSON schemas) across Grok model tiers.

## Architecture

```
User Prompt (+ Conversation History)
        │
        ▼
┌─────────────────────────────────────┐
│ Stage 1: Conservative Rule Fast-Path│  <0.1 ms, 0 API tokens (unambiguous patterns)
└─────────────────┬───────────────────┘
                  │ miss / has prior context
                  ▼
┌─────────────────────────────────────┐
│ Stage 2: Fast Grok Classifier       │  grok-4.20-non-reasoning -> JSON {tier, confidence}
└─────────────────┬───────────────────┘
                  │
                  ▼
┌─────────────────────────────────────┐
│ Stage 3: Confidence Gate (>= 0.85)  │  low confidence -> safely escalates to flagship tier
└─────────────────────────────────────┘
```

## Execution-Verified Benchmark Tasks (7 Built-In)

Every task is scored by running real code or verifying exact mathematical properties — zero LLM-as-a-judge drift:

| Task ID | Category | Verification Method |
| --- | --- | --- |
| `code-lis` | Algorithms | Runs generated Python against 5 LIS test vectors |
| `sql-top3` | SQL | Executes SQL against in-memory SQLite with tie-breaking |
| `crypto-xor-sha256` | Crypto | Verifies exact SHA-256 digest after bytewise XOR |
| `crypto-crc32-patch` | Crypto | Verifies 4-byte patch achieves target `zlib.crc32` |
| `crypto-bsgs` | Crypto | Verifies `pow(g, x, p) == h` across 3 discrete-log targets |
| `proto-frame-parser` | Systems | Parses binary `0xCAFE` frames and drops corrupted XOR checksums |
| `strict-json-schema` | Formatting | Rejects markdown fences; validates exact JSON structure |

## Quick Start

Zero external dependencies (Python 3.10+ stdlib only).

```bash
# Offline dry-run (no API key required)
python3 -m grok_route_bench route "compare SQLite WAL vs PostgreSQL trade-offs" --mock --json
python3 -m grok_route_bench savings --mock
python3 -m grok_route_bench bench --mock --models grok-4.20-non-reasoning,grok-4.7

# Live against xAI Grok API
export XAI_API_KEY="xai-..."
python3 -m grok_route_bench models
python3 -m grok_route_bench route "why does systemd timer skip runs after suspend?" --json
python3 -m grok_route_bench bench \
  --models grok-4.20-non-reasoning,grok-4.20-reasoning,grok-4.7 \
  --out results.jsonl \
  --markdown report.md
```

## Grok Build (`xai-org/grok-build`) MCP Integration

Ships with `.grok/config.toml`, `.mcp.json`, and `AGENTS.md`, or register globally:

```bash
grok mcp add grok-route-bench -- python3 -m grok_route_bench.mcp_server
```

| MCP Tool | Purpose |
| --- | --- |
| `grok_route_prompt` | Classify & route a prompt + history through the 3-stage gate |
| `grok_list_bench_tasks` | List all execution-verified benchmark tasks |
| `grok_run_bench` | Run selected tasks against Grok models (or offline mock) |
| `grok_estimate_savings` | Estimate cost reduction of tiered routing vs 100% flagship |

## Testing

```bash
python3 -m unittest discover -s tests -v
```

## License

MIT

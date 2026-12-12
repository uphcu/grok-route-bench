# AGENTS.md — Grok Build Instructions for `grok-route-bench`

This repository implements a 3-stage confidence-gated router and execution-verified benchmark harness for xAI's Grok API (`https://api.x.ai/v1`).

## Agent Guidelines
- Keep zero external dependencies (Python 3.10+ stdlib only).
- Never hardcode or log `XAI_API_KEY`.
- Always preserve `--mock` offline parity so unit tests and CI pass without network access.
- Every benchmark task must have a deterministic, executable verifier (Python subprocess, SQLite, or exact mathematical/checksum check) — never subjective LLM-only scoring.

## Verification
```bash
python3 -m unittest discover -s tests -v
python3 -m grok_route_bench savings --mock
python3 -m grok_route_bench bench --mock
```

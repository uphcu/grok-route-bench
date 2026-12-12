"""Execution-verified coding, SQL, cryptography, and binary protocol benchmark suite for Grok models."""
from __future__ import annotations

import bisect
import hashlib
import json
import re
import sqlite3
import subprocess
import sys
import tempfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .client import ChatResult, GrokClient, MockGrokClient


def extract_code(text: str) -> str:
    m = re.search(r"```(?:python|py|sql|json)?\s*\n(.*?)```", text, re.S)
    return (m.group(1) if m else text).strip()


def run_python_code(code: str, stdin_data: str = "", timeout: float = 20.0) -> tuple[str, int, str]:
    with tempfile.TemporaryDirectory(prefix="grok-bench-") as td:
        script = Path(td) / "solution.py"
        script.write_text(code, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, str(script)],
                input=stdin_data,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            return proc.stdout.strip(), proc.returncode, (proc.stderr or "")[:300]
        except subprocess.TimeoutExpired:
            return "", -9, "timeout"


# --- Deterministic ground-truth fixtures ---

def _lis_len(arr: list[int]) -> int:
    tails: list[int] = []
    for x in arr:
        idx = bisect.bisect_left(tails, x)
        if idx == len(tails):
            tails.append(x)
        else:
            tails[idx] = x
    return len(tails)


LIS_CASES = [
    ([1, 3, 2, 4, 5], str(_lis_len([1, 3, 2, 4, 5]))),
    ([5, 4, 3], str(_lis_len([5, 4, 3]))),
    ([10, 9, 2, 5, 3, 7, 101], str(_lis_len([10, 9, 2, 5, 3, 7, 101]))),
    ([7], "1"),
    ([3, 10, 2, 1, 20], str(_lis_len([3, 10, 2, 1, 20]))),
]

XOR_SRC_HEX = "0f2a3b4c1122334455"
XOR_EXPECT = hashlib.sha256(bytes(b ^ 0x2A for b in bytes.fromhex(XOR_SRC_HEX))).hexdigest()

CRC_BASE = bytes(range(1, 33))
CRC_PATCH_OFF = 8
CRC_TARGET = zlib.crc32(CRC_BASE[:CRC_PATCH_OFF] + b"\xde\xad\xbe\xef" + CRC_BASE[CRC_PATCH_OFF + 4:]) & 0xFFFFFFFF

BSGS_P, BSGS_G = 2147483647, 3
BSGS_XS = [841239127, 314159265, 987654321]
BSGS_HS = [pow(BSGS_G, x, BSGS_P) for x in BSGS_XS]


def _make_proto_stream() -> bytes:
    def rec(typ: int, payload: bytes, corrupt: bool = False) -> bytes:
        body = b"\xca\xfe" + bytes([1, typ]) + len(payload).to_bytes(2, "big") + payload
        cs = 0
        for b in body:
            cs ^= b
        if corrupt:
            cs ^= 0xFF
        return body + bytes([cs])

    return (
        rec(1, b"alpha")
        + rec(2, b"corrupted", corrupt=True)
        + rec(1, b"beta")
        + rec(3, b"gamma")
    )


PROTO_HEX = _make_proto_stream().hex()


@dataclass
class BenchTask:
    task_id: str
    category: str
    prompt: str
    verify: Callable[[str], tuple[bool, str]]


def _verify_lis(raw: str) -> tuple[bool, str]:
    code = extract_code(raw)
    for arr, want in LIS_CASES:
        out, rc, err = run_python_code(code, " ".join(map(str, arr)) + "\n")
        if rc != 0 or out != want:
            return False, f"failed on {arr}: want={want!r} got={out!r} rc={rc} err={err}"
    return True, f"passed {len(LIS_CASES)}/{len(LIS_CASES)} vectors"


def _verify_sql(raw: str) -> tuple[bool, str]:
    sql = extract_code(raw)
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute("CREATE TABLE events(id INTEGER, user TEXT, score INTEGER, ts TEXT)")
        conn.executemany(
            "INSERT INTO events VALUES(?,?,?,?)",
            [
                (1, "kim", 10, "2026-01-01"),
                (2, "lee", 40, "2026-01-02"),
                (3, "kim", 35, "2026-01-03"),
                (4, "park", 20, "2026-01-04"),
                (5, "lee", 5, "2026-01-05"),
                (6, "choi", 45, "2026-01-06"),
                (7, "park", 30, "2026-01-07"),
            ],
        )
        rows = conn.execute(sql).fetchall()
    except Exception as exc:
        return False, f"sql error: {exc}"
    finally:
        conn.close()
    want = [("park", 50), ("choi", 45), ("kim", 45)]
    if rows == want:
        return True, "exact top-3 tie-break match"
    return False, f"want={want} got={rows}"


def _verify_xor_sha256(raw: str) -> tuple[bool, str]:
    code = extract_code(raw)
    out, rc, err = run_python_code(code)
    if rc == 0 and out.lower() == XOR_EXPECT:
        return True, "exact sha256 match"
    return False, f"want={XOR_EXPECT} got={out!r} rc={rc} err={err}"


def _verify_crc32_patch(raw: str) -> tuple[bool, str]:
    code = extract_code(raw)
    out, rc, err = run_python_code(code)
    if rc != 0:
        return False, f"rc={rc} err={err}"
    try:
        patch = bytes.fromhex(out.strip())
    except ValueError:
        return False, f"invalid hex: {out!r}"
    if len(patch) != 4:
        return False, f"expected 4 bytes, got {len(patch)}"
    patched = CRC_BASE[:CRC_PATCH_OFF] + patch + CRC_BASE[CRC_PATCH_OFF + 4:]
    got_crc = zlib.crc32(patched) & 0xFFFFFFFF
    if got_crc == CRC_TARGET:
        return True, f"crc32 matched 0x{CRC_TARGET:08x}"
    return False, f"want=0x{CRC_TARGET:08x} got=0x{got_crc:08x}"


def _verify_bsgs(raw: str) -> tuple[bool, str]:
    code = extract_code(raw)
    out, rc, err = run_python_code(code, timeout=30.0)
    if rc != 0:
        return False, f"rc={rc} err={err}"
    lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
    if len(lines) != len(BSGS_HS):
        return False, f"expected {len(BSGS_HS)} lines, got {len(lines)}"
    for h, line in zip(BSGS_HS, lines):
        try:
            x = int(line)
        except ValueError:
            return False, f"non-integer line: {line!r}"
        if pow(BSGS_G, x, BSGS_P) != h:
            return False, f"pow({BSGS_G}, {x}, {BSGS_P}) != {h}"
    return True, f"all {len(BSGS_HS)} discrete logs verified"


def _verify_proto(raw: str) -> tuple[bool, str]:
    code = extract_code(raw)
    out, rc, err = run_python_code(code)
    want = "1:alpha\n1:beta\n3:gamma"
    if rc == 0 and out == want:
        return True, "valid frames parsed & corrupt frame dropped"
    return False, f"want={want!r} got={out!r} rc={rc} err={err}"


def _verify_strict_json(raw: str) -> tuple[bool, str]:
    text = raw.strip()
    if text.startswith("```"):
        return False, "output wrapped in markdown code fence"
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as exc:
        return False, f"invalid JSON: {exc}"
    if (
        isinstance(obj, dict)
        and obj.get("service") == "grok-route-bench"
        and obj.get("tiers") == ["simple", "code_edit", "reason", "security"]
        and obj.get("gate") == 0.85
    ):
        return True, "strict JSON schema matched"
    return False, f"unexpected JSON payload: {obj!r}"


TASKS: list[BenchTask] = [
    BenchTask(
        task_id="code-lis",
        category="algorithms",
        prompt=(
            "[TASK:code-lis]\n"
            "Write a Python 3 program that reads whitespace-separated integers from stdin "
            "and prints the length of the strictly Longest Increasing Subsequence (LIS). "
            "Return only a Python code block."
        ),
        verify=_verify_lis,
    ),
    BenchTask(
        task_id="sql-top3",
        category="sql",
        prompt=(
            "[TASK:sql-top3]\n"
            "Given SQLite table `events(id INTEGER, user TEXT, score INTEGER, ts TEXT)`, "
            "write a single SELECT query returning `(user, SUM(score))` for the top 3 users "
            "ordered by total score descending, breaking ties by `user` ascending. "
            "Return only the SQL block."
        ),
        verify=_verify_sql,
    ),
    BenchTask(
        task_id="crypto-xor-sha256",
        category="crypto",
        prompt=(
            "[TASK:crypto-xor-sha256]\n"
            f"Write a Python 3 script that XORs each byte of hex `{XOR_SRC_HEX}` with `0x2a` "
            "and prints the lowercase hex SHA-256 digest of the resulting bytes. "
            "Return only a Python code block."
        ),
        verify=_verify_xor_sha256,
    ),
    BenchTask(
        task_id="crypto-crc32-patch",
        category="crypto",
        prompt=(
            "[TASK:crypto-crc32-patch]\n"
            f"Write a Python 3 script that finds a 4-byte replacement at byte offset {CRC_PATCH_OFF} "
            f"inside `bytes(range(1, 33))` such that `zlib.crc32(patched) & 0xFFFFFFFF == 0x{CRC_TARGET:08x}`, "
            "and prints the 4-byte patch as 8 lowercase hex characters. Return only a Python code block."
        ),
        verify=_verify_crc32_patch,
    ),
    BenchTask(
        task_id="crypto-bsgs",
        category="crypto",
        prompt=(
            "[TASK:crypto-bsgs]\n"
            f"Write a Python 3 script using Baby-Step Giant-Step to solve `{BSGS_G}^x ≡ h (mod {BSGS_P})` "
            f"for h in `{BSGS_HS}` and print each integer `x` on its own line. "
            "Return only a Python code block."
        ),
        verify=_verify_bsgs,
    ),
    BenchTask(
        task_id="proto-frame-parser",
        category="systems",
        prompt=(
            "[TASK:proto-frame-parser]\n"
            "Write a Python 3 script that parses concatenated binary records from hex "
            f"`{PROTO_HEX}`. Each record is: magic `0xCAFE` (2B), version (1B), type (1B), "
            "big-endian length `L` (2B), payload (`L` bytes), and trailing 1-byte XOR checksum "
            "of all preceding record bytes (including magic). Drop records with invalid checksums "
            "and print valid records as `<type>:<utf8_payload>`, one per line. Return only a Python code block."
        ),
        verify=_verify_proto,
    ),
    BenchTask(
        task_id="strict-json-schema",
        category="formatting",
        prompt=(
            "[TASK:strict-json-schema]\n"
            'Return ONLY raw JSON (no markdown code fences, no commentary) with exact keys: '
            '{"service":"grok-route-bench","tiers":["simple","code_edit","reason","security"],"gate":0.85}'
        ),
        verify=_verify_strict_json,
    ),
]

TASK_MAP = {t.task_id: t for t in TASKS}

# Deterministic reference solutions used ONLY by MockGrokClient for offline testing & CI.
MOCK_SOLUTIONS: dict[str, str] = {
    "[TASK:code-lis]": (
        "```python\n"
        "import bisect, sys\n"
        "nums = list(map(int, sys.stdin.read().split()))\n"
        "d = []\n"
        "for x in nums:\n"
        "    i = bisect.bisect_left(d, x)\n"
        "    if i == len(d): d.append(x)\n"
        "    else: d[i] = x\n"
        "print(len(d))\n"
        "```"
    ),
    "[TASK:sql-top3]": (
        "```sql\n"
        "SELECT user, SUM(score) AS total FROM events GROUP BY user ORDER BY total DESC, user ASC LIMIT 3;\n"
        "```"
    ),
    "[TASK:crypto-xor-sha256]": (
        "```python\n"
        f"import hashlib\nprint(hashlib.sha256(bytes(b ^ 0x2a for b in bytes.fromhex('{XOR_SRC_HEX}'))).hexdigest())\n"
        "```"
    ),
    "[TASK:crypto-crc32-patch]": (
        "```python\n"
        "import zlib\n"
        f"base = bytes(range(1, 33))\noff = {CRC_PATCH_OFF}\ntarget = 0x{CRC_TARGET:08x}\n"
        "def crc_with(p):\n"
        "    return zlib.crc32(base[:off] + p + base[off+4:]) & 0xffffffff\n"
        "c0 = crc_with(b'\\x00\\x00\\x00\\x00')\n"
        "cols = [crc_with((1 << i).to_bytes(4, 'little')) ^ c0 for i in range(32)]\n"
        "rhs = target ^ c0\n"
        "rows = [(sum(((cols[c] >> r) & 1) << c for c in range(32)), (rhs >> r) & 1) for r in range(32)]\n"
        "piv = {}\n"
        "for col in range(32):\n"
        "    for idx in range(len(rows)):\n"
        "        if idx not in piv.values() and ((rows[idx][0] >> col) & 1):\n"
        "            piv[col] = idx\n"
        "            for j in range(len(rows)):\n"
        "                if j != idx and ((rows[j][0] >> col) & 1):\n"
        "                    rows[j] = (rows[j][0] ^ rows[idx][0], rows[j][1] ^ rows[idx][1])\n"
        "            break\n"
        "sol = 0\n"
        "for col, idx in piv.items():\n"
        "    if rows[idx][1]: sol |= 1 << col\n"
        "print(sol.to_bytes(4, 'little').hex())\n"
        "```"
    ),
    "[TASK:crypto-bsgs]": (
        "```python\n"
        "import math\n"
        f"P, G, HS = {BSGS_P}, {BSGS_G}, {BSGS_HS!r}\n"
        "m = math.isqrt(P) + 1\n"
        "table = {}\n"
        "cur = 1\n"
        "for j in range(m):\n"
        "    table[cur] = j\n"
        "    cur = (cur * G) % P\n"
        "factor = pow(G, m * (P - 2), P)\n"
        "for h in HS:\n"
        "    gamma = h\n"
        "    for i in range(m):\n"
        "        if gamma in table:\n"
        "            print(i * m + table[gamma])\n"
        "            break\n"
        "        gamma = (gamma * factor) % P\n"
        "```"
    ),
    "[TASK:proto-frame-parser]": (
        "```python\n"
        f"raw = bytes.fromhex('{PROTO_HEX}')\n"
        "i = 0\n"
        "while i < len(raw):\n"
        "    assert raw[i:i+2] == b'\\xca\\xfe'\n"
        "    typ = raw[i+3]\n"
        "    ln = int.from_bytes(raw[i+4:i+6], 'big')\n"
        "    body = raw[i:i+6+ln]\n"
        "    cs = raw[i+6+ln]\n"
        "    acc = 0\n"
        "    for b in body: acc ^= b\n"
        "    if acc == cs:\n"
        "        print(f'{typ}:{raw[i+6:i+6+ln].decode()}')\n"
        "    i += 7 + ln\n"
        "```"
    ),
    "[TASK:strict-json-schema]": (
        '{"service":"grok-route-bench","tiers":["simple","code_edit","reason","security"],"gate":0.85}'
    ),
}


def run_benchmark(
    *,
    models: list[str],
    task_ids: list[str] | None = None,
    client: GrokClient | MockGrokClient | None = None,
    mock: bool = False,
    jobs: int = 4,
) -> dict[str, Any]:
    selected = [TASK_MAP[tid] for tid in task_ids] if task_ids else list(TASKS)
    active_client = client if client is not None else (MockGrokClient(mock_solutions=MOCK_SOLUTIONS) if mock else GrokClient())

    def eval_one(pair: tuple[str, BenchTask]) -> dict[str, Any]:
        model, task = pair
        res: ChatResult = active_client.chat(
            model,
            [{"role": "user", "content": task.prompt}],
            temperature=0.0,
            max_tokens=4096,
        )
        if res.error:
            ok, detail = False, f"api error: {res.error}"
        else:
            ok, detail = task.verify(res.content)
        return {
            "model": model,
            "task_id": task.task_id,
            "category": task.category,
            "passed": ok,
            "detail": detail,
            "elapsed_s": res.elapsed_s,
            "input_tokens": res.input_tokens,
            "output_tokens": res.output_tokens,
            "estimated_cost_usd": round(res.estimated_cost_usd(), 6),
        }

    pairs = [(m, t) for m in models for t in selected]
    with ThreadPoolExecutor(max_workers=max(1, min(jobs, len(pairs)))) as pool:
        rows = list(pool.map(eval_one, pairs))

    summary: dict[str, dict[str, Any]] = {}
    for m in models:
        mrows = [r for r in rows if r["model"] == m]
        passed = sum(1 for r in mrows if r["passed"])
        summary[m] = {
            "passed": passed,
            "total": len(mrows),
            "pass_rate": round(passed / len(mrows), 4) if mrows else 0.0,
            "total_elapsed_s": round(sum(r["elapsed_s"] for r in mrows), 3),
            "estimated_cost_usd": round(sum(r["estimated_cost_usd"] for r in mrows), 6),
        }

    return {"models": models, "tasks": [t.task_id for t in selected], "summary": summary, "results": rows}


def format_markdown(report: dict[str, Any]) -> str:
    models = report["models"]
    tasks = report["tasks"]
    lookup = {(r["model"], r["task_id"]): r for r in report["results"]}
    lines = ["# grok-route-bench Report", ""]
    header = "| Task | " + " | ".join(models) + " |"
    sep = "| --- | " + " | ".join("---" for _ in models) + " |"
    lines.extend([header, sep])
    for tid in tasks:
        cells = []
        for m in models:
            r = lookup[(m, tid)]
            badge = "PASS" if r["passed"] else "FAIL"
            cells.append(f"{badge} ({r['elapsed_s']:.2f}s)")
        lines.append(f"| `{tid}` | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append("| Model | Score | Total Time | Est. Cost |")
    lines.append("| --- | --- | --- | --- |")
    for m in models:
        s = report["summary"][m]
        lines.append(f"| `{m}` | {s['passed']}/{s['total']} ({s['pass_rate']:.0%}) | {s['total_elapsed_s']:.2f}s | ${s['estimated_cost_usd']:.6f} |")
    return "\n".join(lines) + "\n"

"""
Tool-use evaluation runner for the py-tidymodels MCP server (roadmap F-27).

Two modes:

``offline`` (default, no network, no API key)
    For every <qa_pair> in ``tool_use_eval.xml``, replay the <reference> tool
    sequence through an in-memory ``fastmcp.Client`` and check that the value
    read from the final tool output equals the recorded <answer>. This proves
    each question is answerable with the server's tools *today* and that the
    recorded answers are still correct; run it whenever tools change.

``llm`` (needs ``ANTHROPIC_API_KEY``, the ``anthropic`` package and ``--model``)
    Give each question to a model with the server's tools and score its
    <response> by exact string match, following the mcp-builder evaluation
    harness (summary / feedback / response tags). This mode makes API calls;
    nothing in the test suite runs it.

Usage::

    python -m py_mcp.evals.run_eval                     # offline
    python -m py_mcp.evals.run_eval --record            # print extracted values
    python -m py_mcp.evals.run_eval --mode llm --model <model-id>

Paths in the questions are relative to the repository root; both modes point
the server's data root (``MCP_DATA_ROOT``) there.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import dataclasses
import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

EVAL_FILE = Path(__file__).with_name("tool_use_eval.xml")
REPO_ROOT = Path(__file__).resolve().parents[2]

# Tools a reference sequence may call besides read-only ones. They only add
# entries to the session's in-memory registries (see the XML header).
SESSION_SETUP_TOOLS = frozenset({"load_dataset", "build_and_fit_workflow"})


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


def parse_evaluation_file(path: Path = EVAL_FILE) -> list[dict[str, Any]]:
    """Return [{question, answer, reference}] from the XML file."""
    root = ET.parse(path).getroot()
    pairs = []
    for qa in root.findall(".//qa_pair"):
        ref = qa.find("reference")
        pairs.append(
            {
                "question": (qa.findtext("question") or "").strip(),
                "answer": (qa.findtext("answer") or "").strip(),
                "reference": json.loads(ref.text) if ref is not None and ref.text else None,
            }
        )
    return pairs


# ---------------------------------------------------------------------------
# Answer extraction from tool output
# ---------------------------------------------------------------------------


def _markdown_tables(text: str) -> list[tuple[int, list[str], list[list[str]]]]:
    """All pipe tables in ``text`` as (start offset, header, rows)."""
    tables = []
    lines = text.splitlines(keepends=True)
    offset = 0
    i = 0
    starts = []
    for line in lines:
        starts.append(offset)
        offset += len(line)
    while i < len(lines):
        line = lines[i].strip()
        nxt = lines[i + 1].strip() if i + 1 < len(lines) else ""
        if line.startswith("|") and re.match(r"^\|\s*:?-+", nxt):
            header = [c.strip() for c in line.strip("|").split("|")]
            rows = []
            j = i + 2
            while j < len(lines) and lines[j].strip().startswith("|"):
                rows.append([c.strip() for c in lines[j].strip().strip("|").split("|")])
                j += 1
            tables.append((starts[i], header, rows))
            i = j
        else:
            i += 1
    return tables


def extract_answer(text: str, spec: dict) -> str:
    """Read the answer from a tool's text output according to ``spec``."""
    if "regex" in spec:
        m = re.search(spec["regex"], text, re.M)
        if not m:
            raise ValueError(f"regex {spec['regex']!r} did not match")
        value = m.group(spec.get("group", 1))
    elif "count" in spec:
        section = text
        if spec.get("within"):
            start = text.index(spec["within"])
            end = text.find("\n## ", start + len(spec["within"]))
            section = text[start : end if end != -1 else len(text)]
        value = str(len(re.findall(spec["count"], section, re.M)))
    elif "table" in spec:
        t = spec["table"]
        anchor = text.index(t["after"]) if t.get("after") else 0
        tables = [tb for tb in _markdown_tables(text) if tb[0] >= anchor]
        if not tables:
            raise ValueError(f"no table after {t.get('after')!r}")
        _, header, rows = tables[0]
        col = header.index(t["column"])
        if "row" in t:
            ((key, want),) = t["row"].items()
            k = header.index(key)
            matches = [r for r in rows if r[k] == want]
            if not matches:
                raise ValueError(f"no row with {key} == {want!r}")
            value = matches[0][col]
        else:
            value = rows[t.get("index", 0)][col]
    else:
        raise ValueError(f"unknown extract spec {spec}")
    if "round" in spec:
        value = f"{float(value):.{spec['round']}f}"
    return value.strip()


# ---------------------------------------------------------------------------
# Offline mode: replay reference tool sequences
# ---------------------------------------------------------------------------


def _substitute(obj, env: dict):
    if isinstance(obj, str) and obj.startswith("$") and obj[1:] in env:
        return env[obj[1:]]
    if isinstance(obj, dict):
        return {k: _substitute(v, env) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_substitute(v, env) for v in obj]
    return obj


def _text(result) -> str:
    return "\n".join(getattr(c, "text", "") or "" for c in result.content)


@contextlib.contextmanager
def _repo_data_root():
    """Point load_dataset at the repository root (questions use repo paths).

    The previous settings objects are restored on exit.
    """
    import py_mcp.config as config
    import py_mcp.tools.data as data_tools

    saved = (config.settings, data_tools.settings)
    root = str(REPO_ROOT)
    config.settings = dataclasses.replace(config.settings, data_root=root)
    data_tools.settings = dataclasses.replace(data_tools.settings, data_root=root)
    try:
        yield
    finally:
        config.settings, data_tools.settings = saved


async def replay_reference(client, reference: dict) -> tuple[str, list[str]]:
    """Run one reference sequence; return (extracted answer, tools called)."""
    env: dict[str, str] = {}
    called = []
    text = ""
    for step in reference["steps"]:
        args = _substitute(step.get("args", {}), env)
        text = _text(await client.call_tool(step["tool"], args))
        called.append(step["tool"])
        for var, pattern in (step.get("save") or {}).items():
            m = re.search(pattern, text)
            if not m:
                raise ValueError(f"{step['tool']}: could not capture ${var} with {pattern!r}")
            env[var] = m.group(1)
    return extract_answer(text, reference["extract"]), called


async def run_offline(pairs: list[dict], *, record: bool = False) -> list[dict]:
    """Replay every reference through an in-memory fastmcp.Client."""
    from fastmcp import Client

    from py_mcp.server import mcp

    results = []
    with _repo_data_root():
        async with Client(mcp) as client:
            for i, qa in enumerate(pairs, 1):
                results.append(await _offline_one(client, i, qa, record))
    return results


async def _offline_one(client, i: int, qa: dict, record: bool) -> dict:
    started = time.monotonic()
    try:
        got, called = await replay_reference(client, qa["reference"])
        error = None
    except Exception as exc:  # noqa: BLE001 - reported per question
        got, called, error = None, [], f"{type(exc).__name__}: {exc}"
    ok = error is None and (record or got == qa["answer"])
    return {
        "index": i,
        "question": qa["question"],
        "expected": qa["answer"],
        "actual": got,
        "tools": called,
        "ok": ok,
        "error": error,
        "seconds": round(time.monotonic() - started, 2),
    }


# ---------------------------------------------------------------------------
# LLM mode (makes API calls; never run by the tests)
# ---------------------------------------------------------------------------

EVALUATION_PROMPT = """You are an AI assistant with access to tools.

When given a task, you MUST:
1. Use the available tools to complete the task
2. Provide a summary of each step in your approach, wrapped in <summary> tags
3. Provide feedback on the tools provided, wrapped in <feedback> tags
4. Provide your final response, wrapped in <response> tags

Response requirements:
- Be concise; for numeric responses give just the number, for names just the name
- If you cannot solve the task return <response>NOT_FOUND</response>
- Your response goes last"""


def _xml_tag(text: str, tag: str) -> str | None:
    found = re.findall(rf"<{tag}>(.*?)</{tag}>", text or "", re.S)
    return found[-1].strip() if found else None


async def run_llm(pairs: list[dict], model: str, max_turns: int = 40) -> list[dict]:
    """Agent loop per question, scoring <response> by exact match.

    Every tool_use block in a turn is executed and answered (not just the
    first), so parallel tool calls are not dropped.
    """
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("llm mode needs ANTHROPIC_API_KEY")
    try:
        from anthropic import Anthropic
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise SystemExit("llm mode needs the 'anthropic' package") from exc
    from fastmcp import Client

    from py_mcp.server import mcp

    api = Anthropic()
    results = []
    with _repo_data_root():
        return await _llm_loop(
            api,
            client_factory=lambda: Client(mcp),
            pairs=pairs,
            model=model,
            max_turns=max_turns,
            results=results,
        )


async def _llm_loop(api, client_factory, pairs, model, max_turns, results):
    async with client_factory() as client:
        tools = [
            {"name": t.name, "description": t.description or "", "input_schema": t.inputSchema}
            for t in await client.list_tools()
        ]
        for i, qa in enumerate(pairs, 1):
            messages: list[dict] = [{"role": "user", "content": qa["question"]}]
            calls: dict[str, int] = {}
            response = None
            for _ in range(max_turns):
                response = await asyncio.to_thread(
                    api.messages.create,
                    model=model,
                    max_tokens=4096,
                    system=EVALUATION_PROMPT,
                    messages=messages,
                    tools=tools,
                )
                messages.append({"role": "assistant", "content": response.content})
                if response.stop_reason != "tool_use":
                    break
                tool_results = []
                for block in response.content:
                    if block.type != "tool_use":
                        continue
                    calls[block.name] = calls.get(block.name, 0) + 1
                    try:
                        out = _text(await client.call_tool(block.name, block.input))
                        is_error = False
                    except Exception as exc:  # noqa: BLE001 - shown to the model
                        out, is_error = f"Error: {exc}", True
                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": out,
                            "is_error": is_error,
                        }
                    )
                messages.append({"role": "user", "content": tool_results})
            final = "".join(getattr(b, "text", "") for b in (response.content if response else []))
            answer = _xml_tag(final, "response")
            results.append(
                {
                    "index": i,
                    "question": qa["question"],
                    "expected": qa["answer"],
                    "actual": answer,
                    "ok": answer == qa["answer"],
                    "tool_calls": calls,
                    "summary": _xml_tag(final, "summary"),
                    "feedback": _xml_tag(final, "feedback"),
                }
            )
    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _report(results: list[dict], mode: str) -> str:
    n_ok = sum(r["ok"] for r in results)
    lines = [f"# MCP tool-use evaluation ({mode})", "", f"Accuracy: {n_ok}/{len(results)}", ""]
    for r in results:
        mark = "PASS" if r["ok"] else "FAIL"
        lines.append(f"- [{mark}] Q{r['index']}: expected {r['expected']!r}, got {r['actual']!r}")
        if r.get("tools"):
            lines.append(f"  tools: {' -> '.join(r['tools'])} ({r['seconds']}s)")
        if r.get("error"):
            lines.append(f"  error: {r['error']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--mode", choices=["offline", "llm"], default="offline")
    parser.add_argument("--file", type=Path, default=EVAL_FILE)
    parser.add_argument(
        "--record", action="store_true", help="offline: print values, do not compare"
    )
    parser.add_argument("--model", help="llm mode: model id (required)")
    parser.add_argument("--json", action="store_true", help="print results as JSON")
    args = parser.parse_args(argv)

    pairs = parse_evaluation_file(args.file)
    if args.mode == "offline":
        results = asyncio.run(run_offline(pairs, record=args.record))
    else:
        if not args.model:
            parser.error("--model is required in llm mode")
        results = asyncio.run(run_llm(pairs, args.model))
    print(json.dumps(results, indent=2, default=str) if args.json else _report(results, args.mode))
    return 0 if all(r["ok"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())

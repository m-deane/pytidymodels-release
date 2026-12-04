"""
F-27: the tool-use evaluation set is well formed and every reference tool
sequence still produces the recorded answer through a real fastmcp.Client.

Only the offline mode runs here; the LLM mode needs an API key and is never
exercised by the tests.
"""

import asyncio
import xml.etree.ElementTree as ET

import pytest
from fastmcp import Client

from py_mcp.annotations import READ_ONLY_TOOLS
from py_mcp.evals.run_eval import (
    EVAL_FILE,
    SESSION_SETUP_TOOLS,
    extract_answer,
    parse_evaluation_file,
    run_offline,
)
from py_mcp.server import mcp


@pytest.fixture(scope="module")
def pairs():
    return parse_evaluation_file(EVAL_FILE)


@pytest.mark.mcp
class TestEvaluationFile:
    def test_xml_validates_with_thirteen_pairs(self, pairs):
        root = ET.parse(EVAL_FILE).getroot()
        assert root.tag == "evaluation"
        assert len(root.findall("qa_pair")) == 13
        assert len(pairs) == 13
        for qa in pairs:
            assert qa["question"] and qa["answer"]
            assert "\n" not in qa["answer"], "answers must be single values"
            assert qa["reference"]["steps"] and qa["reference"]["extract"]

    def test_questions_are_unique(self, pairs):
        assert len({qa["question"] for qa in pairs}) == len(pairs)

    def test_reference_tools_exist_and_are_read_only_or_session_setup(self, pairs):
        async def _names():
            async with Client(mcp) as client:
                return {t.name for t in await client.list_tools()}

        registered = asyncio.run(_names())
        for qa in pairs:
            for step in qa["reference"]["steps"]:
                tool = step["tool"]
                assert tool in registered, tool
                assert tool in READ_ONLY_TOOLS or tool in SESSION_SETUP_TOOLS, tool

    def test_answers_are_diverse(self, pairs):
        assert len({qa["answer"] for qa in pairs}) >= 8


@pytest.mark.mcp
class TestExtractors:
    TABLE = (
        "### Numeric Summary\n"
        "| stat | a | b |\n|:--|:--|:--|\n| mean | 1.25 | 2.5 |\n| std | 0.1 | 0.2 |\n"
    )

    def test_table_row_column_and_round(self):
        spec = {
            "table": {"after": "Numeric Summary", "row": {"stat": "mean"}, "column": "a"},
            "round": 1,
        }
        assert extract_answer(self.TABLE, spec) == "1.2"  # 1.25 -> '1.2' (float formatting)

    def test_table_index(self):
        assert extract_answer(self.TABLE, {"table": {"index": 1, "column": "b"}}) == "0.2"

    def test_count_within_section(self):
        text = "## A\n| `x` |\n| `y` |\n## B\n| `z` |\n"
        assert extract_answer(text, {"count": r"^\| `", "within": "## A"}) == "2"

    def test_regex_miss_raises(self):
        with pytest.raises(ValueError):
            extract_answer("nothing here", {"regex": r"Total: (\d+)"})


@pytest.mark.mcp
class TestOfflineRun:
    def test_every_reference_sequence_yields_the_recorded_answer(self, pairs):
        results = asyncio.run(run_offline(pairs))
        failures = [r for r in results if not r["ok"]]
        assert not failures, failures
        # The sequences really ran through the client (multi-step ones included).
        assert sum(len(r["tools"]) > 1 for r in results) >= 6

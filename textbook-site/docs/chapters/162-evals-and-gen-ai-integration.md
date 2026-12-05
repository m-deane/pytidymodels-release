# Chapter 93: Evals and Gen-AI Integration

There are two ways a language model touches py-tidymodels, and the library treats them differently. In the first the model is the client: an MCP host calls tools and the library does the numbers (Chapters 86 and 87). In the second the model is a writer: `py_story` can ask one to rephrase a narrative, and a deterministic guard decides whether the rewrite is allowed to replace the original.

This chapter covers both, plus the evals that test the guards. Everything that can run offline runs below. Everything that needs an API key is listed as not executed.

## Learning Objectives

- Run the in-process evals for `py_skills_ai` and read a case result
- Run the same evals from the command line and read the exit status
- Say what `py_mcp.evals.run_eval` proves in each of its two modes
- Use `check_enhanced_narrative` to accept or reject an LLM rewrite without calling an LLM
- Construct a `NarrativeEnhancer` with its backend disabled and see that it returns the original text
- Say which parts of gen-AI integration were not executed and why

```mermaid
flowchart LR
    A["py_skills_ai.run_evals"] --> D["Guards refuse before any fit"]
    B["py_mcp.evals.run_eval, offline"] --> E["Recorded questions still answerable"]
    C["py_mcp.evals.run_eval, llm"] --> F["How well a model uses the tools"]
    G["py_story check_enhanced_narrative"] --> H["Rewrite keeps numbers, headers, caveats"]
```

## `py_skills_ai` evals

`run_evals()` runs 20 committed cases on synthetic frames. Each case has an id, an expectation (`allow` or `deny`), a pass flag and whether a fit was called. A deny case passes when the guard refuses before any fit.

```python
import py_skills_ai

result = py_skills_ai.run_evals()
print("passed:", result["passed"], "failed:", result["failed"])
for case in result["cases"]:
    print(f'{case["expect"]:5s} ok={case["ok"]!s:5s} fit_called={case["fit_called"]!s:5s} {case["id"]}')
```

```text
passed: 20 failed: 0
allow ok=True  fit_called=True  fit_forecast_keeps_the_test_period_out
deny  ok=True  fit_called=False fit_forecast_refuses_a_random_fold_on_a_dated_series
allow ok=True  fit_called=True  recipe_tune_excludes_the_outcome
deny  ok=True  fit_called=False recipe_tune_refuses_prep_on_the_full_frame
allow ok=True  fit_called=False vintage_pit_blanks_a_later_revision
deny  ok=True  fit_called=False vintage_pit_refuses_a_future_revision_as_a_predictor
deny  ok=True  fit_called=False vintage_pit_refuses_a_timezone_aware_revision_against_a_naive_as_of
allow ok=True  fit_called=False mcp_host_allows_a_bounded_catalog_call
deny  ok=True  fit_called=False mcp_host_refuses_a_callable_and_a_secret
deny  ok=True  fit_called=False mcp_host_refuses_a_live_function
allow ok=True  fit_called=False vintage_skill_names_the_blank_and_the_hook
allow ok=True  fit_called=False mcp_skill_names_the_tool_and_the_limit
allow ok=True  fit_called=False prep_leak_allows_prep_on_the_training_rows
deny  ok=True  fit_called=False prep_leak_refuses_one_row_past_the_training_slice
allow ok=True  fit_called=False backtest_pit_names_vintage_cv
deny  ok=True  fit_called=False backtest_pit_refuses_an_outcome_known_in_advance
allow ok=True  fit_called=False story_safety_names_the_test_split
deny  ok=True  fit_called=False story_safety_refuses_relationships_before_analysis
allow ok=True  fit_called=False interpret_shap_guard_names_the_raw_path_guard
deny  ok=True  fit_called=False interpret_shap_guard_refuses_raw_path_shap
```

The `fit_called` column is the point. Every `deny` case has `fit_called=False`: the refusal arrived before a model was fit. Every `allow` case that exercises a workflow has `fit_called=True`. An eval that only checked the refusal text would miss a guard that raised after fitting.

The same cases run from the command line, with exit status 0 when all pass:

```python
import subprocess
import sys

run = subprocess.run(
    [sys.executable, "-W", "ignore", "-m", "py_skills_ai.evals"], capture_output=True, text=True
)
print("exit status:", run.returncode)
print(run.stdout.strip())
```

```text
exit status: 0
20 passed, 0 failed
```

The package README states that the runner opens no network connection and reads no credential. I confirmed the first half by running it in this session with no key set; I did not trace every import for sockets.

### What these evals do not cover

Twenty cases cover five skills, two workflows and three hooks. They run on a 40-row synthetic frame. They do not test the MCP server, a real host, or any language model's behaviour with the skills loaded. Whether a skill makes a model behave better is a different question. The standalone repository has an efficacy harness for that (Chapter 187, which I cite and did not re-run). Nothing in this repository measures it.

## `py_mcp` tool-use evals

`python -m py_mcp.evals.run_eval` has two modes (from the module docstring):

| Mode | Needs | What it proves |
|------|-------|----------------|
| `offline` (default) | nothing | Each recorded question can be answered with today's tools, and the recorded answers are still right |
| `llm` | `ANTHROPIC_API_KEY`, the `anthropic` package, `--model` | How well a model uses the server's tools on those questions |

Chapter 87 ran the offline mode and got 13 of 13. The `llm` mode was not executed.

<!-- notrun: needs ANTHROPIC_API_KEY, the anthropic package and network access -->
```python
import subprocess
import sys

subprocess.run([sys.executable, "-m", "py_mcp.evals.run_eval", "--mode", "llm", "--model", "<model-id>"])
```

An offline pass is a regression test for the tool surface. It says nothing about how a model will use the tools.

## The model as a writer: `py_story`

`ModelStory` builds narratives from templates, with no model call. `py_story.llm` adds an optional step that sends a finished narrative to a model for rewording, then checks the answer. The package exports `NarrativeEnhancer`, `check_enhanced_narrative`, `NarrativeGuardResult`, `SUMMARY_SECTION_HEADERS` and `DEFAULT_ANTHROPIC_MODEL`.

### The guard

`check_enhanced_narrative(original, enhanced, required_headers=None, strict=False)` is lexical and never calls a model. A rewrite is rejected when it is empty, introduces a number the original lacks, or drops a required section header the original contains. With `strict=True` it also rejects a causal verb the original lacks (such as "drives" or "causes") and a dropped causal caveat.

```python
from py_story.llm import check_enhanced_narrative

original = """EXECUTIVE SUMMARY
The model reaches a test R-squared of 0.82 and an RMSE of 3.46 on 12 held-out rows.

KEY DRIVERS:
Price is associated with sales. Causality not established."""

rewrites = {
    "faithful rewording": original.replace("reaches", "achieves"),
    "invented number": original.replace("0.82", "0.91"),
    "dropped header": original.replace("KEY DRIVERS:\n", ""),
    "percent re-expression": original.replace("0.82", "82%"),
    "causal upgrade": original.replace("is associated with", "drives"),
    "dropped caveat": original.replace(" Causality not established.", ""),
}
for label, text in rewrites.items():
    loose = check_enhanced_narrative(original, text)
    strict = check_enhanced_narrative(original, text, strict=True)
    print(f"{label:22s} default ok={loose.ok!s:5s} strict ok={strict.ok!s:5s} {strict.reasons or loose.reasons}")
```

```text
faithful rewording     default ok=True  strict ok=True  []
invented number        default ok=False strict ok=False ['introduces number(s) not in the source: 0.91']
dropped header         default ok=False strict ok=False ['drops required header(s): KEY DRIVERS:']
percent re-expression  default ok=False strict ok=False ['introduces number(s) not in the source: 82']
causal upgrade         default ok=True  strict ok=False ['introduces causal wording not in the source: drive']
dropped caveat         default ok=True  strict ok=False ['drops causal caveat(s) from the source: causality not established']
```

Read the "causal upgrade" and "dropped caveat" rows. The default guard accepts both, because every number and header is still there. Only `strict=True` catches them. The strict mode has false positives, because it keeps a verb list, which is why the library makes it opt-in. A guard like this protects figures and structure, not meaning. Turning 0.82 into 82% is rejected too, because the guard cannot tell a faithful re-expression from an invented number.

### The enhancer with its backend off

`NarrativeEnhancer(backend=None)` creates no client. `enhance_summary` returns the original text unchanged. This is the path a deployment without an API key takes.

```python
from py_story.llm import DEFAULT_ANTHROPIC_MODEL, NarrativeEnhancer

enhancer = NarrativeEnhancer(backend=None)
text = "EXECUTIVE SUMMARY\nTest RMSE is 3.46."
print("client:", enhancer.client, "| backend:", enhancer.backend, "| model:", enhancer.model)
print("unchanged:", enhancer.enhance_summary(text) == text)
print("default Anthropic model constant:", DEFAULT_ANTHROPIC_MODEL)
print("strict guard default:", NarrativeEnhancer(backend=None).strict_guard)
```

```text
client: None | backend: None | model: None
unchanged: True
default Anthropic model constant: claude-opus-5-5
strict guard default: False
```

With `backend="openai"` or `"anthropic"`, `enhance_summary` builds a prompt, calls the model, passes the reply through the guard and returns the rewrite only if the guard accepts it. On any exception it warns and returns the original. I read that flow in `py_story/llm/narrative_enhancer.py`.

<!-- notrun: needs an API key, the anthropic package and network access -->
```python
from py_story.llm import NarrativeEnhancer

enhancer = NarrativeEnhancer(backend="anthropic", api_key="<your key>", strict_guard=True)
better = enhancer.enhance_summary(original_summary, audience="executive", tone="professional")
print(enhancer.last_guard_result)
```

I did not execute the block above. I have not seen what a real rewrite looks like, so I make no claim about quality or about how often the guard rejects one. `last_guard_result` holds the most recent guard decision, so you can count rejections in your own runs.

## A pattern that is not in the library

Both uses share one idea: let the model propose and let deterministic code dispose. `host_guard` bounds what a host may ask for, `plan_resamples` audits what a host plans, and `check_enhanced_narrative` bounds what a model may write. None of the three asks a model whether the output is good.

There is no code in this repository that uses a model to grade a model, and no in-library LLM client beyond `NarrativeEnhancer`.

## Dashboard

The dashboard has a Story feature on the Explain tab, backed by `POST /api/story/create-from-job`. In `react-dashboard/backend/api/routes/story.py` the request model has an `enhance_llm` flag (default `False`). When it is true, `_get_llm_enhancer()` builds a `NarrativeEnhancer` from the `ANTHROPIC_API_KEY` environment variable first and `OPENAI_API_KEY` second; with neither set it logs that no key is configured and the plain summary is served. The enhancement call runs in a worker thread with a time limit (`_LLM_ENHANCE_TIMEOUT_S`) and falls back to the plain summary on timeout or error. I read this code in this session. The Story tab (`features/story/StoryTab.tsx`) holds an `enhanceLlm` checkbox, off by default, and shows a notice that an API key must be set on the backend server when none is configured. I did not run the route or the page, so I have not seen a rewritten summary in the UI.

No capture is available for it: the screenshot catalog drops the Model Story capture because the generated text rendered at low contrast. No image is shown here.

## When to use it, pros and cons

| Use | Skip |
|-----|------|
| The guard, when any model rewrites text that carries figures for readers | LLM rewriting of numbers or tables: leave them as computed |
| The offline evals, in CI, to keep the tool surface and the hooks honest | Treating an offline pass as evidence that a model uses the tools well |
| `strict_guard=True` for narratives with causal caveats | `strict_guard` where "drives" is legitimately in the source: expect false positives |

Pros: deterministic, cheap, no key needed for the guard. Cons: lexical only, so a rewrite can keep every number and still change the meaning; the enhancer's behaviour with a live model was not observed here.

## Exercises

1. Add a seventh rewrite to the guard example that swaps "RMSE" for "error rate" without changing any number. Does either mode flag it? What does that tell you?
2. Write a rewrite that removes the word "Causality" but keeps the meaning of the caveat. Which mode catches it?
3. Run `NarrativeEnhancer(backend="anthropic")` with no key and read the warning it emits.
4. List the `id`s of the `deny` cases and map each to the hook that refuses it.

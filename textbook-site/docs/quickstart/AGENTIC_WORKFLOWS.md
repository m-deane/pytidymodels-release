# Agentic Workflows

**Audience:** Operators composing search + MCP + scheduled residual checks  
**Deep dive:** [Chapter 89](../chapters/48-agentic-workflows.md) · search [Chapter 22](../chapters/14-iterative-search.md) · MCP [Chapter 85](../chapters/44-mcp-for-modelers.md)

Agentic here is **three library pieces**, not a free-running LLM. You (or cron, or an MCP host) call them. There is no `OperatorSession`, `run_agent_tick`, `register_schedule` or `ScheduledAgentLoop` in the code base.

![Style A: iterative_search → MCP host → scheduled check you own. The figure still shows retired boxes and needs regenerating.](../images/style-a/sa_ch48_four_layers.png)

| Piece | Object | Where |
|------|--------|-------|
| Search | `iterative_search` + `IterationState` | Python; or MCP `run_formula_search` / `cancel_formula_search` |
| Host | 114 MCP tools, 10 prompts, 13 resources (counted from the live server on 2026-12-04, Chapter 86) | Chat client; not a dashboard station |
| Scheduled check | your cron / CI job over `get_group_residuals()` or `run_vintage_backtest` | **Not** dashboard Monitoring; no library scheduler |

## One-shot vs a loop

Use `workflow().fit(train)` when the formula is known. Use `iterative_search(..., state_path=)` when you will iterate formulas this week.

<!-- notrun: fragment, `train` and `cv` are not defined here; the runnable version with real output is Chapter 90 -->
```python title="Search remembers; you decide what to fit"
from py_workflowsets import iterative_search

result = iterative_search(
    data=train, formulas=["sales ~ promo", "sales ~ promo + price"],
    models=[linear_reg()], resamples=cv, state_path="search.json",
)
print(result.best_formula, result.best_score, result.convergence_reason)
```

From an MCP host, the equivalent is `run_formula_search(dataset_id, formulas=[...], search_id="s1")`; stop it with `cancel_formula_search("s1")` and continue with `resume=True`. The host's own tool-approval prompt is the human gate.

The library ships no scheduler, triage queue or alert tool. If you want a recurring residual check, run your own script from cron or CI (Chapter 89, Layer 4). Dashboard Monitoring is a snapshot of the last fit, not a scheduled check.

Runnable versions of the loops on this page, with real output: [Chapter 90](../chapters/163-agentic-loops-in-practice.md). Tool inventory: [Chapter 86](../chapters/158-the-mcp-tool-inventory.md). Guards and evals: [Chapters 91 to 93](../chapters/160-in-repo-skills-files.md).

See also [ITERATIVE_WORKFLOW_SEARCH.md](ITERATIVE_WORKFLOW_SEARCH.md), [MCP_SERVER_GUIDE.md](MCP_SERVER_GUIDE.md), [REACT_DASHBOARD_STUDIO.md](REACT_DASHBOARD_STUDIO.md).

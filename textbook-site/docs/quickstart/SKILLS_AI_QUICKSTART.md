# In-repo skills, hooks and evals

`py_skills_ai` ships inside the library. It is not the standalone skills repository in Chapter 90. Chapter 105 is the longer map. This page is the inventory and the three hooks.

On 3 Dec 2026, `list_items()` returned 5 skills, 2 workflows, 3 hooks and 20 eval cases. `run_evals()` passed 20 and failed 0.

```python
from collections import Counter
import py_skills_ai

items = py_skills_ai.list_items()
print(Counter(i["kind"] for i in items))
print(sorted(i["name"] for i in items if i["kind"] == "skill"))
print(sorted(i["name"] for i in items if i["kind"] == "hook"))
print(py_skills_ai.run_hook("pit_leak", {"split": "random", "dated": True}))
print(py_skills_ai.run_hook("host_guard", {"tool": "list_models", "limit": 5}))
print(py_skills_ai.run_hook("prep_leak", {"prep_rows": 161, "train_rows": 160}))
res = py_skills_ai.run_evals()
print(res["passed"], res["failed"])
```

```text
Counter({'eval': 20, 'skill': 5, 'hook': 3, 'workflow': 2})
['backtest_pit', 'interpret_shap_guard', 'mcp_host_usage', 'story_safety', 'vintage_pit_safety']
['host_guard', 'pit_leak', 'prep_leak']
{'allow': False, 'reason': 'a random fold on a dated series uses the future as if it were the past'}
{'allow': True, 'reason': 'bounded catalog call'}
{'allow': False, 'reason': 'prep rows include rows past the training slice'}
20 0
```

`load_skill(name)` reads one of those five files. An unknown name raises `ValueError` and lists them. `run_workflow` is still `fit_forecast` or `recipe_tune`.

`list_skills` on the MCP server is the read-only catalogue. It calls `list_items` and `load_skill`. It does not call `run_workflow`, `run_hook` or `run_evals`.

The three hooks, one allowed call and one refused call:

| Hook | Allowed | Refused |
|---|---|---|
| `pit_leak` | a dated split that is not a random fold | `{"split": "random", "dated": True}` |
| `host_guard` | `{"tool": "list_models", "limit": 5}` | a key named `password` or `api-key` |
| `prep_leak` | `prep_rows` inside `train_rows` | `prep_rows` one above `train_rows` |

`pit_leak.blank_after_as_of` builds a vintage with `create_vintage_data` and blanks columns published after `as_of`. `prep_leak` refuses a normalize, center or scale step whose columns include the outcome.

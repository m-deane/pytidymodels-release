# py-skills-ai

<!-- api-read-next:start -->

## Read next

Importing `py_skills_ai` does not open a network client. `run_evals` runs the committed cases.

* [Using the skills](../../chapters/96-using-the-skills.md)
* [How the skills are built and verified](../../chapters/97-how-the-skills-are-built-and-verified.md)

<!-- api-read-next:end -->

## Public signatures

<!-- api-signature-catalog:start -->

```text
CASES <tuple>
    Built-in immutable sequence. If no argument is given, the constructor returns an empty tuple. If iterable is specified the tuple is initialized from iterable's items. If the argument is a tuple, the return value is th...
Path(*args, **kwargs)
    PurePath subclass that can make system calls. Path represents a filesystem path but unlike PurePath, also offers methods to do system calls on path objects. Depending on your system, instantiating a Path will return e...
evals <module py_skills_ai.evals>
    Committed eval cases. Run them with python -m py_skills_ai.evals.
fit_forecast <module py_skills_ai.workflows.fit_forecast>
    Fit a linear model on the past of a dated series and hold out the last horizon.
hooks <module py_skills_ai.hooks>
    Safety hooks for the seeded skills.
host_guard <module py_skills_ai.hooks.host_guard>
    Refuse a host event that carries a callable, a secret, or an Ask Omega token.
list_items()
    Return the seeded skills, workflows, hooks and eval cases.
load_skill(name)
    Return the frontmatter and body of a seeded skill. No network.
pit_leak <module py_skills_ai.hooks.pit_leak>
    Point-in-time checks for a dated series and for vintage revisions.
recipe_tune <module py_skills_ai.workflows.recipe_tune>
    Tune a small grid on a recipe that keeps the outcome out of the predictors.
run_evals()
    Run the eight committed cases. Returns passed, failed and cases.
run_hook(name, event)
    Run pit_leak or host_guard. The result is allow plus a reason.
run_workflow(name, **kwargs)
    Run fit_forecast or recipe_tune. A refused case raises ValueError before fit.
workflows <module py_skills_ai.workflows>
    Seeded workflows. Each one checks its bounds before fit.
```

<!-- api-signature-catalog:end -->

## December 2026

`list_items()` returns skills, workflows, hooks, then eval cases. On 3 Dec 2026 that was 5 skills (`vintage_pit_safety`, `mcp_host_usage`, `backtest_pit`, `story_safety`, `interpret_shap_guard`), 2 workflows, 3 hooks (`pit_leak`, `host_guard`, `prep_leak`) and 20 eval cases. `run_evals()` passed 20 and failed 0.

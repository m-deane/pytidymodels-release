# Bayesian bug-hunt autopilot — checkpoint

**Last updated:** 2026-08-16, after round 9's commit+push.
**Repo state at time of writing:** `main` @ `307ac78d` (round 9's commit), clean working
tree except an unrelated pre-existing untracked video file in repo root (not part of
this effort — leave it alone).

## What this is

An open-ended, user-authorized autopilot loop: find real bugs in py-tidymodels2 →
adversarially verify each finding → fix confirmed bugs with real regression tests →
validate → commit → push → decide whether to run another round. Originally kicked off
by: *"give me a full list of feature enhancements identified, autopilot and continue to
fix validate retest and look for more bugs and fix those in an iteratively Bayesian
workflow."* Re-authorized every round since via terse "Autopilot" / "Autopilot and
continue" messages.

9 rounds completed. **Session total: 128 bugs fixed, plus 3 direct regressions**, all
committed and pushed as of `307ac78d`.

## Methodology (reuse this exact shape for round 10)

Each round is a `Workflow` tool invocation (background multi-agent orchestration) with
roughly this pipeline — pipeline-parallel where possible, not a hard barrier between
stages:

1. **Find** — several parallel finder agents, each hunting a different slice of the
   codebase (e.g. by package: py_parsnip engines, py_recipes steps, py_workflows,
   py_mcp tools, py_visualize, react-dashboard backend). Finders are told to actively
   try to refute their own findings before reporting — only report what survives that.
2. **Verify** — one independent adversarial verifier agent per finding, from a fresh
   context (no access to the finder's reasoning). Default posture is `refuted=true`
   unless the verifier can reproduce the exact defect end-to-end and rule out that it's
   intended/already-tested behavior. This is the step that keeps yield honest — it has
   killed plausible-but-wrong findings in prior rounds.
3. **Fix** — one agent per confirmed bug. Must implement a real fix (never a
   workaround/mock) plus a regression test that would have caught the bug. Every fix
   agent's prompt carries these ground rules verbatim:
   - Never use mock data, results, or workarounds.
   - Activate `.venv_dashboard_test` (NOT `py-tidymodels2/bin/activate`, which is
     broken on this machine — hardcoded to a different user's path).
   - Clear `__pycache__` before testing; never run `pip install -e . --force-reinstall`
     mid-round (only after all rounds' fixes are merged, if needed).
   - Run the scoped test file for your fix; a segfault in a *broader* directory run
     that traces into `xgboost`/`lightgbm`/`joblib`/`loky`/`shap`/`kaleido` native
     threading is **pre-existing environment flakiness on this machine, confirmed
     10+ times across this session** — don't chase it, just confirm your own file(s)
     pass cleanly and move on.
   - **Do NOT run any git command** — no `commit`, `add`, `push`, and critically
     **no bare/pathspec-less `git stash`** (this caused the round 9 collision
     incident below — every ground-rule prompt going forward must forbid this
     explicitly). Leave all changes as plain uncommitted file edits; the
     orchestrating session handles git.
4. **Validate** (orchestrating session, not sub-agents) — re-run every fix's scoped
   test file directly, spot-check diffs against the fix report, then a broader sweep
   across touched packages (`-m "not slow"`), accepting that it will likely hit the
   known native-library segfault partway through — that's fine, it's not this round's
   fault, don't chase it past confirming it's unrelated to any touched file.
5. **Sanity-check before commit** — `git log -1` (HEAD unchanged from what you expect),
   `git stash list` (unchanged), `git status --short` (file list matches exactly what
   the round touched, nothing extra/missing). If anything looks off, STOP and ask the
   user rather than committing over unknown state — see incidents below for why.
6. **Commit + push** — one commit for the whole round, same message style as
   `307ac78d`/`b1cc68d2`: a bullet per bug grouped by category, file:line citations,
   root cause + fix explanation, `Co-Authored-By: Claude Sonnet 5` trailer.
7. **Decide on the next round** — lean continue given sustained multi-round user
   interest, *unless* yield drops (0-2 confirmed in a round is a natural stopping
   signal worth surfacing plainly). Watch the trend across rounds, not just the latest
   one. Round 9 was 15/15 confirmed — no drop yet.

## ⚠️ Known hazard: concurrent/external git resets on this repo

This repo is Dropbox-synced and, across this entire session, has shown a recurring,
still-unexplained pattern in `git reflog` of `"reset: moving to HEAD"` entries
appearing right after commits — predating even this session's first commit. No git
hooks are present (`.git/hooks/` only has `.sample` files). Root cause is **still not
identified** — the user only confirmed "It's safe" to resume after the incident below,
not that the cause has been found or fixed. Treat this as a live risk for round 10.

**Two serious incidents this session:**
1. Mid-round, 10-42+ concurrent `claude` processes were observed running against this
   repo (`ps aux`), at least one of which ran a **bare, pathspec-less `git stash`**
   that swept up ~30 other agents' uncommitted work. Resolved via careful stash
   inspection and targeted `git checkout stash@{N} -- <file>` / `git merge-file`
   3-way restoration.
2. Later, immediately after dropping a now-redundant stash (a read-only, working-tree-
   safe operation), the working tree lost 13 of round 9's 15 confirmed fixes — traced
   to the recurring external "reset: moving to HEAD" pattern above, not to anything
   this session did. Recovered by extracting the full fix reports from the workflow
   journal (`journal.jsonl`) and reapplying by hand; the 2 most algorithmically
   complex fixes (`croston_reg(alpha=...)`, `ets_boost(error=...)`) were redone via
   fresh agents rather than hand-transcribed, since only prose descriptions survived.
   All 15 fixes, plus all their regression tests (11 of which had *also* been silently
   wiped and needed rewriting from the journal), were re-verified and are now
   committed in `307ac78d`.

**Before starting round 10:** re-run the same sanity checks as step 5 above even before
kicking off the Find phase, and consider checking `ps aux | grep claude` for
concurrent sessions. If anything about repo state looks unexpected at any point,
stop and surface it rather than pushing through.

## Round-by-round history

| Round | Confirmed / Fixed | Notable bugs |
|---|---|---|
| 1-8 | 113 fixed (cumulative) + 3 direct regressions | See `b1cc68d2` and earlier commits on `main` for full per-round detail |
| 9 | 15 / 15 (100%) | `croston_reg(alpha=...)` and `ets_boost(error=...)` dead params; `seasonal_reg(seasonal_period_3=...)` silent drop; NaN corruption in `StepPercentile`/`StepQuantileEncode`; `apply_theme()` global-state mutation; `add_step` MCP silent no-op; `create_workflowset` MCP spec collision; `StepSafeV2` spurious warning; `plot_panel_acf` ZeroDivisionError; `auto_ces`/`theta_reg`/`auto_theta` unvalidated enum params. Full detail in the `307ac78d` commit message. |

## Resuming round 10

1. Re-confirm repo is safe to work in (see hazard section above).
2. Launch a new `Workflow` following the methodology above. If useful, the prior
   round's run can be inspected for exact prompt phrasing via its journal at
   `~/.claude/projects/-Users-matthewdeane-Dropbox-02-data-science-pytidymodels-ecosystem-py-tidymodels2/dbb47697-2642-4fa7-a341-722e0f1c4663/subagents/workflows/wf_7c1d3d94-e42/journal.jsonl`
   (round 9's journal — useful as a template for finder/verifier/fixer prompt style,
   not for its bug content, which is already fixed).
3. Pick finder targets not yet exhausted — after 9 rounds and 128+ bugs, consider
   steering finders toward less-picked-over areas: `react-dashboard/` (both frontend
   and backend), `py_mcp/` tools not yet covered, `py_bayes`/`py_causal`/
   `py_sensitivity` (newer, less-reviewed packages), or cross-package integration
   paths (e.g. `Workflow.fit_nested()` + `py_tune` + `py_workflowsets` interactions).
4. Follow steps 1-7 of the methodology through to commit+push.
5. Update this checkpoint file with round 10's outcome before ending the session or
   pausing again.

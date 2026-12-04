# CI runners: why every check on this repo fails in seconds

Checked 2026-11-09 on the PRs for wave 1b of the tidy-interop close-out (#518 to #521).

## Finding

GitHub Actions jobs on `m-deane/py-tidymodels2` are never given a runner. Every job ends as `failure` about three seconds after it is created, before any step runs. The failures say nothing about the code under test.

## Evidence

| Check | Result |
|---|---|
| Run 42667803692 (`Tests` on #518), jobs | 20 jobs. All `failure`, created 17:46:02, completed 17:46:05 |
| Job 129336021115 (`lint`) | `runner_id: 0`, `runner_name: ""`, `runner_group_id: 0` |
| Run usage for 42667803692 | `total_ms: 0` for 12 Ubuntu, 6 Windows and 2 macOS jobs. `run_duration_ms: 6000` |
| Check run 129336021115 output | Empty title, summary and text. There is no step log |
| Other workflows on the same PRs (`Dashboard E2E (Playwright)`, `Dashboard Codegen Round-Trip`) | Same pattern: completed 4 to 6 seconds after creation, `failure` |

The jobs ask for GitHub-hosted labels (`ubuntu-latest`, `windows-latest`, `macos-*`), so the repository is not waiting on a self-hosted runner that has gone offline.

## Likely cause

Not confirmed. The GitHub API calls available in this session do not expose account billing or the job annotation text. The pattern matches GitHub refusing to start hosted jobs at the account level: zero billable minutes, no runner assigned, and failure within seconds. For a private repository the usual reasons are:

1. The Actions spending limit for the account has been reached, or set to $0 after the included minutes ran out.
2. A payment on the account failed.
3. Actions has been disabled or restricted for the account or the repository.

## How to confirm and fix

1. Open any failed job in the browser, for example https://github.com/m-deane/py-tidymodels2/actions/runs/42667803692. When GitHub refuses to start a job for billing reasons, the run page shows an annotation saying so. That annotation names the cause.
2. Check Settings → Billing and plans → Spending limits for GitHub Actions, and the payment method.
3. Check repository Settings → Actions → General and confirm Actions is allowed.
4. After the change, re-run one failed run. A fixed account shows a non-zero `runner_id` and billable minutes on the job.

## What this means for PRs in the meantime

A red check on these PRs is not a test result. Each PR from the close-out lists the local commands it ran: its acceptance scripts through `.claude/specs/run_ac.sh`, the package's pytest suite, and `python -m black --check` at the CI pin (26.10.1). Once runners come back, the first green run on `main` is the real check that local results match CI.

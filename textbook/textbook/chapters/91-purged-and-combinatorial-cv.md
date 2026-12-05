# Chapter 28: Purged, combinatorial and walk-forward resampling for panels

You have a symbol by date panel and a label that looks five days ahead. A plain K-fold leaks, because a training row on Monday has a label that overlaps a test row on Wednesday. A single blocked K-fold fixes the leak and hands you one number, and that one number hides how much the answer depends on where the cut fell. This chapter shows two splitters that address those two problems: `combinatorial_purged_cv`, which gives you several out-of-sample paths through the same history, and `walk_forward_cv`, which scores one cross-section per rebalance date the way a live model would be run.

If you build the models, the chapter is a worked comparison on one seeded panel. It names every public object the two modules export, fits `linear_reg` on each split, stitches the out-of-sample predictions into complete paths, and puts the spread of `rank_ic` across those paths next to one blocked K-fold number. Two things in it behave differently from what you might expect: the audit counts rows and not dates, and the walk-forward fold count depends on a one-date margin. Both are shown with output.

## Learning Objectives

- Build a combinatorial purged split set with `combinatorial_purged_cv` and read its split count and path count
- Use `cpcv_groups`, `cpcv_splits` and `n_cpcv_paths` to see the calendar-level partition before any rows are touched
- Read `cpcv_path_map` and stitch out-of-sample predictions into complete backtest paths
- Run `audit_resamples` on a panel and know which unit `target_horizon` is counted in
- Build a monthly expanding walk-forward with `walk_forward_cv`, and say why a given `min_train` gives the fold count it does
- Compare the spread of `rank_ic` over paths with a single blocked K-fold number, and say what each can and cannot tell you

## The panel

Everything here is **synthetic**. The panel has 240 business days and 8 symbols, so 1,920 rows, and every date carries one row per symbol. The label `y` is the sum of the next five daily returns. Feature `f1` carries the signal, with a strength that drifts over the year, and `f2` is noise. The model never sees the drift, which is what makes the path-to-path spread interesting.

Both splitters keep all rows of a date together. A date is wholly in training, wholly in test, or wholly in a gap. That is the reason to use them on a panel: a row-count window would put half of one date's cross-section on each side.

```python
import warnings
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_rsample import (CPCVSplit, CombinatorialPurgedCV, WalkForwardCV, audit_resamples,
                        combinatorial_purged_cv, cpcv_groups, cpcv_path_map, cpcv_splits,
                        n_cpcv_paths, purged_cv, walk_forward_cv)
from py_workflows import workflow
from py_yardstick import rank_ic

warnings.filterwarnings("ignore")

rng = np.random.default_rng(91)
dates = pd.bdate_range("2024-01-01", periods=240)          # 240 business days
syms = [f"S{i}" for i in range(8)]
T, M, H = len(dates), len(syms), 5
f1 = rng.normal(size=(T + H, M))                           # f1 carries the signal
f2 = rng.normal(size=(T + H, M))                           # f2 is pure noise
beta = 0.20 + 0.15 * np.sin(np.linspace(0, 3 * np.pi, T + H))   # signal strength drifts over the year
r = np.zeros((T + H, M))
r[1:] = beta[1:, None] * f1[:-1] + rng.normal(0, 1.0, (T + H - 1, M))   # daily return
y = np.stack([r[t + 1 : t + H + 1].sum(axis=0) for t in range(T)])      # label: next-5-day return
panel = pd.DataFrame({"date": np.repeat(dates, M), "symbol": np.tile(syms, T),
                      "f1": f1[:T].ravel(), "f2": f2[:T].ravel(), "y": y.ravel()})
print(panel.shape, "| dates:", panel["date"].nunique(), "| rows per date:", M)
print(panel.head(3).round(3).to_string(index=False))
```

```text
(1920, 5) | dates: 240 | rows per date: 8
      date symbol     f1     f2      y
2024-01-01     S0  0.123 -0.522  0.413
2024-01-01     S1  0.724  0.987 -3.301
2024-01-01     S2 -1.312 -0.158  2.095
```

```mermaid
flowchart TD
    A["Panel with a label horizon"] --> B{"Want several alternative backtest paths?"}
    B -->|"yes"| C["combinatorial_purged_cv"]
    B -->|"no: one deployable history"| D["walk_forward_cv"]
    C --> E["cpcv_path_map stitches out-of-sample predictions into paths"]
    D --> F["one assessed rebalance date per fold"]
    E --> G["audit_resamples with target_horizon"]
    F --> G
```

## Combinatorial purged CV

`combinatorial_purged_cv` cuts the sorted unique dates into `n_groups` contiguous groups. Every choice of `k_test` groups is a test set, so there are `C(N, k)` splits. `horizon` dates before each test group are purged, because a label that starts there reaches into the test span. `embargo` dates after each test group are dropped. Both are counted in unique dates.

With 6 groups and 2 test groups per split that is `C(6, 2)` = 15 splits. The next block builds them and audits them.

```python
cv = combinatorial_purged_cv(panel, "date", n_groups=6, k_test=2, horizon=5, embargo=5)
print(cv)
print("splits:", len(cv), "| paths:", len(cv.path_map), "| n_cpcv_paths(6, 2):", n_cpcv_paths(6, 2))
audit = audit_resamples(cv, date_column="date", target_horizon=5)
print("audit scheme:", audit.scheme, "| ok:", audit.ok, "| findings:", len(audit.findings))
```

```text
CombinatorialPurgedCV(n_groups=6, k_test=2, splits=15, paths=5, horizon=5, embargo=5)
splits: 15 | paths: 5 | n_cpcv_paths(6, 2): 5
audit scheme: blocked | ok: True | findings: 0
```

The object prints its own summary: 15 splits, 5 paths, horizon 5, embargo 5. The path count agrees with `n_cpcv_paths(6, 2)`, which the source defines as `C(N - 1, k - 1)`, the same number as `k * C(N, k) / N`. The audit infers the `blocked` scheme from the type and reports no findings.

## The calendar underneath

The three small functions below work on dates alone. `cpcv_groups` returns the groups, `cpcv_splits` returns a list of frozen `CPCVSplit` objects (fields `index`, `test_groups`, `train_dates`, `test_dates`), and `combinatorial_purged_cv` turns those into row indices with `isin` on the date column.

```python
groups = cpcv_groups(panel["date"], 6)
print("group sizes (dates):", [len(g) for g in groups])
print("group 0:", groups[0][0].date(), "to", groups[0][-1].date(), "| group 1 starts", groups[1][0].date())
cal = cpcv_splits(panel["date"], 6, 2, 5, 5)
print(type(cal[0]).__name__, "| test_groups of splits 0, 5, 9:", [cal[i].test_groups for i in (0, 5, 9)])
for i in (0, 5, 9):
    s = cal[i]
    print(f"split {i}: train {len(s.train_dates)} dates, test {len(s.test_dates)} dates, "
          f"purged or embargoed {240 - len(s.train_dates) - len(s.test_dates)}")
fold = cv[5].split
print(fold.id, "| rows in train:", len(fold.in_id), "| rows in test:", len(fold.out_id),
      "| overlap:", len(set(fold.in_id) & set(fold.out_id)))
```

```text
group sizes (dates): [40, 40, 40, 40, 40, 40]
group 0: 2024-01-01 to 2024-02-23 | group 1 starts 2024-02-26
CPCVSplit | test_groups of splits 0, 5, 9: [(0, 1), (1, 2), (2, 3)]
split 0: train 155 dates, test 80 dates, purged or embargoed 5
split 5: train 150 dates, test 80 dates, purged or embargoed 10
split 9: train 150 dates, test 80 dates, purged or embargoed 10
Fold06 | rows in train: 1200 | rows in test: 640 | overlap: 0
```

Each group has 40 dates. Split 0 tests groups 0 and 1, which are adjacent, and group 0 starts the calendar, so there is nothing to purge before it. Only the 5-date embargo after group 1 is lost: 155 train dates, 80 test dates, 5 dropped. Splits 5 and 9 each test two adjacent groups in the middle, so they lose 5 dates before and 5 after, 10 in all. Splits with two separated test groups lose up to 20.

The row-level check at the end is the one that matters: fold `Fold06` has 1,200 training rows and 640 test rows, and no row is in both.

![Train, test and purged or embargoed dates for each of the 15 splits, with the six groups marked by white lines](../images/ch91_cpcv_split_map.png)

Read the map one row at a time. Each row is a split, and the green blocks are the two test groups. The orange strips are the gaps, always on the training side of a test block. Every group is green in exactly 5 of the 15 rows.

## The path map

Each group is tested in 5 different splits. A complete backtest path needs every group tested once, by some split. `cpcv_path_map` hands out those assignments, and path `p` takes the `p`-th split that tests each group.

```python
print("path 0:", cv.path_map[0])
print("path 4:", cv.path_map[4])
used = [(split, g) for pm in cv.path_map for g, split in pm.items()]
print("(split, group) cells used:", len(used), "| distinct:", len(set(used)), "| 15 splits x 2 test groups = 30")
```

```text
path 0: {0: 0, 1: 0, 2: 1, 3: 2, 4: 3, 5: 4}
path 4: {0: 4, 1: 8, 2: 11, 3: 13, 4: 14, 5: 14}
(split, group) cells used: 30 | distinct: 30 | 15 splits x 2 test groups = 30
```

Path 0 reads group 0 and group 1 from split 0, group 2 from split 1, and so on. Path 4 reads groups 4 and 5 from split 14. Across the 5 paths every one of the 30 (split, group) cells is used once. Nothing is dropped and nothing is counted twice.

![Matrix of the split index that fills each group on each of the five paths](../images/ch91_path_map.png)

## Fitting each split and stitching the paths

Fit `linear_reg` on each split's training rows, predict its test rows, and keep the predictions. A path is then the concatenation, over groups, of the test predictions that the path map points to. The metric is `rank_ic` with `group=date`: a Spearman correlation between label and prediction on each date, averaged over dates. `min_obs=6` skips any date with fewer than 6 names, and with 8 symbols none is skipped.

```python
def fit_predict(rsplit):
    train, test = rsplit.training(), rsplit.testing()
    fit = workflow().add_formula("y ~ f1 + f2").add_model(linear_reg()).fit(train)
    out = test[["date", "symbol", "y"]].copy()
    out["pred"] = fit.predict(test)[".pred"].to_numpy()
    return out


def date_ic(df):
    """Mean over dates of the cross-sectional Spearman between label and prediction."""
    return float(rank_ic(df["y"], df["pred"], group=df["date"], min_obs=6)["value"].iloc[0])


split_preds = [fit_predict(s) for s in cv]
paths = []
for pm in cv.path_map:
    parts = [split_preds[i][split_preds[i]["date"].isin(groups[g])] for g, i in pm.items()]
    paths.append(pd.concat(parts).sort_values(["date", "symbol"]).reset_index(drop=True))
path_ic = np.array([date_ic(p) for p in paths])
print("rows per path:", [len(p) for p in paths], "| dates per path:", [p["date"].nunique() for p in paths])
print("path rank_ic:", path_ic.round(4).tolist())
print(f"mean {path_ic.mean():.4f} | min {path_ic.min():.4f} | max {path_ic.max():.4f} | spread {np.ptp(path_ic):.4f}")
```

```text
rows per path: [1920, 1920, 1920, 1920, 1920] | dates per path: [240, 240, 240, 240, 240]
path rank_ic: [0.0864, 0.0732, 0.0819, 0.0924, 0.0676]
mean 0.0803 | min 0.0676 | max 0.0924 | spread 0.0248
```

Every path covers all 240 dates once, 1,920 rows each. The five path values run from 0.0676 to 0.0924, a spread of 0.0248 around a mean of 0.0803. Same data, same model, same 15 fits. The paths differ only in which splits' predictions land in which group.

That spread is a gauge of how much the answer depends on the cut. Read it that way and skip the confidence-interval reading, because the paths share fits: each split feeds two of the 30 cells.

## One blocked K-fold number

Now the comparison the chapter set out to make. `purged_cv` is the blocked K-fold in the same package. It counts rows, so a 5-date purge and embargo on this panel is 40 rows, 5 dates times 8 symbols.

```python
blocked = purged_cv(panel, "date", v=5, purge=40, embargo=40)   # 40 rows = 5 dates x 8 symbols
blocked_pred = pd.concat([fit_predict(s) for s in blocked])
blocked_ic = date_ic(blocked_pred)
print(blocked)
print("blocked 5-fold rank_ic (one number):", round(blocked_ic, 4))
print("inside the CPCV path range?", bool(path_ic.min() <= blocked_ic <= path_ic.max()))
```

```text
PurgedCV(v=5, purge=40, embargo=40)
blocked 5-fold rank_ic (one number): 0.0762
inside the CPCV path range? True
```

The blocked number is 0.0762. It sits inside the path range of 0.0676 to 0.0924, and it is a fair summary of it. What it cannot do is tell you that nearby cuts of the same data would have scored anywhere from 0.0676 to 0.0924. You get the point and lose the range.

![Rank IC for the five CPCV paths with the blocked K-fold value drawn as a dashed line inside the shaded path range](../images/ch91_path_rank_ic.png)

Two cautions. The blocked fit trains on 182 to 187 dates per fold against 140 to 155 for the CPCV splits, so the two are not an identical experiment. And a one-time comparison on one seed says how wide the spread was here. It does not say the blocked number is usually inside the range.

## What the gap buys here

The purge and embargo cost dates. Do they change the answer on this panel? One more run, with `horizon=0` and `embargo=0`, answers it.

```python
def path_ics(cv_):
    preds = [fit_predict(s) for s in cv_]
    out = []
    for pm in cv_.path_map:
        parts = [preds[i][preds[i]["date"].isin(groups[g])] for g, i in pm.items()]
        out.append(date_ic(pd.concat(parts)))
    return np.array(out)


ungapped = path_ics(combinatorial_purged_cv(panel, "date", n_groups=6, k_test=2, horizon=0, embargo=0))
print("no purge, no embargo:", ungapped.round(4).tolist(), "| mean", round(float(ungapped.mean()), 4))
print("horizon 5, embargo 5:", path_ic.round(4).tolist(), "| mean", round(float(path_ic.mean()), 4))
```

```text
no purge, no embargo: [0.0911, 0.0763, 0.0788, 0.0895, 0.0601] | mean 0.0791
horizon 5, embargo 5: [0.0864, 0.0732, 0.0819, 0.0924, 0.0676] | mean 0.0803
```

The mean moves from 0.0791 to 0.0803, which is less than the spread between paths. On this panel the gap does nothing visible. The reason is in the simulation: `f1` and `f2` are fresh draws each day, so a training row carries no information about a neighbouring test label through its features. The gap earns its keep when features have memory, such as rolling means, and the label window reaches over them. This chapter does not show that case, and the numbers above should not be read as a reason to drop the gap.

## Auditing the gap

`audit_resamples(cv, date_column="date", target_horizon=5)` found nothing for the 5 and 5 setting. The next block runs it on weaker settings.

```python
for h, e in [(5, 5), (5, 2), (5, 0), (0, 5)]:
    c = combinatorial_purged_cv(panel, "date", n_groups=6, k_test=2, horizon=h, embargo=e)
    a = audit_resamples(c, date_column="date", target_horizon=5)
    print(f"horizon={h} embargo={e}: findings={len(a.findings)}", sorted({f.code for f in a.findings}))
c = combinatorial_purged_cv(panel, "date", n_groups=6, k_test=2, horizon=5, embargo=2)
a40 = audit_resamples(c, date_column="date", target_horizon=40)
print(len(a40.findings), "findings for embargo=2 at target_horizon=40:", a40.findings[0].message)
print(len(audit_resamples(cv, date_column="date", target_horizon=40).findings), "findings for embargo=5 at target_horizon=40")
```

```text
horizon=5 embargo=5: findings=0 []
horizon=5 embargo=2: findings=0 []
horizon=5 embargo=0: findings=20 ['insufficient_gap']
horizon=0 embargo=5: findings=20 ['insufficient_gap']
20 findings for embargo=2 at target_horizon=40: Fewer than 40 row(s) embargoed after the test block.
0 findings for embargo=5 at target_horizon=40
```

Dropping the embargo, or dropping the purge, gives 20 `insufficient_gap` warnings. That is the audit working: with `embargo=0` the nearest training row after a test block is too close, and the message says so.

The line `horizon=5 embargo=2` is the surprise. It passes. The message at the bottom says why: the audit counts rows, and its text reads "Fewer than 40 row(s) embargoed". With 8 symbols per date, a 2-date embargo is 16 rows, which clears a `target_horizon` of 5 rows. A `target_horizon` of 5 means 5 rows here, and your label spans 5 dates, which is 40 rows. Set `target_horizon=40` and the 2-date embargo fails with 20 findings, while the 5-date embargo passes with none (both counts are in the output above).

The docstring of `combinatorial_purged_cv` says the audit is clean when `embargo >= horizon`. That holds on a single series. On a panel, multiply the horizon by the number of rows per date before you pass it to the audit.

## Walk-forward

`walk_forward_cv` has a different shape. Each assessment fold is every row on one rebalance date, and training is an expanding window of everything before that date minus the embargo. `rebalance` is `"weekly"`, `"monthly"`, `"quarterly"` (the last observation in each period) or a positive integer for every n-th date. An integer `embargo` is a count of unique dates between the last training date and the rebalance date.

```python
wf = walk_forward_cv(panel, "date", rebalance="monthly", embargo=5, min_train=60)
print(wf)
print("folds:", len(wf), "| first assessed:", wf.rebalance_dates[0].date(), "| last:", wf.rebalance_dates[-1].date())
print("training dates per fold:", [len(s.training()["date"].unique()) for s in wf])
print("assessment rows per fold:", sorted({len(s.split.out_id) for s in wf}))
wf_audit = audit_resamples(wf, date_column="date", target_horizon=5)
print("audit scheme:", wf_audit.scheme, "| findings:", len(wf_audit.findings))
print("min_train=40 gives", len(walk_forward_cv(panel, "date", rebalance="monthly", embargo=5, min_train=40)), "folds")
```

```text
WalkForwardCV(expanding, 8 splits, rebalance='monthly', embargo=5, retrain_every=1)
folds: 8 | first assessed: 2024-04-30 | last: 2024-11-29
training dates per fold: [81, 104, 124, 147, 169, 190, 213, 234]
assessment rows per fold: [8]
audit scheme: forward | findings: 0
min_train=40 gives 9 folds
```

The result is 8 folds. The 240 dates run from 1 January to 29 November, so monthly rebalancing yields 11 candidates. January and February are too early for `min_train=60`, the minimum number of training dates after the embargo. March has 64 dates before its rebalance date, 5 are held out, and 59 remain: one date short. With `min_train=40` you get 9 folds, and the next block shows 59 does too.

```python
for mt in (59, 60):
    print("min_train =", mt, "->", len(walk_forward_cv(panel, "date", rebalance="monthly", embargo=5, min_train=mt)), "folds")
w3 = walk_forward_cv(panel, "date", rebalance="monthly", embargo=5, min_train=60, retrain_every=3)
print("anchors with retrain_every=3:", [a.strftime("%b %d") for a in w3.anchors])
print("assessed dates:", [d.strftime("%b %d") for d in w3.rebalance_dates])
```

```text
min_train = 59 -> 9 folds
min_train = 60 -> 8 folds
anchors with retrain_every=3: ['Apr 30', 'Apr 30', 'Apr 30', 'Jul 31', 'Jul 31', 'Jul 31', 'Oct 31', 'Oct 31']
assessed dates: ['Apr 30', 'May 31', 'Jun 28', 'Jul 31', 'Aug 30', 'Sep 30', 'Oct 31', 'Nov 29']
```

The fold count is a property of where the month ends fall, so a one-date change in `min_train` adds a fold. Plan the minimum against the calendar and not against a round number.

The second part of the output shows `retrain_every`. With 3, folds 1 to 3 all train through the April 30 cutoff, folds 4 to 6 through July 31, and folds 7 and 8 through October 31. The assessed dates are unchanged. Only the training cutoff is frozen, which models a refit on a cadence.

![Eight expanding walk-forward folds with the five-date embargo and the assessed date, next to the rank IC of each one-date cross-section](../images/ch91_walk_forward_folds.png)

## Scoring the walk-forward

The folds score one cross-section each, so the metric per fold is a single Spearman over 8 names.

```python
wf_preds = [fit_predict(s) for s in wf]
wf_fold_ic = np.array([float(rank_ic(p["y"], p["pred"])["value"].iloc[0]) for p in wf_preds])
print("walk-forward rank_ic per fold (8 names each):", wf_fold_ic.round(2).tolist())
print(f"mean {wf_fold_ic.mean():.4f} | std {wf_fold_ic.std(ddof=1):.4f}")
```

```text
walk-forward rank_ic per fold (8 names each): [-0.12, 0.07, -0.67, -0.33, 0.29, -0.17, 0.48, -0.02]
mean -0.0595 | std 0.3552
```

The fold values run from -0.67 to 0.48, with a standard deviation of 0.3552 and a mean of -0.0595. The standard error of that mean is 0.3552 divided by the square root of 8, about 0.126, so the mean cannot be told apart from zero, and it is not comparable with the CPCV paths. The paths score all 240 dates and the walk-forward scores 8, from April onward. They answer different questions: what the model would have earned across the whole year had it been trained on the other groups, against what a live model refit monthly would have scored on each month-end.

Use `combinatorial_purged_cv` to size how much a validation number depends on the cut. Use `walk_forward_cv` to rehearse the deployment, and treat each fold as one noisy observation.

## What did not behave as expected

- **Audit unit.** `target_horizon` is in rows. On a panel with 8 symbols per date, pass 8 times the date horizon. The docstring's `embargo >= horizon` rule is a single-series rule.
- **Fold count.** `walk_forward_cv(..., min_train=60)` gives 8 folds on this panel. A count of 9 needs `min_train` of 59 or less, because March has 59 training dates.
- **Paths share fits.** The five path values come from 15 fits. Their spread measures the stitching alone.
- **No gap effect here.** On this panel, removing the purge and embargo changed the mean path value from 0.0803 to 0.0791. The simulation has no feature memory, so it cannot show the leak the gap prevents.

## Summary

- `combinatorial_purged_cv(n_groups=6, k_test=2, horizon=5, embargo=5)` on 240 dates gave 15 splits and 5 paths, and `audit_resamples(..., target_horizon=5)` reported no findings.
- `cpcv_groups`, `cpcv_splits` and `n_cpcv_paths` work on dates alone. `CPCVSplit` holds the train and test dates of one split. `cpcv_path_map` assigns each of the 30 (split, group) cells to exactly one path.
- Stitching `linear_reg` predictions into the 5 paths gave `rank_ic` from 0.0676 to 0.0924. The blocked 5-fold number was 0.0762, one point inside that range.
- The audit counts rows. With 8 symbols per date, a 2-date embargo passes at `target_horizon=5` and fails at 40.
- `walk_forward_cv` monthly with `embargo=5` and `min_train=60` gave 8 folds. March has 59 training dates, so `min_train=59` gives 9.
- Walk-forward folds score 8 names each, and their mean of -0.0595 has a standard error of about 0.126. Use them to rehearse deployment, and the paths to measure sensitivity to the cut.

# Chapter 143: Reading the caveat list

`sensitivity()` writes a list of dicts onto `metadata['caveats']` and sets `metadata['caveats_scanned']` to True. Each dict has a `code` and a `message`. Read that list before you quote a rank.

The same checks are available on their own as `sensitivity_caveats(method, data, target=...)`. Chapter 134 calls that function directly. This chapter reads the copy the result already holds.

## Learning Objectives

- Read `metadata['caveats']` and `metadata['caveats_scanned']`
- Tell `small_sample` from `correlated_features`, and see which methods get the correlation code
- Turn the scan off with `caveats=False`
- Know that a backtest frame keeps the same dicts on `attrs['caveats']` (Chapter 144)

## Two codes on 20 rows

The data are the pair from Chapter 135: 20 test rows, `x1` and `x2` correlated at 0.994. The scan's row floor is 100 and its correlation floor is 0.8, so both codes fire. OAT is in the correlation set, with `pfi`, `pdp`, `ice`, `morris`, `tornado` and `elasticity`. ALE gets the sample warning only.

![Scatter of x2 against x1 on the 20 test rows. The points sit on a line; the correlation is 0.994, above the 0.8 floor.](../images/ch113_correlated_pair.png)

The line is the reason the correlation code exists. A method that moves `x1` while holding `x2` still is scoring a corner of the plot that has no points.

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_sensitivity import sensitivity_caveats
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 80
x1 = rng.normal(size=n)
x2 = 0.95 * x1 + rng.normal(scale=0.15, size=n)
y = 2.0 * x1 - 0.3 * x2 + rng.normal(scale=0.4, size=n)
data = pd.DataFrame({"x1": x1, "x2": x2, "y": y})
train, test = data.iloc[:60], data.iloc[60:]
fit = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(train)

res = fit.sensitivity(test, method="oat", shock_grid=[-0.2, 0.0, 0.2])
print("scanned", res.metadata["caveats_scanned"])
for caveat in res.metadata["caveats"]:
    print(caveat["code"])
    print(caveat["message"])
for method in ("pfi", "ale", "tornado"):
    codes = [item["code"] for item in sensitivity_caveats(method, test, target="y")]
    print(method, codes)
```

```text
scanned True
small_sample
Only 20 rows; rankings and curves can change with a different sample.
correlated_features
Highly correlated features: x1~x2 (0.99). OAT moves one feature with the others held fixed, so it scores combinations of these features that never occur in the data.
pfi ['small_sample', 'correlated_features']
ale ['small_sample']
tornado ['small_sample', 'correlated_features']
```

The message rounds the correlation to 2 decimals (0.99). The OAT sentence is specific to that method. PFI's message, on the same pair, says the importance is split across the two columns. ALE stays off the correlation list because it only compares a row with nearby rows.

`caveats_scanned` True with an empty list means the scan ran and found nothing. You only get that on a larger, weakly correlated frame. Here the list has 2 entries, so a ranking of `x1` over `x2` needs the group shuffle from Chapter 140 (`groups={"pair": ["x1", "x2"]}`) before it is worth repeating.

## Which methods get which code

```mermaid
flowchart TD
    A["sensitivity(method=...)"] --> B["scan the test rows"]
    B --> C{"fewer than min_rows = 100?"}
    C -- yes --> D["small_sample"]
    B --> E{"method in the correlation set?"}
    E -- "pfi, pdp, ice, morris, oat, tornado, elasticity" --> F{"pair correlated above 0.8?"}
    F -- yes --> G["correlated_features"]
    E -- "ale and the rest" --> H["no correlation code"]
    D --> I["metadata['caveats']"]
    G --> I
```

The row floor is a statement about spread, not a hard rule. The next figure scores `x1` with PFI on random subsets of a larger frame from the same generator, 40 subsets at each size, with the fit held fixed:

![Mean permutation importance of x1 against the number of test rows on a log axis, with a shaded 5th to 95th percentile band that is wide at 10 rows and narrow at 400, and a dashed line at the 100-row floor.](../images/ch113_sample_size_spread.png)

*Synthetic pair (seed 0): x2 is 0.95 times x1 plus noise, linear fit on 200 rows, test subsets drawn from the other 1,000 rows.*

The mean stays near 2.5 at every size. The spread does not: the 5th to 95th percentile runs from 1.75 to 3.25 at 10 rows, 2.26 to 2.81 at 100 rows and 2.38 to 2.62 at 400. `small_sample` fires at 80 rows and not at 100, which is the floor. The warning is about how far one run's score can sit from the long-run value.

## Turning the scan off

`caveats=False` skips the scan. The metadata then has no `caveats` key and no `caveats_scanned` key. `py_story` does this on purpose when it calls PFI (Chapter 146): it already has its own wording, and the scan is quadratic in the number of columns.

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 80
x1 = rng.normal(size=n)
x2 = 0.95 * x1 + rng.normal(scale=0.15, size=n)
y = 2.0 * x1 - 0.3 * x2 + rng.normal(scale=0.4, size=n)
data = pd.DataFrame({"x1": x1, "x2": x2, "y": y})
train, test = data.iloc[:60], data.iloc[60:]
fit = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(train)
off = fit.sensitivity(test, method="pfi", caveats=False, n_repeats=2)
print("caveats" in off.metadata, off.metadata.get("caveats_scanned"))
print(off.scores["feature"].tolist())
```

```text
False None
['x1', 'x2']
```

The scores still come back. What you lose is the sentence about the 0.99 correlation. Put `caveats=True` back, which is the default, whenever the result is going to a person.

Morris adds a third code, `morris_off_support`, into the same list when most of its design points have no neighbour in the data. Chapter 138 reads that one off `metadata['caveats']` on the Morris result itself. It is written by the engine, and the scan appends the correlation and sample codes after it.

## Summary

- On this OAT result `caveats_scanned` is True and the list is `small_sample`, then `correlated_features` for `x1~x2` at 0.99.
- PFI gets both codes. ALE gets `small_sample` only, and tornado gets both, like OAT.
- `caveats=False` leaves both metadata keys unset. The feature list is still `x1`, `x2`.

## Exercises

1. Pass `features=["x1"]` to `sensitivity_caveats("pfi", test, target="y", features=["x1"])`. Which code disappears, and why is one column not a pair?
2. Build a frame with 120 rows and two independent normal columns. Which codes remain?
3. After Chapter 144, open `attrs['caveats']` on a stored-fit frame and find the `fold_idx` key the single-fit metadata does not have.

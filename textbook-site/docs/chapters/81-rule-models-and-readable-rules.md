# Chapter 63: Rule models and readable rules

A desk head asks why the model said the refinery margin would drop. "Because the forest said so" ends the meeting. "Because utilisation is above 87.9% and the crack is the only thing that matters in that regime" keeps it going.

Rule models exist for that second sentence. `cubist_rules()` turns a regression into a short list of IF conditions, each with its own small linear equation. `C5_rules()` does the same for a yes/no question, such as "will the curve be in contango next month?". `py_interpret` then reads the rules back out with `extract_rules()`, `active_predictors()` and `num_trees()`.

If you act on the result, here's the short version. On the synthetic refinery data below, Cubist finds the utilisation break at 87.9% against a true break at 88, and it recovers the crack slope in both regimes to within 0.03. A reader can check each rule against the desk's own knowledge, which is the whole selling point.

Three things make a rule list read as more certain than it is. Rules can overlap, so a row is often decided by several of them at once. The list can change a lot when you refit on a resample: on 30 bootstrap resamples the Cubist fit kept the same 2 rules only 67% of the time, and the C5 fit gave 27 different biggest rules in 30 tries. And "active predictor" means something looser than you'd hope.

If you build the models, the rest of the chapter goes through the fitted rule tables, the `committees`, `neighbors` and `trees` arguments and what they do to what you can read, and the places where `extract_rules()` and `num_trees()` don't mean what they mean for a forest.

## Learning Objectives

- Fit `cubist_rules()` for a regression and read each rule as a condition plus a linear equation
- Fit `C5_rules()` for a classification and read `value`, `n`, `support` and `confidence`
- Say what the C5 engine is: a pure-Python C5-style rule learner, not the C5.0 binary
- Use `extract_rules()`, `active_predictors()` and `num_trees()` on these fits, and know where each behaves differently from the tree case
- Check that the printed rules reproduce `predict()`, and see when they don't (`neighbors > 0`)
- Measure overlap between rules and explain why a rule's `support` isn't a share of the data
- Measure how much a rule list moves across bootstrap resamples, and say what that means for a stakeholder slide

## The scenario

The data are **synthetic**: generated in code from seeded random number generators, so every number below can be rerun. Nothing here describes a real market.

Two datasets share one block. The first is a refinery margin ($/bbl) over 300 periods, driven by Brent, the 3-2-1 crack, utilisation, product stocks and an outage flag. The generator has a regime break: below 88% utilisation, margin follows `4.0 + 0.30 * crack - 0.02 * (crude - 78)`. At 88% and above it follows `7.0 + 0.55 * crack - 0.01 * (crude - 78)`. An outage costs 3.5 in both regimes. Stocks do nothing at all. The first 240 rows train, the last 60 are held out.

The second is a yes/no label for whether the curve is in contango next month, over 500 periods, from the front spread (M1 minus M2), stocks against the 5-year average, implied volatility, a winter flag and the days to roll. The label depends on spread and stocks deviation mostly. The first 400 rows train.

```python
import numpy as np, pandas as pd
from py_parsnip import cubist_rules, C5_rules, rand_forest
from py_interpret import extract_rules, active_predictors, num_trees

rng = np.random.default_rng(8101)
n = 300
refinery = pd.DataFrame({
    "crude": rng.normal(78, 9, n).round(2),        # Brent, $/bbl
    "crack": rng.normal(24, 6, n).round(2),        # 3-2-1 crack, $/bbl
    "util": rng.uniform(78, 97, n).round(1),       # refinery utilisation, %
    "stocks": rng.normal(420, 25, n).round(1),     # product stocks, million bbl
    "outage": rng.binomial(1, 0.15, n),            # unplanned outage flag
})
low = refinery["util"] < 88
margin = np.where(low, 4.0 + 0.30 * refinery["crack"] - 0.02 * (refinery["crude"] - 78),
                  7.0 + 0.55 * refinery["crack"] - 0.01 * (refinery["crude"] - 78))
refinery["margin"] = (margin - 3.5 * refinery["outage"] + rng.normal(0, 1.2, n)).round(3)
r_train, r_test = refinery.iloc[:240], refinery.iloc[240:]

rng = np.random.default_rng(8102)
m = 500
curve = pd.DataFrame({
    "spread": rng.normal(-0.4, 0.9, m).round(2),       # M1 minus M2, $/bbl
    "stocks_dev": rng.normal(0, 18, m).round(1),       # stocks vs 5-year average, million bbl
    "vol": rng.gamma(4, 1.8, m).round(2),              # implied volatility, %
    "winter": rng.binomial(1, 0.33, m),
    "roll_days": rng.integers(1, 22, m),
})
z = (-1.1 * curve["spread"] + 0.07 * curve["stocks_dev"] - 0.5 * curve["winter"]
     + 0.02 * curve["vol"] + rng.normal(0, 0.9, m))
curve.insert(0, "contango_next", np.where(z > 0.3, "yes", "no"))
c_train, c_test = curve.iloc[:400], curve.iloc[400:]

print(refinery.shape, curve.shape)
print(refinery.describe().loc[["mean", "std"]].round(2).to_string())
print(c_train["contango_next"].value_counts().to_string())
```

```text
(300, 6) (500, 6)
      crude  crack   util  stocks  outage  margin
mean  78.99  23.73  87.23  418.18    0.19   14.52
std    9.29   6.15   5.54   26.35    0.39    5.36
contango_next
yes    221
no     179
```

Keep two habits from the start. Both models are fit with a plain formula, so `extract_rules()` can report predictor names exactly as you wrote them. And both datasets keep the training and test frames separate, because a rule list that looks tidy on training rows says little about new ones.

## Reading a Cubist rule

Cubist builds a model tree, turns each root-to-leaf path into a rule, and puts a linear model in the consequent. A prediction is the linear model of the rule that fires. With `committees=1` there's one pass and nothing else on top.

The engine wraps the Python `cubist` package, a binding of Quinlan's Cubist C code. Install it with `pip install cubist` (the repo's extra is `pip install -e ".[cubist]"`). The block below prints every rule as an IF/THEN pair, then the fit statistics.

```python
RF = "margin ~ crude + crack + util + stocks + outage"
fit_c = cubist_rules(committees=1).fit(r_train, RF)
rules_c = extract_rules(fit_c)
print(rules_c.columns.tolist())
for _, r in rules_c.iterrows():
    print(f"rule {r['rule_id']}: IF {r['rule']}  (n={r['n']}, {r['support']:.0%})")
    print(f"        THEN {r['model']}")
_, _, stats_c = fit_c.extract_outputs()
print(stats_c[stats_c["metric"].isin(["rmse", "r_squared"])][["split", "metric", "value"]].round(3).to_string(index=False))
test_rmse = float(np.sqrt(((fit_c.predict(r_test)[".pred"].values - r_test["margin"].values) ** 2).mean()))
print("held-out RMSE:", round(test_rmse, 3))
```

```text
['committee', 'rule_id', 'rule', 'model', 'n', 'support']
rule 1: IF util <= 87.9  (n=129, 54%)
        THEN margin = 4.322 - 0.016 * crude + 0.296 * crack + 0.014 * util - 3.2 * outage
rule 2: IF util > 87.9  (n=111, 46%)
        THEN margin = 7.7134 + 0.572 * crack - 0.003 * stocks - 3.7 * outage
split    metric     value
train      rmse  1.206158
train r_squared  0.948161
held-out RMSE: 1.178
```

`extract_rules()` returns the engine's own rule table: `committee`, `rule_id`, `rule`, `model`, `n` and `support`. There's no `tree` or `value` column here, because a Cubist rule has an equation where a tree leaf has a number.

Here's how an analyst reads it. The tree split once, on utilisation, at 87.9%. That's the generator's break at 88, found from 240 noisy rows. Below the break the model gives crack a slope of 0.296, against a true 0.30. Above it the slope is 0.572, against a true 0.55. An outage costs 3.2 in the low regime and 3.7 in the high one, against a true 3.5 in both. The small `stocks` term in rule 2 (-0.003 per million bbl) is noise the generator never put there. A term that small is why the permutation check in the next section matters.

A sentence for the desk: "When refineries run above 87.9%, each extra dollar of crack adds about 57 cents of margin. Below that, it adds about 30."

![Left: training rows of refinery margin against utilisation coloured by which Cubist rule covers them, with the fitted break at 87.9 and the true break at 88; right: margin against crack for each rule with the rule's own linear slope](../images/ch81_cubist_rules.png)

*Left: the single split sits on the true break. Right: each rule is one straight line through its own rows, with slopes 0.296 and 0.572. The lines are drawn from the printed rule equations with crude, utilisation and stocks held at their training means, and only no-outage rows are plotted.*

The held-out RMSE of 1.178 is close to the training RMSE of 1.206, so the two rules aren't overfitting these 240 rows. The generator's noise has a standard deviation of 1.2, so neither is far from the floor.

> **Note:** `n` counts the training rows that satisfy the condition, and `support` divides it by the training size. For Cubist the equation is fitted on those rows, so a rule with `n=12` has a linear model estimated from 12 points. Read `n` before you quote a slope.

## What the three helpers return

The 3 `py_interpret` functions were written for trees first. For `cubist_rules` and `C5_rules` they read the engine's rule table, and a few of their answers change meaning.

```python
print("num_trees:", num_trees(fit_c))
print("active_predictors:", active_predictors(fit_c))
import re
split_vars = sorted({v for v in r_train.columns if re.search(rf"\b{v}\b", " ".join(rules_c["rule"]))})
print("named in a rule condition:", split_vars)

def permutation_rmse_rise(fit, data, target, cols, seed=1):
    gen = np.random.default_rng(seed)
    base = np.sqrt(((fit.predict(data)[".pred"].values - data[target].values) ** 2).mean())
    out = {}
    for c in cols:
        d = data.copy()
        d[c] = gen.permutation(d[c].values)
        out[c] = np.sqrt(((fit.predict(d)[".pred"].values - d[target].values) ** 2).mean()) - base
    return pd.Series(out).round(3)

print(permutation_rmse_rise(fit_c, r_test, "margin", ["crude", "crack", "util", "stocks", "outage"]).to_string())
```

```text
num_trees: 1
active_predictors: ['crack', 'crude', 'outage', 'stocks', 'util']
named in a rule condition: ['util']
crude    -0.009
crack     2.565
util      5.019
stocks   -0.008
outage    1.023
```

- **`num_trees()`** returns 1 for any `cubist_rules` or `C5_rules` fit, whatever `committees` or `trees` you chose. For a forest it counts trees. Here it's a constant, so don't use it to report model size. Count the rows of the rule table instead, or call `num_ensemble_members()` (see "Formatting rules and counting them" below).
- **`extract_rules(fit)`** returns the whole table. The `tree=` argument is accepted and ignored for these fits.
- **`active_predictors()`** returns every predictor named in a rule condition **or** carrying a non-zero coefficient in any rule's linear equation. For the Cubist fit above, only `util` appears in a condition, yet all 5 predictors come back, because each has some non-zero coefficient in one of the two equations.

The permutation table shows why the distinction matters. Shuffling `util` raises the held-out RMSE by 5.0 and shuffling `crack` raises it by 2.6. Shuffling `stocks` or `crude` changes it by less than 0.01 in either direction. Both are "active" and neither does anything.

So `active_predictors()` answers "which columns does the fitted formula mention?", and the permutation rise answers "which columns does the prediction need?". Use the second for a slide on drivers, and see [Chapter 153](72-story-importance-relationships.md) for importance methods wrapped in `ModelStory`.

![Horizontal bars of the held-out RMSE rise when each of crude, crack, utilisation, stocks and outage is shuffled: about 5.0 for utilisation, 2.6 for crack, 1.0 for outage and zero for crude and stocks](../images/ch81_permutation_vs_active.png)

*`active_predictors()` returned all five names. Only three of them move the held-out error.*

## Committees and neighbors

Two arguments change what the rule table means.

**`committees`** fits a sequence of rule sets, each trained on targets adjusted by the previous set's errors, and averages them. Every row is then covered by one rule per committee.

**`neighbors`** (0 to 9) adds Quinlan's instance-based correction: the rule's prediction is nudged using the closest training rows. The correction happens inside `predict()` and appears nowhere in the rule table.

The next block fits 3 committees and counts how many rules fire per row. It then rebuilds the predictions from the printed rules alone and compares them with `predict()` at `neighbors=0` and `neighbors=5`.

```python
fit_3 = cubist_rules(committees=3).fit(r_train, RF)
rules_3 = extract_rules(fit_3)
print(rules_3[["committee", "rule_id", "rule", "n"]].to_string(index=False))
print("num_trees:", num_trees(fit_3), " rows in rule table:", len(rules_3))
fires = np.column_stack([r_train.eval(r).values for r in rules_3["rule"]])
print("rules firing per row:", np.bincount(fires.sum(axis=1)).tolist())

def rule_prediction(fit, data):
    out = np.full(len(data), np.nan)
    for _, row in fit.fit_data["rules"].iterrows():
        mask = data.eval(row["rule"]).values
        t = row["terms"]
        val = t.get("(Intercept)", 0.0) + sum(v * data[k].values for k, v in t.items() if k != "(Intercept)")
        out[mask] = val[mask]
    return out

for nb in (0, 5):
    f = cubist_rules(committees=1, neighbors=nb).fit(r_train, RF)
    gap = np.abs(rule_prediction(f, r_test) - f.predict(r_test)[".pred"].values)
    print(f"neighbors={nb}: largest gap between the printed rules and predict() = {gap.max():.3f}")
```

```text
 committee  rule_id         rule   n
         1        1 util <= 87.9 129
         1        2  util > 87.9 111
         2        1 util <= 87.9 129
         2        2  util > 87.9 111
         3        1 util <= 87.9 129
         3        2  util > 87.9 111
num_trees: 1  rows in rule table: 6
rules firing per row: [0, 0, 0, 240]
neighbors=0: largest gap between the printed rules and predict() = 0.000
neighbors=5: largest gap between the printed rules and predict() = 1.307
```

On this data all 3 committees land on the same 2 rules, so the table has 6 rows that say 2 things. Every one of the 240 training rows is covered by 3 rules. If you list the table for a stakeholder as "6 rules", you've overcounted. Filter to one committee for the slide, or group on `rule`.

The second check is the important one. At `neighbors=0` the largest gap between the hand-built prediction and `predict()` rounds to 0.000, so the printed rules are the model. At `neighbors=5` the largest gap is 1.307, on a margin whose standard deviation is 5.4. The rules are still a good summary, but they're no longer the prediction, and a slide that says "the model is these 2 equations" is wrong by up to 1.3 $/bbl on some rows.

> **Tip:** If readability is the point, leave `neighbors=0`. Add neighbors only after a held-out comparison shows it's worth losing the exact rule-to-prediction link.

## C5 rules for a yes/no question

`C5_rules()` is a classifier. It doesn't wrap the C5.0 binary, because there's no maintained Python binding of it. The `c5` engine is a pure-Python re-implementation of the C4.5/C5.0 rule-set idea, built on scikit-learn and scipy:

1. grow an entropy decision tree;
2. turn each leaf into one rule;
3. drop conditions from each rule when that lowers its pessimistic error rate;
4. drop rules no better than chance;
5. predict with a confidence-weighted vote of the rules that fire, falling back to a default class when none does.

With `trees > 1` it adds SAMME boosting over rule sets. It follows the same recipe but it isn't C5.0, so don't expect the same rules or the same predictions as R's `C5.0` or `rules::C5_rules()` on identical data. This chapter's results describe this engine only.

`min_n` sets the minimum cases per branch. A larger value gives fewer, fatter rules. The block fits `min_n=30` and prints the rule table.

```python
CF = "contango_next ~ spread + stocks_dev + vol + winter + roll_days"
fit_k = C5_rules(trees=1, min_n=30).fit(c_train, CF)
rules_k = extract_rules(fit_k)
print(rules_k.columns.tolist())
print(rules_k[["rule_id", "rule", "value", "n", "confidence"]].round(3).to_string(index=False))
print("sum of support:", round(rules_k["support"].sum(), 2))
print("active_predictors:", active_predictors(fit_k), " num_trees:", num_trees(fit_k))
acc = (fit_k.predict(c_test, type="class")[".pred_class"].values == c_test["contango_next"].values).mean()
print("held-out accuracy:", round(float(acc), 3))
```

```text
['tree', 'rule_id', 'rule', 'value', 'n', 'support', 'confidence', 'tree_weight']
 rule_id                                      rule value     n  confidence
       0                     stocks_dev <= -9.3500    no 125.0       0.795
       1  spread <= -0.5250 & stocks_dev > -9.3500   yes 131.0       0.917
       2 spread > -0.5250 & stocks_dev <= -12.8000    no  55.0       0.965
       3   spread > -0.5250 & stocks_dev <= 2.7500    no 119.0       0.893
       4    spread > 0.1800 & stocks_dev <= 2.7500    no  55.0       0.982
       5    spread <= 0.3350 & stocks_dev > 2.7500   yes 141.0       0.930
       6   spread <= -0.2350 & stocks_dev > 8.0500   yes  77.0       0.987
       7    spread <= 0.3350 & stocks_dev > 8.0500   yes 107.0       0.972
       8                           spread > 0.3350    no  81.0       0.759
sum of support: 2.23
active_predictors: ['spread', 'stocks_dev']  num_trees: 1
held-out accuracy: 0.78
```

Columns: `value` is the class the rule predicts, `n` the training rows meeting the condition, `support` is `n` over the training size, and `confidence` is a Laplace-smoothed training accuracy, `(correct + 1) / (n + 2)`. It's measured on the same rows that built the rule, so it flatters.

Read rule 1 as an analyst would: "when the spread is at or below -0.525 and stocks are above -9.35 million bbl against the 5-year average, the answer is yes, and that held for about 92% of the 131 training periods like it". That's a statement a trader can argue with. The 9 rules use only `spread` and `stocks_dev`, which the generator makes the dominant drivers, and the held-out accuracy is 0.78 on 100 rows.

The `sum of support` line deserves attention: 2.23. Supports of a partition would sum to 1. These sum to more than 2, so the average training row satisfies more than 2 rules. The rules are not slices of the data.

## One prediction, several rules

Overlap changes how you explain a single prediction. This block takes the first test period, lists every rule it satisfies, and prints the predicted probabilities.

```python
row = c_test.iloc[[0]]
hit = [i for i, r in rules_k.iterrows() if row.eval(r["rule"]).iloc[0]]
print(row.drop(columns="contango_next").to_string(index=False))
print(rules_k.loc[hit, ["rule_id", "rule", "value", "confidence"]].round(3).to_string(index=False))
print(fit_k.predict(row, type="prob").round(3).to_string(index=False))
print("actual:", row["contango_next"].iloc[0])
fires_k = np.column_stack([c_train.eval(r).values for r in rules_k["rule"]])
print("rules firing per training row:", np.bincount(fires_k.sum(axis=1)).tolist())
fires_t = np.column_stack([c_test.eval(r).values for r in rules_k["rule"]])
print("test rows with no rule firing:", int((fires_t.sum(axis=1) == 0).sum()), "of", len(c_test))
```

```text
 spread  stocks_dev  vol  winter  roll_days
  -0.46         8.7  5.7       0         11
 rule_id                                    rule value  confidence
       5  spread <= 0.3350 & stocks_dev > 2.7500   yes       0.930
       6 spread <= -0.2350 & stocks_dev > 8.0500   yes       0.987
       7  spread <= 0.3350 & stocks_dev > 8.0500   yes       0.972
 .pred_no  .pred_yes
    0.036      0.964
actual: yes
rules firing per training row: [0, 179, 64, 60, 81, 16]
test rows with no rule firing: 0 of 100
```

The period satisfies rules 5, 6 and 7, all of which say yes, with confidences 0.930, 0.987 and 0.972. The engine averages their class distributions weighted by confidence, which gives 0.964 for yes. The period was a yes.

The firing counts show how common that is: of the 400 training rows, 179 satisfy 1 rule, 64 satisfy 2, 60 satisfy 3, 81 satisfy 4 and 16 satisfy 5. When overlapping rules disagree, the answer is the vote. No single rule is "the reason", so a slide shouldn't say it is.

The last line reports test rows that satisfy no rule. Those get the default class, which isn't in the rule table. `extract_rules()` returns the rules, and the default class and its distribution stay inside the fitted engine.

![Filled contour map of the C5 rule list's predicted probability of contango across the spread and stocks-deviation plane, with the 0.5 contour in black and the 100 held-out periods as red and blue points](../images/ch81_c5_boundary.png)

*Predicted probability of "yes" with volatility held at its training median, winter off and 10 days to roll. The rectangles are the rule conditions made visible; the narrow vertical strip near a spread of 0.2 is where several overlapping rules stack. Held-out accuracy is 0.78.*

> **Warning:** A rule's confidence is the smoothed accuracy on the rows that built it. It isn't a calibrated probability and doesn't come with an interval. Chapter 150 shows what happens to an in-sample weight when nobody checks it out of sample, and the same instinct applies here.

## More rule sets: trees

`trees` is the C5 counterpart of `committees`. Each boosted rule set gets a weight, and the vote combines them.

```python
fit_k10 = C5_rules(trees=10, min_n=30).fit(c_train, CF)
rules_k10 = extract_rules(fit_k10)
print("rows:", len(rules_k10), " rule sets:", rules_k10["tree"].nunique(), " num_trees:", num_trees(fit_k10))
print(rules_k10.groupby("tree").agg(rules=("rule_id", "size"), weight=("tree_weight", "first")).round(2).to_string())
print(len(extract_rules(fit_k10, tree=3)), "rows with tree=3 (the argument is ignored)")
acc10 = (fit_k10.predict(c_test, type="class")[".pred_class"].values == c_test["contango_next"].values).mean()
print("held-out accuracy with 10 rule sets:", round(float(acc10), 3))
```

```text
rows: 96  rule sets: 10  num_trees: 1
      rules  weight
tree
0         9    1.59
1         9    1.37
2        10    1.26
3         9    0.94
4        10    1.09
5         9    0.96
6         9    0.81
7        10    0.98
8        10    0.72
9        11    0.76
96 rows with tree=3 (the argument is ignored)
held-out accuracy with 10 rule sets: 0.8
```

The table shows 10 rule sets of 9 to 11 rules each, 96 rows in all. The `tree_weight` column runs from 1.59 for the first rule set down to 0.72 for the ninth, as boosting reweights the hard rows. `num_trees()` still says 1, and `extract_rules(fit, tree=3)` still returns all 96 rows, so filter on the `tree` column yourself.

Ten rule sets scored 0.80 against 0.78 on the 100 held-out rows, a gap of 2 periods that sits inside the noise. A boosted vote is also harder to explain than one list: no desk can recite 96 rules. If the goal is a readable model, a single rule set is the one to show. If the goal is accuracy, compare against a boosted-tree model through resampling (`fit_resamples`, as in Chapter 150) rather than reading the rules.

## Formatting rules and counting them

`py_interpret` also exposes the small functions the rule text is built from, ported from the R `rules` and `lorax` packages. You'll use them when you generate rules yourself, for example to turn a rule from another tool into a string `DataFrame.eval()` can run, or to size an ensemble of any kind.

- **`rect_split_to_expr(name, op, value)`** writes one split. `op` is one of `<`, `<=`, `>`, `>=`. A name that isn't a plain identifier is wrapped in backticks.
- **`combine_rule_elements(elements)`** ANDs split strings with ` & `. `"TRUE"` elements drop out, and an empty list gives `"TRUE"`.
- **`rule_expression(conditions)`** takes `(name, op, value)` triples and formats them the way `extract_rules()` does, merging repeated bounds on one predictor into the tightest lower and upper bound.
- **`num_ensemble_members(fit)`** counts the members of any supported fit: trees for tree models, rules for rule models.

```python
from py_interpret import num_ensemble_members, rect_split_to_expr, combine_rule_elements, rule_expression

print(rect_split_to_expr("util", "<=", 87.9))
print(rect_split_to_expr("stocks dev", ">", -9.35))
print(combine_rule_elements(["util > 87.9", "TRUE", "crack <= 30.5"]))
print(combine_rule_elements([]))
print(rule_expression([("util", ">", 85.0), ("util", ">", 87.9), ("crack", "<=", 30.5), ("crack", "<=", 28.0)]))
try:
    rect_split_to_expr("util", "==", 1)
except ValueError as exc:
    print("ValueError:", exc)

rule1 = combine_rule_elements([rect_split_to_expr("spread", "<=", -0.525),
                               rect_split_to_expr("stocks_dev", ">", -9.35)])
print(rule1, "->", int(c_train.eval(rule1).sum()), "training rows")
```

```text
util <= 87.9
`stocks dev` > -9.35
util > 87.9 & crack <= 30.5
TRUE
util > 87.9 & crack <= 28.0
ValueError: operator must be one of ('<', '<=', '>', '>='), got '=='
spread <= -0.525 & stocks_dev > -9.35 -> 131 training rows
```

`rule_expression()` turned the two lower bounds on `util` into the tighter one (`util > 87.9`) and the two upper bounds on `crack` into `crack <= 28.0`. The rebuilt rule 1 of the C5 fit (`fit_k`) matches 131 training rows, the `n` the rule table reports. The table prints the thresholds to 4 decimals and these helpers print the number as given, so the strings can differ in spelling while selecting the same rows.

`num_trees()` and `num_ensemble_members()` differ for exactly the models covered here:

```python
forest = rand_forest(trees=50, min_n=5).set_mode("regression").fit(r_train, RF)
members = {"rand_forest, 50 trees": forest, "cubist, 3 committees": fit_3,
           "C5, 1 rule set": fit_k, "C5, 10 rule sets": fit_k10}
print(pd.DataFrame({"num_trees": {k: num_trees(f) for k, f in members.items()},
                    "num_ensemble_members": {k: num_ensemble_members(f) for k, f in members.items()}}).to_string())
```

```text
                       num_trees  num_ensemble_members
rand_forest, 50 trees         50                    50
cubist, 3 committees           1                     6
C5, 1 rule set                 1                     9
C5, 10 rule sets               1                    96
```

For the forest the two agree. For the rule models `num_trees()` stays at 1 and `num_ensemble_members()` returns the number of rows in the rule table: 6 for three committees, 96 for ten C5 rule sets. The 6 is the overcount from earlier in the chapter, since all three committees held the same 2 rules, so read the number as a table size and not as a count of distinct rules. For a `rule_fit` model it counts the rule terms. It also counts the fitted members of a `BlendedStack` or `SimpleEnsemble`, and a stack whose members are not yet refit raises a `ValueError` asking you to call `fit_members()` first.

`extract_rules()` has one more argument, `unit=`. The default `"rule"` returns the rule table used above. `unit="column"` is for `rule_fit` fits only and reports an importance per predictor (`column`, `n_rules`, `importance`), the analogue of `tidy.xrf(unit="columns")`. On a Cubist or C5 fit it raises a `ValueError`, as the next block shows. The `rule_fit` engine needs the `imodels` package, which isn't installed where this chapter was run, so no `rule_fit` output is shown here.

```python
try:
    extract_rules(fit_3, unit="column")
except ValueError as exc:
    print("ValueError:", exc)
```

```text
ValueError: unit='column' is only available for rule_fit fits, which carry a per-term importance; got 'cubist_rules'.
```

## Where rules mislead

### Overlap

Covered above: `support` doesn't partition the data, committees repeat rules, and a prediction is a vote. Whenever you show a rule, show how many other rules fire on the same rows.

### Instability across resamples

A single rule list feels definitive. The engines have a fixed internal seed (`random_state=0` in both), so refitting on the same data gives the same rules. That's the first check below. A different seed would change nothing, because the instability comes from the data. The right test is to refit on bootstrap resamples of the training rows and compare.

```python
again = extract_rules(cubist_rules(committees=1).fit(r_train, RF))
print("same data, refit: identical rule table ->", again.equals(rules_c))

def boot(data, seed):
    idx = np.random.default_rng(seed).integers(0, len(data), len(data))
    return data.iloc[idx].reset_index(drop=True)

recs = []
for b in range(30):
    f = cubist_rules(committees=1).fit(boot(r_train, b), RF)
    rr = extract_rules(f)
    first = rr["rule"].iloc[0]
    recs.append({"n_rules": len(rr), "first_rule": first, "active": ",".join(active_predictors(f)),
                 "util_cut": float(mm.group(1)) if (mm := re.search(r"util [<>]=? ([0-9.]+)", " ".join(rr["rule"]))) else np.nan})
bc = pd.DataFrame(recs)
print("rules per resample:", bc["n_rules"].value_counts().sort_index().to_dict())
print("share of resamples with exactly the 2-rule util split:", round(float((bc["n_rules"] == 2).mean()), 2))
print("util cut-point range:", bc["util_cut"].min(), "to", bc["util_cut"].max())
print("share naming stocks as active:", round(float(bc["active"].str.contains("stocks").mean()), 2))
print(bc["active"].value_counts().head(4).to_string())
```

```text
same data, refit: identical rule table -> True
rules per resample: {2: 20, 3: 6, 5: 1, 6: 1, 14: 1, 15: 1}
share of resamples with exactly the 2-rule util split: 0.67
util cut-point range: 87.1 to 88.1
share naming stocks as active: 0.5
active
crack,crude,outage,util           11
crack,crude,outage,stocks,util    10
crack,outage,stocks,util           5
crack,outage,util                  4
```

The same data gives the identical table. Resample the rows and it moves:

- 20 of 30 resamples (67%) gave the clean 2-rule utilisation split. The other 10 gave 3, 5, 6, 14 or 15 rules. A 14-rule list contains the same economics, split into fragments no one would read.
- The utilisation cut-point itself ranged from 87.1 to 88.1. That's tight, and the real break is 88.
- `stocks` was named as active in half the resamples. It has no effect in the generator, so any rule list that credits it has fitted noise. The set of active predictors took several forms; the table lists the 4 most common.

The headline rule is stable here only because the signal is strong and the structure is simple. The C5 list is a harder case.

```python
recs = []
for b in range(30):
    f = C5_rules(trees=1, min_n=30).fit(boot(c_train, b), CF)
    rr = extract_rules(f)
    top = rr.sort_values("n", ascending=False).iloc[0]
    recs.append({"n_rules": len(rr), "biggest_rule": top["rule"], "active": ",".join(active_predictors(f))})
kc = pd.DataFrame(recs)
print("rules per resample: min", kc["n_rules"].min(), "median", int(kc["n_rules"].median()), "max", kc["n_rules"].max())
print("distinct rule sets:", kc["active"].nunique(), "distinct biggest rules:", kc["biggest_rule"].nunique())
print(kc["biggest_rule"].value_counts().head(3).to_string())
```

```text
rules per resample: min 7 median 9 max 10
distinct rule sets: 6 distinct biggest rules: 27
biggest_rule
spread > -0.7550 & stocks_dev <= 8.0500    3
spread > -0.5050 & stocks_dev <= 8.1000    2
stocks_dev > 3.5500                        1
```

Each C5 resample gave between 7 and 10 rules, which looks stable. But the biggest rule, the one you'd put on a slide, differed in 27 of 30 resamples. Every one of the 30 fits names `spread` and `stocks_dev` as active (some also pick up `vol`, `winter` or `roll_days`, which are weak drivers or noise), and the cut-points shift: a threshold of -0.755 in one, -0.505 in another. The most common biggest rule appeared 3 times in 30.

![Three histograms across 30 bootstrap fits: Cubist rules per resample, the Cubist utilisation cut-point, and the spread threshold of the biggest C5 rule](../images/ch81_bootstrap_stability.png)

*Left and middle: Cubist keeps 2 rules in 20 resamples and the cut-point stays between 87.1 and 88.1. Right: the spread threshold in the biggest C5 rule ranges from about -1.0 to +0.4, and 8 resamples have no spread condition in their biggest rule.*

What the stakeholder can safely take from that is the *pair of drivers* and the direction of each effect. The exact thresholds are estimates with wide error bars, and the rules don't say how wide.

### What to do about it

| Slide claim | Check before you say it |
| --- | --- |
| "The model is these N rules" | Rows of the table, per committee or tree, and `neighbors=0` |
| "This rule explains the forecast" | How many other rules fire on that row |
| "The threshold is 87.9%" | Range of the cut-point across 30 bootstrap fits |
| "Stocks matter" | Permutation rise on held-out rows, not `active_predictors()` |
| "Confidence is 92%" | Accuracy of that rule on held-out rows |

Resample-based checks are cheap with these models. The 30 C5 fits above took about a second on 400 rows. Where a design needs honest estimates of the whole procedure, use the nested resampling tools instead of reading rule tables.

## Explaining to a stakeholder

[Chapter 58](18-explaining-models-and-predictions.md) explained models with SHAP, which gives each prediction a set of additive contributions. Rules offer something different: a global description a person can read without a plot. The two answer different questions.

| Need | Use |
| --- | --- |
| "What does the model do, in words?" | `extract_rules()` on a single rule set |
| "Why this prediction, with magnitudes?" | `explain()` from Chapter 58 |
| "Which inputs matter, ranked?" | Permutation importance, as in Chapter 153 |
| "Is the description stable?" | Bootstrap refits, as above |

A reasonable deck for the refinery model: one slide with the 2 rules in plain English, one with the permutation table, and one with the cut-point range from the bootstrap. That last slide is the one most decks skip, and it's the one that stops the question "how sure are you about 87.9?".

## RuleFit on XGBoost rules and its penalty path

`rule_fit()` has a second engine, `engine="xrf"`, modelled on R's xrf. XGBoost grows the trees, the path to every non-root node becomes a 0/1 rule (duplicates dropped), and a lasso on the rules plus the original predictors picks the few that matter. `trees` (boosting rounds, default 15), `learn_rate`, `min_n`, `loss_reduction`, `sample_size` and `mtry` go to XGBoost, `tree_depth` is its `max_depth` (default 6) and `penalty` is the lasso lambda on the glmnet scale (unset means 5-fold CV picks it). `max_rules` and `tree_generator` belong to the `imodels` engine and are rejected. The engine is implemented inside `py_parsnip` on top of `xgboost`, a core dependency, so it needs no extra install. Classification is binary only.

Two helpers read a fitted xrf model:

- `rule_fit_penalty_path(fit)` returns the lasso path: `penalty` (decreasing, starting at lambda_max where every coefficient is zero) and `n_nonzero` (linear and rule terms left at that penalty).
- `rule_fit_multi_predict(fit, new_data, penalty=None)` predicts at several penalties from one fit. The rules are generated once and only the lasso coefficients change. It returns `penalty`, `.row` and `.pred` (Chapter 27 covers `multi_predict` for other models).

Here the outcome is the monthly NW Europe Brent cracking margin from `_md/__data/refinery_margins.csv` (one country's rows; the market columns repeat across countries), explained by the three crude prices and two other regions' margins. 2006-2018 trains and 2019-2021 is held out.

```python
import warnings
import numpy as np, pandas as pd
from py_parsnip import rule_fit, rule_fit_penalty_path, rule_fit_multi_predict
warnings.filterwarnings("ignore", category=UserWarning)

margins = pd.read_csv("_md/__data/refinery_margins.csv", parse_dates=["date"])
nwe = margins[margins["country"] == "Germany"].sort_values("date").reset_index(drop=True)
train, test = nwe[nwe["date"] < "2019-01-01"], nwe[nwe["date"] >= "2019-01-01"]
formula = ("brent_cracking_nw_europe ~ brent + dubai + wti + dubai_cracking_singapore"
           " + x50_50_hls_lls_cracking_usgc")
fit = (rule_fit(trees=10, tree_depth=2, penalty=0.05, engine="xrf")
       .set_mode("regression").fit(train, formula))
_, coefs, _ = fit.extract_outputs()
kept = coefs[coefs["coefficient"] != 0]
print(len(train), len(test), coefs["term_type"].value_counts().to_dict(),
      "non-zero:", kept["term_type"].value_counts().to_dict())
top = kept.reindex(kept["coefficient"].abs().sort_values(ascending=False).index).head(3)
print(top[["variable", "coefficient", "support"]].round(3).to_string(index=False))

path = rule_fit_penalty_path(fit)
print(path.shape)
print(path.iloc[::5].round(4).to_string())
```

```text
156 36 {'rule': 52, 'linear': 5} non-zero: {'rule': 23}
                                                                                         variable  coefficient  support
                  x50_50_hls_lls_cracking_usgc >= 3.9700000286102295 and wti >= 59.79999923706055        1.528    0.019
                     dubai_cracking_singapore >= 6.96999979019165 and brent >= 48.119998931884766        1.102    0.154
dubai_cracking_singapore < 6.96999979019165 and x50_50_hls_lls_cracking_usgc < 1.9800000190734863       -1.085    0.622
(50, 2)
    penalty  n_nonzero
0    1.5284          0
5    0.7553          4
10   0.3732         16
15   0.1844         16
20   0.0911         19
25   0.0450         22
30   0.0223         25
35   0.0110         27
40   0.0054         30
45   0.0027         30
```

Ten depth-2 trees gave 52 candidate rules. At `penalty=0.05` the lasso keeps 23 of them and none of the five linear terms. The biggest coefficient belongs to a rule that holds in only 1.9% of training months (high USGC margin and WTI above $59.80), so it adds about $1.53 in a few unusual months. Read `support` beside every coefficient.

The path has 50 penalties. At lambda_max (1.53) nothing is in the model. By 0.37 there are 16 terms, and from 0.0054 down the count stays at 30.

Now predict the held-out months at six points on that path:

```python
pens = path["penalty"].iloc[[5, 10, 20, 25, 35, 45]].tolist()
mp = rule_fit_multi_predict(fit, test, penalty=pens)
print(list(mp.columns), mp.shape)
y = test["brent_cracking_nw_europe"].to_numpy()
rows = []
for pen, g in mp.groupby("penalty", sort=False):
    nz = int(path.loc[np.isclose(path["penalty"], pen), "n_nonzero"].iloc[0])
    rmse = float(np.sqrt(np.mean((g.sort_values(".row")[".pred"].to_numpy() - y) ** 2)))
    rows.append({"penalty": pen, "n_nonzero": nz, "test_rmse": rmse})
print(pd.DataFrame(rows).round(4).to_string(index=False))
print("training-mean forecast rmse:", round(float(np.sqrt(np.mean((train["brent_cracking_nw_europe"].mean() - y) ** 2))), 4))
```

```text
['penalty', '.row', '.pred'] (216, 3)
 penalty  n_nonzero  test_rmse
  0.7553          4     3.0538
  0.3732         16     2.9753
  0.0911         19     2.8442
  0.0450         22     2.8227
  0.0110         27     3.0432
  0.0027         30     2.8687
training-mean forecast rmse: 3.0807
```

All six fits beat the training mean (3.08), but only just. Test RMSE is not monotone in the penalty: it falls from 3.05 with 4 terms to 2.82 with 22, rises to 3.04 with 27 and drops again to 2.87 with 30. The 36 test months include 2020, when the margin averaged $1.44 and dipped to -$0.58, against a 2006-2018 mean of $5.01 and a minimum of $0.21, so the differences between these rows are small next to that shock. Don't choose the penalty from this table, which would be tuning on the test set. Leave `penalty` unset and let the engine's 5-fold CV pick it, or tune it on resamples of the training rows.

## Summary

- `cubist_rules(committees=, neighbors=, max_rules=)` fits Quinlan's Cubist through the `cubist` package; `extract_rules()` returns `committee`, `rule_id`, `rule`, `model`, `n` and `support`.
- On the synthetic margin data the single committee found 2 rules, split at utilisation 87.9 (true 88), with crack slopes 0.296 and 0.572 (true 0.30 and 0.55). Held-out RMSE was 1.178.
- `C5_rules(trees=, min_n=)` is a pure-Python C5-style learner: entropy tree, one rule per leaf, pessimistic-error pruning, a confidence-weighted vote and a default class. It isn't the C5.0 binary and doesn't reproduce its rules.
- Its rule table adds `value`, `confidence` (Laplace-smoothed training accuracy) and, for boosting, `tree` and `tree_weight`.
- `num_trees()` returns 1 for both models, `extract_rules(tree=)` is ignored, and `active_predictors()` includes any variable with a non-zero coefficient in a rule's equation. All 5 Cubist predictors were "active" while shuffling `stocks` or `crude` moved the held-out RMSE by under 0.01.
- Rules overlap. The 9 C5 rules had supports summing to 2.23, and 3 identical Cubist committees covered every row 3 times.
- With `neighbors=5` the printed Cubist rules differ from `predict()` by up to 1.307. At `neighbors=0` the gap is zero.
- Across 30 bootstrap resamples Cubist kept the 2-rule split 67% of the time (cut-point 87.1 to 88.1), and the C5 fit gave 27 different biggest rules.

## Exercises

1. Refit the Cubist model with `max_rules=2` and again with `max_rules=6`. Do the rules change, and how does the held-out RMSE move?
2. Change the generator so utilisation has no regime break (one equation for all rows). How many rules does Cubist return, and what happens to the bootstrap rule counts?
3. Write `to_sentence(row)` that turns one row of the Cubist rule table into a plain-English sentence with the crack slope. Use it on all rules in a 30-resample bootstrap and report how many distinct sentences appear.
4. Fit `C5_rules(trees=1, min_n=10)` and `min_n=60`. Compare the number of rules, the sum of `support` and the held-out accuracy.
5. For the C5 fit, compute accuracy of each rule on the 100 held-out rows where it fires. How does it compare with `confidence`?
6. Count, for each bootstrap fit, whether `spread` and `stocks_dev` are the only active predictors in the C5 list. Is the pair stable even though the thresholds aren't?

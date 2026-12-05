# Chapter 147: One winter stock draw

The question, from the gasoil desk in Chapter 134: on the cold weeks, how far does a 10% move in distillate stocks push the boosted model's crack, and is that the input the model is actually using?

Two numbers answer it. Permutation importance says whether shuffling stocks hurts the fit on those weeks. The tornado says how many $/bbl a 10% shock moves the mean prediction. Both are read with the caveat list, because a winter slice is a small sample.

## Learning Objectives

- Cut the gasoil test window to weeks colder than 4 deg C and rerun PFI
- Read a ±10% tornado on that slice, in $/bbl
- Hold the `small_sample` caveat next to the rank, and compare the stock shock with the full test window

## The cold weeks

The generator, the 252/108 split and the boosted fit are the ones every chapter in this Part builds (`textbook/scripts/generate_part12_sens_figures.py`, seed 3412, 300 trees). Weeks with `temp < 4` are the winter slice: 28 of the 108 test rows. Temperature and demand correlate at -0.766 there, under the 0.8 caveat floor, so the correlation code stays quiet. 28 is under the 100-row floor, so `small_sample` fires.

```python
import sys
sys.path.insert(0, "textbook/scripts")
from generate_part12_sens_figures import build_scenario

state = build_scenario()
gbm, test = state["gbm_fit"], state["test"]
winter = test[test["temp"] < 4].copy()
print("rows", len(winter), "of", len(test))
print("temp-demand correlation", round(float(winter["temp"].corr(winter["demand"])), 3))

pfi = gbm.sensitivity(winter, method="pfi")
print(pfi.scores[["feature", "importance", "importance_std", "rank"]].round(3).to_string(index=False))
for caveat in pfi.metadata["caveats"]:
    print(caveat["code"], caveat["message"])

tornado = gbm.sensitivity(winter, method="tornado", shock_pct=0.10)
print("perturb", tornado.perturb)
print(tornado.scores[["feature", "importance"]].round(3).to_string(index=False))
print(tornado.curves[["feature", "feature_value", "effect"]].round(3).to_string(index=False))
```

```text
rows 28 of 108
temp-demand correlation -0.766
feature  importance  importance_std  rank
 stocks       1.548           0.323     1
 demand       0.064           0.016     2
freight       0.032           0.019     3
  brent       0.025           0.011     4
   temp      -0.005           0.005     5
small_sample Only 28 rows; rankings and curves can change with a different sample.
perturb baked
feature  importance
 stocks       3.816
 demand       1.424
  brent       0.878
freight       0.599
   temp       0.053
feature  feature_value  effect
   temp           -0.1   0.031
   temp            0.1  -0.022
 demand           -0.1  -0.938
 demand            0.1   0.486
 stocks           -0.1   2.244
 stocks            0.1  -1.572
freight           -0.1  -0.271
freight            0.1   0.328
  brent           -0.1  -0.152
  brent            0.1   0.727
```

On the full 108 test weeks, Chapter 134's boosted PFI puts stocks at 0.494. On these 28 cold weeks it is 1.548, and demand drops to 0.064. Temperature's importance is slightly negative: one of the 10 shuffles improved the score. The standard deviation on stocks, 0.323, is a fifth of the importance, so the rank over demand is not a coin flip. The sample caveat still applies. 28 rows can move.

The tornado is in $/bbl on the mean prediction. A 10% tighter stock cover (the -10% bar) raises the crack by 2.24. A 10% easier cover lowers it by 1.57. The importance, 3.82, is the gap. On the full test window the same shock to stocks is +1.56 and -1.01, a gap of 2.57 (Chapter 134's tornado preview). The winter gap is wider. Demand's winter shock is under 1 $/bbl in either direction, which matches the small PFI.

![Tornado of ±10% shocks on the 28 winter weeks. Stocks move the mean crack by +2.24 and -1.57 $/bbl. Demand, Brent, freight and temperature are smaller, and temperature is nearly flat.](../images/ch117_winter_tornado.png)

`perturb` is `baked`. Tornado's default is raw, and this formula fit has no lags, so the dispatcher falls back quietly. Chapter 134 shows the warning you get if you pass `perturb="raw"` yourself.

On the cold weeks the boosted model is using stocks, and a 10% draw moves its crack by about 2 $/bbl. That 2 $/bbl describes this fit on 28 rows. Chapter 142 is where a sensitivity number stops being a claim about the market. The correlation of temperature and demand is -0.766 here, so the correlation caveat stayed off. It was -0.965 on the full test window, and it will come back if you score the whole window again.

## Summary

- 28 of 108 test weeks are colder than 4 deg C. Boosted PFI ranks stocks first at 1.548, against 0.494 on the full window. The only caveat is `small_sample`.
- A -10% stock shock raises the mean prediction by 2.24 $/bbl. A +10% shock lowers it by 1.57. The full-window gap for the same shock is 2.57.
- Temperature's winter PFI is -0.005. The tornado moves it by a few hundredths of a dollar.

## Exercises

1. Rerun the PFI with `n_repeats=30`. Does stocks stay above 1, and does temperature stay negative?
2. Build `mild = test[test["temp"] >= 4]` and run the same tornado. Is the stock gap still wider than demand's?
3. Pass `caveats=False` on the winter PFI. Which sentence disappears, and which rank table stays?

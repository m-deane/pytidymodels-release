# boost_tree fill side by side

`boost_tree(engine="xgboost")` maps onto `xgboost.XGBRegressor`. `trees` becomes `n_estimators`, `tree_depth` becomes `max_depth`, and `learn_rate` becomes `learning_rate`. The booster does not fill missing predictors. A missing cell stays missing until a recipe replaces it.

Strategy Lab fills those cells with `fillna(0)` before it fits `XGBRegressor`. This page does not copy that fill. The fill here is `step_impute_median`, outside the booster, on the same rows both models see. One path bakes that step and fits `XGBRegressor` on the baked matrix. The other fits `boost_tree(engine="xgboost")` through a workflow that uses the same recipe. The three hyperparameters match. Predictions on the baked rows agree.

The executed comparison is `tests/test_parsnip/test_boost_tree_recipe_fill.py`. It builds a small frame with a numeric predictor that contains missing values, bakes `step_impute_median`, and checks `np.allclose` between the workflow predictions and `XGBRegressor`. There is no tuning grid on this page.

```text
pytest tests/test_parsnip/test_boost_tree_recipe_fill.py -q
```

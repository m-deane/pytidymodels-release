/**
 * A recorded as-of job, for the Signals acceptance checks that render the panel.
 *
 * `RECORDED_ASOF_RESULT` is the body `GET /api/signals/status/{job}` returned on
 * 2026-11-14 for the dashboard's default request (generated data from
 * `_md/__data/generate_gdist_fvm_synthetic.py`: planted strength 1, seed 42,
 * 1,800 daily rows per plant, two plants, 18-month first training window).
 * Numbers are rounded to six decimals; the per-trade ledgers, the validation
 * text and the divergence summary are left out because the panel does not
 * render them. `RECORDED_ASOF_FIGURES` holds three of the same job's
 * `GET /api/signals/figure/{job}/{kind}?variant=` bodies without the Plotly
 * template. Nothing here is hand-written.
 */
import type { AsofResult, SignalsFigure } from '../../../../api/signals';

export const RECORDED_ASOF_RESULT = {
  "label": "Research signal — not investment advice",
  "config": {
    "data_source": "generated",
    "planted_strength": 1.0,
    "seed": 42,
    "n_samples": 1800,
    "n_groups": 2,
    "noise_scale": 0.35,
    "min_train_months": 18,
    "variants": ["planted", "null"],
    "trade_overrides": {}
  },
  "variants": {
    "planted": {
      "variant": "planted",
      "source": "generated:planted",
      "groups": ["GOE_MED", "GOE_NW"],
      "n_months": 60,
      "n_asof_dates": 37,
      "n_tuning_asof": 27,
      "n_holdout_asof": 10,
      "tuning_cutoff": "2023-08-01",
      "baseline_variable": "seasonal_factor",
      "top_features": ["seasonal_factor", "temperature", "winter_indicator", "speculation_ratio", "shipping_cost"],
      "candidates": [
        {"id": "baseline", "label": "Single-variable baseline", "family": "linear"},
        {"id": "ridge", "label": "Multivariate ridge", "family": "linear"},
        {"id": "forest", "label": "Random forest", "family": "tree"},
        {"id": "arima_boost", "label": "ARIMA + XGBoost", "family": "time series"},
        {"id": "panel_reg", "label": "Panel random intercept", "family": "panel"}
      ],
      "candidate_errors": {"panel_reg": "NotImplementedError: Grouped backtesting via VintageCV(group_col='group') (formerly group_by) is not supported by fit_backtests(): predictions and metrics would be pooled across groups without the group column. Use fit_backtests_grouped(resamples, group_col=...) for per-group backtesting, or build the VintageCV without group_by for a pooled backtest."},
      "error_by_horizon": [
        {"candidate": "arima_boost", "horizon": 1, "rmse": 2.469644, "mae": 2.173825, "n": 14},
        {"candidate": "arima_boost", "horizon": 2, "rmse": 4.137596, "mae": 3.30759, "n": 14},
        {"candidate": "arima_boost", "horizon": 3, "rmse": 3.688533, "mae": 3.045771, "n": 14},
        {"candidate": "arima_boost", "horizon": 4, "rmse": 4.088739, "mae": 3.491403, "n": 14},
        {"candidate": "arima_boost", "horizon": 5, "rmse": 4.805251, "mae": 3.863448, "n": 14},
        {"candidate": "arima_boost", "horizon": 6, "rmse": 4.883563, "mae": 4.041793, "n": 14},
        {"candidate": "baseline", "horizon": 1, "rmse": 4.096396, "mae": 3.388173, "n": 14},
        {"candidate": "baseline", "horizon": 2, "rmse": 3.854103, "mae": 3.152913, "n": 14},
        {"candidate": "baseline", "horizon": 3, "rmse": 4.737165, "mae": 4.07757, "n": 14},
        {"candidate": "baseline", "horizon": 4, "rmse": 3.287627, "mae": 2.57824, "n": 14},
        {"candidate": "baseline", "horizon": 5, "rmse": 5.82515, "mae": 4.846517, "n": 14},
        {"candidate": "baseline", "horizon": 6, "rmse": 5.752503, "mae": 4.563763, "n": 14},
        {"candidate": "forest", "horizon": 1, "rmse": 3.790943, "mae": 3.141232, "n": 14},
        {"candidate": "forest", "horizon": 2, "rmse": 4.202351, "mae": 3.356119, "n": 14},
        {"candidate": "forest", "horizon": 3, "rmse": 5.819091, "mae": 4.977695, "n": 14},
        {"candidate": "forest", "horizon": 4, "rmse": 4.203155, "mae": 3.85745, "n": 14},
        {"candidate": "forest", "horizon": 5, "rmse": 5.767659, "mae": 4.808564, "n": 14},
        {"candidate": "forest", "horizon": 6, "rmse": 4.542379, "mae": 3.821733, "n": 14},
        {"candidate": "ridge", "horizon": 1, "rmse": 7.125251, "mae": 5.572931, "n": 14},
        {"candidate": "ridge", "horizon": 2, "rmse": 5.685061, "mae": 4.591644, "n": 14},
        {"candidate": "ridge", "horizon": 3, "rmse": 4.16, "mae": 3.396397, "n": 14},
        {"candidate": "ridge", "horizon": 4, "rmse": 4.698719, "mae": 3.707941, "n": 14},
        {"candidate": "ridge", "horizon": 5, "rmse": 7.003513, "mae": 6.442518, "n": 14},
        {"candidate": "ridge", "horizon": 6, "rmse": 5.066597, "mae": 3.838817, "n": 14}
      ],
      "direction_by_horizon": [
        {"candidate": "arima_boost", "horizon": 1, "n": 14, "n_hits": 9, "hit_rate": 0.642857, "ci_lower": 0.387644, "ci_upper": 0.836553, "n_asof": 7},
        {"candidate": "arima_boost", "horizon": 2, "n": 14, "n_hits": 9, "hit_rate": 0.642857, "ci_lower": 0.387644, "ci_upper": 0.836553, "n_asof": 7},
        {"candidate": "arima_boost", "horizon": 3, "n": 14, "n_hits": 9, "hit_rate": 0.642857, "ci_lower": 0.387644, "ci_upper": 0.836553, "n_asof": 7},
        {"candidate": "arima_boost", "horizon": 4, "n": 14, "n_hits": 13, "hit_rate": 0.928571, "ci_lower": 0.685313, "ci_upper": 0.987278, "n_asof": 7},
        {"candidate": "arima_boost", "horizon": 5, "n": 14, "n_hits": 12, "hit_rate": 0.857143, "ci_lower": 0.600586, "ci_upper": 0.959906, "n_asof": 7},
        {"candidate": "arima_boost", "horizon": 6, "n": 14, "n_hits": 10, "hit_rate": 0.714286, "ci_lower": 0.453509, "ci_upper": 0.882786, "n_asof": 7},
        {"candidate": "baseline", "horizon": 1, "n": 14, "n_hits": 9, "hit_rate": 0.642857, "ci_lower": 0.387644, "ci_upper": 0.836553, "n_asof": 7},
        {"candidate": "baseline", "horizon": 2, "n": 14, "n_hits": 10, "hit_rate": 0.714286, "ci_lower": 0.453509, "ci_upper": 0.882786, "n_asof": 7},
        {"candidate": "baseline", "horizon": 3, "n": 14, "n_hits": 7, "hit_rate": 0.5, "ci_lower": 0.267992, "ci_upper": 0.732008, "n_asof": 7},
        {"candidate": "baseline", "horizon": 4, "n": 14, "n_hits": 13, "hit_rate": 0.928571, "ci_lower": 0.685313, "ci_upper": 0.987278, "n_asof": 7},
        {"candidate": "baseline", "horizon": 5, "n": 14, "n_hits": 11, "hit_rate": 0.785714, "ci_lower": 0.524108, "ci_upper": 0.924286, "n_asof": 7},
        {"candidate": "baseline", "horizon": 6, "n": 14, "n_hits": 11, "hit_rate": 0.785714, "ci_lower": 0.524108, "ci_upper": 0.924286, "n_asof": 7},
        {"candidate": "forest", "horizon": 1, "n": 14, "n_hits": 8, "hit_rate": 0.571429, "ci_lower": 0.325906, "ci_upper": 0.786192, "n_asof": 7},
        {"candidate": "forest", "horizon": 2, "n": 14, "n_hits": 10, "hit_rate": 0.714286, "ci_lower": 0.453509, "ci_upper": 0.882786, "n_asof": 7},
        {"candidate": "forest", "horizon": 3, "n": 14, "n_hits": 8, "hit_rate": 0.571429, "ci_lower": 0.325906, "ci_upper": 0.786192, "n_asof": 7},
        {"candidate": "forest", "horizon": 4, "n": 14, "n_hits": 12, "hit_rate": 0.857143, "ci_lower": 0.600586, "ci_upper": 0.959906, "n_asof": 7},
        {"candidate": "forest", "horizon": 5, "n": 14, "n_hits": 11, "hit_rate": 0.785714, "ci_lower": 0.524108, "ci_upper": 0.924286, "n_asof": 7},
        {"candidate": "forest", "horizon": 6, "n": 14, "n_hits": 11, "hit_rate": 0.785714, "ci_lower": 0.524108, "ci_upper": 0.924286, "n_asof": 7},
        {"candidate": "ridge", "horizon": 1, "n": 14, "n_hits": 6, "hit_rate": 0.428571, "ci_lower": 0.213808, "ci_upper": 0.674094, "n_asof": 7},
        {"candidate": "ridge", "horizon": 2, "n": 14, "n_hits": 9, "hit_rate": 0.642857, "ci_lower": 0.387644, "ci_upper": 0.836553, "n_asof": 7},
        {"candidate": "ridge", "horizon": 3, "n": 14, "n_hits": 7, "hit_rate": 0.5, "ci_lower": 0.267992, "ci_upper": 0.732008, "n_asof": 7},
        {"candidate": "ridge", "horizon": 4, "n": 14, "n_hits": 12, "hit_rate": 0.857143, "ci_lower": 0.600586, "ci_upper": 0.959906, "n_asof": 7},
        {"candidate": "ridge", "horizon": 5, "n": 14, "n_hits": 7, "hit_rate": 0.5, "ci_lower": 0.267992, "ci_upper": 0.732008, "n_asof": 7},
        {"candidate": "ridge", "horizon": 6, "n": 14, "n_hits": 10, "hit_rate": 0.714286, "ci_lower": 0.453509, "ci_upper": 0.882786, "n_asof": 7}
      ],
      "selection": {
        "pareto": [
          {"wflow_id": "arima_boost", "pareto_rank": 0, "rmse": 4.024036, "hit_rate": 0.738095},
          {"wflow_id": "baseline", "pareto_rank": 1, "rmse": 4.615107, "hit_rate": 0.72619},
          {"wflow_id": "forest", "pareto_rank": 2, "rmse": 4.653637, "hit_rate": 0.714286},
          {"wflow_id": "ridge", "pareto_rank": 3, "rmse": 5.359427, "hit_rate": 0.607143}
        ],
        "desirability": [
          {"rank": 1, "wflow_id": "arima_boost", "desirability": 0.831728, "d_rmse": 0.726359, "d_hit_rate": 0.952381},
          {"rank": 2, "wflow_id": "baseline", "desirability": 0.741119, "d_rmse": 0.607074, "d_hit_rate": 0.904762},
          {"rank": 3, "wflow_id": "forest", "desirability": 0.716718, "d_rmse": 0.599298, "d_hit_rate": 0.857143},
          {"rank": 4, "wflow_id": "ridge", "desirability": 0.44249, "d_rmse": 0.456861, "d_hit_rate": 0.428571}
        ],
        "chosen": "arima_boost",
        "beats_baseline": {"arima_boost": false, "baseline": null, "forest": false, "ridge": false},
        "targets": {
          "rmse": {"goal": "minimize", "low": 2.668124, "high": 7.623211},
          "hit_rate": {"goal": "maximize", "low": 0.5, "high": 0.75}
        },
        "pooled_direction": [
          {"candidate": "arima_boost", "n": 84, "n_hits": 62, "hit_rate": 0.738095, "ci_lower": 0.635151},
          {"candidate": "baseline", "n": 84, "n_hits": 61, "hit_rate": 0.72619, "ci_lower": 0.622526},
          {"candidate": "forest", "n": 84, "n_hits": 60, "hit_rate": 0.714286, "ci_lower": 0.60998},
          {"candidate": "ridge", "n": 84, "n_hits": 51, "hit_rate": 0.607143, "ci_lower": 0.500218}
        ]
      },
      "signal_by_horizon": [
        {"slice": "tuning", "horizon": 1, "ic": 0.286678, "p_value": 0.035581, "hit_rate": 0.537037, "ci_lower": 0.406054, "ci_upper": 0.663101, "n": 54, "p_holm": 0.035581},
        {"slice": "tuning", "horizon": 2, "ic": 0.525596, "p_value": 4.481754164712538e-05, "hit_rate": 0.722222, "ci_lower": 0.591096, "ci_upper": 0.823832, "n": 54, "p_holm": 8.963508329425076e-05},
        {"slice": "tuning", "horizon": 3, "ic": 0.70688, "p_value": 2.3186639271791204e-09, "hit_rate": 0.796296, "ci_lower": 0.670977, "ci_upper": 0.882259, "n": 54, "p_holm": 6.955991781537361e-09},
        {"slice": "tuning", "horizon": 4, "ic": 0.805679, "p_value": 2.0210886872073322e-13, "hit_rate": 0.759259, "ci_lower": 0.630525, "ci_upper": 0.853557, "n": 54, "p_holm": 8.084354748829329e-13},
        {"slice": "tuning", "horizon": 5, "ic": 0.814828, "p_value": 6.50891398043937e-14, "hit_rate": 0.814815, "ci_lower": 0.691641, "ci_upper": 0.896173, "n": 54, "p_holm": 3.254456990219685e-13},
        {"slice": "tuning", "horizon": 6, "ic": 0.844025, "p_value": 1.1006787638920742e-15, "hit_rate": 0.814815, "ci_lower": 0.691641, "ci_upper": 0.896173, "n": 54, "p_holm": 6.6040725833524454e-15},
        {"slice": "holdout", "horizon": 1, "ic": 0.147575, "p_value": 0.55897, "hit_rate": 0.666667, "ci_lower": 0.437495, "ci_upper": 0.837212, "n": 18, "p_holm": 0.724427},
        {"slice": "holdout", "horizon": 2, "ic": 0.244118, "p_value": 0.362213, "hit_rate": 0.6875, "ci_lower": 0.444044, "ci_upper": 0.858354, "n": 16, "p_holm": 0.724427},
        {"slice": "holdout", "horizon": 3, "ic": 0.437363, "p_value": 0.117845, "hit_rate": 0.714286, "ci_lower": 0.453509, "ci_upper": 0.882786, "n": 14, "p_holm": 0.430373},
        {"slice": "holdout", "horizon": 4, "ic": 0.608392, "p_value": 0.035806, "hit_rate": 0.75, "ci_lower": 0.467695, "ci_upper": 0.911058, "n": 12, "p_holm": 0.17903},
        {"slice": "holdout", "horizon": 5, "ic": 0.539394, "p_value": 0.107593, "hit_rate": 0.8, "ci_lower": 0.490162, "ci_upper": 0.943318, "n": 10, "p_holm": 0.430373},
        {"slice": "holdout", "horizon": 6, "ic": 0.761905, "p_value": 0.028005, "hit_rate": 0.75, "ci_lower": 0.409275, "ci_upper": 0.928521, "n": 8, "p_holm": 0.16803}
      ],
      "entry_horizon": 6,
      "entry_rule": "highest tuning-slice signal IC whose hit-rate Wilson interval excludes 0.5",
      "signal_detected": true,
      "n_trials": 6,
      "trade": {
        "status": "ok",
        "entry_horizon": 6,
        "params": {"entry_threshold": 8.593824, "cost_per_trade": 0.38535, "exit_fraction": 0.5, "stop_multiple": 2.0, "slippage_frac": 0.0},
        "defaults": {"entry_threshold": 8.593824, "cost_per_trade": 0.38535, "exit_fraction": 0.5, "stop_multiple": 2.0, "slippage_frac": 0.0},
        "edited": [],
        "assumptions": ["entry_threshold = 1 std of divergence on the tuning slice", "cost_per_trade = 5% of settlement std on the tuning slice", "exit_fraction = 0.5 of entry divergence closed", "stop_multiple = 2.0 x entry divergence", "slippage_frac = 0 of entry divergence"],
        "tuning": {
          "metrics": {"n_trades": 17, "total_pnl": 118.93933, "mean_pnl": 6.996431, "hit_rate": 1.0, "sharpe_per_trade": 3.499395, "sharpe_monthly": 2.799364, "max_drawdown": 0.0, "avg_holding_months": 4.352941, "trades_per_asof_month": 0.62963, "skipped_incomplete": 12},
          "equity": {
            "date": ["2021-09-01", "2021-10-01", "2021-12-01", "2022-04-01", "2022-04-01", "2022-06-01", "2022-06-01", "2022-07-01", "2022-11-01", "2022-11-01", "2022-11-01", "2023-03-01", "2023-04-01", "2023-06-01", "2023-09-01", "2023-11-01", "2023-12-01"],
            "cum_pnl": [9.577273, 17.279145, 23.712159, 26.955093, 34.482169, 38.668775, 48.378522, 55.559276, 59.551446, 69.792217, 74.825546, 82.24515, 88.889903, 97.1495, 103.789226, 111.963967, 118.93933],
            "drawdown": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
          },
          "baseline": {"actual_total_pnl": 118.93933, "baseline_mean": -22.112022, "baseline_std": 24.377901, "percentile": 1.0, "p_value": 0.000999, "n_sims": 1000}
        },
        "holdout": {
          "metrics": {"n_trades": 1, "total_pnl": 6.862911, "mean_pnl": 6.862911, "hit_rate": 1.0, "sharpe_per_trade": null, "sharpe_monthly": null, "max_drawdown": 0.0, "avg_holding_months": 5.0, "trades_per_asof_month": 0.25, "skipped_incomplete": 12},
          "equity": {"date": ["2024-03-01"], "cum_pnl": [6.862911], "drawdown": [0.0]},
          "baseline": {"actual_total_pnl": 6.862911, "baseline_mean": -1.416942, "baseline_std": 4.070421, "percentile": 0.9715, "p_value": 0.057942, "n_sims": 1000}
        },
        "gates": {"holdout_pnl_positive": true, "above_random_p95": false},
        "holdout_scored_count": 1,
        "notes": ["Holdout scored 1 time(s) for this configuration."]
      },
      "validation": {},
      "divergence_summary": []
    },
    "null": {
      "variant": "null",
      "source": "generated:null",
      "groups": ["GOE_MED", "GOE_NW"],
      "n_months": 60,
      "n_asof_dates": 37,
      "n_tuning_asof": 27,
      "n_holdout_asof": 10,
      "tuning_cutoff": "2023-08-01",
      "baseline_variable": "seasonal_factor",
      "top_features": ["seasonal_factor", "temperature", "winter_indicator", "speculation_ratio", "shipping_cost"],
      "candidates": [
        {"id": "baseline", "label": "Single-variable baseline", "family": "linear"},
        {"id": "ridge", "label": "Multivariate ridge", "family": "linear"},
        {"id": "forest", "label": "Random forest", "family": "tree"},
        {"id": "arima_boost", "label": "ARIMA + XGBoost", "family": "time series"},
        {"id": "panel_reg", "label": "Panel random intercept", "family": "panel"}
      ],
      "candidate_errors": {"panel_reg": "NotImplementedError: Grouped backtesting via VintageCV(group_col='group') (formerly group_by) is not supported by fit_backtests(): predictions and metrics would be pooled across groups without the group column. Use fit_backtests_grouped(resamples, group_col=...) for per-group backtesting, or build the VintageCV without group_by for a pooled backtest."},
      "error_by_horizon": [
        {"candidate": "arima_boost", "horizon": 1, "rmse": 2.469644, "mae": 2.173825, "n": 14},
        {"candidate": "arima_boost", "horizon": 2, "rmse": 4.137596, "mae": 3.30759, "n": 14},
        {"candidate": "arima_boost", "horizon": 3, "rmse": 3.688533, "mae": 3.045771, "n": 14},
        {"candidate": "arima_boost", "horizon": 4, "rmse": 4.088739, "mae": 3.491403, "n": 14},
        {"candidate": "arima_boost", "horizon": 5, "rmse": 4.805251, "mae": 3.863448, "n": 14},
        {"candidate": "arima_boost", "horizon": 6, "rmse": 4.883563, "mae": 4.041793, "n": 14},
        {"candidate": "baseline", "horizon": 1, "rmse": 4.096396, "mae": 3.388173, "n": 14},
        {"candidate": "baseline", "horizon": 2, "rmse": 3.854103, "mae": 3.152913, "n": 14},
        {"candidate": "baseline", "horizon": 3, "rmse": 4.737165, "mae": 4.07757, "n": 14},
        {"candidate": "baseline", "horizon": 4, "rmse": 3.287627, "mae": 2.57824, "n": 14},
        {"candidate": "baseline", "horizon": 5, "rmse": 5.82515, "mae": 4.846517, "n": 14},
        {"candidate": "baseline", "horizon": 6, "rmse": 5.752503, "mae": 4.563763, "n": 14},
        {"candidate": "forest", "horizon": 1, "rmse": 3.790943, "mae": 3.141232, "n": 14},
        {"candidate": "forest", "horizon": 2, "rmse": 4.202351, "mae": 3.356119, "n": 14},
        {"candidate": "forest", "horizon": 3, "rmse": 5.819091, "mae": 4.977695, "n": 14},
        {"candidate": "forest", "horizon": 4, "rmse": 4.203155, "mae": 3.85745, "n": 14},
        {"candidate": "forest", "horizon": 5, "rmse": 5.767659, "mae": 4.808564, "n": 14},
        {"candidate": "forest", "horizon": 6, "rmse": 4.542379, "mae": 3.821733, "n": 14},
        {"candidate": "ridge", "horizon": 1, "rmse": 7.125251, "mae": 5.572931, "n": 14},
        {"candidate": "ridge", "horizon": 2, "rmse": 5.685061, "mae": 4.591644, "n": 14},
        {"candidate": "ridge", "horizon": 3, "rmse": 4.16, "mae": 3.396397, "n": 14},
        {"candidate": "ridge", "horizon": 4, "rmse": 4.698719, "mae": 3.707941, "n": 14},
        {"candidate": "ridge", "horizon": 5, "rmse": 7.003513, "mae": 6.442518, "n": 14},
        {"candidate": "ridge", "horizon": 6, "rmse": 5.066597, "mae": 3.838817, "n": 14}
      ],
      "direction_by_horizon": [
        {"candidate": "arima_boost", "horizon": 1, "n": 14, "n_hits": 5, "hit_rate": 0.357143, "ci_lower": 0.163447, "ci_upper": 0.612356, "n_asof": 7},
        {"candidate": "arima_boost", "horizon": 2, "n": 14, "n_hits": 8, "hit_rate": 0.571429, "ci_lower": 0.325906, "ci_upper": 0.786192, "n_asof": 7},
        {"candidate": "arima_boost", "horizon": 3, "n": 14, "n_hits": 4, "hit_rate": 0.285714, "ci_lower": 0.117214, "ci_upper": 0.546491, "n_asof": 7},
        {"candidate": "arima_boost", "horizon": 4, "n": 14, "n_hits": 6, "hit_rate": 0.428571, "ci_lower": 0.213808, "ci_upper": 0.674094, "n_asof": 7},
        {"candidate": "arima_boost", "horizon": 5, "n": 14, "n_hits": 7, "hit_rate": 0.5, "ci_lower": 0.267992, "ci_upper": 0.732008, "n_asof": 7},
        {"candidate": "arima_boost", "horizon": 6, "n": 14, "n_hits": 6, "hit_rate": 0.428571, "ci_lower": 0.213808, "ci_upper": 0.674094, "n_asof": 7},
        {"candidate": "baseline", "horizon": 1, "n": 14, "n_hits": 6, "hit_rate": 0.428571, "ci_lower": 0.213808, "ci_upper": 0.674094, "n_asof": 7},
        {"candidate": "baseline", "horizon": 2, "n": 14, "n_hits": 9, "hit_rate": 0.642857, "ci_lower": 0.387644, "ci_upper": 0.836553, "n_asof": 7},
        {"candidate": "baseline", "horizon": 3, "n": 14, "n_hits": 6, "hit_rate": 0.428571, "ci_lower": 0.213808, "ci_upper": 0.674094, "n_asof": 7},
        {"candidate": "baseline", "horizon": 4, "n": 14, "n_hits": 9, "hit_rate": 0.642857, "ci_lower": 0.387644, "ci_upper": 0.836553, "n_asof": 7},
        {"candidate": "baseline", "horizon": 5, "n": 14, "n_hits": 4, "hit_rate": 0.285714, "ci_lower": 0.117214, "ci_upper": 0.546491, "n_asof": 7},
        {"candidate": "baseline", "horizon": 6, "n": 14, "n_hits": 6, "hit_rate": 0.428571, "ci_lower": 0.213808, "ci_upper": 0.674094, "n_asof": 7},
        {"candidate": "forest", "horizon": 1, "n": 14, "n_hits": 6, "hit_rate": 0.428571, "ci_lower": 0.213808, "ci_upper": 0.674094, "n_asof": 7},
        {"candidate": "forest", "horizon": 2, "n": 14, "n_hits": 9, "hit_rate": 0.642857, "ci_lower": 0.387644, "ci_upper": 0.836553, "n_asof": 7},
        {"candidate": "forest", "horizon": 3, "n": 14, "n_hits": 7, "hit_rate": 0.5, "ci_lower": 0.267992, "ci_upper": 0.732008, "n_asof": 7},
        {"candidate": "forest", "horizon": 4, "n": 14, "n_hits": 5, "hit_rate": 0.357143, "ci_lower": 0.163447, "ci_upper": 0.612356, "n_asof": 7},
        {"candidate": "forest", "horizon": 5, "n": 14, "n_hits": 4, "hit_rate": 0.285714, "ci_lower": 0.117214, "ci_upper": 0.546491, "n_asof": 7},
        {"candidate": "forest", "horizon": 6, "n": 14, "n_hits": 6, "hit_rate": 0.428571, "ci_lower": 0.213808, "ci_upper": 0.674094, "n_asof": 7},
        {"candidate": "ridge", "horizon": 1, "n": 14, "n_hits": 4, "hit_rate": 0.285714, "ci_lower": 0.117214, "ci_upper": 0.546491, "n_asof": 7},
        {"candidate": "ridge", "horizon": 2, "n": 14, "n_hits": 7, "hit_rate": 0.5, "ci_lower": 0.267992, "ci_upper": 0.732008, "n_asof": 7},
        {"candidate": "ridge", "horizon": 3, "n": 14, "n_hits": 4, "hit_rate": 0.285714, "ci_lower": 0.117214, "ci_upper": 0.546491, "n_asof": 7},
        {"candidate": "ridge", "horizon": 4, "n": 14, "n_hits": 7, "hit_rate": 0.5, "ci_lower": 0.267992, "ci_upper": 0.732008, "n_asof": 7},
        {"candidate": "ridge", "horizon": 5, "n": 14, "n_hits": 3, "hit_rate": 0.214286, "ci_lower": 0.075714, "ci_upper": 0.475892, "n_asof": 7},
        {"candidate": "ridge", "horizon": 6, "n": 14, "n_hits": 8, "hit_rate": 0.571429, "ci_lower": 0.325906, "ci_upper": 0.786192, "n_asof": 7}
      ],
      "selection": {
        "pareto": [
          {"wflow_id": "arima_boost", "pareto_rank": 0, "rmse": 4.024036, "hit_rate": 0.428571},
          {"wflow_id": "baseline", "pareto_rank": 0, "rmse": 4.615107, "hit_rate": 0.47619},
          {"wflow_id": "forest", "pareto_rank": 1, "rmse": 4.653637, "hit_rate": 0.440476},
          {"wflow_id": "ridge", "pareto_rank": 2, "rmse": 5.359427, "hit_rate": 0.392857}
        ],
        "desirability": [
          {"rank": 1, "wflow_id": "arima_boost", "desirability": 0.0, "d_rmse": 0.726359, "d_hit_rate": 0.0},
          {"rank": 2, "wflow_id": "baseline", "desirability": 0.0, "d_rmse": 0.607074, "d_hit_rate": 0.0},
          {"rank": 3, "wflow_id": "forest", "desirability": 0.0, "d_rmse": 0.599298, "d_hit_rate": 0.0},
          {"rank": 4, "wflow_id": "ridge", "desirability": 0.0, "d_rmse": 0.456861, "d_hit_rate": 0.0}
        ],
        "chosen": "arima_boost",
        "beats_baseline": {"arima_boost": false, "baseline": null, "forest": false, "ridge": false},
        "targets": {
          "rmse": {"goal": "minimize", "low": 2.668124, "high": 7.623211},
          "hit_rate": {"goal": "maximize", "low": 0.5, "high": 0.75}
        },
        "pooled_direction": [
          {"candidate": "arima_boost", "n": 84, "n_hits": 36, "hit_rate": 0.428571, "ci_lower": 0.32816},
          {"candidate": "baseline", "n": 84, "n_hits": 40, "hit_rate": 0.47619, "ci_lower": 0.372784},
          {"candidate": "forest", "n": 84, "n_hits": 37, "hit_rate": 0.440476, "ci_lower": 0.33923},
          {"candidate": "ridge", "n": 84, "n_hits": 33, "hit_rate": 0.392857, "ci_lower": 0.295303}
        ]
      },
      "signal_by_horizon": [
        {"slice": "tuning", "horizon": 1, "ic": -0.217458, "p_value": 0.114208, "hit_rate": 0.37037, "ci_lower": 0.254234, "ci_upper": 0.503725, "n": 54, "p_holm": 0.68525},
        {"slice": "tuning", "horizon": 2, "ic": -0.146636, "p_value": 0.290023, "hit_rate": 0.425926, "ci_lower": 0.303318, "ci_upper": 0.558373, "n": 54, "p_holm": 1.0},
        {"slice": "tuning", "horizon": 3, "ic": -0.030608, "p_value": 0.826097, "hit_rate": 0.462963, "ci_lower": 0.336899, "ci_upper": 0.593946, "n": 54, "p_holm": 1.0},
        {"slice": "tuning", "horizon": 4, "ic": 0.014599, "p_value": 0.916555, "hit_rate": 0.462963, "ci_lower": 0.336899, "ci_upper": 0.593946, "n": 54, "p_holm": 1.0},
        {"slice": "tuning", "horizon": 5, "ic": -0.015056, "p_value": 0.91395, "hit_rate": 0.518519, "ci_lower": 0.388517, "ci_upper": 0.64606, "n": 54, "p_holm": 1.0},
        {"slice": "tuning", "horizon": 6, "ic": -0.101887, "p_value": 0.463495, "hit_rate": 0.518519, "ci_lower": 0.388517, "ci_upper": 0.64606, "n": 54, "p_holm": 1.0},
        {"slice": "holdout", "horizon": 1, "ic": -0.155831, "p_value": 0.536931, "hit_rate": 0.5, "ci_lower": 0.29031, "ci_upper": 0.70969, "n": 18, "p_holm": 0.730256},
        {"slice": "holdout", "horizon": 2, "ic": -0.270588, "p_value": 0.310761, "hit_rate": 0.4375, "ci_lower": 0.230987, "ci_upper": 0.668214, "n": 16, "p_holm": 0.730256},
        {"slice": "holdout", "horizon": 3, "ic": -0.415385, "p_value": 0.139666, "hit_rate": 0.357143, "ci_lower": 0.163447, "ci_upper": 0.612356, "n": 14, "p_holm": 0.69833},
        {"slice": "holdout", "horizon": 4, "ic": -0.412587, "p_value": 0.182564, "hit_rate": 0.5, "ci_lower": 0.253782, "ci_upper": 0.746218, "n": 12, "p_holm": 0.730256},
        {"slice": "holdout", "horizon": 5, "ic": -0.745455, "p_value": 0.01333, "hit_rate": 0.3, "ci_lower": 0.107791, "ci_upper": 0.603222, "n": 10, "p_holm": 0.079981},
        {"slice": "holdout", "horizon": 6, "ic": -0.52381, "p_value": 0.182721, "hit_rate": 0.25, "ci_lower": 0.071479, "ci_upper": 0.590725, "n": 8, "p_holm": 0.730256}
      ],
      "entry_horizon": null,
      "entry_rule": "highest tuning-slice signal IC whose hit-rate Wilson interval excludes 0.5",
      "signal_detected": false,
      "n_trials": 6,
      "trade": {"status": "no_entry_horizon", "message": "No horizon passes the pre-registered rule on the tuning slice (highest IC whose hit-rate interval excludes 0.5), so no trades are simulated."},
      "validation": {},
      "divergence_summary": []
    }
  },
  "comparison": {"available": true, "signal_survives_null": true, "planted_detected": true, "null_detected": false, "planted_holdout_pnl": 6.862911, "null_holdout_pnl": null, "verdict": "The planted signal is detected and the null variant shows no Holm-significant horizon."},
  "assumptions": [
    "Driver values for future months are their first release (realised monthly mean plus 2% first-release noise), treated as forecasts issued at the as-of month: near-perfect driver foresight, not strictly point-in-time for the drivers. Fits and outcomes are strictly point-in-time.",
    "Actuals are published one month after month end, with revisions from create_vintage_data (2% first-release noise).",
    "Models, signal horizon and trade defaults use the first 75% of as-of dates only; targets of the last tuning as-of dates settle up to 6 months after the cutoff.",
    "Selection bounds for desirability: RMSE 0.35 to 1.0 settlement std, hit rate 0.5 to 0.75.",
    "Trade parameters (entry threshold, cost, exit fraction, stop, slippage) are assumptions, not market facts.",
    "Generated data is synthetic: a planted signal exists by construction, and a recovered signal says nothing about real-market edge."
  ]
} as unknown as AsofResult;

export const RECORDED_ASOF_FIGURES = {
  "null_equity_curve": {
    "kind": "equity_curve",
    "variant": "null",
    "figure": {
      "data": [],
      "layout": {
        "margin": {"l": 50, "r": 20, "t": 50, "b": 40},
        "legend": {"orientation": "h", "y": -0.2},
        "title": {"text": "Cumulative net PnL"},
        "xaxis": {
          "title": {"text": "Exit date"}
        },
        "yaxis": {
          "title": {"text": "Net PnL"}
        }
      }
    }
  },
  "null_drawdown": {
    "kind": "drawdown",
    "variant": "null",
    "figure": {
      "data": [],
      "layout": {
        "margin": {"l": 50, "r": 20, "t": 50, "b": 40},
        "legend": {"orientation": "h", "y": -0.2},
        "title": {"text": "Drawdown"},
        "xaxis": {
          "title": {"text": "Exit date"}
        },
        "yaxis": {
          "title": {"text": "Drawdown"}
        }
      }
    }
  },
  "planted_equity_curve": {
    "kind": "equity_curve",
    "variant": "planted",
    "figure": {
      "data": [
        {
          "line": {"shape": "hv"},
          "mode": "lines",
          "name": "tuning",
          "x": ["2021-09-01", "2021-10-01", "2021-12-01", "2022-04-01", "2022-04-01", "2022-06-01", "2022-06-01", "2022-07-01", "2022-11-01", "2022-11-01", "2022-11-01", "2023-03-01", "2023-04-01", "2023-06-01", "2023-09-01", "2023-11-01", "2023-12-01"],
          "y": [9.577273, 17.279145, 23.712159, 26.955093, 34.482169, 38.668775, 48.378522, 55.559276, 59.551446, 69.792217, 74.825546, 82.24515, 88.889903, 97.1495, 103.789226, 111.963967, 118.93933],
          "type": "scatter"
        },
        {
          "line": {"shape": "hv"},
          "mode": "lines",
          "name": "holdout",
          "x": ["2024-03-01"],
          "y": [6.862911],
          "type": "scatter"
        }
      ],
      "layout": {
        "margin": {"l": 50, "r": 20, "t": 50, "b": 40},
        "legend": {"orientation": "h", "y": -0.2},
        "title": {"text": "Cumulative net PnL"},
        "xaxis": {
          "title": {"text": "Exit date"}
        },
        "yaxis": {
          "title": {"text": "Net PnL"}
        }
      }
    }
  }
} as unknown as Record<
  'null_equity_curve' | 'null_drawdown' | 'planted_equity_curve',
  SignalsFigure
>;

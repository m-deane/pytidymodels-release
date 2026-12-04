Model Cards, Monitoring Data and the Overlap Plot
=================================================

Four hand-over helpers in one script. ``create_model_card`` writes a Markdown
card for a fitted workflow, ``validate_model_exists`` checks a saved model
directory, and ``create_monitoring_dashboard_data`` bundles drift, prediction
and accuracy checks for one batch into a dict. ``py_causal.overlap_plot``
returns the propensity-score histogram used to check overlap before a
treatment effect is reported. Nothing here needs an MLflow server: the
tracking store is a SQLite file and an ``mlruns`` folder in the working
directory.

.. code-block:: python

   import logging
   import os
   import warnings

   os.environ["MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR"] = "false"
   warnings.filterwarnings("ignore")

   import mlflow
   import numpy as np
   import pandas as pd
   from mlflow.tracking import MlflowClient

   from py_causal import aipw_ate, overlap_plot
   from py_mlflow import (
       create_model_card,
       create_monitoring_dashboard_data,
       load_model,
       save_model,
       validate_model_exists,
   )
   from py_parsnip import linear_reg
   from py_workflows import workflow

   for name in ("mlflow", "alembic"):
       logging.getLogger(name).setLevel(logging.ERROR)


   def make_demand(seed, n, price_low, price_high):
       rng = np.random.default_rng(seed)
       price = rng.uniform(price_low, price_high, n)
       promo = rng.binomial(1, 0.3, n)
       temp = rng.normal(15, 5, n)
       demand = 200 - 12 * price + 25 * promo + 1.5 * temp + rng.normal(0, 6, n)
       return pd.DataFrame({"price": price, "promo": promo, "temp": temp, "demand": demand})


   features = ["price", "promo", "temp"]
   train = make_demand(104, 300, 8, 12)
   fit = (
       workflow()
       .add_formula("demand ~ price + promo + temp")
       .add_model(linear_reg(penalty=0.01, mixture=0.0))
       .fit(train)
   )

   # Log the fitted workflow to a tracking store in the working directory
   mlflow.set_tracking_uri("sqlite:///mlflow.db")
   mlflow.set_experiment("demand")
   with mlflow.start_run() as run:
       save_model(fit, "model")
       mlflow.log_artifacts("model", artifact_path="model")
       run_id = run.info.run_id

   # validate_model_exists takes a directory, not an MLflow URI
   print("model dir:", validate_model_exists("model"))
   print("missing dir:", validate_model_exists("no_such_model"))
   print("runs:/ URI:", validate_model_exists(f"runs:/{run_id}/model"))

   # Model card for the logged workflow, written to disk and attached to the run
   card = create_model_card(
       load_model(f"runs:/{run_id}/model"),
       metrics={"rmse": 6.2},
       data_info={"dataset_name": "daily_demand", "n_samples": len(train)},
       output_path="MODEL_CARD.md",
   )
   client = MlflowClient()
   client.log_artifact(run_id, "MODEL_CARD.md")
   print(sorted(a.path for a in client.list_artifacts(run_id)))
   print([line for line in card.splitlines() if line.startswith("## ")])

   # Monitoring data for one production batch with higher prices
   batch = make_demand(105, 120, 10, 14)
   dash = create_monitoring_dashboard_data(
       "DemandModel", train[features], batch[features], fit.predict(batch), batch[["demand"]]
   )
   print(list(dash))
   print(sorted(dash["drift_status"]["drifted_features"]))
   print({k: round(v, 4) for k, v in dash["performance"].items()})
   print([a["message"] for a in dash["alerts"]])


   # Propensity overlap: good and poor
   def make_causal(strength, n=2000):
       rng = np.random.default_rng(104)
       x1, x2 = rng.normal(size=n), rng.normal(size=n)
       treated = rng.binomial(1, 1 / (1 + np.exp(-strength * (x1 + 0.5 * x2))))
       y = 1 + 2.0 * treated + 1.5 * x1 + x2 + rng.normal(size=n)
       return pd.DataFrame({"x1": x1, "x2": x2, "treated": treated, "y": y})


   for label, strength in (("good", 0.5), ("poor", 4.0)):
       data = make_causal(strength)
       fig = overlap_plot(data, treatment="treated", covariates=["x1", "x2"])
       scores = np.concatenate([np.asarray(t.x) for t in fig.data])
       est = aipw_ate(data, "y", "treated", ["x1", "x2"])
       print(
           label,
           type(fig).__name__,
           [t.name for t in fig.data],
           "| outside 0.01-0.99:", round(float(np.mean((scores < 0.01) | (scores > 0.99))), 4),
           "| ate", round(est.ate, 4),
           "| trimmed", est.n_trimmed,
       )

Output:

.. code-block:: text

   model dir: True
   missing dir: False
   runs:/ URI: False
   ['MODEL_CARD.md', 'model']
   ['## Model Details', '## Intended Use', '## Training Data', '## Performance Metrics', '## Model Parameters', '## Ethical Considerations', '## Limitations', '## Trade-offs', '## Usage Example', '## Contact']
   ['model_info', 'drift_status', 'performance', 'prediction_stats', 'alerts']
   ['price', 'temp']
   {'rmse': 5.9211, 'mae': 4.8178, 'r_squared': 0.8922}
   ['Data drift detected in 2 features']
   good Figure ['Control', 'Treated'] | outside 0.01-0.99: 0.0 | ate 1.9351 | trimmed 0
   poor Figure ['Control', 'Treated'] | outside 0.01-0.99: 0.335 | ate 1.8611 | trimmed 665

See textbook Chapter 104 for the full treatment.

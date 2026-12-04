"""
py-earth engine for MARS (Multivariate Adaptive Regression Splines)

Maps mars to py-earth's Earth model:
- num_terms → max_terms
- prod_degree → max_degree
- prune_method → controls pruning behavior:
    'backward' (default): standard backward pruning via GCV
    'none': disable pruning entirely (keep all forward-pass terms)
    'forward': disable pruning but widen the forward-pass search
        by setting fast_K = max_terms (exhaustive basis search).
        Despite the name, this is NOT a pruning method — it means
        "forward pass only, with a wider search heuristic".
"""

from typing import Dict, Any, Literal, Optional
import pandas as pd
import numpy as np

from py_parsnip.engine_registry import Engine, register_engine
from py_parsnip.model_spec import ModelSpec, ModelFit
from py_hardhat import MoldedData
from py_parsnip.utils.outcome_labels import as_indexed_series, label_token


@register_engine("mars", "pyearth")
class PyEarthMarsEngine(Engine):
    """
    py-earth engine for MARS regression.

    Parameter mapping:
    - num_terms → max_terms (maximum number of terms)
    - prod_degree → max_degree (maximum interaction degree)
    - prune_method → controls enable_pruning and fast_K
    """

    param_map = {
        "num_terms": "max_terms",
        "prod_degree": "max_degree",
    }

    def fit(
        self,
        spec: ModelSpec,
        molded: MoldedData,
        original_training_data: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """
        Fit MARS model using py-earth.

        Args:
            spec: ModelSpec with model configuration
            molded: MoldedData with outcomes and predictors
            original_training_data: Original training data (optional)

        Returns:
            Dict containing fitted model and metadata
        """
        try:
            from pyearth import Earth
        except ImportError:
            import sys

            if sys.platform == "win32":
                raise ImportError(
                    "pyearth is not available on Windows without a C/Fortran compiler. "
                    "Install via conda: conda install -c conda-forge pyearth"
                ) from None
            raise

        # Extract predictors and outcomes
        X = molded.predictors
        y = molded.outcomes

        classification = spec.mode == "classification"
        class_labels = None
        if classification:
            y = as_indexed_series(y, getattr(X, "index", None))
            class_labels = list(pd.unique(y))
            if len(class_labels) < 2:
                raise ValueError("mars classification needs at least two outcome classes.")
        elif isinstance(y, pd.DataFrame) and y.shape[1] == 1:
            y = y.iloc[:, 0]

        # Build Earth kwargs from spec args (cast to int for defense-in-depth)
        args = spec.args
        earth_kwargs = {}

        # Map num_terms to max_terms
        if "num_terms" in args:
            earth_kwargs["max_terms"] = int(args["num_terms"])

        # Map prod_degree to max_degree
        if "prod_degree" in args:
            earth_kwargs["max_degree"] = int(args["prod_degree"])

        # Handle prune_method — controls whether py-earth prunes after the
        # forward pass.  "forward" is a misnomer (inherited from R's earth
        # package): it means "forward pass only, no pruning" with a wider
        # search heuristic (fast_K = max_terms).  It does NOT perform
        # forward-based pruning.
        prune_method = args.get("prune_method", "backward")
        if prune_method == "none":
            # Keep all terms from the forward pass — no pruning at all.
            earth_kwargs["enable_pruning"] = False
        elif prune_method == "forward":
            # "forward" = forward pass only (no pruning) with exhaustive
            # basis search (fast_K = max_terms).  fast_K controls how many
            # parent terms are considered at each step of the forward pass;
            # setting it equal to max_terms removes the breadth heuristic
            # so every candidate is evaluated.
            earth_kwargs["enable_pruning"] = False
            earth_kwargs["fast_K"] = earth_kwargs.get("max_terms", 100)
        # Default "backward" uses py-earth's standard GCV-based backward
        # pruning (Earth default behavior — no kwargs needed).

        # Create and fit model. Classification is one Earth per class (one-vs-rest).
        if classification:
            class_models = {}
            score_rows = []
            y_values = np.asarray(y).ravel()
            for label in class_labels:  # type: ignore[union-attr]
                indicator = (y_values == label).astype(float)
                member = Earth(**earth_kwargs)
                member.fit(X, indicator)
                class_models[label] = member
                score_rows.append(np.asarray(member.predict(X)).ravel())
            scores = np.column_stack(score_rows)
            fitted = [class_labels[i] for i in np.argmax(scores, axis=1)]  # type: ignore[index]
            residuals = None
            model = class_models[class_labels[0]]  # type: ignore[index]
        else:
            class_models = None
            model = Earth(**earth_kwargs)
            model.fit(X, y)
            fitted = model.predict(X)
            residuals = (y.values if isinstance(y, pd.Series) else y) - fitted

        # Check if there's a date column in outcomes
        date_col = None
        if hasattr(molded, "outcomes_original"):
            # Check if original outcomes DataFrame has date column
            orig = molded.outcomes_original
            if isinstance(orig, pd.DataFrame):
                for col in orig.columns:
                    if pd.api.types.is_datetime64_any_dtype(orig[col]):
                        date_col = col
                        break

        # Return fitted model and metadata
        return {
            "model": model,
            "class_models": class_models,
            "classes": class_labels,
            "n_features": X.shape[1],
            "n_obs": X.shape[0],
            "n_terms": len(model.basis_),
            "gcv": model.gcv_ if hasattr(model, "gcv_") else np.nan,
            "rsq": model.rsq_ if hasattr(model, "rsq_") else np.nan,
            "X_train": X,
            "y_train": y,
            "fitted": fitted,
            "residuals": residuals,
            "date_col": date_col,
            "original_training_data": original_training_data,
        }

    def predict(
        self,
        fit: ModelFit,
        molded: MoldedData,
        type: Literal["numeric", "class", "prob", "conf_int"],
    ) -> pd.DataFrame:
        """
        Make predictions using fitted MARS model.

        Args:
            fit: ModelFit with fitted model
            molded: MoldedData with predictors
            type: Prediction type ("numeric" for regression)

        Returns:
            DataFrame with predictions
        """
        model = fit.fit_data["model"]
        X = molded.predictors

        if fit.spec.mode == "classification":
            classes = fit.fit_data.get("classes") or []
            class_models = fit.fit_data.get("class_models") or {}
            scores = np.column_stack(
                [
                    np.clip(np.asarray(class_models[label].predict(X)).ravel(), 0.0, None)
                    for label in classes
                ]
            )
            totals = scores.sum(axis=1, keepdims=True)
            totals[totals == 0] = 1.0
            probs = scores / totals
            index = X.index if isinstance(X, pd.DataFrame) else None
            if type == "prob":
                columns = [".pred_{}".format(label_token(label)) for label in classes]
                return pd.DataFrame(probs, columns=columns, index=index)
            if type == "class":
                labels = [classes[i] for i in np.argmax(probs, axis=1)]
                return pd.DataFrame({".pred_class": labels}, index=index)
            raise ValueError(
                "mars in classification mode supports type='class' or 'prob', got {!r}".format(type)
            )

        if type != "numeric":
            raise ValueError(f"mars only supports type='numeric', got '{type}'")

        # Make predictions
        predictions = model.predict(X)

        # Return as DataFrame with standard column name
        return pd.DataFrame({".pred": predictions})

    def extract_outputs(self, fit: ModelFit) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Extract comprehensive three-DataFrame output.

        Returns:
            Tuple of (outputs, basis_functions, stats)

            - Outputs: Observation-level results with actuals, fitted, residuals
            - Basis_functions: MARS basis functions with coefficients
            - Stats: Comprehensive metrics by split + model statistics
        """
        model = fit.fit_data["model"]

        # ====================
        # 1. OUTPUTS DataFrame
        # ====================
        outputs_list = []

        # Training data
        y_train = fit.fit_data.get("y_train")
        fitted = fit.fit_data.get("fitted")
        residuals = fit.fit_data.get("residuals")

        if y_train is not None and fitted is not None:
            y_train_array = y_train.values if isinstance(y_train, pd.Series) else y_train
            # Create forecast: actuals where they exist, fitted where they don't
            forecast_train = pd.Series(y_train_array).combine_first(pd.Series(fitted)).values

            train_df = pd.DataFrame(
                {
                    "actuals": y_train_array,
                    "fitted": fitted,
                    "forecast": forecast_train,
                    "residuals": residuals if residuals is not None else y_train_array - fitted,
                    "split": "train",
                }
            )

            # Add model metadata
            train_df["model"] = fit.model_name if fit.model_name else fit.spec.model_type
            train_df["model_group_name"] = fit.model_group_name if fit.model_group_name else ""
            train_df["group"] = "global"

            outputs_list.append(train_df)

        # Test data (if evaluated)
        if "test_predictions" in fit.evaluation_data:
            test_data = fit.evaluation_data["test_data"]
            test_preds = fit.evaluation_data["test_predictions"]
            outcome_col = fit.evaluation_data["outcome_col"]

            test_actuals = test_data[outcome_col].values
            test_predictions = test_preds[".pred"].values
            test_residuals = test_actuals - test_predictions

            # Create forecast: actuals where they exist, fitted where they don't
            forecast_test = (
                pd.Series(test_actuals).combine_first(pd.Series(test_predictions)).values
            )

            test_df = pd.DataFrame(
                {
                    "actuals": test_actuals,
                    "fitted": test_predictions,
                    "forecast": forecast_test,
                    "residuals": test_residuals,
                    "split": "test",
                }
            )

            # Add model metadata
            test_df["model"] = fit.model_name if fit.model_name else fit.spec.model_type
            test_df["model_group_name"] = fit.model_group_name if fit.model_group_name else ""
            test_df["group"] = "global"

            outputs_list.append(test_df)

        outputs = pd.concat(outputs_list, ignore_index=True) if outputs_list else pd.DataFrame()

        # ============================
        # 2. BASIS FUNCTIONS DataFrame
        # ============================
        # Extract basis function information
        basis_list = []

        # Get basis functions
        if hasattr(model, "basis_"):
            for i, basis in enumerate(model.basis_):
                # Get coefficient if available
                coef = (
                    model.coef_[i] if hasattr(model, "coef_") and i < len(model.coef_) else np.nan
                )

                # Get basis function description
                basis_desc = str(basis) if basis is not None else f"basis_{i}"

                basis_list.append(
                    {
                        # P-1: the coefficients-frame contract requires a `variable`
                        # column (engine_registry validator + workflowsets/dashboard
                        # consumers key on it). Expose the basis description AS
                        # `variable` and keep the index under `basis_id`.
                        "variable": basis_desc,
                        "basis_id": i,
                        "coefficient": coef,
                    }
                )

        # If no basis functions, use simple coefficients
        if not basis_list and hasattr(model, "coef_"):
            feature_names = list(fit.blueprint.column_order)
            for i, coef in enumerate(model.coef_):
                basis_list.append(
                    {
                        "variable": feature_names[i] if i < len(feature_names) else f"feature_{i}",
                        "basis_id": i,
                        "coefficient": coef,
                    }
                )

        basis_functions = (
            pd.DataFrame(basis_list)
            if basis_list
            else pd.DataFrame(columns=["variable", "basis_id", "coefficient"])
        )

        # Add model metadata
        if not basis_functions.empty:
            basis_functions["model"] = fit.model_name if fit.model_name else fit.spec.model_type
            basis_functions["model_group_name"] = (
                fit.model_group_name if fit.model_group_name else ""
            )
            basis_functions["group"] = "global"

        # ====================
        # 3. STATS DataFrame
        # ====================
        stats_rows = []

        n_obs = fit.fit_data.get("n_obs", 0)
        n_features = fit.fit_data.get("n_features", 0)
        n_terms = fit.fit_data.get("n_terms", 0)

        # Training metrics
        if y_train is not None and fitted is not None:
            train_metrics = self._calculate_metrics(
                y_train.values if isinstance(y_train, pd.Series) else y_train, fitted
            )

            # Add adjusted R-squared
            r_sq = train_metrics["r_squared"]
            if not np.isnan(r_sq) and n_obs > n_terms:
                adj_r_sq = 1 - (1 - r_sq) * (n_obs - 1) / (n_obs - n_terms - 1)
                train_metrics["adj_r_squared"] = adj_r_sq
            else:
                train_metrics["adj_r_squared"] = np.nan

            for metric_name, value in train_metrics.items():
                stats_rows.append(
                    {
                        "metric": metric_name,
                        "value": value,
                        "split": "train",
                    }
                )

        # Test metrics (if evaluated)
        if "test_predictions" in fit.evaluation_data:
            # Re-extract from evaluation_data to avoid variable scope issues
            test_data_stats = fit.evaluation_data["test_data"]
            test_preds_stats = fit.evaluation_data["test_predictions"]
            outcome_col_stats = fit.evaluation_data["outcome_col"]

            test_actuals = test_data_stats[outcome_col_stats].values
            test_forecast = test_preds_stats[".pred"].values

            test_metrics = self._calculate_metrics(test_actuals, test_forecast)

            for metric_name, value in test_metrics.items():
                stats_rows.append(
                    {
                        "metric": metric_name,
                        "value": value,
                        "split": "test",
                    }
                )

        # MARS-specific statistics
        gcv = fit.fit_data.get("gcv", np.nan)
        rsq = fit.fit_data.get("rsq", np.nan)

        stats_rows.extend(
            [
                {"metric": "gcv", "value": gcv, "split": "train"},
                {"metric": "mars_rsq", "value": rsq, "split": "train"},
                {"metric": "n_terms", "value": n_terms, "split": ""},
                {
                    "metric": "formula",
                    "value": fit.blueprint.formula if hasattr(fit.blueprint, "formula") else "",
                    "split": "",
                },
                {"metric": "model_type", "value": fit.spec.model_type, "split": ""},
                {"metric": "n_obs_train", "value": n_obs, "split": "train"},
                {"metric": "n_features", "value": n_features, "split": ""},
            ]
        )

        stats = pd.DataFrame(stats_rows)

        # Add model metadata
        stats["model"] = fit.model_name if fit.model_name else fit.spec.model_type
        stats["model_group_name"] = fit.model_group_name if fit.model_group_name else ""
        stats["group"] = "global"

        return outputs, basis_functions, stats

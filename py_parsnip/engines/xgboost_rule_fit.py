"""xrf-style RuleFit engine: XGBoost rule generator + lasso on rules and linear terms.

Mirrors the structure of ``xrf::xrf`` used by tidymodels' ``rule_fit(engine = "xrf")``:

1. fit an XGBoost ensemble (``trees``, ``tree_depth``, ``learn_rate``, ``min_n``,
   ``loss_reduction``, ``sample_size``, ``mtry``);
2. turn every non-root node path of every tree into a 0/1 rule feature (duplicates dropped);
3. fit an L1-penalised model (glmnet scaling, columns standardised, intercept unpenalised) on
   the original predictors plus the rule features.

``stop_iter`` (XGBoost early stopping) is not supported because it needs a validation set this
engine would have to invent. Multiclass outcomes are not supported (binary only).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from py_hardhat import MoldedData
from py_parsnip.engine_registry import register_engine
from py_parsnip.engines.imodels_rule_fit import ImodelsRuleFitEngine
from py_parsnip.model_spec import ModelFit, ModelSpec
from py_parsnip.utils.outcome_labels import collapse_outcome

_Cond = Tuple[int, str, float]  # (feature index, op, float32-exact threshold)


def _fmt(x: float) -> str:
    return repr(float(x))


def _booster_paths(booster: Any) -> List[List[_Cond]]:
    """Condition paths of every non-root node of every tree, read from the booster JSON.

    Thresholds keep full float32 precision (the text dump rounds to 8 digits and can move a
    training row across a split). A path is a list of ``(feature_index, op, threshold)`` in
    root-to-node order; the left branch (``x < threshold``) is emitted before the right
    (``x >= threshold``). Feature indices are the column positions of the array the booster
    was fit on.
    """
    import json

    model = json.loads(bytes(booster.get_booster().save_raw("json")))
    gb = model["learner"]["gradient_booster"]
    if "gbtree" in gb:  # dart wraps the tree booster one level deeper
        gb = gb["gbtree"]
    out: List[List[_Cond]] = []
    for t in gb["model"]["trees"]:
        left, right = t["left_children"], t["right_children"]
        stack: List[Tuple[int, List[_Cond]]] = [(0, [])]
        while stack:
            i, conds = stack.pop()
            if left[i] == -1:  # leaf
                if conds:
                    out.append(conds)
                continue
            if conds:
                out.append(conds)
            f = int(t["split_indices"][i])
            thr = float(np.float32(t["split_conditions"][i]))
            stack.append((int(right[i]), conds + [(f, ">=", thr)]))
            stack.append((int(left[i]), conds + [(f, "<", thr)]))
    return out


_GRID_POINTS = 50
_GRID_RANGE = 1e-3


def _sklearn_l1_logit(C: float):
    """LogisticRegression with a pure L1 penalty across scikit-learn's 1.8 API change."""
    import sklearn
    from sklearn.linear_model import LogisticRegression

    major, minor = (int(v) for v in sklearn.__version__.split(".")[:2])
    common = dict(C=C, solver="saga", max_iter=20000, tol=1e-6)
    if (major, minor) >= (1, 8):
        return LogisticRegression(l1_ratio=1.0, **common)
    return LogisticRegression(penalty="l1", **common)


class XrfModel:
    """Fitted xrf-style model (rule generator + lasso). Pure NumPy after fitting."""

    def __init__(
        self,
        task: str,
        trees: int = 15,
        tree_depth: int = 6,
        learn_rate: float = 0.3,
        min_n: float = 1,
        loss_reduction: float = 0.0,
        sample_size: float = 1.0,
        mtry: Optional[int] = None,
        penalty: Optional[float] = None,
        random_state: int = 42,
    ):
        self.task = task
        self.trees = int(trees)
        self.tree_depth = int(tree_depth)
        self.learn_rate = float(learn_rate)
        self.min_n = min_n
        self.loss_reduction = float(loss_reduction)
        self.sample_size = float(sample_size)
        self.mtry = mtry
        self.penalty = penalty
        self.random_state = random_state

    # ---------------------------------------------------------------- fitting
    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "XrfModel":
        import xgboost as xgb

        self.feature_names_ = [str(c) for c in X.columns]
        Xn = X.to_numpy(dtype=float)
        n, p = Xn.shape
        if self.task == "classification":
            self.classes_ = np.unique(y)
            if len(self.classes_) != 2:
                raise ValueError("rule_fit engine='xrf' supports binary classification only")
            y_num = (np.asarray(y) == self.classes_[1]).astype(float)
        else:
            y_num = np.asarray(y, dtype=float)

        params = dict(
            n_estimators=self.trees,
            max_depth=self.tree_depth,
            learning_rate=self.learn_rate,
            min_child_weight=self.min_n,
            gamma=self.loss_reduction,
            subsample=self.sample_size,
            colsample_bynode=1.0 if not self.mtry else min(1.0, float(self.mtry) / p),
            random_state=self.random_state,
            n_jobs=1,
        )
        booster_model = (
            xgb.XGBRegressor(**params) if self.task == "regression" else xgb.XGBClassifier(**params)
        )
        # numpy input keeps xgboost feature names as f0..fN, so unusual column names are safe
        booster_model.fit(Xn.astype(np.float32), y_num)

        self.rules_: List[Tuple[_Cond, ...]] = []
        seen = set()
        for conds in _booster_paths(booster_model):
            rule = tuple(conds)
            key = frozenset(rule)
            if key not in seen:
                seen.add(key)
                self.rules_.append(rule)
        R = self._rule_matrix(Xn, self.rules_)
        support = R.mean(axis=0) if R.shape[1] else np.array([])
        keep = [i for i, s in enumerate(support) if 0.0 < s < 1.0]
        self.rules_ = [self.rules_[i] for i in keep]
        R = R[:, keep]
        self.support_ = support[keep] if len(keep) else np.array([])

        D = np.hstack([Xn, R])
        self._mu = D.mean(axis=0)
        sd = D.std(axis=0)
        self._sd = np.where(sd > 0, sd, 1.0)
        self._Z = (D - self._mu) / self._sd
        self._y = y_num
        self._ybar = float(y_num.mean())
        self._term_std = D.std(axis=0)

        if self.penalty is None:
            self.penalty_ = self._cv_penalty()
        else:
            self.penalty_ = float(self.penalty)
        self.coef_std_, self.intercept_std_ = self._solve(self.penalty_)
        self._set_original_scale()
        self._path_cache: Optional[pd.DataFrame] = None
        return self

    @staticmethod
    def _rule_matrix(Xn: np.ndarray, rules: Sequence[Tuple[_Cond, ...]]) -> np.ndarray:
        X32 = Xn.astype(np.float32)
        R = np.ones((Xn.shape[0], len(rules)))
        for j, rule in enumerate(rules):
            mask = np.ones(Xn.shape[0], dtype=bool)
            for f, op, thr in rule:
                t = np.float32(thr)
                mask &= (X32[:, f] < t) if op == "<" else (X32[:, f] >= t)
            R[:, j] = mask
        return R

    # ----------------------------------------------------------------- lasso
    def _lambda_max(self) -> float:
        n = self._Z.shape[0]
        return float(np.max(np.abs(self._Z.T @ (self._y - self._ybar))) / n)

    def _grid(self) -> np.ndarray:
        lmax = self._lambda_max()
        if lmax <= 0:
            return np.array([1.0])
        return lmax * np.logspace(0, np.log10(_GRID_RANGE), _GRID_POINTS)

    def _solve(self, penalty: float) -> Tuple[np.ndarray, float]:
        n = self._Z.shape[0]
        if self.task == "regression":
            from sklearn.linear_model import Lasso

            m = Lasso(alpha=penalty, tol=1e-10, max_iter=100000).fit(self._Z, self._y - self._ybar)
            return m.coef_.copy(), float(m.intercept_) + self._ybar
        m = _sklearn_l1_logit(C=1.0 / (n * max(penalty, 1e-12))).fit(self._Z, self._y)
        return m.coef_[0].copy(), float(m.intercept_[0])

    def _cv_penalty(self) -> float:
        n = self._Z.shape[0]
        if self.task == "regression":
            from sklearn.linear_model import LassoCV

            cv = LassoCV(cv=5, alphas=self._grid(), random_state=self.random_state, max_iter=50000)
            return float(cv.fit(self._Z, self._y - self._ybar).alpha_)
        from sklearn.metrics import log_loss
        from sklearn.model_selection import StratifiedKFold

        grid = self._grid()[::3]
        losses = np.zeros(len(grid))
        skf = StratifiedKFold(5, shuffle=True, random_state=self.random_state)
        for tr, te in skf.split(self._Z, self._y):
            for k, lam in enumerate(grid):
                m = _sklearn_l1_logit(C=1.0 / (len(tr) * lam)).fit(self._Z[tr], self._y[tr])
                prob = m.predict_proba(self._Z[te])[:, 1]
                losses[k] += log_loss(self._y[te], np.clip(prob, 1e-12, 1 - 1e-12), labels=[0, 1])
        return float(grid[int(np.argmin(losses))])

    def _set_original_scale(self) -> None:
        self.coef = self.coef_std_ / self._sd
        self.intercept = float(self.intercept_std_ - np.sum(self.coef * self._mu))
        p = len(self.feature_names_)
        self.n_features_ = p

    # ------------------------------------------------------------ prediction
    def _design(self, X: pd.DataFrame) -> np.ndarray:
        Xn = X.to_numpy(dtype=float)
        return np.hstack([Xn, self._rule_matrix(Xn, self.rules_)])

    def _linear(self, D: np.ndarray, coef: np.ndarray, intercept: float) -> np.ndarray:
        return np.asarray(D @ coef + intercept)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        eta = self._linear(self._design(X), self.coef, self.intercept)
        if self.task == "regression":
            return eta
        return np.where(eta > 0, self.classes_[1], self.classes_[0])

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.task != "classification":
            raise ValueError("predict_proba is only available for classification")
        eta = self._linear(self._design(X), self.coef, self.intercept)
        p1 = 1.0 / (1.0 + np.exp(-eta))
        return np.column_stack([1.0 - p1, p1])

    # ------------------------------------------------------------ penalty path
    def _coefs_at(
        self, penalties: Union[Sequence[float], np.ndarray]
    ) -> List[Tuple[np.ndarray, float]]:
        """(original-scale coef, intercept) for each penalty, in the order given."""
        out: List[Tuple[np.ndarray, float]] = []
        if self.task == "regression":
            from sklearn.linear_model import lasso_path

            pens = np.asarray(penalties, dtype=float)
            order = np.argsort(-pens)
            _, coefs, _ = lasso_path(
                self._Z, self._y - self._ybar, alphas=pens[order], tol=1e-10, max_iter=100000
            )
            by_pen = {int(i): coefs[:, k] for k, i in enumerate(order)}
            for i in range(len(pens)):
                b = by_pen[i]
                c = b / self._sd
                out.append((c, float(self._ybar - np.sum(c * self._mu))))
            return out
        for lam in penalties:
            b, b0 = self._solve(float(lam))
            c = b / self._sd
            out.append((c, float(b0 - np.sum(c * self._mu))))
        return out

    def penalty_path(self) -> pd.DataFrame:
        if self._path_cache is None:
            grid = self._grid()
            coefs = self._coefs_at(grid)
            self._path_cache = pd.DataFrame(
                {"penalty": grid, "n_nonzero": [int(np.count_nonzero(c)) for c, _ in coefs]}
            )
        return self._path_cache.copy()

    def multi_predict(self, X: pd.DataFrame, penalties: Optional[Sequence[float]]) -> pd.DataFrame:
        pens = list(self._grid() if penalties is None else np.atleast_1d(penalties).astype(float))
        D = self._design(X)
        frames = []
        for lam, (c, b0) in zip(pens, self._coefs_at(pens)):
            eta = self._linear(D, c, b0)
            base = {"penalty": lam, ".row": np.arange(len(D))}
            if self.task == "regression":
                frames.append(pd.DataFrame({**base, ".pred": eta}))
            else:
                p1 = 1.0 / (1.0 + np.exp(-eta))
                cols = {f".pred_{self.classes_[0]}": 1 - p1, f".pred_{self.classes_[1]}": p1}
                cls = np.where(eta > 0, self.classes_[1], self.classes_[0])
                frames.append(pd.DataFrame({**base, ".pred_class": cls, **cols}))
        return pd.concat(frames, ignore_index=True)

    # ----------------------------------------------------------- introspection
    def _rule_text(self, rule: Tuple[_Cond, ...]) -> str:
        return " and ".join(f"{self.feature_names_[f]} {op} {_fmt(t)}" for f, op, t in rule)

    def _get_rules(self, exclude_zero_coef: bool = False) -> pd.DataFrame:
        p = len(self.feature_names_)
        rows = []
        for i, name in enumerate(self.feature_names_):
            rows.append((name, "linear", self.coef[i], 1.0, abs(self.coef[i]) * self._term_std[i]))
        for j, rule in enumerate(self.rules_):
            s = float(self.support_[j])
            c = self.coef[p + j]
            rows.append((self._rule_text(rule), "rule", c, s, abs(c) * np.sqrt(s * (1 - s))))
        df = pd.DataFrame(rows, columns=["rule", "type", "coef", "support", "importance"])
        return df[df["coef"] != 0] if exclude_zero_coef else df


@register_engine("rule_fit", "xrf")
class XrfRuleFitEngine(ImodelsRuleFitEngine):
    """rule_fit via an XGBoost rule generator (see module docstring)."""

    param_map = {
        "tree_depth": "tree_depth",
        "penalty": "penalty",
        "trees": "trees",
        "learn_rate": "learn_rate",
        "min_n": "min_n",
        "loss_reduction": "loss_reduction",
        "sample_size": "sample_size",
        "mtry": "mtry",
    }

    def fit(
        self,
        spec: ModelSpec,
        molded: MoldedData,
        original_training_data: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        unsupported = sorted(set(spec.args) & {"max_rules", "tree_generator"})
        if unsupported:
            raise ValueError(
                f"rule_fit argument(s) {unsupported} are imodels-only and are not supported "
                "by engine='xrf' (use trees / tree_depth / penalty)."
            )
        if spec.mode not in ("regression", "classification"):
            raise ValueError(
                f"Unsupported mode '{spec.mode}' for rule_fit. Use 'regression' or 'classification'."
            )
        X = molded.predictors
        if "Intercept" in X.columns:
            X = X.drop(columns=["Intercept"])
        y = molded.outcomes
        if spec.mode == "classification":
            y = collapse_outcome(y)
        elif isinstance(y, pd.DataFrame) and y.shape[1] == 1:
            y = y.iloc[:, 0]

        args = self.translate_params(spec.args)
        mtry = args.get("mtry")
        model = XrfModel(
            task=spec.mode,
            trees=int(args.get("trees", 15)),
            tree_depth=int(args.get("tree_depth", 6)),
            learn_rate=float(args.get("learn_rate", 0.3)),
            min_n=args.get("min_n", 1),
            loss_reduction=float(args.get("loss_reduction", 0.0)),
            sample_size=float(args.get("sample_size", 1.0)),
            mtry=int(mtry) if mtry is not None else None,
            penalty=args.get("penalty"),
        )
        y_arr = y.values if isinstance(y, pd.Series) else np.asarray(y)
        model.fit(X, y_arr)
        fitted = model.predict(X)
        residuals = (y_arr - fitted) if spec.mode == "regression" else None
        return {
            "model": model,
            "n_features": X.shape[1],
            "n_obs": X.shape[0],
            "model_class": "XrfModel",
            "feature_names": list(X.columns),
            "X_train": X,
            "y_train": y,
            "fitted": fitted,
            "residuals": residuals,
            "original_training_data": original_training_data,
            "mode": spec.mode,
        }

    def extract_outputs(self, fit: ModelFit):
        outputs, coefficients, stats = super().extract_outputs(fit)
        model = fit.fit_data["model"]
        extra = pd.DataFrame(
            [
                {"metric": "penalty", "value": model.penalty_, "split": ""},
                {"metric": "trees", "value": model.trees, "split": ""},
                {"metric": "tree_depth", "value": model.tree_depth, "split": ""},
            ]
        )
        for col in ("model", "model_group_name", "group"):
            extra[col] = stats[col].iloc[0] if len(stats) else ""
        stats = pd.concat([stats, extra], ignore_index=True)
        return outputs, coefficients, stats

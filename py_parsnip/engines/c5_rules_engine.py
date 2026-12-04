"""
C5-style rule-set engine for C5_rules (classification only).

There is no maintained Python binding of Quinlan's C5.0 binary, so this
engine re-implements the C4.5/C5.0 *rule set* algorithm (Quinlan 1993,
"C4.5: Programs for Machine Learning", ch. 5; C5.0 rule-set documentation):

1. Grow an entropy (information-gain) decision tree with scikit-learn
   ``DecisionTreeClassifier(criterion="entropy", min_samples_leaf=min_n)``.
2. Convert every root-to-leaf path into a rule ``IF conditions THEN class``.
3. Post-prune each rule: greedily delete the condition whose removal gives
   the lowest pessimistic error estimate (upper limit of the binomial
   confidence interval at CF = 25%, C4.5's default), while that estimate
   does not get worse. Rules that are no better than chance are dropped.
4. Classify with C5.0's rule-set voting: every firing rule votes for its
   class with its Laplace confidence ``(correct + 1) / (covered + 2)``;
   class probabilities are the confidence-weighted average of the firing
   rules' Laplace class distributions. Rows matched by no rule get the
   default class (the class with most training cases not covered by any
   rule) and the class distribution of those uncovered cases.
5. ``trees > 1``: SAMME boosting over rule sets with a weighted vote.
   Boosting stops early when a rule set is error-free or no better than
   chance, as C5.0 does.

Deviations from C5.0 (documented honestly): the base tree uses sklearn's
binary CART-style splits on the entropy criterion (no gain-ratio, no
multi-way categorical splits, no global tree pruning); C4.5's MDL-based
class-subset selection and rule ordering are replaced by C5.0-style
confidence voting; winnowing and misclassification costs are not supported;
boosting uses SAMME weights rather than C5.0's proprietary reweighting.
"""

from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd

from py_hardhat import MoldedData
from py_parsnip.engine_registry import Engine, register_engine
from py_parsnip.model_spec import ModelFit, ModelSpec

_CF = 0.25  # C4.5 default confidence factor

Condition = Tuple[int, str, float]  # (feature index, "<=" | ">", threshold)


def _pessimistic_errors(errors: float, n: float, cf: float = _CF) -> float:
    """C4.5 pessimistic error: N * upper CF-limit of the binomial error rate."""
    from scipy.stats import beta

    if n <= 0:
        return np.inf
    if errors >= n:
        return float(n)
    return float(n * beta.ppf(1.0 - cf, errors + 1.0, n - errors))


def _quote(name: str) -> str:
    return name if str(name).isidentifier() else f"`{name}`"


class _C5RuleSet:
    """One C5-style rule set grown from a single entropy tree."""

    def __init__(self, min_n: int, feature_names: List[str], n_classes: int):
        self.min_n = int(min_n)
        self.feature_names = list(feature_names)
        self.n_classes = int(n_classes)

    # -- helpers ---------------------------------------------------------
    @staticmethod
    def _mask(X: np.ndarray, conds: List[Condition]) -> np.ndarray:
        m = np.ones(X.shape[0], dtype=bool)
        for f, op, thr in conds:
            m &= (X[:, f] <= thr) if op == "<=" else (X[:, f] > thr)
        return m

    @staticmethod
    def _simplify(conds: List[Condition]) -> List[Condition]:
        """Keep only the tightest bound per (feature, direction)."""
        best: Dict[Tuple[int, str], float] = {}
        for f, op, thr in conds:
            key = (f, op)
            if key not in best:
                best[key] = thr
            else:
                best[key] = min(best[key], thr) if op == "<=" else max(best[key], thr)
        return [(f, op, thr) for (f, op), thr in sorted(best.items())]

    def _class_counts(self, mask, y, w) -> np.ndarray:
        return np.bincount(y[mask], weights=w[mask], minlength=self.n_classes)

    def _rule_string(self, conds: List[Condition]) -> str:
        if not conds:
            return "TRUE"
        return " & ".join(f"{_quote(self.feature_names[f])} {op} {thr:.4f}" for f, op, thr in conds)

    # -- fit -------------------------------------------------------------
    def fit(self, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> "_C5RuleSet":
        from sklearn.tree import DecisionTreeClassifier

        tree = DecisionTreeClassifier(
            criterion="entropy", min_samples_leaf=self.min_n, random_state=0
        )
        tree.fit(X, y, sample_weight=w)
        t = tree.tree_

        paths: List[List[Condition]] = []

        def walk(node: int, conds: List[Condition]):
            if t.children_left[node] == t.children_right[node]:
                paths.append(conds)
                return
            f, thr = int(t.feature[node]), float(t.threshold[node])
            walk(t.children_left[node], conds + [(f, "<=", thr)])
            walk(t.children_right[node], conds + [(f, ">", thr)])

        walk(0, [])
        self.unpruned_rule_strings_ = [self._rule_string(self._simplify(p)) for p in paths]

        rules: Dict[Tuple[Tuple[Condition, ...], int], Dict[str, Any]] = {}
        for path in paths:
            conds = self._simplify(path)
            counts = self._class_counts(self._mask(X, conds), y, w)
            if counts.sum() <= 0:
                continue
            cls = int(np.argmax(counts))
            conds = self._prune(conds, cls, X, y, w)
            counts = self._class_counts(self._mask(X, conds), y, w)
            n = float(counts.sum())
            correct = float(counts[cls])
            if n <= 0:
                continue
            # Drop rules no better than chance (pessimistic error rate).
            if _pessimistic_errors(n - correct, n) / n >= 1.0 - 1.0 / self.n_classes:
                continue
            key = (tuple(conds), cls)
            if key in rules:
                continue
            rules[key] = {
                "conds": conds,
                "cls": cls,
                "n": n,
                "correct": correct,
                "confidence": (correct + 1.0) / (n + 2.0),
                "distribution": (counts + 1.0) / (n + self.n_classes),
            }
        self.rules_ = list(rules.values())

        covered = np.zeros(X.shape[0], dtype=bool)
        for r in self.rules_:
            covered |= self._mask(X, r["conds"])
        uncovered = self._class_counts(~covered, y, w)
        if uncovered.sum() > 0:
            self.default_class_ = int(np.argmax(uncovered))
            base = uncovered
        else:
            base = self._class_counts(np.ones(X.shape[0], dtype=bool), y, w)
            self.default_class_ = int(np.argmax(base))
        self.default_distribution_ = (base + 1.0) / (base.sum() + self.n_classes)
        self.n_total_ = float(w.sum())
        return self

    def _prune(self, conds, cls, X, y, w) -> List[Condition]:
        def pess(cs):
            counts = self._class_counts(self._mask(X, cs), y, w)
            n = counts.sum()
            return _pessimistic_errors(n - counts[cls], n) / n if n > 0 else np.inf

        current = list(conds)
        cur_rate = pess(current)
        while current:
            trials = [(pess(current[:i] + current[i + 1 :]), i) for i in range(len(current))]
            rate, idx = min(trials)
            if rate <= cur_rate:
                current.pop(idx)
                cur_rate = rate
            else:
                break
        return current

    # -- predict ---------------------------------------------------------
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        acc = np.zeros((X.shape[0], self.n_classes))
        wsum = np.zeros(X.shape[0])
        for r in self.rules_:
            m = self._mask(X, r["conds"])
            acc[m] += r["confidence"] * r["distribution"]
            wsum[m] += r["confidence"]
        out = np.tile(self.default_distribution_, (X.shape[0], 1))
        fired = wsum > 0
        out[fired] = acc[fired] / wsum[fired, None]
        return out

    def rule_frame(self, classes: np.ndarray, tree_index: int) -> pd.DataFrame:
        rows = []
        for i, r in enumerate(self.rules_):
            rows.append(
                {
                    "tree": tree_index,
                    "rule_id": i,
                    "rule": self._rule_string(r["conds"]),
                    "value": classes[r["cls"]],
                    "n": r["n"],
                    "support": r["n"] / self.n_total_ if self.n_total_ else np.nan,
                    "confidence": r["confidence"],
                }
            )
        return pd.DataFrame(
            rows, columns=["tree", "rule_id", "rule", "value", "n", "support", "confidence"]
        )


class C5RulesClassifier:
    """Boosted (SAMME) collection of C5-style rule sets."""

    def __init__(self, trees: int = 1, min_n: int = 2):
        self.trees = int(trees)
        self.min_n = int(min_n)

    def fit(self, X: pd.DataFrame, y) -> "C5RulesClassifier":
        self.feature_names_ = list(X.columns)
        Xv = X.to_numpy(dtype=float)
        self.classes_, codes = np.unique(np.asarray(y), return_inverse=True)
        K = len(self.classes_)
        if K < 2:
            raise ValueError("C5_rules needs at least two outcome classes.")
        n = Xv.shape[0]
        w = np.full(n, 1.0 / n)
        self.estimators_: List[_C5RuleSet] = []
        self.estimator_weights_: List[float] = []
        for t in range(self.trees):
            rs = _C5RuleSet(self.min_n, self.feature_names_, K).fit(Xv, codes, w * n)
            pred = np.argmax(rs.predict_proba(Xv), axis=1)
            wrong = pred != codes
            err = float(w[wrong].sum() / w.sum())
            if err >= 1.0 - 1.0 / K:
                if t == 0:  # keep a single (weak) rule set rather than none
                    self.estimators_.append(rs)
                    self.estimator_weights_.append(1.0)
                break
            if err <= 0.0:
                self.estimators_.append(rs)
                self.estimator_weights_.append(1.0 if t == 0 else np.log(1e10) + np.log(K - 1))
                break
            alpha = np.log((1.0 - err) / err) + np.log(K - 1.0)
            self.estimators_.append(rs)
            self.estimator_weights_.append(float(alpha))
            w = w * np.exp(alpha * wrong)
            w = w / w.sum()
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        Xv = X[self.feature_names_].to_numpy(dtype=float)
        total = np.zeros((Xv.shape[0], len(self.classes_)))
        for rs, a in zip(self.estimators_, self.estimator_weights_):
            total += a * rs.predict_proba(Xv)
        total /= float(np.sum(self.estimator_weights_))
        return np.asarray(total / total.sum(axis=1, keepdims=True))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.classes_[np.argmax(self.predict_proba(X), axis=1)])

    @property
    def rules_(self) -> pd.DataFrame:
        frames = [rs.rule_frame(self.classes_, i) for i, rs in enumerate(self.estimators_)]
        out = pd.concat(frames, ignore_index=True)
        out["tree_weight"] = [self.estimator_weights_[t] for t in out["tree"]]
        return out


def _decode_outcome(y) -> pd.Series:
    if isinstance(y, pd.DataFrame):
        if y.shape[1] == 1:
            return y.iloc[:, 0]
        labels = [c.split("[")[1].split("]")[0] if "[" in c and "]" in c else c for c in y.columns]
        return pd.Series([labels[i] for i in y.values.argmax(axis=1)], index=y.index)
    return pd.Series(np.asarray(y))


@register_engine("C5_rules", "c5")
class C5RulesEngine(Engine):
    """C5-style rule-set classifier (pure Python re-implementation)."""

    param_map = {"trees": "trees", "min_n": "min_n"}

    def fit(
        self,
        spec: ModelSpec,
        molded: MoldedData,
        original_training_data: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        if spec.mode != "classification":
            raise ValueError(f"C5_rules only supports mode='classification', got '{spec.mode}'.")
        X = molded.predictors
        if "Intercept" in X.columns:
            X = X.drop(columns=["Intercept"])
        if X.isnull().any().any():
            nan_cols = X.columns[X.isnull().any()].tolist()
            raise ValueError(
                f"Predictors contain NaN values in columns: {nan_cols}. "
                "Use step_impute_*() or step_naomit() in a recipe before fitting."
            )
        y = _decode_outcome(molded.outcomes)
        args = self.translate_params(spec.args)
        model = C5RulesClassifier(trees=args.get("trees", 1), min_n=args.get("min_n", 2))
        model.fit(X, y.values)
        fitted = model.predict(X)
        return {
            "model": model,
            "n_features": X.shape[1],
            "n_obs": X.shape[0],
            "feature_names": list(X.columns),
            "class_names": list(model.classes_),
            "X_train": X,
            "y_train": y,
            "fitted": fitted,
            "residuals": None,
            "rules": model.rules_,
            "original_training_data": original_training_data,
        }

    def predict(
        self,
        fit: ModelFit,
        molded: MoldedData,
        type: Literal["numeric", "class", "prob", "conf_int"] = "class",
    ) -> pd.DataFrame:
        model: C5RulesClassifier = fit.fit_data["model"]
        X = molded.predictors
        if "Intercept" in X.columns:
            X = X.drop(columns=["Intercept"])
        if type == "class":
            return pd.DataFrame({".pred_class": model.predict(X)})
        if type == "prob":
            return pd.DataFrame(
                model.predict_proba(X), columns=[f".pred_{c}" for c in model.classes_]
            )
        raise ValueError(
            f"C5_rules does not support type='{type}'. "
            "Use type='class' for labels or type='prob' for probabilities."
        )

    def extract_outputs(self, fit: ModelFit) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        from py_parsnip.utils.metrics_utils import calculate_classification_metrics

        model_name = fit.model_name if fit.model_name else fit.spec.model_type
        group_name = fit.model_group_name if fit.model_group_name else ""
        y_train = np.asarray(fit.fit_data["y_train"])
        fitted = np.asarray(fit.fit_data["fitted"])
        frames = [
            pd.DataFrame(
                {
                    "actuals": y_train,
                    "fitted": fitted,
                    "forecast": fitted,
                    "residuals": np.nan,
                    "split": "train",
                }
            )
        ]
        test_actuals = test_pred = None
        if "test_predictions" in fit.evaluation_data:
            test_data = fit.evaluation_data["test_data"]
            test_actuals = np.asarray(test_data[fit.evaluation_data["outcome_col"]].values)
            test_pred = np.asarray(fit.evaluation_data["test_predictions"][".pred_class"].values)
            frames.append(
                pd.DataFrame(
                    {
                        "actuals": test_actuals,
                        "fitted": test_pred,
                        "forecast": test_pred,
                        "residuals": np.nan,
                        "split": "test",
                    }
                )
            )
        outputs = pd.concat(frames, ignore_index=True)
        outputs["model"] = model_name
        outputs["model_group_name"] = group_name
        outputs["group"] = "global"

        try:
            from py_parsnip.utils import _infer_date_column

            orig = fit.fit_data.get("original_training_data")
            if orig is not None:
                date_col = _infer_date_column(orig, spec_date_col=None, fit_date_col=None)
                get = (
                    (lambda d: d.index.values)
                    if date_col == "__index__"
                    else (lambda d: d[date_col].values)
                )
                dates = get(orig)
                if "original_test_data" in fit.evaluation_data:
                    dates = np.concatenate([dates, get(fit.evaluation_data["original_test_data"])])
                if len(dates) == len(outputs):
                    outputs.insert(0, "date", dates)
        except (ValueError, ImportError, KeyError):
            pass

        rules = fit.fit_data["rules"]
        coefficients = pd.DataFrame(
            {
                "tree": rules["tree"],
                "rule_id": rules["rule_id"],
                "rule": rules["rule"],
                "variable": rules["value"].astype(str),
                "coefficient": rules["confidence"],
                "n": rules["n"],
                "support": rules["support"],
                "tree_weight": rules["tree_weight"],
                "std_error": np.nan,
                "t_stat": np.nan,
                "p_value": np.nan,
                "ci_0.025": np.nan,
                "ci_0.975": np.nan,
                "vif": np.nan,
            }
        )
        coefficients["model"] = model_name
        coefficients["model_group_name"] = group_name
        coefficients["group"] = "global"

        stats_rows = []
        for k, v in calculate_classification_metrics(y_train, fitted).items():
            stats_rows.append({"metric": k, "value": v, "split": "train"})
        if test_actuals is not None and test_pred is not None:
            for k, v in calculate_classification_metrics(test_actuals, test_pred).items():
                stats_rows.append({"metric": k, "value": v, "split": "test"})
        model: C5RulesClassifier = fit.fit_data["model"]
        stats_rows.extend(
            [
                {"metric": "formula", "value": getattr(fit.blueprint, "formula", ""), "split": ""},
                {"metric": "model_type", "value": fit.spec.model_type, "split": ""},
                {"metric": "mode", "value": fit.spec.mode, "split": ""},
                {"metric": "n_rules", "value": len(rules), "split": ""},
                {"metric": "trees_used", "value": len(model.estimators_), "split": ""},
                {"metric": "n_classes", "value": len(model.classes_), "split": ""},
                {"metric": "n_features", "value": fit.fit_data["n_features"], "split": ""},
                {"metric": "n_obs_train", "value": fit.fit_data["n_obs"], "split": "train"},
            ]
        )
        stats = pd.DataFrame(stats_rows)
        stats["model"] = model_name
        stats["model_group_name"] = group_name
        stats["group"] = "global"
        return outputs, coefficients, stats

"""
StepSelectGeneticRL — GA+RL hybrid feature selection.

Composition wrapper around :class:`StepSelectGeneticAlgorithm` (decision
§7 in the implementation plan): an RL mutation policy is plugged into
the underlying ``GeneticAlgorithm`` via the ``_post_ga_init_hook``,
transitions are recorded into a :class:`ReplayBuffer` during evolution,
and an offline trainer (CQL by default) updates the policy after
``prep()`` completes.

Public API mirrors :class:`StepSelectGeneticAlgorithm`'s lifecycle —
``prep(data)`` then ``bake(data)`` — plus extra accessors for the
trained policy and replay buffer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from py_recipes.steps.genetic_selection import StepSelectGeneticAlgorithm

try:  # Torch is optional; guard at import time.
    import torch  # noqa: F401

    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - import guard
    _TORCH_AVAILABLE = False


@dataclass
class StepSelectGeneticRL:
    """
    GA+RL hybrid feature-selection step.

    Wraps a :class:`StepSelectGeneticAlgorithm` and replaces its uniform
    bit-flip mutation with a learned RL policy. All vanilla GA mechanics
    (selection, crossover, elitism, constraints, CV fitness, ensembling)
    are preserved.

    There are two ways to specify the underlying GA:

    1. Pass a pre-built step via ``ga_step=StepSelectGeneticAlgorithm(...)``.
    2. Pass GA constructor kwargs via ``ga_config={"outcome": ..., ...}``.
       The wrapper builds the GA step internally on first use.

    Parameters
    ----------
    ga_step
        Pre-configured GA step. Mutually exclusive with ``ga_config``.
    ga_config
        Kwargs forwarded to :class:`StepSelectGeneticAlgorithm`.
        Used only when ``ga_step`` is None.
    rl_policy_class
        Currently only ``"MLPPolicy"`` is supported.
    rl_policy_config
        Kwargs forwarded to :class:`MLPPolicy` (e.g. ``hidden_dims``).
    rl_offline_train
        If True, train the policy offline on the replay buffer after the
        GA finishes exploration.
    rl_offline_algorithm
        ``"cql"`` (default), ``"iql"``, or ``"bc"``.
    rl_offline_epochs / rl_offline_batch_size
        Offline trainer hyperparameters.
    rl_replay_buffer_size
        Maximum transitions retained during evolution (FIFO eviction).
    rl_cql_alpha
        Conservative-Q penalty weight (CQL-only; ignored otherwise).
    rl_iql_expectile, rl_iql_temperature
        IQL-only hyperparameters.
    rl_online_train
        After offline training, optionally re-run the GA with the trained
        policy. Useful for benchmarking trained vs untrained behaviour.
    rl_importance_method
        ``"permutation"`` (default), ``"shap"``, or ``"none"``. Static
        feature-importance signal fed to the policy. v1 computes this
        once before evolution starts on a quick LinearRegression
        surrogate (see "Known limitations" in
        ``docs/user_guide/rl_feature_selection.md``).
    rl_importance_refresh_every
        Reserved for a future per-generation refresh against the GA's
        current best chromosome. **No-op in v1** — importance is always
        computed once. The field is kept on the public surface so
        callers can pin a value and not need a code change when the
        feature ships; values other than ``1`` are silently ignored.
    rl_seed
        Seed for the policy network's torch initialisation.
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    # --- Wrapped GA step (composition, decision §7) ---------------------
    ga_step: Optional[StepSelectGeneticAlgorithm] = None
    ga_config: Dict[str, Any] = field(default_factory=dict)

    # --- RL policy ------------------------------------------------------
    rl_policy_class: str = "MLPPolicy"
    rl_policy_config: Dict[str, Any] = field(default_factory=dict)

    # --- Offline training ----------------------------------------------
    rl_offline_algorithm: str = "cql"
    rl_offline_train: bool = True
    rl_offline_epochs: int = 50
    rl_offline_batch_size: int = 32
    rl_replay_buffer_size: int = 10_000
    rl_cql_alpha: float = 1.0
    rl_iql_expectile: float = 0.7
    rl_iql_temperature: float = 3.0

    # --- Optional online re-run ----------------------------------------
    rl_online_train: bool = False

    # --- Feature importance (decision §4) ------------------------------
    rl_importance_method: str = "permutation"
    rl_importance_refresh_every: int = 1

    # --- Seed -----------------------------------------------------------
    rl_seed: int = 42

    # --- Persisted state (set during prep()) ---------------------------
    _ga_step: Optional[StepSelectGeneticAlgorithm] = field(default=None, init=False, repr=False)
    _rl_policy: Any = field(default=None, init=False, repr=False)
    _replay_buffer: Any = field(default=None, init=False, repr=False)
    _importance_vector: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    _is_prepared: bool = field(default=False, init=False, repr=False)

    # --- Sentinels for runtime contract checking -----------------------
    _IMPORT_ERROR_HINT = (
        "StepSelectGeneticRL requires PyTorch when rl_offline_train=True or "
        "rl_online_train=True. Install with `pip install torch` or set both "
        "training flags to False to use a randomly-initialised policy only."
    )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def __post_init__(self):
        if self.ga_step is not None and self.ga_config:
            raise ValueError("Pass either ga_step or ga_config, not both.")
        if self.ga_step is None and not self.ga_config:
            raise ValueError("Provide ga_step=StepSelectGeneticAlgorithm(...) or ga_config={...}.")
        if self.rl_offline_algorithm not in ("cql", "iql", "bc"):
            raise ValueError(
                f"rl_offline_algorithm must be 'cql', 'iql', or 'bc'; "
                f"got {self.rl_offline_algorithm!r}"
            )
        if self.rl_policy_class != "MLPPolicy":
            raise ValueError(
                f"rl_policy_class must be 'MLPPolicy' in v1; got {self.rl_policy_class!r}"
            )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _resolve_ga_step(self) -> StepSelectGeneticAlgorithm:
        """
        Return the wrapped GA step, building it from ga_config if needed.

        When the user passed a pre-built ``ga_step``, we clone it via
        ``dataclasses.replace`` so attaching the post-init hook does not
        mutate the user's instance.
        """
        if self.ga_step is not None:
            from dataclasses import replace

            return replace(self.ga_step)
        return StepSelectGeneticAlgorithm(**self.ga_config)

    def _check_parallelism(self, ga_step: StepSelectGeneticAlgorithm) -> None:
        """Reject n_jobs > 1 when RL training is on (decision §5)."""
        if not (self.rl_offline_train or self.rl_online_train):
            return
        n_jobs = getattr(ga_step, "n_jobs", 1)
        if n_jobs not in (1, None):
            raise ValueError(
                "StepSelectGeneticRL does not support n_jobs > 1 while RL "
                f"training is enabled (got n_jobs={n_jobs}). Set "
                "ga_step.n_jobs=1 or disable rl_offline_train/rl_online_train. "
                "See docs/rl_feature_selection.md#parallelism."
            )

    def _check_torch(self) -> None:
        """Raise a clear ImportError if torch is needed but missing."""
        if (self.rl_offline_train or self.rl_online_train) and not _TORCH_AVAILABLE:
            raise ImportError(self._IMPORT_ERROR_HINT)

    def _build_policy(self, n_features: int):
        from py_recipes.rl.policies.mlp import MLPPolicy

        cfg = dict(self.rl_policy_config)
        cfg.setdefault("hidden_dims", (32, 16))
        return MLPPolicy(n_features=n_features, seed=self.rl_seed, **cfg)

    def _build_replay_buffer(self):
        from py_recipes.rl.replay_buffer import ReplayBuffer

        return ReplayBuffer(max_size=self.rl_replay_buffer_size)

    def _make_recording_callback(self) -> Callable:
        """Return a mutation callback that appends to self._replay_buffer."""
        from py_recipes.rl.replay_buffer import Transition

        def _record(*, parent: np.ndarray, action: np.ndarray, context: dict) -> None:
            # Reward is unknown at mutation time; populated as 0.0 here and
            # left for offline trainers to use as-is. A future enhancement
            # could backfill rewards after fitness eval (decision §1.4 of
            # plan §2.4); for v1 the policy learns from state-action regularities.
            self._replay_buffer.append(
                Transition(
                    state={
                        "chromosome": np.asarray(parent, dtype=np.uint8),
                        "mutation_rate": float(context.get("mutation_rate", 0.0)),
                        "generation": int(context.get("generation", 0)),
                        "generation_progress": float(context.get("generation_progress", 0.0)),
                        "diversity_index": float(context.get("diversity_index", 0.5)),
                        "per_feature_penalties": context.get("per_feature_penalties"),
                        "feature_importance": context.get("feature_importance"),
                    },
                    action=np.asarray(action, dtype=np.uint8),
                    reward=0.0,
                    next_state={"chromosome": np.asarray(action, dtype=np.uint8)},
                    done=False,
                    metadata={},
                )
            )

        return _record

    def _make_post_ga_init_hook(self) -> Callable:
        """
        Return a hook that wires the policy + recording callback (and, when
        available, the cached feature-importance vector) into a fresh GA.
        """
        recorder = self._make_recording_callback()
        importance = self._importance_vector  # may be None

        def _hook(ga) -> None:
            ga.set_mutation_policy(self._rl_policy, callbacks=[recorder])
            if importance is not None:
                ga.set_feature_importance(importance)

        return _hook

    def _compute_feature_importance(
        self, ga_step: StepSelectGeneticAlgorithm, data: pd.DataFrame, n_features: int
    ) -> Optional[np.ndarray]:
        """
        Compute a single feature-importance vector for the policy to consume.

        v1 scope: computed once on the full candidate set before evolution
        starts (decision §4 mandated caching; per-generation refresh is a
        future enhancement noted in docs). Method dispatch:

        - ``"none"``: returns None (the policy sees zeros via context default).
        - ``"permutation"`` *(default)*: sklearn permutation_importance on a
          quick-fitting surrogate (LinearRegression).
        - ``"shap"``: mean(|shap_values|) on the same surrogate.

        On any failure (insufficient data, model error) returns None and lets
        the policy proceed with zero importance — never blocks ``prep()``.
        """
        if self.rl_importance_method == "none":
            return None
        try:
            from py_recipes.rl.importance import FeatureImportanceCache

            outcome = ga_step.outcome
            if ga_step.columns is None:
                cands = [c for c in data.columns if c != outcome]
            elif isinstance(ga_step.columns, str):
                cands = [ga_step.columns]
            elif callable(ga_step.columns):
                cands = list(ga_step.columns(data))
            else:
                cands = list(ga_step.columns)
            cands = [c for c in cands if c != outcome]
            numeric_cols = data[cands].select_dtypes(include=[np.number]).columns.tolist()
            if len(numeric_cols) != n_features:
                # Column-resolution drift; bail safely rather than mis-align.
                return None

            # Drop NaN rows the same way StepSelectGeneticAlgorithm.prep() will.
            cols_to_check = [outcome] + numeric_cols
            df = data.dropna(subset=cols_to_check)
            if len(df) < 10:
                return None
            X = df[numeric_cols].to_numpy()
            y = df[outcome].to_numpy()

            from sklearn.linear_model import LinearRegression

            surrogate = LinearRegression().fit(X, y)
            cache = FeatureImportanceCache(
                method=self.rl_importance_method,
                refresh_every=self.rl_importance_refresh_every,
                random_state=self.rl_seed,
            )
            return cache.refresh(generation=0, model=surrogate, X=X, y=y)
        except Exception:
            # Importance is auxiliary; do not let a failure here break prep().
            return None

    # ------------------------------------------------------------------
    # Public lifecycle methods
    # ------------------------------------------------------------------

    def prep(self, data: pd.DataFrame, training: bool = True):
        """
        Run the GA with an RL-guided mutation policy.

        Steps:

        1. Resolve the wrapped GA step (build from ``ga_config`` if needed).
        2. Validate parallelism constraint and torch availability.
        3. Build a fresh untrained policy and replay buffer.
        4. Attach a ``_post_ga_init_hook`` to the GA step so each created
           ``GeneticAlgorithm`` instance receives the policy + recording callback.
        5. Delegate to ``ga_step.prep(data, training)`` — the GA evolves
           with RL-guided mutation.
        6. Optionally train the policy offline on the collected transitions.
        7. Optionally re-run the GA with the trained policy.
        """
        if not training:
            self._is_prepared = True
            return self

        ga_step = self._resolve_ga_step()
        self._check_parallelism(ga_step)
        self._check_torch()

        # Determine n_features from the candidate columns the GA step will use.
        n_features = self._infer_n_features(ga_step, data)
        self._rl_policy = self._build_policy(n_features=n_features) if _TORCH_AVAILABLE else None
        self._replay_buffer = self._build_replay_buffer()
        # Compute the static feature-importance vector once (decision §4 v1
        # scope). Per-generation refresh is a documented future enhancement.
        self._importance_vector = self._compute_feature_importance(ga_step, data, n_features)

        if self._rl_policy is not None:
            ga_step._post_ga_init_hook = self._make_post_ga_init_hook()
        # else: torch missing AND no training requested -> just delegate to vanilla GA.

        # StepSelectGeneticAlgorithm.prep() returns a NEW prepared copy of itself
        # (it uses dataclasses.replace internally), so we capture the return.
        prepared = ga_step.prep(data, training=training)

        if self.rl_offline_train and self._rl_policy is not None:
            self._train_offline()

        if self.rl_online_train and self._rl_policy is not None:
            # Re-run with the trained policy. The hook must be re-attached
            # because `prepared` is a fresh copy without it.
            prepared._post_ga_init_hook = self._make_post_ga_init_hook()
            prepared = prepared.prep(data, training=training)

        self._ga_step = prepared
        self._is_prepared = True
        return self

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply the selected feature subset (delegates to wrapped GA step)."""
        if not self._is_prepared or self._ga_step is None:
            raise RuntimeError("Step must be prepared before baking")
        return self._ga_step.bake(data)

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    def get_selected_features(self) -> List[str]:
        if not self._is_prepared or self._ga_step is None:
            raise RuntimeError("Step must be prepared before accessing selected features")
        return self._ga_step.get_selected_features()

    def get_replay_buffer(self):
        return self._replay_buffer

    def get_policy(self):
        return self._rl_policy

    # ------------------------------------------------------------------
    # Pickle support (decision §2: rely on Python pickle)
    # ------------------------------------------------------------------

    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        # Remove the closure-bearing hook, it can't pickle and is rebuilt on prep.
        if state.get("_ga_step") is not None:
            ga_state = state["_ga_step"].__dict__.copy()
            ga_state["_post_ga_init_hook"] = None
            state["_ga_step"] = state["_ga_step"].__class__.__new__(state["_ga_step"].__class__)
            state["_ga_step"].__dict__.update(ga_state)
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _infer_n_features(self, ga_step: StepSelectGeneticAlgorithm, data: pd.DataFrame) -> int:
        """Mirror the column-resolution logic of StepSelectGeneticAlgorithm.prep."""
        outcome = ga_step.outcome
        if ga_step.columns is None:
            cands = [c for c in data.columns if c != outcome]
        elif isinstance(ga_step.columns, str):
            cands = [ga_step.columns]
        elif callable(ga_step.columns):
            cands = list(ga_step.columns(data))
        else:
            cands = list(ga_step.columns)
        cands = [c for c in cands if c != outcome]
        numeric = data[cands].select_dtypes(include=[np.number]).columns.tolist()
        return len(numeric)

    def _train_offline(self) -> None:
        from py_recipes.rl.trainers.factory import make_offline_trainer

        if len(self._replay_buffer) == 0:
            # Nothing to learn from; skip silently rather than erroring out.
            return
        trainer = make_offline_trainer(
            self.rl_offline_algorithm,
            policy=self._rl_policy,
            cql_alpha=self.rl_cql_alpha,
            iql_expectile=self.rl_iql_expectile,
            iql_temperature=self.rl_iql_temperature,
            batch_size=self.rl_offline_batch_size,
        )
        trainer.fit(self._replay_buffer, epochs=self.rl_offline_epochs)


# ---------------------------------------------------------------------------
# Public factory function (mirrors step_select_genetic_algorithm pattern)
# ---------------------------------------------------------------------------


def step_select_genetic_rl(
    *,
    ga_step: Optional[StepSelectGeneticAlgorithm] = None,
    ga_config: Optional[Dict[str, Any]] = None,
    rl_policy_class: str = "MLPPolicy",
    rl_policy_config: Optional[Dict[str, Any]] = None,
    rl_offline_algorithm: str = "cql",
    rl_offline_train: bool = True,
    rl_offline_epochs: int = 50,
    rl_offline_batch_size: int = 32,
    rl_replay_buffer_size: int = 10_000,
    rl_cql_alpha: float = 1.0,
    rl_iql_expectile: float = 0.7,
    rl_iql_temperature: float = 3.0,
    rl_online_train: bool = False,
    rl_importance_method: str = "permutation",
    rl_importance_refresh_every: int = 1,
    rl_seed: int = 42,
) -> StepSelectGeneticRL:
    """
    Construct a :class:`StepSelectGeneticRL` step.

    See :class:`StepSelectGeneticRL` for parameter documentation.
    """
    return StepSelectGeneticRL(
        ga_step=ga_step,
        ga_config=ga_config or {},
        rl_policy_class=rl_policy_class,
        rl_policy_config=rl_policy_config or {},
        rl_offline_algorithm=rl_offline_algorithm,
        rl_offline_train=rl_offline_train,
        rl_offline_epochs=rl_offline_epochs,
        rl_offline_batch_size=rl_offline_batch_size,
        rl_replay_buffer_size=rl_replay_buffer_size,
        rl_cql_alpha=rl_cql_alpha,
        rl_iql_expectile=rl_iql_expectile,
        rl_iql_temperature=rl_iql_temperature,
        rl_online_train=rl_online_train,
        rl_importance_method=rl_importance_method,
        rl_importance_refresh_every=rl_importance_refresh_every,
        rl_seed=rl_seed,
    )

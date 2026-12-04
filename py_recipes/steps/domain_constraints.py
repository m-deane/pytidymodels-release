"""
Domain-constraint gate for feature sets.

StepSelectDomainConstraints enforces three types of constraints as a final
gate in a selection chain:

- must_keep   : columns always retained regardless of prior selection steps
- forbidden   : columns always removed regardless of prior selection steps
- monotonic_increasing / monotonic_decreasing : metadata-only annotations;
                stored on the fitted step for downstream model configuration
                (e.g. LightGBM monotone_constraints). Raises if on_violation='error'
                and a monotonic column was eliminated by forbidden.

Place this step LAST in a selection chain.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import List, Optional, TYPE_CHECKING

from py_recipes.selectors import resolve_selector

if TYPE_CHECKING:
    import pandas as pd  # for string type annotations only (runtime import is local)


# ---------------------------------------------------------------------------
# Main step class
# ---------------------------------------------------------------------------


@dataclass
class StepSelectDomainConstraints:
    """
    Enforces domain constraints as a final gate on feature sets.

    Parameters
    ----------
    must_keep : list of str
        Columns that must be present in the output regardless of any prior
        selection.  If a must_keep column is not present in X at prep time,
        a warning is emitted and the column is skipped (it cannot be
        materialised from nothing).
    forbidden : list of str
        Columns that must be absent from the output.  Forbidden columns are
        silently dropped if present; silently ignored if absent.
        ``forbidden`` takes precedence over ``must_keep``; a column in both
        lists raises ``ValueError`` unconditionally.
    monotonic_increasing : list of str
        Feature names whose relationship with the target is known to be
        monotonically increasing.  Stored as metadata; does NOT filter
        columns.  If ``on_violation='error'`` and any column in this list
        was removed by ``forbidden``, ``ValueError`` is raised at prep time.
    monotonic_decreasing : list of str
        As above but for monotonically decreasing relationships.
    on_violation : {'remove', 'warn', 'error'}
        How to handle constraint violations (default ``'remove'``):

        * ``'remove'``: silently drop offending columns (forbidden) / skip
          missing must_keep entries.
        * ``'warn'``: same as ``'remove'`` but emits ``UserWarning`` for each
          violation at ``bake()`` time.
        * ``'error'``: raise ``ValueError`` at ``bake()`` time when any
          violation occurred.

        Note: must_keep ∩ forbidden conflicts always raise ``ValueError``
        regardless of ``on_violation``.
    columns : list of str or None
        Restrict the scope of this step to these columns.  When ``None``
        (default), all columns in X (excluding the outcome) are in scope.
    skip : bool
        When ``True`` the step is a no-op at ``bake()`` time (data pass
        through unchanged).  Default ``False``.
    id : str or None
        Optional unique step identifier.

    Examples
    --------
    >>> from py_recipes.steps.domain_constraints import StepSelectDomainConstraints
    >>> import pandas as pd
    >>> X = pd.DataFrame({'price': [1,2,3], 'discount': [4,5,6], 'noise': [7,8,9]})
    >>> step = StepSelectDomainConstraints(
    ...     must_keep=['price'],
    ...     forbidden=['noise'],
    ...     monotonic_increasing=['price'],
    ... )
    >>> step = step.prep(X)
    >>> step.bake(X).columns.tolist()
    ['price', 'discount']
    """

    must_keep: List[str] = field(default_factory=list)
    forbidden: List[str] = field(default_factory=list)
    monotonic_increasing: List[str] = field(default_factory=list)
    monotonic_decreasing: List[str] = field(default_factory=list)
    on_violation: str = "remove"  # 'remove' | 'warn' | 'error'
    columns: Optional[List[str]] = None  # restrict scope; default = all
    skip: bool = False
    id: Optional[str] = None

    # Internal fitted state — not part of public API
    _selected_features: List[str] = field(default_factory=list, init=False, repr=False)
    _monotonic_increasing: List[str] = field(default_factory=list, init=False, repr=False)
    _monotonic_decreasing: List[str] = field(default_factory=list, init=False, repr=False)
    _violations: List[str] = field(default_factory=list, init=False, repr=False)
    _is_fitted: bool = field(default=False, init=False, repr=False)

    # ------------------------------------------------------------------
    # prep
    # ------------------------------------------------------------------

    def prep(
        self, data: "pd.DataFrame", training: bool = True
    ) -> "StepSelectDomainConstraints":  # noqa: N803
        """
        Fit the constraint gate on *data*.

        Parameters
        ----------
        data : pd.DataFrame
            Predictor data (outcome column may or may not be present).
        training : bool
            Unused; present for recipe framework compatibility.

        Returns
        -------
        StepSelectDomainConstraints
            A new *fitted* instance (dataclass replace pattern so the
            original is not mutated).

        Raises
        ------
        ValueError
            If ``on_violation`` is not one of the accepted values.
            If any column appears in both ``must_keep`` and ``forbidden``.
            If ``on_violation='error'`` and a monotonic column is eliminated
            by ``forbidden``.
        """
        import pandas as pd  # local to avoid circular imports at module load

        X = data  # alias for internal use

        # --- 1. Validate on_violation ----------------------------------------
        valid_modes = {"remove", "warn", "error"}
        if self.on_violation not in valid_modes:
            raise ValueError(
                f"StepSelectDomainConstraints: on_violation must be one of "
                f"{sorted(valid_modes)}; got '{self.on_violation}'."
            )

        # --- 2. Detect conflicts (always fatal) ------------------------------
        conflicts = set(self.must_keep) & set(self.forbidden)
        if conflicts:
            raise ValueError(
                f"StepSelectDomainConstraints: the following column(s) appear in "
                f"both must_keep and forbidden: {sorted(conflicts)}. "
                f"Resolve the conflict before fitting."
            )

        # --- 3. Determine candidate columns ----------------------------------
        # Outcome detection: look for DataFrame attribute set by recipe, or
        # just treat all columns as candidates when no outcome attribute exists.
        outcome_col: Optional[str] = getattr(X, "attrs", {}).get("outcome", None)

        if self.columns is not None:
            # Explicit scope provided. Selectors are callables, same as other steps.
            candidates = [c for c in resolve_selector(self.columns, X) if c in X.columns]
        else:
            # All columns except the outcome
            candidates = [c for c in X.columns if c != outcome_col]

        # --- 4. Build _selected_features ------------------------------------
        violations: List[str] = []

        # Start from candidate columns present in X
        selected = list(candidates)

        # Remove forbidden columns
        for col in self.forbidden:
            if col in selected:
                selected.remove(col)
            # (if forbidden column not in X at all, skip silently)

        # Add back must_keep columns (they override selection but NOT forbidden)
        for col in self.must_keep:
            if col in X.columns:
                if col not in selected:
                    selected.append(col)
            else:
                # must_keep column not in X — warn always
                msg = (
                    f"must_keep column '{col}' is not present in X and "
                    f"cannot be added (it will be missing from output)."
                )
                warnings.warn(
                    f"StepSelectDomainConstraints: {msg}",
                    UserWarning,
                    stacklevel=2,
                )
                violations.append(msg)

        # --- 5. Monotonicity metadata & error check -------------------------
        # Store all monotonic annotations unconditionally
        mono_inc = list(self.monotonic_increasing)
        mono_dec = list(self.monotonic_decreasing)

        # If on_violation='error' and a monotonic column was removed by forbidden
        forbidden_set = set(self.forbidden)
        mono_forbidden_inc = [c for c in mono_inc if c in forbidden_set]
        mono_forbidden_dec = [c for c in mono_dec if c in forbidden_set]
        mono_forbidden = mono_forbidden_inc + mono_forbidden_dec

        if self.on_violation == "error" and mono_forbidden:
            raise ValueError(
                f"StepSelectDomainConstraints: the following column(s) have "
                f"monotonicity annotations but are in forbidden: "
                f"{mono_forbidden}. Cannot enforce monotonicity contract."
            )

        # Record violation for columns that ended up removed from candidates
        # but were present in X (so user can track what happened)
        original_set = set(candidates)
        final_set = set(selected)
        removed_cols = original_set - final_set
        for col in sorted(removed_cols):
            if col in forbidden_set:
                violations.append(f"Column '{col}' was removed because it is in forbidden.")

        # --- 6. Finalise fitted state using object.__setattr__ ---------------
        # (dataclasses with frozen=False allow direct attribute assignment, but
        #  we mirror the replace() pattern from autocorr_filter for consistency)
        from dataclasses import replace as _replace

        fitted = _replace(self)
        object.__setattr__(fitted, "_selected_features", selected)
        object.__setattr__(fitted, "_monotonic_increasing", mono_inc)
        object.__setattr__(fitted, "_monotonic_decreasing", mono_dec)
        object.__setattr__(fitted, "_violations", violations)
        object.__setattr__(fitted, "_is_fitted", True)
        return fitted

    # ------------------------------------------------------------------
    # bake
    # ------------------------------------------------------------------

    def bake(self, X: "pd.DataFrame") -> "pd.DataFrame":  # noqa: N803
        """
        Apply the fitted constraint gate to *X*.

        Parameters
        ----------
        X : pd.DataFrame
            Data to transform.

        Returns
        -------
        pd.DataFrame
            *X* with only the selected feature columns retained.
            The outcome column (if present in X) is always preserved.

        Raises
        ------
        sklearn.exceptions.NotFittedError
            If called before ``prep``.
        ValueError
            If ``on_violation='error'`` and any violations were recorded
            during ``prep``.
        """
        from sklearn.exceptions import NotFittedError

        if self.skip:
            return X

        if not self._is_fitted:
            raise NotFittedError(
                "StepSelectDomainConstraints has not been fitted. " "Call prep() before bake()."
            )

        # Emit or raise violations
        if self._violations:
            if self.on_violation == "warn":
                for msg in self._violations:
                    warnings.warn(
                        f"StepSelectDomainConstraints: {msg}",
                        UserWarning,
                        stacklevel=2,
                    )
            elif self.on_violation == "error":
                raise ValueError(
                    "StepSelectDomainConstraints: constraint violations "
                    "occurred during prep:\n  " + "\n  ".join(self._violations)
                )

        # Identify outcome column in X (if present)
        outcome_col: Optional[str] = getattr(X, "attrs", {}).get("outcome", None)

        # Build keep list: selected features + outcome (if in X)
        keep = [c for c in self._selected_features if c in X.columns]
        if outcome_col and outcome_col in X.columns and outcome_col not in keep:
            keep.append(outcome_col)

        # Preserve original column order from X where possible
        ordered_keep = [c for c in X.columns if c in keep]
        # Append any selected features not in original order (edge case)
        for c in keep:
            if c not in ordered_keep:
                ordered_keep.append(c)

        return X[ordered_keep].copy()

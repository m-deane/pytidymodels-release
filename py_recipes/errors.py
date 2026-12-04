"""Typed errors raised by py_recipes."""

from __future__ import annotations


class MissingOutcomeError(ValueError):
    """A supervised recipe step was prepped on a frame that has no outcome.

    Supervised steps (those with ``is_supervised`` true) fit against the
    outcome column. Prepping them on predictors only used to be a silent
    no-op or a late, unrelated failure; ``Recipe.prep`` now stops with this
    error before the step runs. It subclasses ``ValueError`` so existing
    ``except ValueError`` handlers keep working.
    """


__all__ = ["MissingOutcomeError"]

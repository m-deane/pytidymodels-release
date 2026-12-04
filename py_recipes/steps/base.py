"""Base contract for recipe steps (ARCH-02).

This module defines :class:`Step`, a lightweight mixin that recipe-step classes
may inherit from to *declare* whether they are supervised (i.e. require the
outcome column during ``prep`` / ``bake``).

Background
----------
``py_workflows.workflow._step_is_supervised`` historically determined whether a
step needed the outcome by consulting a hand-maintained ~70-entry allowlist of
class names (``_SUPERVISED_STEP_TYPE_NAMES``). That is fragile: a newly added
supervised step that is *omitted* from the allowlist silently produces wrong
results (the workflow strips the outcome before prep, so the step trains on the
wrong frame or raises).

ARCH-02 replaces the forward-direction guesswork with a *declared* contract. A
step sets the class attribute ``is_supervised = True`` and the workflow trusts
it directly via ``getattr(step, "is_supervised", None)`` — falling back to the
allowlist only for steps that have not yet adopted the attribute. This module
is the recipes-domain half of that contract; the workflow-side ``getattr`` check
already exists.

Usage
-----
Recipe steps are plain ``@dataclass`` classes, so the contract is exposed as a
*plain class attribute* (not a dataclass field) to avoid perturbing each step's
generated ``__init__`` signature. A step can either inherit from :class:`Step`::

    @dataclass
    class StepSelectStability(Step):
        is_supervised = True
        ...

or simply set the bare class attribute without inheriting (the workflow only
uses ``getattr``)::

    @dataclass
    class StepHStat:
        is_supervised = True
        ...

Both forms are equivalent from the workflow's perspective. Inheriting from
:class:`Step` additionally gives access to the read-only ``requires_outcome``
alias.
"""

from __future__ import annotations

from typing import ClassVar


class Step:
    """Base mixin declaring the supervised/outcome contract for a recipe step.

    Class attributes
    ----------------
    is_supervised : bool
        ``True`` if the step requires the outcome column to be present during
        ``prep`` (and possibly ``bake``). Unsupervised steps leave this at the
        default ``False``. ``py_workflows`` reads this attribute to decide
        whether to retain the outcome column when preparing the recipe.

    Notes
    -----
    - Declared as a non-annotated ``ClassVar`` so subclasses decorated with
      ``@dataclass`` do **not** treat it as a constructor field.
    - ``requires_outcome`` is provided as a read-only alias for callers/tests
      that prefer the more explicit name; it always mirrors ``is_supervised``.
    """

    #: Whether the step needs the outcome column during prep/bake.
    is_supervised: ClassVar[bool] = False

    @property
    def requires_outcome(self) -> bool:
        """Alias for :attr:`is_supervised` (read-only).

        Provided so downstream code that reads either spelling resolves to the
        same declared value. Always equal to ``self.is_supervised``.
        """
        return bool(self.is_supervised)


__all__ = ["Step"]

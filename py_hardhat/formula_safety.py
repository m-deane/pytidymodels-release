"""
formula_safety: Allowlist-based validation for formulaic/patsy formula strings.

WHY THIS EXISTS — THE THREAT
-----------------------------
formulaic (and patsy) evaluate the right-hand side of a formula as Python
expressions.  Specifically, any ``I(...)`` wrapper is passed directly to
``eval()``, so a formula like::

    y ~ I(__import__("os").system("rm -rf /"))

executes arbitrary code on the server the moment ``model_matrix(formula, data)``
is called.  The py-tidymodels dashboard accepts formula strings over HTTP from
end-users and passes them to ``mold()`` without sanitisation, making this a
remote-code-execution vector in the absence of process isolation.

DEFENCE STRATEGY
----------------
Token-level allowlisting is simpler and more robust than trying to block known
bad patterns.  We tokenise the formula with Python's ``tokenize`` module (which
gives the same token stream the Python parser would use) and permit only:

* Identifiers that are present in ``allowed_columns`` plus the two
  formulaic/patsy wrapper functions ``C`` and ``Q``.
* The standard formula operators: ``~  +  -  :  *  .  (  )``
* Numeric literals (integer and float).
* Whitespace and comment/newline pseudo-tokens (ignored by the grammar).

EXPLICITLY REJECTED
-------------------
* ``I(...)``  — formulaic's eval gateway.
* Any token containing ``__`` (dunder) — guards against ``__import__``,
  ``__builtins__``, attribute-traversal chains, etc.
* Attribute access: a ``.`` that sits *between* two identifiers in the token
  stream (e.g. ``os.system``). The formula dot (``y ~ .``) appears as a lone
  ``OP`` token; attribute access produces ``NAME . NAME``, which is detectable
  from the token sequence.
* Bracket indexing (``[`` / ``]``) — not needed by formulaic.
* Any identifier that is *not* in ``allowed_columns`` and is not one of the
  two permitted wrapper functions (``C``, ``Q``).

TWO GUARDS, TWO JOBS
--------------------
``validate_formula`` / ``check_formula`` above are the *strict* guard for a
trust boundary (HTTP route, MCP tool): no ``I()``, no function calls at all.

``check_formula_expressions`` is the *library-level* guard that ``mold()``
runs on every formula.  It keeps the documented transformations working
(``I(x1**2)``, ``log(x)``, ``C(cat)``, ``poly(x, 2)`` ...) and refuses
everything else that formulaic would hand to ``eval``.  It uses formulaic's
own parser to split the formula into factors (parsing evaluates nothing) and
then inspects the Python ``ast`` of each factor formulaic would evaluate.
``allow_unsafe_formulas()`` switches it off for a block of trusted code.
"""

from __future__ import annotations

import ast
import contextlib
import contextvars
import difflib
import functools
import io
import tokenize
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

# Operators that formulaic / patsy formulas legitimately use.
_ALLOWED_OPS = frozenset({"~", "+", "-", ":", "*", ".", "(", ")"})

# Identifiers that are always allowed regardless of column names.
_ALLOWED_FUNC_NAMES = frozenset({"C", "Q"})

# Token types from the tokenize module (Python 3.8+).
_TT_NAME = tokenize.NAME
_TT_NUMBER = tokenize.NUMBER
_TT_OP = tokenize.OP
_TT_NEWLINE = tokenize.NEWLINE
_TT_NL = tokenize.NL
_TT_COMMENT = tokenize.COMMENT
_TT_ENCODING = tokenize.ENCODING
_TT_ENDMARKER = tokenize.ENDMARKER
_TT_STRING = tokenize.STRING

_IGNORED_TYPES = frozenset({_TT_NEWLINE, _TT_NL, _TT_COMMENT, _TT_ENCODING, _TT_ENDMARKER})


def validate_formula(formula: str, allowed_columns: List[str]) -> None:
    """Validate a formulaic formula string against a strict allowlist.

    Raises ``ValueError`` with a descriptive message if the formula contains
    anything potentially dangerous or structurally unexpected.  Returns
    ``None`` (silently) when the formula is safe.

    Args:
        formula: The formula string to validate, e.g. ``"y ~ x1 + x2"``.
        allowed_columns: Column names that are permitted to appear as
            identifiers in the formula.  Typically the full list of columns
            in the training DataFrame.

    Raises:
        ValueError: If the formula contains a forbidden construct (``I(...)``,
            dunder tokens, attribute access, bracket indexing, or an unknown
            identifier) or if tokenisation fails entirely.

    Examples:
        >>> validate_formula("y ~ x1 + x2", ["y", "x1", "x2"])  # passes silently
        >>> validate_formula("y ~ x1 + C(cat)", ["y", "x1", "cat"])  # passes silently
        >>> validate_formula('y ~ I(x1**2)', ["y", "x1"])  # raises ValueError
        ValueError: ...
        >>> validate_formula('y ~ I(__import__("os"))', ["y"])  # raises ValueError
        ValueError: ...
    """
    allowed_ids = frozenset(allowed_columns) | _ALLOWED_FUNC_NAMES

    # Tokenise using Python's own tokeniser for accuracy.
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(formula).readline))
    except tokenize.TokenError as exc:
        raise ValueError(
            f"Formula could not be parsed: {exc}. "
            f"Ensure parentheses are balanced and the formula is well-formed."
        ) from exc

    # Walk the token list, keeping a look-behind for attribute-access detection.
    prev_type: int = _TT_ENDMARKER
    prev_string: str = ""

    for tok_type, tok_string, tok_start, _tok_end, _line in tokens:
        if tok_type in _IGNORED_TYPES:
            continue

        # --- Dunder guard (applies to every token type) ---
        if "__" in tok_string:
            raise ValueError(
                f"Formula contains a dunder sequence at {tok_start}: {tok_string!r}. "
                f"Dunder identifiers are forbidden in formulas to prevent code execution."
            )

        if tok_type == _TT_NAME:
            # Attribute access: previous token was also a NAME and the token
            # *before that* was a "." operator.  We detect it here as:
            # current is NAME, and the previous meaningful token was OP "."
            # after another NAME.  Track via prev_type/prev_string.
            if prev_type == _TT_OP and prev_string == ".":
                raise ValueError(
                    f"Formula contains attribute access at {tok_start}: "
                    f"...{tok_string!r}. Attribute access is forbidden in formulas."
                )

            # Explicitly reject I() — formulaic's eval gateway.
            if tok_string == "I":
                raise ValueError(
                    f"Formula uses I() at {tok_start}, which causes formulaic to "
                    f"evaluate its argument as arbitrary Python code. "
                    f"Remove the I() wrapper, or express the transformation as a "
                    f"pre-computed column in your DataFrame."
                )

            # Reject any unknown identifier.
            if tok_string not in allowed_ids:
                raise ValueError(
                    f"Formula contains unknown identifier {tok_string!r} at "
                    f"{tok_start}. Allowed identifiers are the dataset column "
                    f"names plus C() and Q(). If this is a column name, ensure "
                    f"it is present in allowed_columns."
                )

        elif tok_type == _TT_OP:
            # Bracket indexing is not a valid formula construct.
            if tok_string in ("[", "]"):
                raise ValueError(
                    f"Formula contains bracket indexing {tok_string!r} at "
                    f"{tok_start}. Bracket indexing is not permitted in formulas."
                )

            # All other operators must be in the allowlist.
            if tok_string not in _ALLOWED_OPS:
                raise ValueError(
                    f"Formula contains disallowed operator {tok_string!r} at "
                    f"{tok_start}. Allowed operators: {sorted(_ALLOWED_OPS)}."
                )

        elif tok_type == _TT_NUMBER:
            # Numeric literals are always fine (e.g. "-1" to suppress intercept).
            pass

        elif tok_type == _TT_STRING:
            # String literals appear legitimately inside Q("col name with spaces").
            # We still need to check the string content for dunders.
            # (The outer "__" guard above handles tok_string itself, but the
            # string value is wrapped in quotes, so check the inner text too.)
            inner = tok_string.strip("\"'")
            if "__" in inner:
                raise ValueError(
                    f"Formula string literal at {tok_start} contains a dunder "
                    f"sequence: {tok_string!r}."
                )
            # The inner value should be a column name.
            if inner not in allowed_ids:
                raise ValueError(
                    f"Formula string literal {tok_string!r} at {tok_start} does "
                    f"not match any allowed column name."
                )

        else:
            # Any other token type (bytes, ellipsis, etc.) is unexpected.
            raise ValueError(
                f"Formula contains an unexpected token of type "
                f"{tokenize.tok_name.get(tok_type, tok_type)!r}: "
                f"{tok_string!r} at {tok_start}."
            )

        prev_type = tok_type
        prev_string = tok_string


@dataclass(frozen=True)
class FormulaFinding:
    """One problem found by :func:`check_formula`."""

    code: str
    token: str
    position: tuple
    message: str
    suggestion: Optional[str] = None


def check_formula(formula: str, allowed_columns: List[str]) -> List[FormulaFinding]:
    """Non-raising companion to :func:`validate_formula`.

    Applies the same allowlist rules but collects *every* problem instead of
    stopping at the first, and suggests the nearest valid column for an unknown
    identifier so a caller (for example an agent) can correct and retry.
    An empty list means ``validate_formula`` would pass silently.

    Finding codes: ``unparseable``, ``dunder``, ``attribute_access``,
    ``eval_gateway`` (``I()``), ``unknown_identifier``, ``bracket_indexing``,
    ``disallowed_operator``, ``unknown_string_literal``, ``unexpected_token``.
    """
    allowed_ids = frozenset(allowed_columns) | _ALLOWED_FUNC_NAMES
    findings: List[FormulaFinding] = []

    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(formula).readline))
    except tokenize.TokenError as exc:
        return [
            FormulaFinding(
                "unparseable",
                formula,
                (1, 0),
                f"Formula could not be parsed: {exc}. Check that parentheses are balanced.",
            )
        ]

    def nearest(name: str) -> Optional[str]:
        close = difflib.get_close_matches(name, [c for c in allowed_columns], n=1, cutoff=0.6)
        return close[0] if close else None

    prev_type: int = _TT_ENDMARKER
    prev_string: str = ""
    for tok_type, tok_string, tok_start, _tok_end, _line in tokens:
        if tok_type in _IGNORED_TYPES:
            continue
        if "__" in tok_string:
            findings.append(
                FormulaFinding(
                    "dunder", tok_string, tok_start, "Dunder sequences are forbidden in formulas."
                )
            )
            prev_type, prev_string = tok_type, tok_string
            continue
        if tok_type == _TT_NAME:
            if prev_type == _TT_OP and prev_string == ".":
                findings.append(
                    FormulaFinding(
                        "attribute_access",
                        tok_string,
                        tok_start,
                        "Attribute access is forbidden in formulas.",
                    )
                )
            if tok_string == "I":
                findings.append(
                    FormulaFinding(
                        "eval_gateway",
                        tok_string,
                        tok_start,
                        "I() makes formulaic evaluate its argument as Python code; "
                        "use a pre-computed column instead.",
                    )
                )
            elif tok_string not in allowed_ids:
                findings.append(
                    FormulaFinding(
                        "unknown_identifier",
                        tok_string,
                        tok_start,
                        f"{tok_string!r} is not a column in the data (allowed: dataset "
                        f"columns plus C() and Q()).",
                        nearest(tok_string),
                    )
                )
        elif tok_type == _TT_OP:
            if tok_string in ("[", "]"):
                findings.append(
                    FormulaFinding(
                        "bracket_indexing",
                        tok_string,
                        tok_start,
                        "Bracket indexing is not permitted in formulas.",
                    )
                )
            elif tok_string not in _ALLOWED_OPS:
                findings.append(
                    FormulaFinding(
                        "disallowed_operator",
                        tok_string,
                        tok_start,
                        f"Operator {tok_string!r} is not allowed; use one of "
                        f"{sorted(_ALLOWED_OPS)}.",
                    )
                )
        elif tok_type == _TT_NUMBER:
            pass
        elif tok_type == _TT_STRING:
            inner = tok_string.strip("\"'")
            if "__" in inner:
                findings.append(
                    FormulaFinding(
                        "dunder",
                        tok_string,
                        tok_start,
                        "Dunder sequences are forbidden in formula string literals.",
                    )
                )
            elif inner not in allowed_ids:
                findings.append(
                    FormulaFinding(
                        "unknown_string_literal",
                        tok_string,
                        tok_start,
                        f"String literal {tok_string!r} does not match any column name.",
                        nearest(inner),
                    )
                )
        else:
            findings.append(
                FormulaFinding(
                    "unexpected_token",
                    tok_string,
                    tok_start,
                    f"Unexpected token of type {tokenize.tok_name.get(tok_type, tok_type)!r}.",
                )
            )
        prev_type, prev_string = tok_type, tok_string
    return findings


# ---------------------------------------------------------------------------
# Library-level guard: allow-list for the factors formulaic evaluates as Python
# ---------------------------------------------------------------------------


class UnsafeFormulaError(ValueError):
    """A formula contains an expression that ``mold()`` refuses to evaluate.

    Raised by :func:`check_formula_expressions` (and so by ``mold()``,
    ``ModelSpec.fit`` and ``Workflow.fit``) *before* formulaic evaluates
    anything.  Subclasses ``ValueError`` so existing ``except ValueError``
    handlers around a fit keep working.
    """


# formulaic's own transforms (``formulaic.transforms.TRANSFORMS`` in 1.2.x,
# including the patsy-compatibility shims) plus the pure builtins that already
# worked in a formula.  A fixed list on purpose: a transform added by a later
# formulaic release is not trusted until it is reviewed and added here.
_SAFE_FUNCTIONS = frozenset(
    {
        # formulaic transforms
        "I",
        "C",
        "Q",
        "center",
        "scale",
        "standardize",
        "poly",
        "bs",
        "cs",
        "cr",
        "cc",
        "lag",
        "hashed",
        "log",
        "log10",
        "log2",
        "exp",
        "exp2",
        "exp10",
        # contrast classes (used as ``C(cat, Treatment(reference="b"))``)
        "Treatment",
        "Sum",
        "Helmert",
        "Diff",
        "Poly",
        # pure builtins
        "abs",
        "round",
        "min",
        "max",
        "sum",
        "pow",
        "len",
    }
)

# Contrast codings may also be passed uncalled: ``C(cat, Sum)``.
_SAFE_CONTRAST_NAMES = frozenset({"Treatment", "Sum", "Helmert", "Diff", "Poly"})

# ``contr.<name>`` -- formulaic's ContrastsRegistry.
_SAFE_CONTR_ATTRS = frozenset({"treatment", "sum", "helmert", "diff", "poly", "SAS", "custom"})

# ``np.<name>(...)``: element-wise maths and reductions only.  ``np`` is the
# one module formulaic puts in the evaluation context; everything else on it
# (``np.load``, ``np.save``, ``np.lib`` ...) stays out of reach.
_SAFE_NP_FUNCTIONS = frozenset(
    {
        "log",
        "log10",
        "log2",
        "log1p",
        "exp",
        "exp2",
        "expm1",
        "sqrt",
        "cbrt",
        "abs",
        "absolute",
        "fabs",
        "sin",
        "cos",
        "tan",
        "arcsin",
        "arccos",
        "arctan",
        "arctan2",
        "sinh",
        "cosh",
        "tanh",
        "arcsinh",
        "arccosh",
        "arctanh",
        "power",
        "square",
        "sign",
        "floor",
        "ceil",
        "round",
        "rint",
        "trunc",
        "minimum",
        "maximum",
        "fmin",
        "fmax",
        "clip",
        "where",
        "isnan",
        "isfinite",
        "isinf",
        "nan_to_num",
        "mod",
        "remainder",
        "reciprocal",
        "negative",
        "hypot",
        "deg2rad",
        "rad2deg",
        "logical_and",
        "logical_or",
        "logical_not",
        "logical_xor",
        "min",
        "max",
        "sum",
        "mean",
        "median",
        "std",
        "var",
        "nanmin",
        "nanmax",
        "nansum",
        "nanmean",
        "nanmedian",
        "nanstd",
        "nanvar",
    }
)
_SAFE_NP_CONSTANTS = frozenset({"pi", "e", "nan", "inf", "euler_gamma"})

_SAFE_CONSTANT_TYPES = (bool, int, float, complex, str, type(None))

_ALLOWED_SUMMARY = (
    "Allowed in an evaluated term: column names of the data (also `quoted` and "
    'Q("quoted")), number and string literals, arithmetic / comparison / boolean '
    "operators, and calls to I, C, Q, poly, bs, cs, cr, cc, center, scale, standardize, "
    "lag, hashed, log, log10, log2, exp, exp2, exp10, abs, round, min, max, sum, pow, len, "
    "np.<maths function> (np.log, np.sqrt, np.where, ...) and contrasts "
    "(contr.<name>, Treatment, Sum, Helmert, Diff, Poly)."
)

_OPT_OUT_HINT = (
    "Compute the value as a column of the data before fitting, or, if the formula "
    "comes from a source you trust, fit inside `with py_hardhat.allow_unsafe_formulas():` "
    "to skip this check."
)

_unsafe_formulas_allowed: contextvars.ContextVar = contextvars.ContextVar(
    "py_hardhat_unsafe_formulas_allowed", default=False
)


@contextlib.contextmanager
def allow_unsafe_formulas() -> Iterator[None]:
    """Let ``mold()`` evaluate any formula expression inside the ``with`` block.

    Inside the block :func:`check_formula_expressions` is skipped, so a formula
    is evaluated by formulaic exactly as before the check existed -- including
    arbitrary function calls.  Use it only for formula strings you wrote or
    otherwise trust; never around a formula that came from a user, a file or a
    network request.

    The switch is a ``contextvars.ContextVar``: it applies to the current
    thread / asyncio task only, is restored on exit (also after an exception),
    and nests.  It is **not** inherited by other threads or by worker
    processes, so combine it with ``n_jobs=1``.

    Examples:
        >>> with allow_unsafe_formulas():
        ...     molded = mold("y ~ x1.shift(1)", data)
    """
    token = _unsafe_formulas_allowed.set(True)
    try:
        yield
    finally:
        _unsafe_formulas_allowed.reset(token)


def unsafe_formulas_allowed() -> bool:
    """Whether the caller is inside an :func:`allow_unsafe_formulas` block."""
    return bool(_unsafe_formulas_allowed.get())


def check_formula_expressions(formula: str, data_columns: Iterable[Any]) -> None:
    """Refuse formula terms that would run arbitrary Python when evaluated.

    formulaic evaluates every factor that is not a plain column lookup or a
    literal (``I(...)``, ``log(x)``, ``{x + 1}``, ``C(cat)`` ...) with
    ``eval``.  This function parses ``formula`` with formulaic's own parser
    (which evaluates nothing), and for each such factor walks its Python
    ``ast`` and allows only:

    * names that are columns of the data (also backtick-quoted);
    * number and string literals, lists / tuples / dicts of allowed values;
    * arithmetic, bitwise, comparison and boolean operators, ``a if c else b``;
    * calls to formulaic's transforms (``I``, ``C``, ``Q``, ``poly``, ``bs``,
      ``cs``, ``cr``, ``cc``, ``center``, ``scale``, ``standardize``, ``lag``,
      ``hashed``, ``log``, ``log10``, ``log2``, ``exp``, ``exp2``, ``exp10``),
      to ``abs`` / ``round`` / ``min`` / ``max`` / ``sum`` / ``pow`` / ``len``,
      to ``np.<maths function>``, and contrast codings (``contr.<name>``,
      ``Treatment``, ``Sum``, ``Helmert``, ``Diff``, ``Poly``), with positional
      and keyword arguments that themselves pass these rules.

    Everything else is refused: any other call, attribute access (including
    methods of a column such as ``x.shift(1)``), names that are not columns,
    subscripts, lambdas, comprehensions, f-strings, starred arguments,
    assignment expressions.

    Plain terms (``x1``, ``x1:x2``, ``.``, ``- 1``, ``(a + b)**2``) are column
    lookups and are not inspected.  The check is skipped inside
    :func:`allow_unsafe_formulas`.

    Args:
        formula: Formula string as given to ``mold()``.
        data_columns: Column names of the data the formula will be applied to.

    Raises:
        UnsafeFormulaError: A factor contains a construct outside the
            allow-list.  The message names the factor and the reason.
        Exception: A formula formulaic itself cannot parse raises formulaic's
            own error (``mold()`` reports it as ``Failed to parse formula``).

    Examples:
        >>> check_formula_expressions("y ~ x1 + I(x1**2) + log(x2)", ["y", "x1", "x2"])
        >>> check_formula_expressions('y ~ I(__import__("os").system("x"))', ["y"])
        Traceback (most recent call last):
        ...
        py_hardhat.formula_safety.UnsafeFormulaError: ...
    """
    if unsafe_formulas_allowed():
        return
    columns = tuple(c for c in data_columns if isinstance(c, str))
    problem = _first_unsafe_expression(formula, columns)
    if problem is not None:
        expr, reason = problem
        raise UnsafeFormulaError(
            f"Formula term `{expr}` is not allowed: {reason}. {_ALLOWED_SUMMARY} {_OPT_OUT_HINT}"
        )


@functools.lru_cache(maxsize=512)
def _first_unsafe_expression(formula: str, columns: Tuple[str, ...]) -> Optional[Tuple[str, str]]:
    """Return ``(factor expression, reason)`` for the first refused factor, else ``None``.

    Cached on the formula string and column tuple: a resampling or nested fit
    molds the same formula against the same columns many times.
    """
    from formulaic import Formula
    from formulaic.utils.code import sanitize_variable_names
    from formulaic.utils.structured import Structured

    # `.` needs to know the available variables; nothing here is evaluated.
    parsed = Formula(formula, _context={"__formulaic_variables_available__": list(columns)})
    parts = parsed._flatten() if isinstance(parsed, Structured) else [parsed]

    column_set = frozenset(columns)
    seen = set()
    for part in parts:
        for term in part:
            for factor in term.factors:
                if factor.eval_method.value in ("lookup", "literal"):
                    # Resolved by name / ast.literal_eval; never executed.
                    continue
                expr = factor.expr
                if expr in seen:
                    continue
                seen.add(expr)
                # Mirror formulaic's stateful_eval: `quoted names` become
                # identifiers, recorded in ``aliases`` (new name -> original).
                aliases: Dict[str, str] = {}
                python_expr = sanitize_variable_names(expr, {}, aliases)
                tree = ast.parse(python_expr, mode="eval")
                reason = _unsafe_node_reason(tree.body, column_set, aliases)
                if reason is not None:
                    return expr, reason
    return None


def _is_column(name: str, columns: frozenset, aliases: Dict[str, str]) -> bool:
    return name in columns or aliases.get(name) in columns


def _unsafe_node_reason(
    node: ast.AST, columns: frozenset, aliases: Dict[str, str]
) -> Optional[str]:
    """Reason ``node`` (or a descendant) is refused, or ``None`` when all of it is allowed."""

    def check_all(nodes: Iterable[Optional[ast.AST]]) -> Optional[str]:
        for child in nodes:
            if child is None:
                continue
            reason = _unsafe_node_reason(child, columns, aliases)
            if reason is not None:
                return reason
        return None

    if isinstance(node, ast.Constant):
        if isinstance(node.value, _SAFE_CONSTANT_TYPES):
            return None
        return f"literal of type {type(node.value).__name__} is not permitted"

    if isinstance(node, ast.Name):
        if _is_column(node.id, columns, aliases) or node.id in _SAFE_CONTRAST_NAMES:
            return None
        if "__" in node.id:
            return f"name `{node.id}` contains a double underscore"
        if node.id in _SAFE_FUNCTIONS:
            return f"function `{node.id}` may be called but not passed around as a value"
        close = difflib.get_close_matches(node.id, list(columns), n=1, cutoff=0.6)
        hint = f" (did you mean `{close[0]}`?)" if close else ""
        return f"name `{node.id}` is not a column of the data{hint}"

    if isinstance(node, ast.Attribute):
        # Only ``np.<constant>`` and ``contr.<coding>`` are values; ``np.<fn>``
        # is handled as the callee of a Call below.
        if isinstance(node.value, ast.Name):
            if node.value.id == "np" and node.attr in _SAFE_NP_CONSTANTS:
                return None
            if node.value.id == "contr" and node.attr in _SAFE_CONTR_ATTRS:
                return None
        return (
            f"attribute access `{_unparse(node)}` is not permitted "
            f"(only np.<maths function> calls, np.pi / np.e / np.nan / np.inf and contr.<name>)"
        )

    if isinstance(node, ast.Call):
        func = node.func
        if isinstance(func, ast.Name):
            if func.id not in _SAFE_FUNCTIONS:
                return f"call to `{func.id}` is not permitted"
        elif (
            isinstance(func, ast.Attribute)
            and isinstance(func.value, ast.Name)
            and (
                (func.value.id == "np" and func.attr in _SAFE_NP_FUNCTIONS)
                or (func.value.id == "contr" and func.attr in _SAFE_CONTR_ATTRS)
            )
        ):
            pass
        else:
            return f"call to `{_unparse(func)}` is not permitted"
        for arg in node.args:
            if isinstance(arg, ast.Starred):
                return "starred arguments (`*args`) are not permitted"
        for kw in node.keywords:
            if kw.arg is None:
                return "`**kwargs` arguments are not permitted"
            if "__" in kw.arg:
                return f"keyword `{kw.arg}` contains a double underscore"
        return check_all([*node.args, *(kw.value for kw in node.keywords)])

    if isinstance(node, ast.BinOp):
        return check_all([node.left, node.right])
    if isinstance(node, ast.UnaryOp):
        return check_all([node.operand])
    if isinstance(node, ast.BoolOp):
        return check_all(node.values)
    if isinstance(node, ast.Compare):
        return check_all([node.left, *node.comparators])
    if isinstance(node, ast.IfExp):
        return check_all([node.test, node.body, node.orelse])
    if isinstance(node, (ast.List, ast.Tuple)):
        return check_all(node.elts)
    if isinstance(node, ast.Dict):
        if any(key is None for key in node.keys):
            return "`**` unpacking in a dict literal is not permitted"
        return check_all([*node.keys, *node.values])

    return f"{_NODE_DESCRIPTIONS.get(type(node).__name__, type(node).__name__)} is not permitted"


_NODE_DESCRIPTIONS = {
    "Subscript": "subscripting (`x[...]`)",
    "Lambda": "a lambda",
    "ListComp": "a comprehension",
    "SetComp": "a comprehension",
    "DictComp": "a comprehension",
    "GeneratorExp": "a generator expression",
    "JoinedStr": "an f-string",
    "FormattedValue": "an f-string",
    "Starred": "a starred expression",
    "NamedExpr": "an assignment expression (`:=`)",
    "Await": "`await`",
    "Yield": "`yield`",
    "YieldFrom": "`yield from`",
    "Set": "a set literal",
    "Slice": "a slice",
}


def _unparse(node: ast.AST) -> str:
    try:
        return ast.unparse(node)
    except Exception:  # pragma: no cover - defensive; unparse handles every expr node
        return type(node).__name__


# ---------------------------------------------------------------------------
# Inline sanity check (runs when module is executed directly or imported by
# the test suite via a simple call).
# ---------------------------------------------------------------------------


def _run_sanity_checks() -> None:
    """Run minimal smoke tests — called by the test suite and ``python -m``."""
    # Should pass silently
    validate_formula("y ~ x1 + x2", ["y", "x1", "x2"])
    validate_formula("y ~ x1 + C(cat)", ["y", "x1", "cat"])
    validate_formula('y ~ Q("col name") + x1', ["y", "col name", "x1"])
    validate_formula("y ~ x1 - 1", ["y", "x1"])

    # Must raise
    _assert_raises('y ~ I(__import__("os"))', ["y"])
    _assert_raises("y ~ I(x1**2)", ["y", "x1"])
    _assert_raises("y ~ os.path", ["y", "os", "path"])
    _assert_raises("y ~ data[0]", ["y", "data"])
    _assert_raises("y ~ unknown_col", ["y"])


def _assert_raises(formula: str, allowed_columns: List[str]) -> None:
    try:
        validate_formula(formula, allowed_columns)
    except ValueError:
        return
    raise AssertionError(
        f"validate_formula({formula!r}, {allowed_columns!r}) should have raised ValueError"
    )


if __name__ == "__main__":
    _run_sanity_checks()
    print("All formula_safety sanity checks passed.")

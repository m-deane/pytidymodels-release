"""
Formula generation routes for building model formulas from predictor variables.
"""

from fastapi import APIRouter, HTTPException
from typing import List, Dict, Optional
from pydantic import BaseModel, Field
import pandas as pd
import logging
import re

from config import settings
from api.validation import validate_safe_id, validate_path_within_directory
from services.as_of import apply_as_of

router = APIRouter()
logger = logging.getLogger(__name__)


# ============================================================================
# Pydantic Models
# ============================================================================


class FormulaGenerateRequest(BaseModel):
    """Request to generate formula combinations."""
    outcome: str = Field(..., description="Outcome variable name")
    predictors: List[str] = Field(default_factory=list, description="List of predictor variables (combination/leave_out mode)")
    mode: str = Field("combination", description="Generation mode: 'combination', 'positional', or 'leave_out'")
    max_predictors: Optional[int] = Field(None, description="Maximum predictors per formula")
    min_predictors: int = Field(1, description="Minimum predictors per formula", ge=1)
    include_interactions: bool = Field(False, description="Add 2-way interaction terms")
    include_polynomials: bool = Field(False, description="Add polynomial terms")
    polynomial_degree: int = Field(2, description="Degree for polynomial terms", ge=2, le=4)
    predictor_positions: Optional[Dict[int, List[str]]] = Field(
        None, description="Positional mode: maps position number to candidate variables"
    )


class FormulaGenerateResult(BaseModel):
    """Result of formula generation."""
    formulas: List[str] = Field(..., description="Generated formula strings")
    count: int = Field(..., description="Number of formulas generated")


class FormulaValidateRequest(BaseModel):
    """Request to validate a formula against data columns."""
    formula: str = Field(..., description="Formula string to validate")
    data_file_id: Optional[str] = Field(None, description="Data file ID to validate against")
    columns: Optional[List[str]] = Field(None, description="Column names to validate against (alternative to data_file_id)")
    target: Optional[str] = Field(None, description="Expected target/outcome variable name")
    as_of: Optional[Dict] = Field(None, description="Optional vintage snapshot")
    date_column: Optional[str] = Field(None, description="Observation date column for as-of")
    group_column: Optional[str] = Field(None, description="Panel id column for as-of")


class FormulaValidateResult(BaseModel):
    """Result of formula validation."""
    valid: bool = Field(..., description="Whether the formula is valid")
    errors: List[str] = Field(default_factory=list, description="Validation error messages")
    warnings: List[str] = Field(default_factory=list, description="Validation warning messages")
    resolved_predictors: List[str] = Field(
        default_factory=list, description="Expanded predictor list (resolved from dot notation)"
    )
    parsed: Optional[Dict] = Field(None, description="Parsed formula components: outcome and predictors")


class FormulaTemplate(BaseModel):
    """A common formula template."""
    name: str
    formula: str
    description: str


# ============================================================================
# Constants
# ============================================================================


FORMULA_TEMPLATES = [
    FormulaTemplate(
        name="All Predictors",
        formula="y ~ .",
        description="Use all available columns as predictors",
    ),
    FormulaTemplate(
        name="Simple Additive",
        formula="y ~ x1 + x2",
        description="Simple additive model with two predictors",
    ),
    FormulaTemplate(
        name="Exclude Datetime",
        formula="y ~ . - datetime",
        description="All predictors excluding datetime columns",
    ),
    # Every template must pass the check /api/workflow/run applies to recipe
    # formulas (no I(), so no polynomial template: add a squared column with a
    # recipe step instead). The interaction is written with ':'.
    FormulaTemplate(
        name="With Interaction",
        formula="y ~ x1 + x2 + x1:x2",
        description="Additive model with a two-way interaction term",
    ),
]

_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _strict_formula_error(formula: str, columns: List[str]) -> Optional[str]:
    """The reason /api/workflow/run would refuse ``formula``, or None.

    Runs the same ``py_hardhat.formula_safety.validate_formula`` the run route
    runs on every recipe formula. With no columns to check names against,
    every name in the formula is taken as a column, so only the constructs the
    run route never accepts (``I()``, attribute access, indexing, dunder names)
    are reported.
    """
    from py_hardhat.formula_safety import validate_formula as strict_validate

    allowed = list(columns) if columns else _IDENTIFIER.findall(formula)
    try:
        strict_validate(formula, allowed)
    except ValueError as exc:
        return str(exc)
    return None


# ``I(a*b)`` as py_workflowsets writes a two-way interaction of two columns.
_GENERATED_INTERACTION = re.compile(r"I\(([^()*]+)\*([^()*]+)\)")

_POLYNOMIALS_REFUSED = (
    "Polynomial terms cannot be run by the dashboard: they are written as "
    "I(x**n), which /api/workflow/run refuses, and the run check accepts no "
    "other way to raise a column to a power in a formula. Turn off "
    "'include_polynomials' and add the powers with the step_poly recipe step."
)


def _runnable_interactions(formula: str) -> str:
    """Write each generated ``I(a*b)`` as ``a:b``.

    For two numeric columns both give the same single product column; the
    ``:`` form is the one the run check accepts.
    """
    return _GENERATED_INTERACTION.sub(
        lambda m: f"{m.group(1).strip()}:{m.group(2).strip()}", formula
    )


# ============================================================================
# Route Handlers
# ============================================================================


@router.post("/generate", response_model=FormulaGenerateResult)
async def generate_formulas(request: FormulaGenerateRequest) -> FormulaGenerateResult:
    """
    Generate formula combinations from predictor variables.

    Supports three modes:
    - combination: All subsets of predictors
    - positional: Cartesian product from position-mapped candidates
    - leave_out: Systematically leave out predictor variables

    Every formula returned passes the strict check `/api/workflow/run` and
    `/api/formula/validate` apply. Interactions are written `a:b`. Polynomial
    terms have no form that check accepts, so `include_polynomials` is a 400,
    and so is a request whose column names cannot be written in a runnable
    formula.
    """
    if request.include_polynomials:
        raise HTTPException(status_code=400, detail=_POLYNOMIALS_REFUSED)

    try:
        from py_workflowsets.formula_generator import (
            generate_formula_combinations,
            leave_out_formula_vars,
        )
    except ImportError:
        raise HTTPException(
            status_code=500,
            detail="py_workflowsets package is not installed or not available",
        )

    if request.mode not in ("combination", "positional", "leave_out"):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid mode '{request.mode}'. Must be 'combination', 'positional', or 'leave_out'",
        )

    try:
        if request.mode == "leave_out":
            if not request.predictors:
                raise HTTPException(
                    status_code=400,
                    detail="'predictors' is required for leave_out mode",
                )
            formulas = leave_out_formula_vars(
                outcome=request.outcome,
                predictors=request.predictors,
                max_predictors=request.max_predictors,
                min_predictors=request.min_predictors,
                include_interactions=request.include_interactions,
                include_polynomials=False,
            )

        elif request.mode == "positional":
            if not request.predictor_positions:
                raise HTTPException(
                    status_code=400,
                    detail="'predictor_positions' is required for positional mode",
                )
            formulas = generate_formula_combinations(
                outcome=request.outcome,
                predictor_positions=request.predictor_positions,
                include_interactions=request.include_interactions,
                include_polynomials=False,
            )

        else:  # combination
            if not request.predictors:
                raise HTTPException(
                    status_code=400,
                    detail="'predictors' is required for combination mode",
                )
            formulas = generate_formula_combinations(
                outcome=request.outcome,
                predictors=request.predictors,
                max_predictors=request.max_predictors,
                min_predictors=request.min_predictors,
                include_interactions=request.include_interactions,
                include_polynomials=False,
            )

        formulas = [_runnable_interactions(formula) for formula in formulas]
        columns = [request.outcome, *request.predictors]
        for candidates in (request.predictor_positions or {}).values():
            columns.extend(candidates)
        for formula in formulas:
            reason = _strict_formula_error(formula, columns)
            if reason is not None:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"The generated formula '{formula}' cannot be run by the "
                        f"dashboard: {reason}"
                    ),
                )

        logger.info(f"Generated {len(formulas)} formulas (mode={request.mode})")

        return FormulaGenerateResult(
            formulas=formulas,
            count=len(formulas),
        )

    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Formula generation failed: {e}")
        raise HTTPException(status_code=500, detail=f"Formula generation failed: {e}")


@router.post("/validate", response_model=FormulaValidateResult)
async def validate_formula(request: FormulaValidateRequest) -> FormulaValidateResult:
    """
    Validate a formula against data columns.

    Accepts columns directly via `columns` parameter, or loads them from
    a data file via `data_file_id`. Checks formula syntax, outcome existence,
    and predictor existence, and applies the strict formula check that
    `/api/workflow/run` applies, so a formula reported valid here is not
    refused there. Returns parsed components and warnings.
    """
    columns: List[str] = []

    # Get columns from request or file
    if request.columns:
        columns = request.columns
    elif request.data_file_id:
        # Validate the id before path construction to prevent traversal
        # (e.g. data_file_id="../../../../etc/passwd"). Only the .csv layout
        # is supported here; the previous raw-path fallback allowed reading
        # arbitrary extensionless files and has been removed.
        file_id = validate_safe_id(request.data_file_id, "data_file_id")
        data_path = settings.UPLOAD_DIR / f"{file_id}.csv"
        validate_path_within_directory(data_path, settings.UPLOAD_DIR)
        if not data_path.exists():
            raise HTTPException(
                status_code=404,
                detail=f"Data file not found: {request.data_file_id}",
            )
        try:
            if request.as_of:
                df = pd.read_csv(data_path)
                df, as_of_meta = apply_as_of(
                    df,
                    request.as_of,
                    date_column=request.date_column,
                    group_column=request.group_column,
                )
                columns = list(df.columns)
                vintage_column = (as_of_meta or {}).get("vintage_column")
                if vintage_column and vintage_column != request.date_column:
                    columns = [col for col in columns if col != vintage_column]
            else:
                df = pd.read_csv(data_path, nrows=0)
                columns = list(df.columns)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to read data file: {e}")

    errors: List[str] = []
    warnings: List[str] = []
    resolved_predictors: List[str] = []

    # Parse formula: "outcome ~ predictor1 + predictor2 + ..."
    formula = request.formula.strip()

    # Syntax checks
    if not formula:
        errors.append("Formula is empty")
        return FormulaValidateResult(valid=False, errors=errors, warnings=warnings, resolved_predictors=[])

    if "~" not in formula:
        errors.append("Formula must contain '~' separating outcome from predictors (e.g., 'y ~ x1 + x2')")
        return FormulaValidateResult(valid=False, errors=errors, warnings=warnings, resolved_predictors=[])

    parts = formula.split("~", 1)
    outcome_str = parts[0].strip()
    rhs = parts[1].strip()

    # Validate outcome
    if not outcome_str:
        errors.append("No outcome variable specified before '~'")
    elif columns and outcome_str not in columns:
        errors.append(f"Outcome variable '{outcome_str}' not found in data columns")

    # Check RHS
    if not rhs:
        warnings.append("No predictors specified after '~' - formula has empty right-hand side")

    # Resolve predictors
    non_outcome_cols = [c for c in columns if c != outcome_str]

    # The run route refuses what this check refuses; report it here too.
    strict_error = _strict_formula_error(formula, columns)

    # Terms are joined by '+'; inside one, '-' removes what follows it.
    exclusions: List[str] = []
    all_columns = False
    for raw_term in rhs.split("+"):
        term, *removed = [part.strip() for part in raw_term.split("-")]
        exclusions.extend(part for part in removed if part)
        if not term:
            continue
        if term == ".":
            all_columns = True
            continue
        if term.startswith("I("):
            inner = term[2:-1] if term.endswith(")") else term[2:]
            for col in columns:
                if col in inner:
                    resolved_predictors.append(col)
            continue
        if not columns or term in columns:
            if columns:
                resolved_predictors.append(term)
            continue
        # A term that is not one column: an interaction (x1:x2, x1*x2), C(cat),
        # an intercept digit. The strict check has vouched for every name in it.
        compound = term.isdigit() or re.search(r"[:*/()]", term) is not None
        if strict_error is None and compound:
            resolved_predictors.extend(n for n in _IDENTIFIER.findall(term) if n in columns)
        else:
            errors.append(f"Predictor '{term}' not found in data columns")
    if all_columns:
        resolved_predictors = list(non_outcome_cols)
    resolved_predictors = [p for p in resolved_predictors if p not in exclusions]

    # An unknown name is already reported above as a missing outcome or predictor.
    if strict_error is not None and not (errors and "unknown identifier" in strict_error):
        errors.append(strict_error)

    # Deduplicate while preserving order
    seen = set()
    unique_predictors = []
    for p in resolved_predictors:
        if p not in seen:
            seen.add(p)
            unique_predictors.append(p)
    resolved_predictors = unique_predictors

    # Additional warnings
    if len(resolved_predictors) == 0 and rhs and rhs != "." and len(errors) == 0:
        warnings.append("No predictors resolved - formula may produce empty model matrix")

    if len(resolved_predictors) > 50:
        warnings.append(f"Large number of predictors ({len(resolved_predictors)}) may slow model fitting")

    valid = len(errors) == 0
    parsed = {
        "outcome": outcome_str,
        "predictors": resolved_predictors,
    }
    logger.info(f"Formula validation: valid={valid}, predictors={len(resolved_predictors)}")

    return FormulaValidateResult(
        valid=valid,
        errors=errors,
        warnings=warnings,
        resolved_predictors=resolved_predictors,
        parsed=parsed,
    )


@router.get("/templates", response_model=List[FormulaTemplate])
async def get_templates() -> List[FormulaTemplate]:
    """
    Return common formula templates.

    Provides starter templates for common formula patterns.
    """
    return FORMULA_TEMPLATES

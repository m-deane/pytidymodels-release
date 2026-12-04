"""
AI Workflow Setup Wizard routes.

Provides an endpoint that calls Claude to generate workflow configurations
based on a natural-language description of the modeling task, target variable,
and available columns. Returns structured workflow configs ready for the
UnifiedWorkflowBuilder to consume.
"""

import asyncio
import json
import logging
import os
from typing import Any, Dict, List, Optional, Union

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field
from slowapi import Limiter
from slowapi.util import get_remote_address

from config import settings
from services.wizard_prompt import (
    SYSTEM_PROMPT,
    build_wizard_prompt,
    validate_wizard_response,
)

limiter = Limiter(key_func=get_remote_address)

router = APIRouter(prefix="/wizard", tags=["Wizard"])
logger = logging.getLogger(__name__)


# ============================================================================
# Pydantic Models
# ============================================================================


class WizardGenerateRequest(BaseModel):
    """Request payload for the AI Workflow Setup Wizard."""

    description: str = Field(
        ...,
        min_length=10,
        max_length=2000,
        description="Natural-language description of the modeling task",
    )
    target: str = Field(
        ...,
        min_length=1,
        max_length=256,
        description="Name of the outcome/target column",
    )
    columns: List[str] = Field(
        default_factory=list,
        max_length=200,
        description="All available column names in the dataset (max 200)",
    )
    date_column: Optional[str] = Field(
        None,
        max_length=256,
        description="Name of the date/datetime column, if any",
    )
    group_column: Optional[str] = Field(
        None,
        max_length=256,
        description="Name of the grouping column for panel/nested data, if any",
    )
    max_workflows: int = Field(
        default=5,
        ge=2,
        le=8,
        description="Maximum number of workflow configurations to generate (2–8)",
    )


class WizardStepConfig(BaseModel):
    """A single recipe step configuration."""

    type: str = Field(..., description="Step type name, e.g. 'step_normalize'")
    columns: Union[List[str], str] = Field(
        ...,
        description="Column selector string ('all_numeric_predictors') or list of column names",
    )
    params: Dict[str, Any] = Field(
        default_factory=dict,
        description="Optional step parameters",
    )


class WizardModelConfig(BaseModel):
    """Model type and engine selection."""

    type: str = Field(..., description="Model type, e.g. 'boost_tree'")
    engine: str = Field(..., description="Engine name, e.g. 'xgboost'")


class WizardWorkflowConfig(BaseModel):
    """A single complete workflow configuration."""

    name: str = Field(..., description="Short descriptive workflow name")
    description: str = Field(..., description="1-2 sentence explanation of the approach")
    model: WizardModelConfig = Field(..., description="Model type and engine")
    recipe_steps: List[WizardStepConfig] = Field(
        default_factory=list,
        description="Ordered list of preprocessing recipe steps",
    )
    excluded_vars: List[str] = Field(
        default_factory=list,
        description="Column names to exclude from the workflow",
    )


class WizardGenerateResponse(BaseModel):
    """Response containing the generated workflow configurations."""

    workflows: List[WizardWorkflowConfig] = Field(
        ...,
        description="List of generated workflow configurations",
    )
    total: int = Field(..., description="Number of workflows generated")
    modeling_goal: str = Field(
        ...,
        description="Inferred modeling goal: regression, forecasting, or classification",
    )


# ============================================================================
# Route
# ============================================================================


@router.post("/generate", response_model=WizardGenerateResponse)
@limiter.limit(settings.RATE_LIMIT_EXECUTE)
async def generate_wizard_workflows(
    request: Request,
    body: WizardGenerateRequest,
) -> WizardGenerateResponse:
    """Generate workflow configurations using Claude AI.

    Accepts a natural-language description of the modeling task along with
    dataset metadata (target column, available columns, date/group columns)
    and returns 2–8 distinct workflow configurations ready for use in the
    UnifiedWorkflowBuilder.

    Requires the `anthropic` Python SDK and a valid `ANTHROPIC_API_KEY`
    environment variable.
    """
    # ── Dependency check ──────────────────────────────────────────────────
    try:
        import anthropic
    except ImportError:
        raise HTTPException(
            status_code=503,
            detail="Anthropic SDK not installed. Run: pip install anthropic",
        )

    from py_story.llm import DEFAULT_ANTHROPIC_MODEL

    # ── API key check ─────────────────────────────────────────────────────
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=503,
            detail="ANTHROPIC_API_KEY environment variable not set",
        )

    # ── Build prompt ──────────────────────────────────────────────────────
    user_prompt = build_wizard_prompt(
        description=body.description,
        target=body.target,
        columns=body.columns,
        date_column=body.date_column,
        group_column=body.group_column,
        max_workflows=body.max_workflows,
    )

    # ── Call Claude ───────────────────────────────────────────────────────
    # H7: the Anthropic SDK call is a blocking network request. Run it in a
    # thread pool so it doesn't stall the event loop (and defeat the
    # TimeoutMiddleware) for the duration of the API round-trip.
    try:
        client = anthropic.Anthropic(api_key=api_key)
        loop = asyncio.get_running_loop()
        message = await loop.run_in_executor(
            None,
            lambda: client.messages.create(
                model=DEFAULT_ANTHROPIC_MODEL,
                # Thinking tokens count against max_tokens; keep effort low and
                # leave room so the JSON answer is not truncated.
                max_tokens=8192,
                output_config={"effort": "low"},
                system=SYSTEM_PROMPT.format(max_workflows=body.max_workflows),
                messages=[{"role": "user", "content": user_prompt}],
            ),
        )
    except anthropic.AuthenticationError:
        logger.error("Anthropic API authentication failed — check ANTHROPIC_API_KEY")
        raise HTTPException(
            status_code=502,
            detail="AI service authentication failed. Check that ANTHROPIC_API_KEY is valid.",
        )
    except anthropic.RateLimitError:
        logger.error("Anthropic API rate limit exceeded")
        raise HTTPException(
            status_code=429,
            detail="AI service rate limit exceeded. Please try again later.",
        )
    except anthropic.APIError as e:
        # Log the status code only — never include the raw exception message, which
        # may contain request headers that include the Authorization / x-api-key value.
        status_code = getattr(e, "status_code", "unknown")
        logger.error(f"Anthropic API error (status={status_code})")
        raise HTTPException(
            status_code=502,
            detail="AI service error. Please try again.",
        )

    # ── Extract text from response ────────────────────────────────────────
    # Skip thinking blocks: take the first block that carries text.
    response_text = next(
        (b.text for b in (message.content or []) if isinstance(getattr(b, "text", None), str)),
        "",
    )
    logger.debug(f"Claude raw response ({len(response_text)} chars): {response_text[:500]}")

    # ── Strip markdown code fences if present ────────────────────────────
    # Claude occasionally wraps the JSON in ```json ... ``` despite the prompt
    # instructions. Strip fences before parsing so we don't fail on a valid
    # response that merely has cosmetic wrapping.
    stripped = response_text.strip()
    if stripped.startswith("```"):
        # Remove the opening fence (```json or ```) and the closing fence
        lines = stripped.splitlines()
        # Drop first line (```json / ```) and last line (```) if they are fences
        inner_lines = lines[1:] if len(lines) > 1 else lines
        if inner_lines and inner_lines[-1].strip() == "```":
            inner_lines = inner_lines[:-1]
        stripped = "\n".join(inner_lines)
    response_text = stripped

    # ── Parse JSON ────────────────────────────────────────────────────────
    try:
        data = json.loads(response_text)
    except json.JSONDecodeError as exc:
        logger.error(f"Claude returned invalid JSON: {exc}\nRaw: {response_text[:1000]}")
        raise HTTPException(
            status_code=502,
            detail="AI returned invalid JSON",
        )

    # ── Validate response ─────────────────────────────────────────────────
    is_valid, errors = validate_wizard_response(
        data,
        columns=body.columns,
        target=body.target,
        max_workflows=body.max_workflows,
    )
    if not is_valid:
        logger.error(f"Wizard response validation failed: {errors}")
        raise HTTPException(
            status_code=422,
            detail=f"Invalid AI response: {errors}",
        )

    # ── Build response objects ────────────────────────────────────────────
    # validate_wizard_response() has already filtered out unrecognised step types
    # in-place on data["workflows"], so we just iterate over what remains.
    # Built inside a try so an odd-but-parsed shape yields 422, not a 500.
    try:
        workflows: List[WizardWorkflowConfig] = []
        for wf in data["workflows"]:
            recipe_steps = [
                WizardStepConfig(
                    type=step["type"],
                    columns=step.get("columns", "all_predictors"),
                    params=step.get("params", {}),
                )
                for step in wf.get("recipe_steps", [])
            ]

            workflows.append(
                WizardWorkflowConfig(
                    name=wf["name"],
                    description=wf["description"],
                    model=WizardModelConfig(
                        type=wf["model"]["type"],
                        engine=wf["model"]["engine"],
                    ),
                    recipe_steps=recipe_steps,
                    excluded_vars=wf.get("excluded_vars", []),
                )
            )

        modeling_goal: str = data.get("modeling_goal", "regression")
        response = WizardGenerateResponse(
            workflows=workflows,
            total=len(workflows),
            modeling_goal=modeling_goal,
        )
    except Exception as exc:
        logger.error(f"Wizard response could not be built: {type(exc).__name__}: {exc}")
        raise HTTPException(
            status_code=422,
            detail=f"Invalid AI response: {type(exc).__name__}",
        )

    logger.info(
        f"Wizard generated {len(workflows)} workflows "
        f"(goal={modeling_goal}, target={body.target})"
    )

    return response

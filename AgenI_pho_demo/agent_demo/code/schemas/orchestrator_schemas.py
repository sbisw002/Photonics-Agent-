"""
Schemas for the Stage C sensitivity-check orchestrator.

The orchestrator takes a SensitivityTask describing what to vary and at what
nominal point, asks the LLM to produce a SweepPlan, dispatches the plan to
the FEM sweep harness, then asks the LLM to produce an AssessmentSummary
from the results. Everything is bundled into a SensitivityReport with full
provenance for audit.

LLM outputs (SweepPlan, AssessmentSummary) are JSON-validated against these
schemas before being trusted. Validation failures trigger a retry with the
error message included in the prompt.
"""
from datetime import datetime
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field, field_validator

from schemas.sweep_schemas import FEMSweepResult


class SensitivityTask(BaseModel):
    """
    Input to the orchestrator: a sensitivity-check task in natural+structured form.

    The orchestrator will ask the LLM to plan a small sweep that varies the
    `swept_parameter` around the nominal value within the given bounds, holding
    all other parameters at their nominal values. The LLM picks the specific
    sweep points; this schema bounds the parameter space.
    """

    task_name: str = Field(
        ...,
        description="Short identifier for this task; used in output filenames."
    )
    description: str = Field(
        ...,
        description="Plain-English description of the sensitivity question, "
                    "e.g. 'How does κ vary with ±20 nm gap variations around "
                    "the nominal design?'"
    )

    # Nominal design point
    nominal_waveguide_width_nm: float = Field(default=500, gt=0)
    nominal_waveguide_height_nm: float = Field(default=220, gt=0)
    nominal_gap_nm: float = Field(default=200, gt=0)
    nominal_wavelength_nm: float = Field(default=1550, gt=0)

    # Which parameter to sweep
    swept_parameter: str = Field(
        ...,
        description="One of: 'gap_nm', 'waveguide_width_nm', "
                    "'waveguide_height_nm', 'wavelength_nm'."
    )
    sweep_min: float = Field(
        ..., gt=0,
        description="Lower bound for the swept parameter."
    )
    sweep_max: float = Field(
        ..., gt=0,
        description="Upper bound for the swept parameter."
    )
    n_points_min: int = Field(
        default=3, ge=2, le=10,
        description="Minimum number of sweep points the LLM should produce."
    )
    n_points_max: int = Field(
        default=7, ge=2, le=20,
        description="Maximum number of sweep points the LLM should produce."
    )

    @field_validator('swept_parameter')
    @classmethod
    def valid_parameter(cls, v):
        allowed = {'gap_nm', 'waveguide_width_nm', 'waveguide_height_nm', 'wavelength_nm'}
        if v not in allowed:
            raise ValueError(f"swept_parameter must be one of {allowed}; got '{v}'")
        return v

    @field_validator('sweep_max')
    @classmethod
    def max_above_min(cls, v, info):
        if 'sweep_min' in info.data and v <= info.data['sweep_min']:
            raise ValueError(f"sweep_max ({v}) must be > sweep_min ({info.data['sweep_min']})")
        return v


class SweepPlan(BaseModel):
    """
    LLM-produced sweep plan: a list of values for the swept parameter,
    plus a brief rationale.

    The orchestrator combines these values with the nominal values for the
    other parameters from the SensitivityTask to construct FEMCrossSectionInput
    specs. The LLM does NOT produce full specs — only the values for the swept
    parameter — to reduce its chance of error.
    """

    swept_parameter: str = Field(
        ...,
        description="Must match the task's swept_parameter."
    )
    swept_values: list[float] = Field(
        ..., min_length=2,
        description="Specific values to use for the swept parameter, in increasing order."
    )
    rationale: str = Field(
        ...,
        description="Brief 1-2 sentence rationale for these choices."
    )

    @field_validator('swept_values')
    @classmethod
    def values_increasing(cls, v):
        for i in range(1, len(v)):
            if v[i] <= v[i-1]:
                raise ValueError(f"swept_values must be in strictly increasing order; "
                                 f"index {i-1}={v[i-1]} >= index {i}={v[i]}")
        return v


class AssessmentVerdict(str, Enum):
    """LLM's overall judgment on the sensitivity result."""
    LOW_SENSITIVITY = "low_sensitivity"      # κ varies <10% over the swept range
    MODERATE_SENSITIVITY = "moderate_sensitivity"  # 10-30% variation
    HIGH_SENSITIVITY = "high_sensitivity"    # >30% variation
    INCONCLUSIVE = "inconclusive"            # data quality issues; can't judge


class AssessmentSummary(BaseModel):
    """
    LLM-produced assessment of the sweep results.

    The LLM is given the per-point κ values and asked to: identify the min/max
    κ, compute the relative variation, classify into low/moderate/high
    sensitivity, and write a brief 2-4 sentence prose summary.

    Numerical extractions (min/max) are validated by the orchestrator against
    the actual sweep data — if the LLM reports a number not in the sweep results,
    we catch and retry.
    """

    kappa_min_per_um: float = Field(
        ..., gt=0,
        description="Smallest κ observed in the sweep."
    )
    kappa_max_per_um: float = Field(
        ..., gt=0,
        description="Largest κ observed in the sweep."
    )
    relative_variation: float = Field(
        ..., ge=0,
        description="(κ_max - κ_min) / κ_nominal, where κ_nominal is the value "
                    "at the swept parameter's nominal point (or the midpoint if "
                    "nominal is outside the sweep range)."
    )
    verdict: AssessmentVerdict = Field(
        ...,
        description="Overall sensitivity classification."
    )
    prose_summary: str = Field(
        ...,
        description="2-4 sentence prose summary of the result. NOTE: after the "
                    "orchestrator runs its deterministic cross-checks, this "
                    "field is replaced with a templated summary generated from "
                    "the corrected numeric fields, so it never contains the "
                    "LLM's own (possibly wrong) arithmetic. The LLM's original "
                    "prose is preserved verbatim in llm_prose_raw for audit."
    )
    llm_prose_raw: Optional[str] = Field(
        default=None,
        description="The LLM's original, UNTRUSTED prose summary, preserved "
                    "verbatim for provenance. The orchestrator copies the "
                    "model's prose here before overwriting prose_summary with "
                    "a deterministic templated version. None on fresh LLM "
                    "output (before the orchestrator processes it) and on "
                    "older artifacts produced before templated prose existed."
    )

# Multi-step refinement fields (Phase 9 Stage C+).
    # When refinement_recommended is True, the orchestrator may run a
    # second sweep with the narrower range. The orchestrator verifies
    # the proposed range via structural and physical cross-checks
    # before accepting; if any check fails, refinement_recommended is
    # overridden to False with a warning.
    refinement_recommended: bool = Field(
        default=False,
        description="Whether the LLM recommends a refinement sweep "
                    "with a narrower range around a high-sensitivity region."
    )
    refinement_rationale: str = Field(
        default="",
        description="Brief explanation of why refinement is recommended "
                    "(required to be non-empty if refinement_recommended is True)."
    )
    refinement_range_min: Optional[float] = Field(
        default=None,
        description="Lower bound of the proposed refinement range. "
                    "Required if refinement_recommended is True. Must be "
                    "strictly inside the current level's range."
    )
    refinement_range_max: Optional[float] = Field(
        default=None,
        description="Upper bound of the proposed refinement range. "
                    "Required if refinement_recommended is True. Must be "
                    "strictly inside the current level's range and greater "
                    "than refinement_range_min."
    )



class SensitivityReport(BaseModel):
    """
    Complete report from the orchestrator: task + plan + sweep + assessment
    + provenance.

    This is the artifact that gets saved to disk for the engineer to review
    and that downstream agents (verifier, memo-writer in later stages) can
    consume.
    """

    task: SensitivityTask
    plan: SweepPlan
    sweep_result: FEMSweepResult
    assessment: AssessmentSummary
    orchestrator_start_time: datetime
    orchestrator_end_time: datetime
    total_elapsed_seconds: float = Field(..., ge=0)
    llm_model: str = Field(
        ...,
        description="The Ollama model name used (e.g. 'qwen2.5:7b')."
    )
    llm_call_count: int = Field(
        ..., ge=1,
        description="Total number of LLM calls (including retries)."
    )
class RefinementLevel(BaseModel):
    """
    One level of analysis in a multi-step sensitivity check:
    a plan, the resulting sweep, the assessment, and any cross-check
    warnings emitted at this level. Level 0 is the initial sweep on
    the original task range; levels 1, 2, 3 are successive refinements.
    """
    level: int = Field(
        ..., ge=0, le=3,
        description="Level index: 0 for initial sweep, 1-3 for refinements. "
                    "Hard cap at 3 (N=3) for bounded recursion."
    )
    range_min: float = Field(
        ..., gt=0,
        description="Lower bound of the swept parameter range at this level."
    )
    range_max: float = Field(
        ..., gt=0,
        description="Upper bound of the swept parameter range at this level."
    )
    plan: SweepPlan
    sweep_result: "FEMSweepResult"
    assessment: AssessmentSummary
    cross_check_warnings: list[str] = Field(
        default_factory=list,
        description="WARNING lines emitted by deterministic cross-checks "
                    "at this level. Empty list means all checks passed."
    )


class TerminationReason(str, Enum):
    """Why the multi-step orchestrator stopped recursing."""
    LLM_DECLINED = "llm_declined"
    DEPTH_CAP = "depth_cap"
    CONVERGED = "converged"
    INVALID_SUBSET = "invalid_subset"
    LOW_SENSITIVITY_GUARD = "low_sensitivity_guard"
    BELOW_MIN_WIDTH = "below_min_width"


class MultiStepSensitivityReport(BaseModel):
    """
    Top-level output of the multi-step orchestrator. The single-shot
    (no-refinement) case is a degenerate instance with
    len(levels) == 1 and termination_reason == LLM_DECLINED.

    Backward compat: the original SensitivityReport schema is preserved
    for loading prior JSON artifacts; new runs produce this type.
    """
    task: SensitivityTask
    levels: list[RefinementLevel] = Field(
        ..., min_length=1, max_length=4,
        description="Sequence of analysis levels. Minimum 1 (initial sweep "
                    "only), maximum 4 (initial + 3 refinements)."
    )
    termination_reason: TerminationReason
    orchestrator_start_time: datetime
    orchestrator_end_time: datetime
    total_elapsed_seconds: float = Field(..., ge=0)
    llm_model: str
    llm_call_count: int = Field(
        ..., ge=2,
        description="Total LLM calls across all levels (each level is 2 calls: "
                    "plan + assess). Minimum 2 for single-level case."
    )


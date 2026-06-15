"""
Prompt templates and example responses for the Stage C orchestrator.

Two LLM calls per orchestration:
  1. PLAN: given a SensitivityTask, produce a SweepPlan
  2. ASSESS: given a SweepPlan + sweep results, produce an AssessmentSummary

Design philosophy for 7B-class models:
  - Concrete roles ("you are a photonic component verification engineer")
  - Bounded numerical asks (pick N values in a known range)
  - Examples of the target output structure
  - No expectation of physics reasoning from first principles —
    just structured choices and summarization of given data
"""
import sys
from pathlib import Path

# Make schemas importable
sys.path.insert(0, str(Path(__file__).parent.parent))

from typing import Optional
from schemas.orchestrator_schemas import (
    SensitivityTask, SweepPlan,
    AssessmentSummary, AssessmentVerdict,
)
from schemas.sweep_schemas import FEMSweepResult


# ============================================================
# PLAN PROMPTS
# ============================================================

PLAN_SYSTEM_PROMPT = """You are an assistant for photonic-component verification.
Your job is to help plan finite-element-method (FEM) parameter sweeps for
silicon-photonic directional couplers.

When asked to plan a sweep, you choose specific numerical values for the
swept parameter within bounds the user provides. You do NOT design the
coupler or reason about its physics — you only choose sweep points that
densely and evenly cover the requested range.

You always respond with valid JSON only. No prose outside the JSON object."""


def build_plan_user_prompt(task: SensitivityTask) -> str:
    """Construct the user prompt for the planning LLM call."""
    return f"""Task: {task.description}

Sweep specification:
  - Parameter to sweep: {task.swept_parameter}
  - Lower bound: {task.sweep_min}
  - Upper bound: {task.sweep_max}
  - Nominal value (the design center): {_get_nominal(task)}
  - Number of sweep points: between {task.n_points_min} and {task.n_points_max}

Pick a list of sweep values that:
  - Are within [sweep_min, sweep_max] (inclusive)
  - Are in strictly increasing order
  - Include or straddle the nominal value (so it's clear how κ varies on both sides)
  - Are roughly evenly spaced unless there's a reason to cluster

Return your choices and a brief rationale."""


def _get_nominal(task: SensitivityTask) -> float:
    """Get the nominal value for the swept parameter from the task."""
    mapping = {
        'gap_nm': task.nominal_gap_nm,
        'waveguide_width_nm': task.nominal_waveguide_width_nm,
        'waveguide_height_nm': task.nominal_waveguide_height_nm,
        'wavelength_nm': task.nominal_wavelength_nm,
    }
    return mapping[task.swept_parameter]


def build_plan_example(task: SensitivityTask) -> SweepPlan:
    """
    Construct an example SweepPlan with placeholder values matching the task's
    swept_parameter. The orchestrator passes this to call_llm_for_json so the
    model sees a concrete example of the output structure.

    The example uses 5 evenly-spaced values across the requested range as a
    sensible default; the model is free to pick differently.
    """
    n_example = 5
    step = (task.sweep_max - task.sweep_min) / (n_example - 1)
    example_values = [
        round(task.sweep_min + i * step, 2)
        for i in range(n_example)
    ]
    return SweepPlan(
        swept_parameter=task.swept_parameter,
        swept_values=example_values,
        rationale=f"Five values evenly spaced across the [{task.sweep_min}, "
                  f"{task.sweep_max}] range, covering the nominal point.",
    )


# ============================================================
# ASSESSMENT PROMPTS
# ============================================================

ASSESS_SYSTEM_PROMPT = """You are an assistant for photonic-component verification.
Your job is to summarize the results of a finite-element-method (FEM)
sensitivity sweep on a silicon-photonic directional coupler.

You are given a table of sweep results (parameter values and the corresponding
coupling coefficient κ in units of inverse micrometers). Your job is to:
  - Report the minimum and maximum κ observed
  - Compute the relative variation (κ_max - κ_min) / κ_at_nominal
  - Classify the sensitivity as low (<10% variation), moderate (10-30%),
    high (>30%), or inconclusive (data quality issues)
  - Write a brief 2-4 sentence prose summary

You always respond with valid JSON only. No prose outside the JSON object."""


def build_assess_user_prompt(
    task: SensitivityTask,
    sweep_result: FEMSweepResult,
    current_level: int = 0,
    current_range_min: Optional[float] = None,
    current_range_max: Optional[float] = None,
) -> str:
    """
    Construct the user prompt for the assessment LLM call.

    current_level: 0 for initial sweep, 1-3 for refinements.
    current_range_min/max: the range covered by the current sweep. At level 0
        these default to the task's sweep_min/sweep_max; at level 1+ they
        are the narrower refinement range.
    """
    swept = task.swept_parameter
    nominal = _get_nominal(task)

    # Determine the current range (defaults to the task bounds at level 0)
    if current_range_min is None:
        current_range_min = task.sweep_min
    if current_range_max is None:
        current_range_max = task.sweep_max

    rows = []
    kappa_at_nominal = None
    for p in sweep_result.points:
        if not p.success or p.result is None:
            continue
        value = getattr(p.input_spec, swept)
        kappa = p.result.kappa_per_um
        rows.append((value, kappa))
        if abs(value - nominal) < 1e-6:
            kappa_at_nominal = kappa

    # Format as a simple table
    table_lines = [f"  {swept:>20} | kappa (per um)"]
    table_lines.append(f"  {'-' * 20}-+-{'-' * 14}")
    for value, kappa in rows:
        table_lines.append(f"  {value:>20.2f} | {kappa:.4f}")
    table_str = "\n".join(table_lines)

    nominal_note = (
        f"The nominal {swept} is {nominal}. "
        f"kappa at nominal = {kappa_at_nominal:.4f} per um."
        if kappa_at_nominal is not None
        else f"The nominal {swept} ({nominal}) is not in this sweep range; "
             f"use the value closest to nominal as kappa_at_nominal."
    )

    # Depth-aware framing for the refinement decision
    if current_level == 0:
        depth_note = (
            f"This is the initial sweep over [{current_range_min}, "
            f"{current_range_max}]."
        )
        refinement_guidance = (
            "After producing the verdict, decide whether a refinement sweep "
            "with a narrower range would be useful. If the verdict is "
            "high_sensitivity or moderate_sensitivity AND there is a "
            "visible region of steeper kappa change, set "
            "refinement_recommended=True and propose a refinement_range "
            "that is a strict subset of the current range, centered on the "
            "steepest region. If the verdict is low_sensitivity, set "
            "refinement_recommended=False. The refinement range must be at "
            "least 5 units wide (5 nm for gap or width sweeps, 2 nm for "
            "wavelength sweeps)."
        )
    else:
        depth_note = (
            f"This is refinement level {current_level} of 3. The current "
            f"narrower range is [{current_range_min}, {current_range_max}]. "
            f"You arrived here because a previous level identified this "
            f"region as warranting closer examination."
        )
        refinement_guidance = (
            f"Because this is already refinement level {current_level}, "
            f"the bar for recommending further refinement is higher. Only "
            f"set refinement_recommended=True if this narrower sweep "
            f"reveals a NEW feature (e.g., a steep gradient in only part "
            f"of the current range) that warrants further zoom-in. If the "
            f"kappa values in this range are smooth and monotone, set "
            f"refinement_recommended=False even if the verdict is "
            f"high_sensitivity. The deeper we are, the less useful "
            f"further refinement becomes."
        )

    return f"""Original task: {task.description}

{depth_note}

Sweep results at this level ({len(rows)} successful points):
{table_str}

{nominal_note}

Produce an AssessmentSummary with:
  - kappa_min_per_um: smallest kappa in the table
  - kappa_max_per_um: largest kappa in the table
  - relative_variation: (kappa_max - kappa_min) / kappa_at_nominal
  - verdict: one of "low_sensitivity", "moderate_sensitivity",
    "high_sensitivity", "inconclusive"
  - prose_summary: 2-4 sentences summarizing the result
  - refinement_recommended: bool (see guidance below)
  - refinement_rationale: brief reason if refinement_recommended is True,
    empty string otherwise
  - refinement_range_min and refinement_range_max: the proposed narrower
    range if refinement_recommended is True, both null otherwise

Verdict thresholds: relative_variation <0.10 -> low; 0.10-0.30 -> moderate;
>0.30 -> high. Use "inconclusive" only if fewer than 3 successful points
or the data looks inconsistent (non-monotonic kappa where it should be smooth).

Refinement guidance: {refinement_guidance}"""


def build_assess_example(
    task: SensitivityTask,
    sweep_result: FEMSweepResult,
    current_level: int = 0,
    current_range_min: Optional[float] = None,
    current_range_max: Optional[float] = None,
) -> AssessmentSummary:
    """
    Construct an example AssessmentSummary with placeholder values.

    Numerical values are derived from the actual sweep so they're realistic.
    The refinement fields are populated with a sensible example proposal
    centered on the current range; the LLM is free to set
    refinement_recommended=False if the data does not warrant refinement.
    """
    successful_kappas = [
        p.result.kappa_per_um for p in sweep_result.points
        if p.success and p.result is not None
    ]
    k_min = min(successful_kappas) if successful_kappas else 0.01
    k_max = max(successful_kappas) if successful_kappas else 0.10

    # Resolve current range (defaults to the task bounds at level 0)
    if current_range_min is None:
        current_range_min = task.sweep_min
    if current_range_max is None:
        current_range_max = task.sweep_max

    # Construct a sensible example refinement range:
    # centered on the middle of the current range, half its width.
    range_center = (current_range_min + current_range_max) / 2.0
    range_half_width = (current_range_max - current_range_min) / 4.0
    example_refinement_min = round(range_center - range_half_width, 2)
    example_refinement_max = round(range_center + range_half_width, 2)

    # Compute a realistic example relative variation from the actual data,
    # so the prose example uses concrete numbers (not "X to Y, Z%").
    if k_max > 0:
        example_rel_var = (k_max - k_min) / ((k_min + k_max) / 2.0)
    else:
        example_rel_var = 0.20
    example_rel_var_pct = example_rel_var * 100.0

    return AssessmentSummary(
        kappa_min_per_um=k_min,
        kappa_max_per_um=k_max,
        relative_variation=example_rel_var,
        verdict=AssessmentVerdict.MODERATE_SENSITIVITY,
        prose_summary=(
            f"Across the swept range, kappa varied from {k_min:.4f} to "
            f"{k_max:.4f} per um, a relative change of "
            f"{example_rel_var_pct:.1f} percent. This represents moderate "
            f"sensitivity for this design; tighter dimensional control "
            f"may be warranted."
        ),
        refinement_recommended=True,
        refinement_rationale=(
            f"The kappa values show a smooth gradient across "
            f"[{current_range_min}, {current_range_max}]; a refinement "
            f"over the central region would resolve the steepest part."
        ),
        refinement_range_min=example_refinement_min,
        refinement_range_max=example_refinement_max,
    )

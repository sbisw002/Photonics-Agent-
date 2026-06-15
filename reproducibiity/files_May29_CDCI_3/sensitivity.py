"""
Stage C orchestrator: single-shot sensitivity-check workflow.

The orchestrator takes a SensitivityTask and returns a SensitivityReport
through exactly two LLM calls and one sweep dispatch:

  1. PLAN: LLM produces a SweepPlan (which values to sweep)
  2. DISPATCH: Stage B harness runs the sweep
  3. ASSESS: LLM produces an AssessmentSummary from the sweep results
  4. BUNDLE: assemble everything into a SensitivityReport with provenance

All LLM calls validate against typed schemas. On validation failure, one
retry is attempted with the error message included in the new prompt.
If both attempts fail, the orchestrator raises — no silent corruption.

The orchestrator writes three artifacts:
  - logs/sensitivity_{task_name}.json     : full report (typed)
  - logs/sensitivity_{task_name}_llm.log  : all LLM prompts+responses
  - outputs/fem_sweep_{task_name}.csv     : the sweep CSV (via Stage B)
"""
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

from schemas.fem_schemas import FEMCrossSectionInput
from schemas.sweep_schemas import FEMSweepRequest
from schemas.orchestrator_schemas import (
    SensitivityTask, SweepPlan,
    AssessmentSummary, AssessmentVerdict,
    SensitivityReport,
    RefinementLevel, TerminationReason, MultiStepSensitivityReport,
)
from specialists.fem_sweep import run_fem_sweep
from orchestrator.llm_client import call_llm_for_json
from orchestrator.prompts import (
    PLAN_SYSTEM_PROMPT, build_plan_user_prompt, build_plan_example,
    ASSESS_SYSTEM_PROMPT, build_assess_user_prompt, build_assess_example,
)


# ============================================================
# Deterministic templated prose (prose-drift fix)
# ============================================================
#
# The numeric cross-checks correct kappa extrema, relative variation, and the
# verdict against ground truth. The LLM's prose_summary, however, was never
# checked and could still contain the model's own (wrong) arithmetic. Since a
# summary of already-corrected numbers has a single correct form -- there is no
# judgment left once the numbers are fixed -- we generate the prose
# deterministically from the corrected fields and preserve the model's original
# prose verbatim in llm_prose_raw for audit. This keeps prose in the
# verified-deterministic half of the system rather than the trusted-LLM half.

_VERDICT_PHRASE = {
    AssessmentVerdict.LOW_SENSITIVITY: "low sensitivity",
    AssessmentVerdict.MODERATE_SENSITIVITY: "moderate sensitivity",
    AssessmentVerdict.HIGH_SENSITIVITY: "high sensitivity",
    AssessmentVerdict.INCONCLUSIVE: "an inconclusive result",
}

_VERDICT_IMPLICATION = {
    AssessmentVerdict.LOW_SENSITIVITY:
        "The design is robust to variation in this parameter over the range "
        "examined; no tighter process control is indicated on this basis.",
    AssessmentVerdict.MODERATE_SENSITIVITY:
        "Tighter dimensional control may be warranted depending on the "
        "coupling tolerance budget.",
    AssessmentVerdict.HIGH_SENSITIVITY:
        "Tight dimensional control is warranted, as small variations in this "
        "parameter produce large changes in the coupling coefficient.",
    AssessmentVerdict.INCONCLUSIVE:
        "The sweep data did not support a clear sensitivity classification; "
        "re-running with more points or a cleaner range is advised.",
}


def build_templated_prose(
    assessment: AssessmentSummary,
    swept_parameter: str,
    units: str = "nm",
) -> str:
    """
    Compose a deterministic prose summary from the corrected assessment fields.

    Pure function: depends only on the (already cross-checked) numeric fields
    and verdict on `assessment`, never on the LLM's own prose or arithmetic.
    Safe to call after the numeric cross-checks have run. The wording mirrors
    the structured numbers exactly, so by construction it cannot drift from
    them.
    """
    kmin = assessment.kappa_min_per_um
    kmax = assessment.kappa_max_per_um
    rel_pct = assessment.relative_variation * 100.0
    verdict_phrase = _VERDICT_PHRASE.get(assessment.verdict, "an unclassified result")
    implication = _VERDICT_IMPLICATION.get(assessment.verdict, "")

    sentences = [
        f"Across the swept {swept_parameter} range, the coupling coefficient "
        f"kappa ranged from {kmin:.4f} to {kmax:.4f} per um, a relative "
        f"variation of {rel_pct:.1f} percent against the nominal value.",
        f"This corresponds to {verdict_phrase}.",
    ]
    if implication:
        sentences.append(implication)

    if assessment.refinement_recommended and (
        assessment.refinement_range_min is not None
        and assessment.refinement_range_max is not None
    ):
        sentences.append(
            f"A refinement sweep over "
            f"[{assessment.refinement_range_min:g}, "
            f"{assessment.refinement_range_max:g}] {units} is recommended to "
            f"resolve the region of steepest change."
        )

    return " ".join(sentences)


def _apply_templated_prose(
    assessment: AssessmentSummary,
    swept_parameter: str,
    units: str = "nm",
) -> None:
    """
    Replace assessment.prose_summary with a deterministic templated summary,
    preserving the LLM's original prose verbatim in assessment.llm_prose_raw.

    Idempotent guard: if llm_prose_raw is already set we do not overwrite it,
    so re-processing a report does not lose the true original prose.
    """
    if assessment.llm_prose_raw is None:
        assessment.llm_prose_raw = assessment.prose_summary
    assessment.prose_summary = build_templated_prose(
        assessment, swept_parameter, units=units
    )


def run_sensitivity_check(
    task: SensitivityTask,
    model: str = "qwen2.5:7b",
    output_dir: Optional[Path] = None,
    log_dir: Optional[Path] = None,
    n_workers: int = 1,
    verbose: bool = True,
) -> SensitivityReport:
    """Run the full sensitivity-check orchestration loop."""
    project_root = Path(__file__).parent.parent.parent
    if output_dir is None:
        output_dir = project_root / "outputs"
    if log_dir is None:
        log_dir = project_root / "logs"
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    llm_log_path = log_dir / f"sensitivity_{task.task_name}_llm.log"
    report_path = log_dir / f"sensitivity_{task.task_name}.json"

    start_time = datetime.now()
    total_llm_calls = 0

    # STAGE 1: PLAN
    if verbose:
        print(f"[orchestrator] Task: {task.task_name}")
        print(f"[orchestrator] Description: {task.description}")
        print("[orchestrator] Stage 1/3: LLM planning the sweep...")

    plan, n_plan_calls = call_llm_for_json(
        model=model,
        system_prompt=PLAN_SYSTEM_PROMPT,
        user_prompt=build_plan_user_prompt(task),
        response_schema=SweepPlan,
        example_response=build_plan_example(task),
        log_path=llm_log_path,
    )
    total_llm_calls += n_plan_calls

    if plan.swept_parameter != task.swept_parameter:
        raise RuntimeError(
            f"LLM produced plan for parameter '{plan.swept_parameter}' "
            f"but task asked for '{task.swept_parameter}'."
        )
    for v in plan.swept_values:
        if not (task.sweep_min <= v <= task.sweep_max):
            raise RuntimeError(
                f"LLM produced sweep value {v} outside bounds "
                f"[{task.sweep_min}, {task.sweep_max}]."
            )
    n = len(plan.swept_values)
    if not (task.n_points_min <= n <= task.n_points_max):
        raise RuntimeError(
            f"LLM produced {n} sweep values; task requires "
            f"between {task.n_points_min} and {task.n_points_max}."
        )

    if verbose:
        print(f"[orchestrator]   Plan: {n} points in {plan.swept_parameter}: "
              f"{plan.swept_values}")
        print(f"[orchestrator]   Rationale: {plan.rationale}")
        print(f"[orchestrator]   ({n_plan_calls} LLM call(s))")

    # STAGE 2: DISPATCH SWEEP
    if verbose:
        print("[orchestrator] Stage 2/3: Running FEM sweep...")

    specs = []
    for value in plan.swept_values:
        spec_kwargs = {
            'waveguide_width_nm': task.nominal_waveguide_width_nm,
            'waveguide_height_nm': task.nominal_waveguide_height_nm,
            'gap_nm': task.nominal_gap_nm,
            'wavelength_nm': task.nominal_wavelength_nm,
        }
        spec_kwargs[task.swept_parameter] = value
        specs.append(FEMCrossSectionInput(**spec_kwargs))

    sweep_request = FEMSweepRequest(
        specs=specs,
        sweep_name=task.task_name,
        description=f"Sensitivity sweep for '{task.task_name}': "
                    f"{task.swept_parameter} from {plan.swept_values[0]} "
                    f"to {plan.swept_values[-1]}",
        n_workers=n_workers,
    )
    sweep_result = run_fem_sweep(
        sweep_request,
        output_dir=output_dir,
        log_dir=log_dir,
        verbose=verbose,
    )

    if sweep_result.success_rate < 0.5:
        raise RuntimeError(
            f"Sweep success rate too low ({sweep_result.success_rate * 100:.1f}%) "
            f"to proceed with assessment."
        )

    # STAGE 3: ASSESS
    if verbose:
        print("[orchestrator] Stage 3/3: LLM assessing results...")

    assessment, n_assess_calls = call_llm_for_json(
        model=model,
        system_prompt=ASSESS_SYSTEM_PROMPT,
        user_prompt=build_assess_user_prompt(task, sweep_result),
        response_schema=AssessmentSummary,
        example_response=build_assess_example(task, sweep_result),
        log_path=llm_log_path,
    )
    total_llm_calls += n_assess_calls

    # Cross-check 1 (existing): kappa_min and kappa_max should be the actual
    # extrema in the sweep data.
    actual_kappas_with_values = [
        (getattr(p.input_spec, task.swept_parameter), p.result.kappa_per_um)
        for p in sweep_result.points
        if p.success and p.result is not None
    ]
    actual_kappas = [k for _, k in actual_kappas_with_values]
    actual_kappa_min = min(actual_kappas)
    actual_kappa_max = max(actual_kappas)

    tolerance = 1e-4
    if abs(assessment.kappa_min_per_um - actual_kappa_min) > tolerance:
        if verbose:
            print(f"[orchestrator]   WARNING: LLM reported kappa_min={assessment.kappa_min_per_um:.4f} "
                  f"but actual kappa_min={actual_kappa_min:.4f}. Overriding with actual.")
        assessment.kappa_min_per_um = actual_kappa_min
    if abs(assessment.kappa_max_per_um - actual_kappa_max) > tolerance:
        if verbose:
            print(f"[orchestrator]   WARNING: LLM reported kappa_max={assessment.kappa_max_per_um:.4f} "
                  f"but actual kappa_max={actual_kappa_max:.4f}. Overriding with actual.")
        assessment.kappa_max_per_um = actual_kappa_max

    # Cross-check 2 (NEW, Option A): relative_variation = (k_max - k_min) / k_nominal
    nominal_value = {
        'gap_nm': task.nominal_gap_nm,
        'waveguide_width_nm': task.nominal_waveguide_width_nm,
        'waveguide_height_nm': task.nominal_waveguide_height_nm,
        'wavelength_nm': task.nominal_wavelength_nm,
    }[task.swept_parameter]

    closest_point = min(
        actual_kappas_with_values,
        key=lambda vk: (abs(vk[0] - nominal_value), vk[0]),
    )
    kappa_at_nominal = closest_point[1]

    actual_rel_var = (actual_kappa_max - actual_kappa_min) / kappa_at_nominal

    rel_var_tolerance = 0.01
    if abs(assessment.relative_variation - actual_rel_var) > rel_var_tolerance:
        if verbose:
            print(f"[orchestrator]   WARNING: LLM reported relative_variation="
                  f"{assessment.relative_variation:.4f} ({assessment.relative_variation*100:.1f}%) "
                  f"but actual={actual_rel_var:.4f} ({actual_rel_var*100:.1f}%). "
                  f"Overriding (kappa_at_nominal={kappa_at_nominal:.4f} "
                  f"at {task.swept_parameter}={closest_point[0]:.2f}).")
        assessment.relative_variation = actual_rel_var

    # Cross-check 3 (NEW, Option C): verdict follows from corrected variation.
    if actual_rel_var < 0.10:
        derived_verdict = AssessmentVerdict.LOW_SENSITIVITY
    elif actual_rel_var <= 0.30:
        derived_verdict = AssessmentVerdict.MODERATE_SENSITIVITY
    else:
        derived_verdict = AssessmentVerdict.HIGH_SENSITIVITY

    if (assessment.verdict != AssessmentVerdict.INCONCLUSIVE
            and assessment.verdict != derived_verdict):
        if verbose:
            print(f"[orchestrator]   WARNING: LLM verdict='{assessment.verdict.value}' "
                  f"inconsistent with corrected relative_variation "
                  f"{actual_rel_var*100:.1f}%. Overriding to "
                  f"'{derived_verdict.value}'.")
        assessment.verdict = derived_verdict

    # Prose cross-check: replace the LLM's (unverified) prose with a templated
    # summary built from the corrected numeric fields, preserving the original
    # prose in llm_prose_raw for audit.
    _apply_templated_prose(assessment, task.swept_parameter, units="nm")

    if verbose:
        print(f"[orchestrator]   Verdict: {assessment.verdict.value}")
        print(f"[orchestrator]   κ range: {assessment.kappa_min_per_um:.4f} - "
              f"{assessment.kappa_max_per_um:.4f} per μm "
              f"(relative variation: {assessment.relative_variation * 100:.1f}%)")
        print(f"[orchestrator]   Summary: {assessment.prose_summary}")
        print(f"[orchestrator]   ({n_assess_calls} LLM call(s))")

    # BUNDLE
    end_time = datetime.now()
    elapsed = (end_time - start_time).total_seconds()

    report = SensitivityReport(
        task=task,
        plan=plan,
        sweep_result=sweep_result,
        assessment=assessment,
        orchestrator_start_time=start_time,
        orchestrator_end_time=end_time,
        total_elapsed_seconds=elapsed,
        llm_model=model,
        llm_call_count=total_llm_calls,
    )

    with open(report_path, "w") as f:
        f.write(report.model_dump_json(indent=2))

    if verbose:
        print(f"[orchestrator] Complete. Total time: {elapsed:.1f}s, "
              f"{total_llm_calls} LLM call(s).")
        print(f"[orchestrator] Report: {report_path}")
        print(f"[orchestrator] LLM log: {llm_log_path}")

    return report


# ============================================================
# Multi-step orchestrator (Phase 9 Stage C+)
# ============================================================

# Minimum refinement-range width per swept parameter, in the parameter's
# native units. Below this width a zoom-in is physically meaningless
# (foundry CD tolerance, FEM mesh resolution).
MIN_REFINEMENT_WIDTH = {
    'gap_nm': 5.0,
    'waveguide_width_nm': 5.0,
    'waveguide_height_nm': 5.0,
    'wavelength_nm': 2.0,
}


def _check_refinement_recommendation(
    assessment: AssessmentSummary,
    task: SensitivityTask,
    current_range_min: float,
    current_range_max: float,
    warnings: list,
) -> Optional[TerminationReason]:
    """
    Verify the LLM's refinement recommendation against three guards:
      (1) Structural: range must be a strict subset of current range
      (2) Physical: width must meet the per-parameter minimum
      (3) Sensibility: don't refine a low_sensitivity verdict

    If any guard fails, sets assessment.refinement_recommended = False
    in place, appends a warning to warnings, and returns the matching
    TerminationReason. Otherwise returns None (recommendation accepted).
    """
    if not assessment.refinement_recommended:
        return None

    # Guard 1: structural subset
    rmin, rmax = assessment.refinement_range_min, assessment.refinement_range_max
    if rmin is None or rmax is None:
        msg = ("WARNING: refinement_recommended=True but range bounds are None; "
               "overriding to False.")
        warnings.append(msg)
        print(f"[orchestrator]   {msg}")
        assessment.refinement_recommended = False
        return TerminationReason.INVALID_SUBSET

    if not (current_range_min < rmin < rmax < current_range_max):
        msg = (f"WARNING: proposed refinement range [{rmin}, {rmax}] is not a "
               f"strict subset of [{current_range_min}, {current_range_max}]; "
               f"overriding refinement_recommended to False.")
        warnings.append(msg)
        print(f"[orchestrator]   {msg}")
        assessment.refinement_recommended = False
        return TerminationReason.INVALID_SUBSET

    # Guard 2: physical minimum width
    min_width = MIN_REFINEMENT_WIDTH.get(task.swept_parameter, 1.0)
    width = rmax - rmin
    if width < min_width:
        msg = (f"WARNING: proposed refinement width {width:.2f} below minimum "
               f"{min_width:.2f} for {task.swept_parameter}; "
               f"overriding refinement_recommended to False.")
        warnings.append(msg)
        print(f"[orchestrator]   {msg}")
        assessment.refinement_recommended = False
        return TerminationReason.BELOW_MIN_WIDTH

    # Guard 3: sensibility — don't refine flat regions
    if assessment.verdict == AssessmentVerdict.LOW_SENSITIVITY:
        msg = ("WARNING: refinement recommended on low_sensitivity verdict; "
               "overriding refinement_recommended to False.")
        warnings.append(msg)
        print(f"[orchestrator]   {msg}")
        assessment.refinement_recommended = False
        return TerminationReason.LOW_SENSITIVITY_GUARD

    return None


def run_multistep_sensitivity_check(
    task: SensitivityTask,
    model: str = "qwen2.5:7b",
    output_dir: Optional[Path] = None,
    log_dir: Optional[Path] = None,
    n_workers: int = 1,
    verbose: bool = True,
    max_refinements: int = 3,
    sleep_between_levels_seconds: float = 15.0,
    sleep_between_points_seconds: float = 3.0,
) -> MultiStepSensitivityReport:
    """
    Run a multi-step sensitivity check with bounded refinement (N up to 3).

    At each level: PLAN -> SWEEP -> ASSESS, then check whether the LLM
    recommended refinement. If yes and the recommendation passes structural,
    physical, and sensibility guards, proceed to the next level with a
    narrower range. Otherwise terminate and bundle all levels into a
    MultiStepSensitivityReport.

    Termination reasons (set into report.termination_reason):
      - llm_declined: LLM did not recommend further refinement
      - depth_cap: reached level == max_refinements (default 3)
      - converged: successive relative variations within 10% of each other
      - invalid_subset / below_min_width / low_sensitivity_guard:
            LLM recommendation rejected by deterministic cross-check
    """
    from orchestrator.prompts import (
        PLAN_SYSTEM_PROMPT, build_plan_user_prompt, build_plan_example,
        ASSESS_SYSTEM_PROMPT, build_assess_user_prompt, build_assess_example,
    )

    project_root = Path(__file__).parent.parent.parent
    if output_dir is None:
        output_dir = project_root / "outputs"
    if log_dir is None:
        log_dir = project_root / "logs"
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    llm_log_path = log_dir / f"multistep_{task.task_name}_llm.log"
    report_path = log_dir / f"multistep_{task.task_name}.json"

    start_time = datetime.now()
    total_llm_calls = 0

    levels = []
    current_range_min = float(task.sweep_min)
    current_range_max = float(task.sweep_max)
    previous_rel_var = None
    termination_reason = None

    nominal_value = {
        'gap_nm': task.nominal_gap_nm,
        'waveguide_width_nm': task.nominal_waveguide_width_nm,
        'waveguide_height_nm': task.nominal_waveguide_height_nm,
        'wavelength_nm': task.nominal_wavelength_nm,
    }[task.swept_parameter]

    for level in range(max_refinements + 1):
        if verbose:
            print(f"[orchestrator] === Level {level} "
                  f"(range [{current_range_min:.2f}, {current_range_max:.2f}]) ===")

        level_warnings = []

        # Build a per-level task with the current narrower range so the
        # plan stage sees bounded values appropriate to this level.
        level_task = task.model_copy(update={
            'sweep_min': current_range_min,
            'sweep_max': current_range_max,
        })

        # PLAN
        if verbose:
            print("[orchestrator]   PLAN")
        plan, n_plan_calls = call_llm_for_json(
            model=model,
            system_prompt=PLAN_SYSTEM_PROMPT,
            user_prompt=build_plan_user_prompt(level_task),
            response_schema=SweepPlan,
            example_response=build_plan_example(level_task),
            log_path=llm_log_path,
        )
        total_llm_calls += n_plan_calls

        if plan.swept_parameter != task.swept_parameter:
            raise RuntimeError(
                f"LLM plan parameter '{plan.swept_parameter}' != task "
                f"parameter '{task.swept_parameter}' at level {level}"
            )
        # Clamp out-of-bounds values rather than failing the run. The LLM
        # sometimes nudges slightly over a narrow range (e.g., 210.5 on a
        # [190, 210] range) due to rounding in its arithmetic. Tolerance:
        # 2% of range width, or 0.5 nm minimum, whichever is larger.
        range_width = current_range_max - current_range_min
        tol = max(0.5, 0.02 * range_width)
        clamped_values = []
        for v in plan.swept_values:
            if v < current_range_min - tol or v > current_range_max + tol:
                raise RuntimeError(
                    f"LLM plan value {v} outside current range "
                    f"[{current_range_min}, {current_range_max}] by more "
                    f"than tolerance {tol:.2f} at level {level}"
                )
            if v < current_range_min:
                msg = (f"WARNING: clamping plan value {v} to lower bound "
                       f"{current_range_min} at level {level}.")
                level_warnings.append(msg)
                print(f"[orchestrator]   {msg}")
                clamped_values.append(current_range_min)
            elif v > current_range_max:
                msg = (f"WARNING: clamping plan value {v} to upper bound "
                       f"{current_range_max} at level {level}.")
                level_warnings.append(msg)
                print(f"[orchestrator]   {msg}")
                clamped_values.append(current_range_max)
            else:
                clamped_values.append(v)
        # Deduplicate while preserving order (two values may clamp to same bound).
        seen = set()
        deduped = []
        for v in clamped_values:
            if v not in seen:
                seen.add(v)
                deduped.append(v)
        if len(deduped) < 2:
            raise RuntimeError(
                f"After clamping, fewer than 2 distinct plan values remain "
                f"at level {level}: {clamped_values}. Sweep cannot proceed."
            )
        plan = plan.model_copy(update={"swept_values": deduped})

        # EXECUTE
        if verbose:
            print(f"[orchestrator]   SWEEP {len(plan.swept_values)} points")
        specs = []
        for value in plan.swept_values:
            spec_kwargs = {
                'waveguide_width_nm': task.nominal_waveguide_width_nm,
                'waveguide_height_nm': task.nominal_waveguide_height_nm,
                'gap_nm': task.nominal_gap_nm,
                'wavelength_nm': task.nominal_wavelength_nm,
            }
            spec_kwargs[task.swept_parameter] = value
            specs.append(FEMCrossSectionInput(**spec_kwargs))

        sweep_request = FEMSweepRequest(
            specs=specs,
            sweep_name=f"{task.task_name}_L{level}",
            description=f"Multi-step level {level}: {task.swept_parameter} "
                        f"in [{current_range_min}, {current_range_max}]",
            n_workers=n_workers,
        )
        sweep_result = run_fem_sweep(
            sweep_request, output_dir=output_dir, log_dir=log_dir,
            verbose=False,  # quiet inside the loop; orchestrator narrates
            sleep_between_points_seconds=sleep_between_points_seconds,
        )

        if sweep_result.success_rate < 0.5:
            raise RuntimeError(
                f"Sweep success rate {sweep_result.success_rate:.1%} too low "
                f"at level {level}; aborting."
            )

        # ASSESS
        if verbose:
            print("[orchestrator]   ASSESS")
        assessment, n_assess_calls = call_llm_for_json(
            model=model,
            system_prompt=ASSESS_SYSTEM_PROMPT,
            user_prompt=build_assess_user_prompt(
                level_task, sweep_result,
                current_level=level,
                current_range_min=current_range_min,
                current_range_max=current_range_max,
            ),
            response_schema=AssessmentSummary,
            example_response=build_assess_example(
                level_task, sweep_result,
                current_level=level,
                current_range_min=current_range_min,
                current_range_max=current_range_max,
            ),
            log_path=llm_log_path,
        )
        total_llm_calls += n_assess_calls

        # Cross-checks 1-3 (kappa_min/max, relative_variation, verdict)
        actual_kappas_with_values = [
            (getattr(p.input_spec, task.swept_parameter), p.result.kappa_per_um)
            for p in sweep_result.points
            if p.success and p.result is not None
        ]
        actual_kappas = [k for _, k in actual_kappas_with_values]
        actual_kappa_min = min(actual_kappas)
        actual_kappa_max = max(actual_kappas)

        tolerance = 1e-4
        if abs(assessment.kappa_min_per_um - actual_kappa_min) > tolerance:
            msg = (f"WARNING: LLM kappa_min={assessment.kappa_min_per_um:.4f} "
                   f"vs actual {actual_kappa_min:.4f}; overriding.")
            level_warnings.append(msg)
            if verbose:
                print(f"[orchestrator]   {msg}")
            assessment.kappa_min_per_um = actual_kappa_min
        if abs(assessment.kappa_max_per_um - actual_kappa_max) > tolerance:
            msg = (f"WARNING: LLM kappa_max={assessment.kappa_max_per_um:.4f} "
                   f"vs actual {actual_kappa_max:.4f}; overriding.")
            level_warnings.append(msg)
            if verbose:
                print(f"[orchestrator]   {msg}")
            assessment.kappa_max_per_um = actual_kappa_max

        closest_point = min(
            actual_kappas_with_values,
            key=lambda vk: (abs(vk[0] - nominal_value), vk[0]),
        )
        kappa_at_nominal = closest_point[1]
        actual_rel_var = (actual_kappa_max - actual_kappa_min) / kappa_at_nominal

        if abs(assessment.relative_variation - actual_rel_var) > 0.01:
            msg = (f"WARNING: LLM rel_var={assessment.relative_variation:.4f} "
                   f"vs actual {actual_rel_var:.4f}; overriding.")
            level_warnings.append(msg)
            if verbose:
                print(f"[orchestrator]   {msg}")
            assessment.relative_variation = actual_rel_var

        if actual_rel_var < 0.10:
            derived_verdict = AssessmentVerdict.LOW_SENSITIVITY
        elif actual_rel_var <= 0.30:
            derived_verdict = AssessmentVerdict.MODERATE_SENSITIVITY
        else:
            derived_verdict = AssessmentVerdict.HIGH_SENSITIVITY

        if (assessment.verdict != AssessmentVerdict.INCONCLUSIVE
                and assessment.verdict != derived_verdict):
            msg = (f"WARNING: LLM verdict '{assessment.verdict.value}' "
                   f"inconsistent with rel_var {actual_rel_var:.1%}; "
                   f"overriding to '{derived_verdict.value}'.")
            level_warnings.append(msg)
            if verbose:
                print(f"[orchestrator]   {msg}")
            assessment.verdict = derived_verdict

        if verbose:
            print(f"[orchestrator]   verdict={assessment.verdict.value}, "
                  f"rel_var={actual_rel_var:.1%}")

        # Cross-check 4 (refinement): may override refinement_recommended to
        # False if a guard rejects the proposed range.
        rejected_reason = _check_refinement_recommendation(
            assessment, task, current_range_min, current_range_max,
            level_warnings,
        )

        # Prose cross-check: replace unverified prose with a templated summary
        # built from the corrected numeric fields, preserving the original in
        # llm_prose_raw. Done AFTER the refinement guard so the prose reflects
        # the final refinement_recommended state (a rejected refinement must
        # not be described as recommended), and before recording the level.
        _apply_templated_prose(assessment, task.swept_parameter, units="nm")

        # Record this level
        levels.append(RefinementLevel(
            level=level,
            range_min=current_range_min,
            range_max=current_range_max,
            plan=plan,
            sweep_result=sweep_result,
            assessment=assessment,
            cross_check_warnings=level_warnings,
        ))

        # Termination decisions, in priority order
        if rejected_reason is not None:
            termination_reason = rejected_reason
            break

        if not assessment.refinement_recommended:
            termination_reason = TerminationReason.LLM_DECLINED
            break

        # Convergence check (only meaningful with prior data)
        if previous_rel_var is not None and previous_rel_var > 0:
            rel_change = abs(actual_rel_var - previous_rel_var) / previous_rel_var
            if rel_change < 0.10:
                if verbose:
                    print(f"[orchestrator]   CONVERGED: "
                          f"rel_var changed {rel_change:.1%} (< 10%); terminating.")
                termination_reason = TerminationReason.CONVERGED
                break

        # Depth cap
        if level == max_refinements:
            termination_reason = TerminationReason.DEPTH_CAP
            break

        # Advance to next iteration
        previous_rel_var = actual_rel_var
        current_range_min = float(assessment.refinement_range_min)
        current_range_max = float(assessment.refinement_range_max)

        # Thermal cooldown: pause before starting the next level's FEM burst.
        # Only fires when we're actually going to iterate (no break above).
        if sleep_between_levels_seconds > 0:
            if verbose:
                print(f"[orchestrator]   cooldown {sleep_between_levels_seconds:.1f}s "
                      f"before level {level + 1}...")
            time.sleep(sleep_between_levels_seconds)

    end_time = datetime.now()
    elapsed = (end_time - start_time).total_seconds()

    report = MultiStepSensitivityReport(
        task=task,
        levels=levels,
        termination_reason=termination_reason,
        orchestrator_start_time=start_time,
        orchestrator_end_time=end_time,
        total_elapsed_seconds=elapsed,
        llm_model=model,
        llm_call_count=total_llm_calls,
    )

    with open(report_path, "w") as f:
        f.write(report.model_dump_json(indent=2))

    if verbose:
        print(f"[orchestrator] Done. {len(levels)} level(s), {total_llm_calls} LLM calls, "
              f"{elapsed:.1f}s. Termination: {termination_reason.value}")
        print(f"[orchestrator] Report: {report_path}")

    return report


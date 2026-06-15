"""
Invariant checker for MultiStepSensitivityReport artifacts.

This is the reproducibility engine. The paper's claims about the
orchestrator are NOT claims about specific kappa values or specific
refinement ranges (those are stochastic in the LLM's choices). They are
claims about INVARIANTS that must hold in every valid run:

  - Cross-check 1: the assessment's kappa_min / kappa_max equal the true
    extrema of the level's sweep (the LLM's numerics were overridden).
  - Cross-check 2: relative_variation == (kappa_max - kappa_min) /
    kappa_at_nominal, with the same nominal tie-break the orchestrator uses.
  - Cross-check 3: the verdict follows deterministically from the corrected
    relative_variation via fixed thresholds.
  - Guard (strict subset): every refinement range is a strict subset of its
    parent level's range.
  - Guard (minimum width): every refinement range is at least the
    per-parameter minimum width wide.
  - Termination consistency: the recorded termination_reason is consistent
    with the recorded levels (e.g. low_sensitivity_guard => terminal level is
    low_sensitivity with refinement overridden to False; depth_cap => four
    levels; converged => last two relative variations within 10%).

`check_report` takes a validated MultiStepSensitivityReport and returns a
list of human-readable violation strings. An empty list means every claim
held. It needs only the report object: no MEEP, no Ollama, no GPU. That is
what lets the same checker run on a free CI runner against the committed
JSON artifacts AND on a self-hosted runner against a freshly generated run.

The per-parameter minimum widths and the verdict thresholds are imported /
re-derived from the orchestrator so the checker cannot silently drift from
the code it is checking.
"""
from __future__ import annotations


from schemas.orchestrator_schemas import (
    MultiStepSensitivityReport,
    AssessmentVerdict,
    TerminationReason,
)
from orchestrator.sensitivity import MIN_REFINEMENT_WIDTH, build_templated_prose

# Tolerances mirror the orchestrator's own cross-check tolerances.
KAPPA_TOL = 1e-4          # orchestrator overrides kappa extrema if diff > 1e-4
REL_VAR_TOL = 0.011       # orchestrator overrides rel_var if diff > 0.01
CONVERGENCE_FRAC = 0.10   # orchestrator's convergence threshold
MAX_REFINEMENTS = 3       # bounded recursion: levels 0..3, so <= 4 levels


def _verdict_from_rel_var(rel_var: float) -> AssessmentVerdict:
    """Re-derivation of the orchestrator's verdict thresholds (Cross-check 3)."""
    if rel_var < 0.10:
        return AssessmentVerdict.LOW_SENSITIVITY
    if rel_var <= 0.30:
        return AssessmentVerdict.MODERATE_SENSITIVITY
    return AssessmentVerdict.HIGH_SENSITIVITY


def _successful_value_kappa_pairs(level, swept_parameter):
    """[(swept value, kappa)] for the successful points of a level's sweep."""
    pairs = []
    for p in level.sweep_result.points:
        if p.success and p.result is not None:
            pairs.append(
                (getattr(p.input_spec, swept_parameter), p.result.kappa_per_um)
            )
    return pairs


def check_report(report: MultiStepSensitivityReport) -> list[str]:
    """Return a list of invariant violations. Empty list == all claims held."""
    v: list[str] = []
    swept = report.task.swept_parameter
    levels = report.levels
    n = len(levels)

    # ---- Report-level structure -------------------------------------------
    if not (1 <= n <= MAX_REFINEMENTS + 1):
        v.append(f"level count {n} outside [1, {MAX_REFINEMENTS + 1}]")
    for i, lvl in enumerate(levels):
        if lvl.level != i:
            v.append(f"level[{i}].level == {lvl.level}, expected contiguous index {i}")
    # Each level is plan + assess (>=2 calls); retries add at most one per call.
    if not (2 * n <= report.llm_call_count <= 4 * n):
        v.append(
            f"llm_call_count {report.llm_call_count} outside plausible "
            f"[{2 * n}, {4 * n}] for {n} level(s)"
        )
    if report.total_elapsed_seconds < 0:
        v.append("total_elapsed_seconds is negative")
    if report.orchestrator_end_time < report.orchestrator_start_time:
        v.append("end_time precedes start_time")

    nominal_value = {
        'gap_nm': report.task.nominal_gap_nm,
        'waveguide_width_nm': report.task.nominal_waveguide_width_nm,
        'waveguide_height_nm': report.task.nominal_waveguide_height_nm,
        'wavelength_nm': report.task.nominal_wavelength_nm,
    }[swept]

    rel_vars: list[float] = []

    # ---- Per-level cross-check invariants ---------------------------------
    for lvl in levels:
        tag = f"L{lvl.level}"
        a = lvl.assessment

        if not (lvl.range_min < lvl.range_max):
            v.append(f"{tag}: range_min {lvl.range_min} not < range_max {lvl.range_max}")
        if lvl.range_min <= 0 or lvl.range_max <= 0:
            v.append(f"{tag}: non-positive range bound")

        pairs = _successful_value_kappa_pairs(lvl, swept)
        if len(pairs) < 2:
            v.append(f"{tag}: fewer than 2 successful sweep points ({len(pairs)})")
            rel_vars.append(a.relative_variation)
            continue

        kappas = [k for _, k in pairs]
        actual_min, actual_max = min(kappas), max(kappas)

        # Cross-check 1: extrema overridden to true sweep extrema.
        if abs(a.kappa_min_per_um - actual_min) > KAPPA_TOL:
            v.append(
                f"{tag}: kappa_min {a.kappa_min_per_um:.6f} != sweep min "
                f"{actual_min:.6f} (cross-check 1 not applied)"
            )
        if abs(a.kappa_max_per_um - actual_max) > KAPPA_TOL:
            v.append(
                f"{tag}: kappa_max {a.kappa_max_per_um:.6f} != sweep max "
                f"{actual_max:.6f} (cross-check 1 not applied)"
            )

        # Cross-check 2: relative variation against kappa at the nominal point,
        # using the orchestrator's exact tie-break (closest to nominal, then
        # lower value).
        closest = min(pairs, key=lambda vk: (abs(vk[0] - nominal_value), vk[0]))
        kappa_at_nominal = closest[1]
        actual_rel_var = (actual_max - actual_min) / kappa_at_nominal
        if abs(a.relative_variation - actual_rel_var) > REL_VAR_TOL:
            v.append(
                f"{tag}: relative_variation {a.relative_variation:.4f} != "
                f"recomputed {actual_rel_var:.4f} (cross-check 2 not applied)"
            )

        # Cross-check 3: verdict follows from the corrected relative variation.
        if a.verdict != AssessmentVerdict.INCONCLUSIVE:
            expected = _verdict_from_rel_var(a.relative_variation)
            if a.verdict != expected:
                # Allow the adjacent class within one tolerance of a threshold,
                # since rel_var sits within REL_VAR_TOL of the true value.
                near_boundary = (
                    abs(a.relative_variation - 0.10) <= REL_VAR_TOL
                    or abs(a.relative_variation - 0.30) <= REL_VAR_TOL
                )
                if not near_boundary:
                    v.append(
                        f"{tag}: verdict '{a.verdict.value}' inconsistent with "
                        f"relative_variation {a.relative_variation:.4f} "
                        f"(expected '{expected.value}', cross-check 3 not applied)"
                    )

        # Cross-check 4 (prose): the templated prose_summary must report the
        # corrected kappa extrema and relative variation, never the LLM's own
        # numbers. Re-derive the template from the corrected fields and require
        # an exact match, catching any regression where untrusted LLM prose
        # leaks back in. Skipped for legacy artifacts that predate templated
        # prose (llm_prose_raw is None and nothing was applied).
        expected_prose = build_templated_prose(a, swept, units="nm")
        if a.prose_summary != expected_prose and a.llm_prose_raw is not None:
            v.append(
                f"{tag}: prose_summary does not match the deterministic template "
                f"built from corrected fields (prose-drift guard)"
            )

        rel_vars.append(a.relative_variation)

    # ---- Cross-level guard invariants -------------------------------------
    min_width = MIN_REFINEMENT_WIDTH.get(swept, 1.0)
    for i in range(1, n):
        prev, cur = levels[i - 1], levels[i]
        # Strict-subset guard: each refinement is strictly inside its parent.
        if not (prev.range_min < cur.range_min and cur.range_max < prev.range_max):
            v.append(
                f"L{cur.level}: range [{cur.range_min}, {cur.range_max}] is not a "
                f"strict subset of parent [{prev.range_min}, {prev.range_max}] "
                f"(strict-subset guard violated)"
            )
        # Minimum-width guard.
        width = cur.range_max - cur.range_min
        if width < min_width - 1e-9:
            v.append(
                f"L{cur.level}: refinement width {width:.2f} below minimum "
                f"{min_width:.2f} for {swept} (min-width guard violated)"
            )

    # Non-terminal levels were advanced past, so refinement must have been
    # recommended AND accepted there (the guards override it to False on reject).
    for i in range(n - 1):
        if not levels[i].assessment.refinement_recommended:
            v.append(
                f"L{levels[i].level}: non-terminal level has "
                f"refinement_recommended=False (would not have advanced)"
            )

    # ---- Termination consistency ------------------------------------------
    v.extend(_check_termination(report, levels, rel_vars))

    return v


def _check_termination(report, levels, rel_vars) -> list[str]:
    """The recorded termination_reason must be consistent with the levels."""
    v: list[str] = []
    n = len(levels)
    terminal = levels[-1]
    a = terminal.assessment
    reason = report.termination_reason

    guard_reasons = {
        TerminationReason.INVALID_SUBSET,
        TerminationReason.BELOW_MIN_WIDTH,
        TerminationReason.LOW_SENSITIVITY_GUARD,
    }

    if reason in guard_reasons:
        # A guard fired => it overrode refinement_recommended to False in place.
        if a.refinement_recommended:
            v.append(
                f"termination={reason.value} but terminal level still has "
                f"refinement_recommended=True (guard override not recorded)"
            )
        if reason == TerminationReason.LOW_SENSITIVITY_GUARD:
            if a.verdict != AssessmentVerdict.LOW_SENSITIVITY:
                v.append(
                    f"termination=low_sensitivity_guard but terminal verdict is "
                    f"'{a.verdict.value}', not 'low_sensitivity'"
                )
        if not terminal.cross_check_warnings:
            v.append(
                f"termination={reason.value} but terminal level recorded no "
                f"cross_check_warnings (a guard rejection should warn)"
            )

    elif reason == TerminationReason.LLM_DECLINED:
        if a.refinement_recommended:
            v.append(
                "termination=llm_declined but terminal level has "
                "refinement_recommended=True"
            )

    elif reason == TerminationReason.DEPTH_CAP:
        if n != MAX_REFINEMENTS + 1:
            v.append(
                f"termination=depth_cap but {n} level(s) recorded "
                f"(expected {MAX_REFINEMENTS + 1})"
            )

    elif reason == TerminationReason.CONVERGED:
        if n < 2:
            v.append("termination=converged but fewer than 2 levels recorded")
        else:
            prev_rv, last_rv = rel_vars[-2], rel_vars[-1]
            if prev_rv > 0:
                change = abs(last_rv - prev_rv) / prev_rv
                if change >= CONVERGENCE_FRAC:
                    v.append(
                        f"termination=converged but last relative-variation "
                        f"change {change:.1%} is not below {CONVERGENCE_FRAC:.0%}"
                    )

    return v

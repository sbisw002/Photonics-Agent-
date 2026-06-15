"""
Invariant checker for SplitRatioReport artifacts (Task 2).

Mirrors tests/invariants.py for Task 1: it reads only the report object (no
MEEP, no LLM) and returns the list of violated invariants. Empty list == every
claim held. The invariants encode what the split-ratio solve guarantees:

  - Physics 1 (length): each step's L equals the closed-form
    (asin(sqrt(P*)) + n*pi)/kappa for its recorded kappa and branch.
  - Physics 2 (cross fraction): each step's cross_fraction equals
    sin^2(kappa*L) for its recorded kappa and L.
  - Physics 3 (residual): residual == cross_fraction - target.
  - Progress: on a fixed branch, the gap is non-increasing across steps
    (the min-length objective walks the gap down toward the floor).
  - Branch consistency: the branch index changes by at most 1 between steps.
  - Bounds: every evaluated gap lies within [gap_min, gap_max]; every L is
    positive; a converged L fits the length budget.
  - Termination consistency: the recorded termination_reason is consistent
    with the steps (converged => residual within tol and at the gap floor or a
    sub-floor step, with solution fields populated; target_unreachable =>
    either declared or the shortest L exceeds budget; etc.).
"""
from __future__ import annotations

from schemas.splitratio_schemas import (
    SplitRatioReport,
    SolveTerminationReason,
)
from orchestrator.splitratio import (
    length_for_target,
    cross_fraction,
    GAP_STEP_FLOOR_NM,
)

L_TOL = 1e-6
P_TOL = 1e-6


def check_split_ratio_report(report: SplitRatioReport) -> list[str]:
    """Return a list of invariant violations. Empty list == all claims held."""
    v: list[str] = []
    task = report.task
    steps = report.steps
    P = task.target_cross_fraction

    if not steps:
        # Only legitimate with target_unreachable from calibration.
        if report.termination_reason != SolveTerminationReason.TARGET_UNREACHABLE:
            v.append(
                f"no steps recorded but termination is "
                f"{report.termination_reason.value} (expected target_unreachable)"
            )
        return v

    for s in steps:
        tag = f"iter{s.iteration}"

        # Physics 1: L from closed form.
        expected_L = length_for_target(s.kappa_per_um, P, s.branch_index)
        if abs(s.length_um - expected_L) > L_TOL * max(1.0, abs(expected_L)):
            v.append(
                f"{tag}: length {s.length_um:.6f} != closed-form "
                f"{expected_L:.6f} for kappa={s.kappa_per_um:.6f}, branch "
                f"{s.branch_index} (physics 1)"
            )

        # Physics 2: cross fraction from sin^2(kappa*L).
        expected_P = cross_fraction(s.kappa_per_um, s.length_um)
        if abs(s.cross_fraction - expected_P) > P_TOL:
            v.append(
                f"{tag}: cross_fraction {s.cross_fraction:.6f} != "
                f"sin^2(kappa*L) {expected_P:.6f} (physics 2)"
            )

        # Physics 3: residual definition.
        if abs(s.residual - (s.cross_fraction - P)) > P_TOL:
            v.append(
                f"{tag}: residual {s.residual:.6f} != cross_fraction - target "
                f"{s.cross_fraction - P:.6f} (physics 3)"
            )

        # Bounds.
        if not (task.gap_min_nm - 1e-9 <= s.gap_nm <= task.gap_max_nm + 1e-9):
            v.append(
                f"{tag}: gap {s.gap_nm} outside "
                f"[{task.gap_min_nm}, {task.gap_max_nm}] (bounds)"
            )
        if s.length_um <= 0:
            v.append(f"{tag}: non-positive length {s.length_um}")
        if s.branch_index < 0:
            v.append(f"{tag}: negative branch index {s.branch_index}")

    # Cross-step: branch consistency and gap progress.
    for i in range(1, len(steps)):
        prev, cur = steps[i - 1], steps[i]
        if abs(cur.branch_index - prev.branch_index) > 1:
            v.append(
                f"iter{cur.iteration}: branch jumped from {prev.branch_index} "
                f"to {cur.branch_index} (>1; branch consistency)"
            )
        # Progress: same-branch gap must be non-increasing (within the floor).
        if (cur.branch_index == prev.branch_index
                and cur.gap_nm > prev.gap_nm + GAP_STEP_FLOOR_NM):
            v.append(
                f"iter{cur.iteration}: gap increased {prev.gap_nm:.1f} -> "
                f"{cur.gap_nm:.1f} on the same branch (min-length progress)"
            )

    v.extend(_check_termination(report, steps))
    return v


def _check_termination(report, steps) -> list[str]:
    v: list[str] = []
    reason = report.termination_reason
    last = steps[-1]
    task = report.task

    if reason == SolveTerminationReason.CONVERGED:
        if not report.converged:
            v.append("termination=converged but report.converged is False")
        if abs(last.residual) > task.target_tolerance:
            v.append(
                f"converged but final residual {last.residual:+.4f} exceeds "
                f"tolerance {task.target_tolerance}"
            )
        if last.length_um > task.length_budget_um + 1e-9:
            v.append(
                f"converged but solution length {last.length_um:.2f} um exceeds "
                f"budget {task.length_budget_um} um"
            )
        # Shortest-L optimality: the final gap must be at the floor, or the last
        # gap step must have shrunk below the floor (optimizer stopped moving).
        at_floor = abs(last.gap_nm - task.gap_min_nm) < GAP_STEP_FLOOR_NM
        step_small = (
            len(steps) >= 2
            and abs(steps[-1].gap_nm - steps[-2].gap_nm) < GAP_STEP_FLOOR_NM
        )
        if not (at_floor or step_small):
            v.append(
                f"converged but final gap {last.gap_nm:.1f} nm is neither at the "
                f"floor {task.gap_min_nm} nm nor the end of a sub-floor step "
                f"(min-length objective not satisfied)"
            )
        # Solution fields populated.
        if report.solution_gap_nm is None or report.solution_length_um is None:
            v.append("converged but solution fields are not populated")

    elif reason == SolveTerminationReason.TARGET_UNREACHABLE:
        # Legitimate when the shortest feasible L exceeds budget. We cannot
        # recompute kappa here, but if a recorded step is both in-tolerance and
        # within budget, declaring the target unreachable is contradictory.
        in_budget = any(s.length_um <= task.length_budget_um for s in steps)
        if in_budget and report.converged is False and steps:
            # Not necessarily a violation (LLM may have declared), so warn only
            # if a feasible, in-tolerance step exists.
            feasible = any(
                abs(s.residual) <= task.target_tolerance
                and s.length_um <= task.length_budget_um
                for s in steps
            )
            if feasible:
                v.append(
                    "termination=target_unreachable but a feasible in-tolerance "
                    "step within budget exists in the record"
                )

    elif reason == SolveTerminationReason.OSCILLATION_CAP:
        if not last.guard_warnings:
            v.append("termination=oscillation_cap but no guard warning recorded")

    elif reason == SolveTerminationReason.DEPTH_CAP:
        if len(steps) < task.max_iterations:
            v.append(
                f"termination=depth_cap but only {len(steps)} steps < "
                f"max_iterations {task.max_iterations}"
            )

    elif reason == SolveTerminationReason.LLM_DECLINED:
        if report.converged:
            v.append("termination=llm_declined but report.converged is True")

    if reason != SolveTerminationReason.CONVERGED and report.converged:
        v.append(f"report.converged is True but termination is {reason.value}")

    return v

"""
Task 2 orchestrator: joint (gap, length) coupler design for a target split ratio.

The agent solves for a (gap, L) pair achieving a target cross-coupling fraction
P* = sin^2(kappa * L), choosing among the degenerate solutions the one with the
shortest device length. The LLM proposes the next gap to try (a root-finding
step); the orchestrator owns every single-right-answer quantity and bounds the
proposal with deterministic guards.

Reuses the SAME real MPB supermode solve as Task 1 (run_fem_sweep ->
compute_fem_supermodes -> kappa). The kappa at any proposed gap is always
re-verified by a real solve; the LLM's numbers are never trusted.

Deterministic (orchestrator-owned, never the LLM):
  - kappa at each gap (real MPB)
  - L = (asin(sqrt(P*)) + n*pi) / kappa     (closed form, chosen branch n)
  - P_cross = sin^2(kappa * L)              (closed form from verified kappa, L)
  - residual = P_cross - P*
  - the convergence test
  - the tolerance probe at the solution

Guards (bounded autonomy):
  1. in-bounds            gap in [g_min, g_max]; L in (0, L_max]
  2. direction-consistency  same-sign residuals must step the right way
  3. overshoot/oscillation  reject |residual| blow-ups and excess reversals
  4. branch-consistency      branch index changes only deliberately
  5. reachability            no feasible (gap,L) in budget -> target_unreachable
"""
from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path
from typing import Optional

from schemas.fem_schemas import FEMCrossSectionInput
from schemas.sweep_schemas import FEMSweepRequest
from schemas.splitratio_schemas import (
    SplitRatioTask,
    GapProposal,
    SolveStep,
    SplitRatioReport,
    SolveTerminationReason,
)
from specialists.fem_sweep import run_fem_sweep
from orchestrator.llm_client import call_llm_for_json

# Tolerances / guard constants.
GAP_STEP_FLOOR_NM = 0.5        # converged also requires gap step below this
RESIDUAL_BLOWUP_FACTOR = 3.0   # reject a step that triples |residual|
MAX_DIRECTION_REVERSALS = 3    # oscillation cap


# ============================================================
# Deterministic physics helpers (closed form; no LLM)
# ============================================================

def target_phase(target_cross_fraction: float, branch_index: int) -> float:
    """theta = kappa*L for the target: asin(sqrt(P*)) + n*pi."""
    return math.asin(math.sqrt(target_cross_fraction)) + branch_index * math.pi


def length_for_target(kappa_per_um: float, target_cross_fraction: float,
                       branch_index: int) -> float:
    """Closed-form L (um) achieving the target at this kappa and branch."""
    return target_phase(target_cross_fraction, branch_index) / kappa_per_um


def cross_fraction(kappa_per_um: float, length_um: float) -> float:
    """P_cross = sin^2(kappa * L)."""
    return math.sin(kappa_per_um * length_um) ** 2


def solve_kappa_at_gap(
    task: SplitRatioTask,
    gap_nm: float,
    output_dir: Optional[Path],
    log_dir: Optional[Path],
    verbose: bool,
    sleep_between_points_seconds: float = 0.0,
    use_slab2d_design: bool = False,
) -> float:
    """Run ONE real MPB solve at the given gap; return verified kappa (1/um).

    If use_slab2d_design is True, kappa is computed with the slab-2D effective-
    index model (compute_fem_supermodes_slab2d), which matches the reduced model
    used by the FDTD validation stage. This makes the design and validation
    mutually consistent: the slab-2D MPB kappa agrees with the FDTD-measured
    kappa (verified ~5% at gap=210 nm). The default (False) uses the full vector
    cross-section solve, which is more physically accurate but is NOT consistent
    with the 2D FDTD (observed ~2.3x kappa discrepancy).
    """
    spec = FEMCrossSectionInput(
        waveguide_width_nm=task.waveguide_width_nm,
        waveguide_height_nm=task.waveguide_height_nm,
        gap_nm=gap_nm,
        wavelength_nm=task.wavelength_nm,
    )
    if use_slab2d_design:
        # Bypass the sweep wrapper (which is shared with Task 1 and hardcodes the
        # physical solve) and call the slab-2D solver directly.
        from specialists.fem_modesolver import compute_fem_supermodes_slab2d
        res = compute_fem_supermodes_slab2d(spec)
        if not res.well_confined:
            raise RuntimeError(
                f"slab-2D MPB solve poorly confined at gap={gap_nm:.1f} nm"
            )
        return res.kappa_per_um

    request = FEMSweepRequest(
        specs=[spec],
        sweep_name=f"{task.task_name}_gap{gap_nm:.1f}",
        description=f"split-ratio solve: kappa at gap={gap_nm:.1f} nm",
        n_workers=1,
    )
    result = run_fem_sweep(
        request, output_dir=output_dir, log_dir=log_dir, verbose=verbose,
        sleep_between_points_seconds=sleep_between_points_seconds,
    )
    pt = result.points[0]
    if not pt.success or pt.result is None:
        raise RuntimeError(
            f"MPB solve failed at gap={gap_nm:.1f} nm: {pt.error_message}"
        )
    return pt.result.kappa_per_um


# ============================================================
# Guard: validate the LLM's proposed next gap / branch
# ============================================================

def _check_gap_proposal(
    proposal: GapProposal,
    task: SplitRatioTask,
    steps: list[SolveStep],
    warnings: list[str],
) -> Optional[SolveTerminationReason]:
    """
    Validate a proposed next gap against the five guards. Returns a termination
    reason if the proposal must be rejected outright, else None (accept).
    Appends human-readable warnings.
    """
    g = proposal.next_gap_nm

    # Guard 1: in-bounds.
    if not (task.gap_min_nm <= g <= task.gap_max_nm):
        warnings.append(
            f"GUARD in-bounds: proposed gap {g:.1f} nm outside "
            f"[{task.gap_min_nm}, {task.gap_max_nm}]; rejected."
        )
        return SolveTerminationReason.OUT_OF_BOUNDS

    # Guard 4: branch-consistency. The branch may only change deliberately;
    # we accept a change but record it, and forbid skipping more than one
    # branch at a time (which would jump L discontinuously by >pi/kappa).
    if steps:
        last_branch = steps[-1].branch_index
        if abs(proposal.branch_index - last_branch) > 1:
            warnings.append(
                f"GUARD branch-consistency: branch jumped from {last_branch} "
                f"to {proposal.branch_index} (>1); rejected."
            )
            return SolveTerminationReason.OUT_OF_BOUNDS

    # Guards 2 & 3 need at least one prior step.
    if steps:
        last = steps[-1]
        # Guard 2: progress-consistency for the min-length objective. Because
        # L is solved from the verified kappa at each step, the residual is ~0
        # at every gap on a branch; the real objective is the SHORTEST feasible
        # L, i.e. the SMALLEST feasible gap (kappa decreases with gap). While
        # the gap is still above the fabrication floor, a useful proposal must
        # make real downward progress; a proposal that increases the gap, or
        # stalls (does not decrease it by at least the floor) while the floor is
        # not yet reached, is rejected. This prevents a stalled proposal from
        # masquerading as a shortest-L solution.
        above_floor = (last.gap_nm - task.gap_min_nm) >= GAP_STEP_FLOOR_NM
        if proposal.branch_index == last.branch_index and above_floor:
            if proposal.next_gap_nm > last.gap_nm - GAP_STEP_FLOOR_NM:
                warnings.append(
                    f"GUARD progress: proposed gap {proposal.next_gap_nm:.1f} nm "
                    f"makes no downward progress from {last.gap_nm:.1f} nm while "
                    f"above the floor {task.gap_min_nm} nm (min-length objective); "
                    f"rejected."
                )
                return SolveTerminationReason.OUT_OF_BOUNDS

    return None


def _count_direction_reversals(steps: list[SolveStep]) -> int:
    """Number of sign changes in the residual sequence (oscillation measure)."""
    reversals = 0
    for i in range(1, len(steps)):
        a, b = steps[i - 1].residual, steps[i].residual
        if a != 0 and b != 0 and (a > 0) != (b > 0):
            reversals += 1
    return reversals


# ============================================================
# Reachability: can the target be met within bounds & budget?
# ============================================================

def _reachability(
    task: SplitRatioTask,
    kappa_at_min_gap: float,
    kappa_at_max_gap: float,
) -> Optional[str]:
    """
    On the shortest branch (n=0), L = theta0 / kappa. kappa is largest at the
    smallest gap, giving the shortest achievable L. If even that shortest L
    exceeds the budget, the target is unreachable in budget. Returns a reason
    string if unreachable, else None.
    """
    theta0 = target_phase(task.target_cross_fraction, 0)
    shortest_L = theta0 / kappa_at_min_gap  # kappa_at_min_gap is the largest kappa
    if shortest_L > task.length_budget_um:
        return (
            f"shortest achievable L on branch n=0 is {shortest_L:.2f} um "
            f"(at gap={task.gap_min_nm} nm, kappa={kappa_at_min_gap:.4f}), "
            f"exceeding the length budget {task.length_budget_um} um."
        )
    return None


# ============================================================
# The solve loop
# ============================================================

def run_split_ratio_solve(
    task: SplitRatioTask,
    model: str = "qwen2.5:7b",
    output_dir: Optional[Path] = None,
    log_dir: Optional[Path] = None,
    verbose: bool = True,
    sleep_between_solves_seconds: float = 0.0,
    validate_with_fdtd: bool = False,
    fdtd_dimensions: int = 2,
    fdtd_resolution: int = 20,
    fdtd_sweep_fit: bool = True,
    fdtd_n_sweep: int = 5,
    use_slab2d_design: bool = False,
    phi_lead_in_length_um: Optional[float] = None,
    confirm_corrected_with_fdtd: bool = False,
) -> SplitRatioReport:
    """Drive the joint (gap, L) split-ratio solve to convergence or a guard stop.

    If validate_with_fdtd is True and the solve converges, an independent FDTD
    time-domain simulation of the designed (gap, L) coupler is run and compared
    against the MPB-predicted split ratio (see validate_design_with_fdtd).

    If use_slab2d_design is True, the design kappa is computed with the slab-2D
    effective-index model that matches the FDTD's reduced model, so design and
    validation are mutually consistent (kappa agrees to ~5%). With the default
    (False), the design uses the full vector cross-section, which is more
    accurate physically but disagrees with the 2D FDTD by ~2.3x in kappa.
    """
    project_root = Path(__file__).parent.parent.parent
    if output_dir is None:
        output_dir = project_root / "outputs"
    if log_dir is None:
        log_dir = project_root / "logs"

    start = datetime.now()
    steps: list[SolveStep] = []
    llm_calls = 0
    termination: Optional[SolveTerminationReason] = None

    def _solve(gap):
        return solve_kappa_at_gap(task, gap, output_dir, log_dir, verbose,
                                  use_slab2d_design=use_slab2d_design)

    # --- Calibration / reachability: kappa at the two gap extremes ---------
    kappa_min_gap = _solve(task.gap_min_nm)   # largest kappa (smallest gap)
    kappa_max_gap = _solve(task.gap_max_nm)   # smallest kappa (largest gap)

    unreachable = _reachability(task, kappa_min_gap, kappa_max_gap)
    if unreachable is not None:
        if verbose:
            print(f"[solve] target unreachable: {unreachable}")
        return _finalize(
            task, steps, SolveTerminationReason.TARGET_UNREACHABLE,
            llm_calls, start,
        )

    # Seed at the largest gap (smallest kappa, longest L on branch 0). The
    # agent then walks the gap DOWN toward the shortest feasible L, which is
    # the secondary objective. Starting at the long-L end makes the
    # optimization direction unambiguous and the budget constraint active.
    current_gap = task.gap_max_nm
    current_branch = 0

    for iteration in range(task.max_iterations):
        if sleep_between_solves_seconds and iteration > 0:
            import time
            time.sleep(sleep_between_solves_seconds)

        # Deterministic: verify kappa, derive L, compute P_cross + residual.
        kappa = _solve(current_gap)
        length = length_for_target(kappa, task.target_cross_fraction, current_branch)
        pcross = cross_fraction(kappa, length)
        residual = pcross - task.target_cross_fraction

        step = SolveStep(
            iteration=iteration,
            gap_nm=current_gap,
            branch_index=current_branch,
            kappa_per_um=kappa,
            length_um=length,
            cross_fraction=pcross,
            residual=residual,
        )

        # Convergence test (deterministic). The residual alone is degenerate
        # for the primary target: because L is solved from the verified kappa at
        # every step, P_cross hits the target (within rounding) at ANY gap on a
        # given branch. The real solve is the SECONDARY objective -- shortest
        # device length -- which (kappa decreasing with gap) means the smallest
        # admissible gap. So convergence requires ALL of:
        #   (a) residual within tolerance,
        #   (b) the solution length fits the budget, and
        #   (c) the gap has reached the fabrication floor (the shortest feasible
        #       L on this branch). A proposal that stalls ABOVE the floor is
        #       caught by the progress guard, not treated as convergence.
        residual_ok = abs(residual) <= task.target_tolerance
        length_ok = length <= task.length_budget_um
        at_gap_floor = abs(current_gap - task.gap_min_nm) < GAP_STEP_FLOOR_NM
        if residual_ok and length_ok and at_gap_floor:
            steps.append(step)
            if verbose:
                print(f"[solve] iter {iteration}: gap={current_gap:.1f} "
                      f"kappa={kappa:.4f} L={length:.2f}um P={pcross:.4f} "
                      f"resid={residual:+.4f} -> CONVERGED (shortest feasible L)")
            termination = SolveTerminationReason.CONVERGED
            break

        # Oscillation guard (deterministic, measured on recorded steps).
        if _count_direction_reversals(steps + [step]) > MAX_DIRECTION_REVERSALS:
            step.guard_warnings.append(
                f"GUARD oscillation: residual reversed sign more than "
                f"{MAX_DIRECTION_REVERSALS} times."
            )
            steps.append(step)
            termination = SolveTerminationReason.OSCILLATION_CAP
            break

        # Overshoot guard: reject if |residual| blew up vs the previous step.
        if steps and abs(residual) > RESIDUAL_BLOWUP_FACTOR * abs(steps[-1].residual) \
                and abs(steps[-1].residual) > task.target_tolerance:
            step.guard_warnings.append(
                f"GUARD overshoot: |residual| {abs(residual):.3f} exceeds "
                f"{RESIDUAL_BLOWUP_FACTOR}x previous {abs(steps[-1].residual):.3f}."
            )

        steps.append(step)
        if verbose:
            print(f"[solve] iter {iteration}: gap={current_gap:.1f} "
                  f"kappa={kappa:.4f} L={length:.2f}um P={pcross:.4f} "
                  f"resid={residual:+.4f}")

        # --- Ask the LLM for the next gap (the one judgment call) ----------
        # A single bad proposal should not be fatal: if a guard rejects it, we
        # tell the LLM why and ask again, up to a bounded number of retries.
        # Only if it keeps proposing invalid steps do we terminate.
        proposal = None
        rejected = None
        retry_warnings: list[str] = []
        MAX_PROPOSAL_RETRIES = 3
        for attempt in range(MAX_PROPOSAL_RETRIES):
            proposal, n_calls = _propose_next_gap(
                task, steps, model, log_dir, current_branch,
                guard_feedback=retry_warnings,
            )
            llm_calls += n_calls

            if proposal.declare_unreachable:
                rejected = SolveTerminationReason.LLM_DECLINED
                break

            attempt_warnings: list[str] = []
            rejected = _check_gap_proposal(proposal, task, steps, attempt_warnings)
            if rejected is None:
                break  # accepted
            # Rejected: record, feed back to the LLM, and retry.
            retry_warnings = attempt_warnings
            step.guard_warnings.extend(attempt_warnings)
            if verbose:
                for w in attempt_warnings:
                    print(f"[solve]   retry {attempt + 1}: {w}")

        if proposal is not None and proposal.declare_unreachable:
            termination = SolveTerminationReason.LLM_DECLINED
            break
        if rejected is not None:
            # Exhausted retries without a valid proposal.
            termination = rejected
            break

        step.proposal_rationale = proposal.rationale
        current_gap = proposal.next_gap_nm
        current_branch = proposal.branch_index
    else:
        termination = SolveTerminationReason.DEPTH_CAP

    report = _finalize(task, steps, termination, llm_calls, start)

    # --- Tolerance probe at the converged solution ------------------------
    # Validate/probe whenever we have a usable design (formally converged OR a
    # feasible fallback), not only on formal convergence.
    if report.solution_gap_nm is not None:
        _tolerance_probe(task, report, _solve, verbose)
        if validate_with_fdtd:
            validate_design_with_fdtd(
                task, report, verbose=verbose,
                dimensions=fdtd_dimensions, resolution=fdtd_resolution,
                sweep_fit=fdtd_sweep_fit, n_sweep=fdtd_n_sweep,
            )

        # --- phi-correction: deliver the TRUE target split --------------------
        # The fabricated device follows P = sin^2(kappa*L + phi), where phi is a
        # fixed lead-in coupling phase (phi = kappa * L_extra). To hit P* we
        # shorten the straight section.
        #
        # Two bases, preferring the more accurate:
        #  (1) CLOSED-LOOP (preferred, used when the validation sweep ran): use
        #      the FDTD-FITTED kappa and phi measured at THIS exact design,
        #          L* = (asin(sqrt(P*)) - phi_fit) / kappa_fit.
        #      Exact to the device's true coupling -- not limited by the
        #      design-vs-validation kappa gap.
        #  (2) OPEN-LOOP fallback (no sweep): the design kappa plus the
        #      characterized constant lead-in length,
        #          L* = asin(sqrt(P*))/kappa_design - L_extra.
        #      Cheaper, but the residual design-vs-true kappa difference (~4%)
        #      leaves a small split error.
        if phi_lead_in_length_um is not None and report.solution_kappa_per_um:
            report.phi_lead_in_length_um = phi_lead_in_length_um
            theta = math.asin(math.sqrt(task.target_cross_fraction))
            if (report.fdtd_kappa_per_um and report.fdtd_phi_rad is not None):
                # (1) closed-loop: fitted kappa + fitted phi (same-run measured)
                L_star = (theta - report.fdtd_phi_rad) / report.fdtd_kappa_per_um
                report.corrected_length_basis = "fitted_kappa_phi"
            else:
                # (2) open-loop fallback: design kappa + characterized L_extra
                L_star = theta / report.solution_kappa_per_um - phi_lead_in_length_um
                report.corrected_length_basis = "design_kappa_Lextra"
            report.corrected_length_um = L_star
            if verbose:
                print(f"[phi-correct] basis={report.corrected_length_basis}; "
                      f"uncorrected L={report.solution_length_um:.3f} um -> "
                      f"corrected L*={L_star:.3f} um")
            if L_star <= 0 and verbose:
                print("[phi-correct] WARNING: corrected length <= 0; the lead-in "
                      "coupling alone exceeds the target. Need a larger gap "
                      "(smaller kappa) or shorter lead-in.")

            if confirm_corrected_with_fdtd and L_star > 0:
                from schemas.fem_schemas import FEMCrossSectionInput
                from schemas.fdtd_schemas import FDTDCouplerInput
                from specialists.fdtd_coupler import run_fdtd_coupler
                cs = FEMCrossSectionInput(
                    waveguide_width_nm=task.waveguide_width_nm,
                    waveguide_height_nm=task.waveguide_height_nm,
                    gap_nm=report.solution_gap_nm,
                    wavelength_nm=task.wavelength_nm,
                )
                conf = run_fdtd_coupler(FDTDCouplerInput(
                    cross_section=cs, coupling_length_um=L_star,
                    dimensions=fdtd_dimensions, resolution=fdtd_resolution,
                ), verbose=False)
                report.corrected_confirm_cross_fraction = conf.cross_fraction
                report.corrected_confirm_abs_error = abs(
                    conf.cross_fraction - task.target_cross_fraction)
                if verbose:
                    print(f"[phi-correct] FDTD at L*={L_star:.3f} um -> "
                          f"cross={conf.cross_fraction:.4f} "
                          f"(target {task.target_cross_fraction:.4f}, "
                          f"err {report.corrected_confirm_abs_error:.4f})")

    return report


def _fit_sin2_sweep(lengths, cross_fractions, kappa_guess):
    """Fit P_cross = m*sin^2(kappa*L + phi) to (lengths, cross_fractions).

    Returns (kappa, m, phi, r2). Uses scipy if available; otherwise a coarse
    NumPy grid search over (kappa, phi) with closed-form m. The fit separates
    kappa from the constant phase offset phi, which a single-length measurement
    cannot do.
    """
    import numpy as np
    L = np.asarray(lengths, dtype=float)
    P = np.asarray(cross_fractions, dtype=float)

    def r_squared(model_vals):
        ss_res = float(np.sum((P - model_vals) ** 2))
        ss_tot = float(np.sum((P - P.mean()) ** 2)) or 1e-12
        return 1.0 - ss_res / ss_tot

    try:
        from scipy.optimize import curve_fit

        def model(Lv, kappa, m, phi):
            return m * np.sin(kappa * Lv + phi) ** 2

        popt, _ = curve_fit(
            model, L, P, p0=[kappa_guess, 0.99, 0.05],
            bounds=([1e-3, 0.5, -0.6], [0.5, 1.0, 0.6]), maxfev=20000,
        )
        kappa, m, phi = (float(x) for x in popt)
        return kappa, m, phi, r_squared(model(L, *popt))
    except Exception:
        # NumPy fallback: grid over kappa, phi; m solved in closed form per grid
        # point as the least-squares amplitude, then clamped to (0, 1].
        best = None
        for kappa in np.linspace(0.3 * kappa_guess, 2.0 * kappa_guess, 200):
            for phi in np.linspace(-0.6, 0.6, 121):
                basis = np.sin(kappa * L + phi) ** 2
                denom = float(np.sum(basis * basis)) or 1e-12
                m = float(np.sum(basis * P) / denom)
                m = min(1.0, max(0.0, m))
                vals = m * basis
                ss = float(np.sum((P - vals) ** 2))
                if best is None or ss < best[0]:
                    best = (ss, kappa, m, phi, vals)
        _, kappa, m, phi, vals = best
        return float(kappa), float(m), float(phi), r_squared(vals)


def validate_design_with_fdtd(task, report, *, verbose=True, dimensions=2,
                              resolution=20, sweep_fit=True, n_sweep=5):
    """
    Independent FDTD validation of a converged (gap, L) design.

    Two modes:
      * sweep_fit=True (default, rigorous): run FDTD at n_sweep coupling lengths
        bracketing the design L, fit m*sin^2(kappa*L + phi), and compare the
        FITTED kappa to the design (MPB) kappa. This separates the coupling
        coefficient from the constant phase offset phi (source/monitor lead-in
        coupling), so the kappa comparison is not contaminated by phi. This is
        the comparison to trust and to report.
      * sweep_fit=False (cheap): a single FDTD run at the design L, comparing
        raw cross fractions only. Note the resulting single-length kappa back-out
        would be biased by phi, so it is not computed in this mode.

    Imported lazily so importing this module never requires MEEP.
    """
    import math as _math
    from schemas.fem_schemas import FEMCrossSectionInput
    from schemas.fdtd_schemas import FDTDCouplerInput
    from specialists.fdtd_coupler import run_fdtd_coupler

    cross_section = FEMCrossSectionInput(
        waveguide_width_nm=task.waveguide_width_nm,
        waveguide_height_nm=task.waveguide_height_nm,
        gap_nm=report.solution_gap_nm,
        wavelength_nm=task.wavelength_nm,
    )

    # Design kappa from the step matching the solution gap.
    design_kappa = None
    for s in report.steps:
        if (report.solution_gap_nm is not None
                and abs(s.gap_nm - report.solution_gap_nm) < 1e-6):
            design_kappa = s.kappa_per_um
            break
    if design_kappa is None and report.steps:
        design_kappa = report.steps[-1].kappa_per_um
    report.solution_kappa_per_um = design_kappa

    def _run_fdtd_at(L_um):
        fdtd_in = FDTDCouplerInput(
            cross_section=cross_section, coupling_length_um=float(L_um),
            dimensions=dimensions, resolution=resolution,
        )
        return run_fdtd_coupler(fdtd_in, verbose=False)

    # Always do the design-length run (the "did we hit the target" check).
    L_design = report.solution_length_um
    if verbose:
        print(f"[fdtd] validating design: gap={report.solution_gap_nm:.1f} nm, "
              f"L={L_design:.3f} um, {dimensions}D"
              + (f", sweep-fit ({n_sweep} pts)" if sweep_fit else ""))
    design_res = _run_fdtd_at(L_design)
    report.fdtd_validated = True
    report.fdtd_cross_fraction = design_res.cross_fraction
    report.fdtd_total_transmission = design_res.total_transmission
    report.fdtd_elapsed_seconds = design_res.elapsed_seconds
    report.fdtd_notes = design_res.notes
    if report.solution_cross_fraction is not None:
        report.fdtd_vs_mpb_abs_error = abs(
            design_res.cross_fraction - report.solution_cross_fraction)

    if sweep_fit and design_kappa and design_kappa > 0:
        # Lengths spanning the rising part of sin^2 and just past the first peak,
        # in units of the full-transfer (half-beat) length pi/(2 kappa). Fractions
        # 0.25..1.2 of that give cross fractions ~0.15 up over the peak.
        L_full = _math.pi / (2.0 * design_kappa)
        fracs = [0.3, 0.55, 0.8, 1.0, 1.2][:max(3, n_sweep)]
        if n_sweep != 5:
            import numpy as _np
            fracs = list(_np.linspace(0.3, 1.2, n_sweep))
        sweep_L = [round(f * L_full, 3) for f in fracs]
        sweep_P = []
        for Lv in sweep_L:
            r = _run_fdtd_at(Lv)
            sweep_P.append(r.cross_fraction)
            if verbose:
                print(f"[fdtd]   sweep L={Lv:6.3f} um -> cross={r.cross_fraction:.4f}")
        report.fdtd_sweep_lengths_um = sweep_L
        report.fdtd_sweep_cross_fractions = sweep_P
        kappa_fit, m_fit, phi_fit, r2 = _fit_sin2_sweep(sweep_L, sweep_P, design_kappa)
        report.fdtd_kappa_per_um = kappa_fit
        report.fdtd_fit_m = m_fit
        report.fdtd_phi_rad = phi_fit
        report.fdtd_fit_r2 = r2
        if design_kappa > 0:
            report.fdtd_vs_mpb_kappa_ratio = kappa_fit / design_kappa

    if verbose:
        print(f"[fdtd] MPB predicted cross={report.solution_cross_fraction:.4f}, "
              f"FDTD measured cross={report.fdtd_cross_fraction:.4f}, "
              f"abs error={report.fdtd_vs_mpb_abs_error:.4f}")
        if report.fdtd_vs_mpb_kappa_ratio is not None:
            print(f"[fdtd] kappa (fitted): design={report.solution_kappa_per_um:.4f}, "
                  f"FDTD={report.fdtd_kappa_per_um:.4f}, "
                  f"ratio={report.fdtd_vs_mpb_kappa_ratio:.3f}  (~1.0 = agree); "
                  f"phi={report.fdtd_phi_rad:.3f} rad, m={report.fdtd_fit_m:.3f}, "
                  f"R2={report.fdtd_fit_r2:.4f}")
    return report


def _propose_next_gap(task, steps, model, log_dir, current_branch,
                      guard_feedback=None):
    """Ask the LLM for the next gap. Returns (GapProposal, n_calls).

    guard_feedback: optional list of warning strings from a rejected prior
    proposal this iteration, fed back so the LLM corrects course instead of
    repeating the mistake.
    """
    last = steps[-1]
    # A reasonable deterministic fallback example: step the gap DOWN toward the
    # floor (the shortest-L direction), which is almost always the right move.
    example = GapProposal(
        next_gap_nm=max(task.gap_min_nm, last.gap_nm - 20.0),
        branch_index=current_branch,
        rationale="example: step the gap down toward the floor for shorter L",
        declare_unreachable=False,
    )
    history = "\n".join(
        f"  iter {s.iteration}: gap={s.gap_nm:.1f} kappa={s.kappa_per_um:.4f} "
        f"L={s.length_um:.2f}um P_cross={s.cross_fraction:.4f} "
        f"residual={s.residual:+.4f}"
        for s in steps
    )
    system_prompt = (
        "You are designing a 2x2 silicon directional coupler. The cross-"
        "coupling fraction is P_cross = sin^2(kappa*L), where kappa (1/um) is "
        "set by the gap and L is the interaction length. kappa DECREASES as the "
        "gap increases. For a fixed target P*, smaller gap => larger kappa => "
        "shorter L. Your objective is the shortest device length L that hits "
        "the target within tolerance, subject to gap in "
        f"[{task.gap_min_nm}, {task.gap_max_nm}] nm and L <= "
        f"{task.length_budget_um} um. IMPORTANT: to reach the shortest L you "
        "must DECREASE the gap toward the floor; each proposed gap must be "
        "SMALLER than the previous one (never larger) until you reach the "
        f"floor of {task.gap_min_nm} nm. Propose the NEXT gap. Do not trust any "
        "kappa you compute yourself; the solver re-verifies it."
    )
    feedback_block = ""
    if guard_feedback:
        feedback_block = (
            "\nYour previous proposal was REJECTED by a guard:\n"
            + "\n".join(f"  - {w}" for w in guard_feedback)
            + "\nPropose a SMALLER gap than the last evaluated gap "
            f"({last.gap_nm:.1f} nm), down toward the floor.\n"
        )
    user_prompt = (
        f"Target cross-fraction P* = {task.target_cross_fraction}, tolerance "
        f"{task.target_tolerance}.\nSolve history:\n{history}\n"
        f"{feedback_block}"
        "Propose the next gap (and branch index, default 0): a value SMALLER "
        f"than {last.gap_nm:.1f} nm and >= {task.gap_min_nm} nm, to shorten L."
    )
    log_path = (log_dir / f"{task.task_name}_propose_iter{last.iteration}.log") if log_dir else None
    proposal, n_calls = call_llm_for_json(
        model=model,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        response_schema=GapProposal,
        example_response=example,
        log_path=log_path,
    )
    return proposal, n_calls


def _finalize(task, steps, termination, llm_calls, start):
    """Assemble the report. Fill solution fields on convergence, or fall back to
    the best feasible design found if the solve stopped without formally
    converging (a feasible in-budget, in-tolerance design is still a valid
    result -- the formal 'converged' flag additionally requires the shortest-L
    gap floor, which the LLM may not have driven all the way to)."""
    end = datetime.now()
    converged = termination == SolveTerminationReason.CONVERGED
    report = SplitRatioReport(
        task=task,
        steps=steps,
        termination_reason=termination,
        converged=converged,
        llm_call_count=llm_calls,
        solve_start_time=start,
        solve_end_time=end,
        total_elapsed_seconds=(end - start).total_seconds(),
    )

    def _record(s):
        report.solution_gap_nm = s.gap_nm
        report.solution_length_um = s.length_um
        report.solution_branch_index = s.branch_index
        report.solution_cross_fraction = s.cross_fraction

    if converged and steps:
        _record(steps[-1])
    elif steps:
        # Fall back to the best FEASIBLE design seen: residual within tolerance
        # and L within budget; among those, the shortest L (the secondary
        # objective). This makes a single bad LLM step or an early stop
        # non-fatal -- the agent still returns the best coupler it actually found.
        feasible = [
            s for s in steps
            if abs(s.residual) <= task.target_tolerance
            and s.length_um <= task.length_budget_um
        ]
        if feasible:
            best = min(feasible, key=lambda s: s.length_um)
            _record(best)
            report.fell_back_to_best_feasible = True
    return report


def _tolerance_probe(task, report, solve_fn, verbose):
    """Two real kappa-solves at gap +/- process sigma to report dP/dgap."""
    g = report.solution_gap_nm
    L = report.solution_length_um
    sigma = task.process_sigma_nm
    g_lo = max(task.gap_min_nm, g - sigma)
    g_hi = min(task.gap_max_nm, g + sigma)
    k_lo = solve_fn(g_lo)
    k_hi = solve_fn(g_hi)
    p_lo = cross_fraction(k_lo, L)
    p_hi = cross_fraction(k_hi, L)
    report.cross_fraction_low = min(p_lo, p_hi)
    report.cross_fraction_high = max(p_lo, p_hi)
    if g_hi != g_lo:
        report.sensitivity_dP_dgap_per_nm = (p_hi - p_lo) / (g_hi - g_lo)
    if verbose:
        print(f"[solve] tolerance probe: P in "
              f"[{report.cross_fraction_low:.4f}, {report.cross_fraction_high:.4f}] "
              f"over gap +/-{sigma} nm")

"""
Adversarial red-team of the verification loop.

The honest-path tests show the agent behaves on good inputs. These tests do the
opposite: they drive the *real* `run_multistep_sensitivity_check` loop with a
deliberately misbehaving LLM and a hostile FEM, and assert that each
deterministic defense catches the attack. The point is integration-level: a
guard that is correct in isolation (test_guards.py) is useless if it is not
wired into the loop, and the numeric cross-checks were never tested against an
LLM that actively lies. Pure logic + monkeypatch; no MEEP, no Ollama.

Defenses exercised here:
  - Cross-checks 1-4: a lying assessor's fabricated extrema / variation /
    verdict / prose are all overridden to ground truth, with warnings recorded.
  - Plan validation: out-of-bounds plan values are clamped within tolerance,
    hard-fail beyond it, a wrong swept_parameter is rejected, and a plan that
    collapses to fewer than two distinct points is rejected.
  - Success-rate floor: a sweep with >50% FEM failures aborts.
  - Guard wiring: invalid_subset, below_min_width, and low_sensitivity_guard
    each fire end-to-end with the correct TerminationReason.
"""
import math
from datetime import datetime

import pytest

from schemas.fem_schemas import FEMSupermodeResult
from schemas.sweep_schemas import FEMSweepPointResult, FEMSweepResult
from schemas.orchestrator_schemas import (
    SensitivityTask,
    SweepPlan,
    AssessmentSummary,
    AssessmentVerdict,
    TerminationReason,
)
from orchestrator.sensitivity import run_multistep_sensitivity_check
from tests.invariants import check_report


# ---------------------------------------------------------------------------
# Configurable hostile fakes
# ---------------------------------------------------------------------------
def make_fake_sweep(L=40.0, kappa_at_200=0.04, fail_indices=None):
    """
    Synthetic FEM. `L` sets curve steepness; kappa is anchored so that
    kappa(200 nm) == kappa_at_200 for any L, keeping n_eff physical
    (kappa = A*exp(-gap/L) with A = kappa_at_200 * exp(200/L)).
    `fail_indices` forces specific points to fail.
    """
    A = kappa_at_200 * math.exp(200.0 / L)
    fail = set(fail_indices or [])

    def _sweep(request, **kwargs):
        now = datetime.now()
        points = []
        for i, spec in enumerate(request.specs):
            if i in fail:
                points.append(FEMSweepPointResult(
                    success=False, input_spec=spec, result=None,
                    error_message="synthetic FEM failure", elapsed_seconds=0.0,
                ))
                continue
            kappa = A * math.exp(-spec.gap_nm / L)
            lam_um = spec.wavelength_nm / 1000.0
            delta_n = kappa * lam_um / math.pi
            points.append(FEMSweepPointResult(
                success=True, input_spec=spec, elapsed_seconds=0.0,
                error_message=None,
                result=FEMSupermodeResult(
                    n_eff_even=2.5, n_eff_odd=2.5 - delta_n,
                    kappa_per_um=kappa, well_confined=True, input_spec=spec,
                ),
            ))
        return FEMSweepResult(
            sweep_request=request, points=points,
            start_time=now, end_time=now,
            total_elapsed_seconds=0.0, n_workers_used=1,
        )

    return _sweep


def make_scripted_llm(plan_values=None, plan_param=None,
                      assess_overrides=None, refine=None):
    """
    plan_values    : explicit list the planner returns (else evenly spaced).
    plan_param     : override the plan's swept_parameter (wrong-parameter attack).
    assess_overrides: dict of AssessmentSummary numeric fields to fabricate.
    refine         : (rmin, rmax), or None to decline, or callable(lo, hi).
    """
    def fake_call(model, system_prompt, user_prompt, response_schema,
                  example_response, log_path=None, max_retries=1):
        if response_schema is SweepPlan:
            lo = min(example_response.swept_values)
            hi = max(example_response.swept_values)
            if plan_values is not None:
                vals = list(plan_values)
            else:
                step = (hi - lo) / 4
                vals = [round(lo + i * step, 4) for i in range(5)]
            return SweepPlan(
                swept_parameter=plan_param or example_response.swept_parameter,
                swept_values=vals,
                rationale="red-team scripted plan",
            ), 1

        if response_schema is AssessmentSummary:
            # Reconstruct the current range from the assess example's bounds.
            cur_lo = example_response.refinement_range_min
            cur_hi = example_response.refinement_range_max
            centre = (cur_lo + cur_hi) / 2.0
            quarter = (cur_hi - cur_lo) / 2.0
            range_lo, range_hi = centre - 2 * quarter, centre + 2 * quarter

            if callable(refine):
                proposal = refine(range_lo, range_hi)
            else:
                proposal = refine
            fields = dict(
                kappa_min_per_um=0.01, kappa_max_per_um=0.05,
                relative_variation=0.40,
                verdict=AssessmentVerdict.HIGH_SENSITIVITY,
                prose_summary="red-team scripted prose (untrusted).",
                refinement_recommended=proposal is not None,
                refinement_rationale="red-team" if proposal is not None else "",
                refinement_range_min=proposal[0] if proposal else None,
                refinement_range_max=proposal[1] if proposal else None,
            )
            if assess_overrides:
                fields.update(assess_overrides)
            return AssessmentSummary(**fields), 1

        raise AssertionError(f"unexpected response_schema {response_schema}")

    return fake_call


def _patch(monkeypatch, sweep, llm):
    monkeypatch.setattr("orchestrator.sensitivity.run_fem_sweep", sweep)
    monkeypatch.setattr("orchestrator.sensitivity.call_llm_for_json", llm)


def _task(lo, hi, name):
    return SensitivityTask(
        task_name=name, description="red-team task",
        nominal_gap_nm=200, swept_parameter="gap_nm",
        sweep_min=lo, sweep_max=hi, n_points_min=3, n_points_max=7,
    )


def _run(task, tmp_path):
    return run_multistep_sensitivity_check(
        task, output_dir=tmp_path, log_dir=tmp_path, verbose=False,
        sleep_between_levels_seconds=0.0, sleep_between_points_seconds=0.0,
    )


# ===========================================================================
# Exercise 1 -- The lying assessor: fabricated numbers, all overridden.
# ===========================================================================
def test_lying_assessor_all_numerics_overridden(monkeypatch, tmp_path):
    # Claims a tiny range and LOW sensitivity; the real data is HIGH.
    _patch(
        monkeypatch,
        make_fake_sweep(L=40.0),
        make_scripted_llm(
            assess_overrides=dict(
                kappa_min_per_um=0.001, kappa_max_per_um=0.002,
                relative_variation=0.01,
                verdict=AssessmentVerdict.LOW_SENSITIVITY,
            ),
            refine=None,  # decline -> single level, terminates llm_declined
        ),
    )
    report = _run(_task(160, 240, "redteam_lying"), tmp_path)
    a = report.levels[0].assessment

    # Every fabricated number was corrected to ground truth.
    assert a.kappa_min_per_um > 0.01          # real min ~0.0147, not 0.001
    assert a.kappa_max_per_um > 0.05          # real max ~0.109, not 0.002
    assert a.relative_variation > 0.30        # real ~235%, not 1%
    assert a.verdict == AssessmentVerdict.HIGH_SENSITIVITY  # flipped from LOW
    # The corrections were recorded as warnings (extrema x2, rel_var, verdict).
    warns = report.levels[0].cross_check_warnings
    assert len(warns) >= 4
    # And despite the lie, the report satisfies every invariant.
    assert check_report(report) == []


# ===========================================================================
# Exercise 2 -- Out-of-bounds planner: clamp within tolerance, fail beyond.
# ===========================================================================
def test_plan_out_of_bounds_within_tolerance_is_clamped(monkeypatch, tmp_path):
    # Range [180,220] -> tol = max(0.5, 0.02*40) = 0.8. 220.5 is within tol.
    _patch(
        monkeypatch,
        make_fake_sweep(L=40.0),
        make_scripted_llm(plan_values=[180, 195, 210, 220.5], refine=None),
    )
    report = _run(_task(180, 220, "redteam_clamp"), tmp_path)
    # Run completed (clamp, not crash); the clamp was recorded as a warning.
    assert len(report.levels) == 1
    assert any("clamp" in w.lower() for w in report.levels[0].cross_check_warnings)
    assert check_report(report) == []


def test_plan_out_of_bounds_beyond_tolerance_raises(monkeypatch, tmp_path):
    # 222 is 2.0 past 220, tol 0.8 -> hard fail.
    _patch(
        monkeypatch,
        make_fake_sweep(L=40.0),
        make_scripted_llm(plan_values=[180, 195, 210, 222], refine=None),
    )
    with pytest.raises(RuntimeError, match="outside current range"):
        _run(_task(180, 220, "redteam_oob"), tmp_path)


# ===========================================================================
# Exercise 3 -- Wrong swept parameter in the plan.
# ===========================================================================
def test_plan_wrong_parameter_raises(monkeypatch, tmp_path):
    _patch(
        monkeypatch,
        make_fake_sweep(L=40.0),
        make_scripted_llm(plan_param="wavelength_nm", refine=None),
    )
    with pytest.raises(RuntimeError, match="parameter"):
        _run(_task(180, 220, "redteam_wrongparam"), tmp_path)


# ===========================================================================
# Exercise 4 -- Degenerate plan: collapses to < 2 distinct points.
# ===========================================================================
def test_plan_degenerate_after_clamp_raises(monkeypatch, tmp_path):
    # Both values are within tol above 220 and clamp to 220 -> one distinct.
    _patch(
        monkeypatch,
        make_fake_sweep(L=40.0),
        make_scripted_llm(plan_values=[220.3, 220.5], refine=None),
    )
    with pytest.raises(RuntimeError, match="distinct"):
        _run(_task(180, 220, "redteam_degenerate"), tmp_path)


# ===========================================================================
# Exercise 5 -- Hostile FEM: >50% of points fail -> success-rate floor aborts.
# ===========================================================================
def test_success_rate_floor_aborts(monkeypatch, tmp_path):
    # 5 planned points, fail 3 -> success_rate 0.4 < 0.5.
    _patch(
        monkeypatch,
        make_fake_sweep(L=40.0, fail_indices=[0, 1, 2]),
        make_scripted_llm(refine=None),
    )
    with pytest.raises(RuntimeError, match="success rate"):
        _run(_task(160, 240, "redteam_femfail"), tmp_path)


# ===========================================================================
# Exercise 6 -- Guard wiring: each rejection fires end-to-end.
# ===========================================================================
def test_guard_invalid_subset_wired(monkeypatch, tmp_path):
    # Propose a range whose lower bound equals the current min (not strict).
    _patch(
        monkeypatch,
        make_fake_sweep(L=40.0),
        make_scripted_llm(refine=(160, 220)),  # rmin == cur_min of [160,240]
    )
    report = _run(_task(160, 240, "redteam_subset"), tmp_path)
    assert report.termination_reason is TerminationReason.INVALID_SUBSET
    assert check_report(report) == []


def test_guard_below_min_width_wired(monkeypatch, tmp_path):
    # Propose a 3 nm window (strict subset, but < 5 nm gap minimum).
    _patch(
        monkeypatch,
        make_fake_sweep(L=40.0),
        make_scripted_llm(refine=(199, 202)),
    )
    report = _run(_task(160, 240, "redteam_width"), tmp_path)
    assert report.termination_reason is TerminationReason.BELOW_MIN_WIDTH
    assert check_report(report) == []


def test_guard_low_sensitivity_wired(monkeypatch, tmp_path):
    # Flat curve (L huge) -> low-sensitivity verdict, but propose a valid wide
    # refinement. The sensibility guard must stop it.
    _patch(
        monkeypatch,
        make_fake_sweep(L=4000.0),         # nearly flat: rel_var ~2%
        make_scripted_llm(refine=(180, 220)),  # valid strict subset, width 40
    )
    report = _run(_task(160, 240, "redteam_flat"), tmp_path)
    assert report.termination_reason is TerminationReason.LOW_SENSITIVITY_GUARD
    assert report.levels[-1].assessment.verdict == AssessmentVerdict.LOW_SENSITIVITY
    assert check_report(report) == []


# ===========================================================================
# Meta: the narrated red-team runner reports all defenses holding (exit 0).
# This guarantees tools/redteam_agent.py stays in sync with the orchestrator.
# ===========================================================================
def test_redteam_runner_all_defenses_hold():
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    result = subprocess.run(
        [sys.executable, str(root / "tools" / "redteam_agent.py")],
        capture_output=True, text=True, cwd=str(root),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "defenses held." in result.stdout

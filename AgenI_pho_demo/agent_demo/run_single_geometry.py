"""
Single-geometry runner for the multi-step orchestrator.

Usage:
    python run_single_geometry.py <name>

where <name> is one of:
    gap        --- gap sensitivity, [180, 220] nm (Geometry 1)
    wavelength --- wavelength C-band, [1530, 1570] nm (Geometry 2)
    widegap    --- wide-gap [150, 300] nm sweep (Geometry 3)

Each invocation is a fresh Python process: releases all memory, gives
the GPU/CPU full thermal recovery before the next run. Cooldowns
between levels (15s) and between FEM points (3s) are enabled by
default in the orchestrator for thermal safety.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "code"))

from schemas.orchestrator_schemas import SensitivityTask
from orchestrator.sensitivity import run_multistep_sensitivity_check


GEOMETRIES = {
    "gap": SensitivityTask(
        task_name="multistep_gap_sensitivity",
        description=(
            "Determine how the coupling coefficient kappa at the nominal "
            "directional-coupler design (500 nm width, 220 nm height, "
            "200 nm gap, 1550 nm wavelength on SOI) varies with the gap, "
            "refining if a region of steep change is identified."
        ),
        nominal_waveguide_width_nm=500,
        nominal_waveguide_height_nm=220,
        nominal_gap_nm=200,
        nominal_wavelength_nm=1550,
        swept_parameter="gap_nm",
        sweep_min=180,
        sweep_max=220,
        n_points_min=3,
        n_points_max=5,
    ),
    "wavelength": SensitivityTask(
        task_name="multistep_wavelength_cband",
        description=(
            "Determine how the coupling coefficient kappa at the nominal "
            "directional-coupler design (500 nm width, 220 nm height, "
            "200 nm gap) varies with wavelength across the C-band, "
            "refining toward any region of steeper wavelength dependence."
        ),
        nominal_waveguide_width_nm=500,
        nominal_waveguide_height_nm=220,
        nominal_gap_nm=200,
        nominal_wavelength_nm=1550,
        swept_parameter="wavelength_nm",
        sweep_min=1530,
        sweep_max=1570,
        n_points_min=3,
        n_points_max=5,
    ),
    "widegap": SensitivityTask(
        task_name="multistep_widegap",
        description=(
            "Determine how the coupling coefficient kappa at the nominal "
            "directional-coupler design (500 nm width, 220 nm height, "
            "1550 nm wavelength) varies across a wide gap range, refining "
            "toward the region of steepest kappa change."
        ),
        nominal_waveguide_width_nm=500,
        nominal_waveguide_height_nm=220,
        nominal_gap_nm=200,
        nominal_wavelength_nm=1550,
        swept_parameter="gap_nm",
        sweep_min=150,
        sweep_max=300,
        n_points_min=3,
        n_points_max=5,
    ),
    "steepwide": SensitivityTask(
        # Best-effort candidate for exercising a NON-low-sensitivity live
        # termination (converged or depth_cap). Honest physics caveat: for a
        # monotone exponential kappa(gap), the relative variation over a window
        # of half-width h is 2*sinh(h/L), which depends only on h, not on where
        # the window sits or how wide it STARTED. So each narrowing shrinks the
        # variation regardless, and with the SOI decay length L ~ 90-130 nm a
        # gap sweep flattens into the low-sensitivity guard before the depth cap
        # (this is why gap/wavelength/widegap all terminate that way). Starting
        # wider does not change that; it only adds levels before the flatten.
        # The one lever that helps is a SHORTER effective decay length, which
        # the strongly-coupled small-gap regime below approximates (the weak-
        # coupling exponential steepens as the guides' modes overlap). This
        # window therefore has the best -- but not guaranteed -- chance of a
        # live converged/depth_cap. The RELIABLE coverage of those two paths is
        # deterministic and lives in tests/test_termination_paths.py, which does
        # not depend on Qwen's stochastic narrowing or on the physics holding.
        task_name="multistep_steepwide",
        description=(
            "Determine how the coupling coefficient kappa at the nominal "
            "directional-coupler design (500 nm width, 220 nm height, "
            "1550 nm wavelength) varies across the strongly-coupled small-gap "
            "regime, refining repeatedly toward the region of steepest kappa "
            "change."
        ),
        nominal_waveguide_width_nm=500,
        nominal_waveguide_height_nm=220,
        nominal_gap_nm=120,
        nominal_wavelength_nm=1550,
        swept_parameter="gap_nm",
        sweep_min=60,
        sweep_max=200,
        n_points_min=3,
        n_points_max=5,
    ),
}


def summarize(report, label):
    print()
    print("=" * 72)
    print(f"SUMMARY: {label}")
    print("=" * 72)
    print(f"Swept parameter:    {report.task.swept_parameter}")
    print(f"Levels executed:    {len(report.levels)}")
    print(f"Termination reason: {report.termination_reason.value}")
    print(f"LLM calls (total):  {report.llm_call_count}")
    print(f"Total elapsed:      {report.total_elapsed_seconds:.1f}s")
    print("Per-level breakdown:")
    for lvl in report.levels:
        a = lvl.assessment
        print(f"  Level {lvl.level}: range "
              f"[{lvl.range_min:.2f}, {lvl.range_max:.2f}], "
              f"verdict={a.verdict.value}, "
              f"rel_var={a.relative_variation*100:.1f}%, "
              f"refine={a.refinement_recommended}")
        for w in lvl.cross_check_warnings:
            short = w.replace("WARNING: ", "")
            print(f"    [warn] {short[:78]}")


def main():
    if len(sys.argv) != 2:
        print("Usage: python run_single_geometry.py <gap|wavelength|widegap>")
        sys.exit(2)

    name = sys.argv[1].lower().strip()
    if name not in GEOMETRIES:
        print(f"Unknown geometry: '{name}'")
        print(f"Available: {', '.join(GEOMETRIES.keys())}")
        sys.exit(2)

    task = GEOMETRIES[name]

    print("#" * 72)
    print(f"# RUNNING GEOMETRY: {name}")
    print(f"# Task: {task.task_name}")
    print(f"# Swept: {task.swept_parameter} in [{task.sweep_min}, {task.sweep_max}]")
    print("# Thermal cooldowns: 15s between levels, 3s between FEM points")
    print("#" * 72)

    report = run_multistep_sensitivity_check(task, verbose=True)
    summarize(report, f"Geometry '{name}'")


if __name__ == "__main__":
    main()

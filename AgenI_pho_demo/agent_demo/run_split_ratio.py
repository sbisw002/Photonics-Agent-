#!/usr/bin/env python3
"""
Run the Task 2 split-ratio design agent on the real MPB stack.

Usage:
    python run_split_ratio.py              # runs the default 50/50 splitter
    python run_split_ratio.py tap_9010     # a named target below
    python run_split_ratio.py --list

Each target solves jointly for (gap, length) to hit a cross-coupling ratio,
choosing the shortest feasible device length, then probes the fabrication
tolerance at the solution. Requires the photonics-agent env (MEEP/MPB) and
Ollama serving qwen2.5:7b. The deterministic control-logic coverage that does
NOT need that stack lives in tests/test_splitratio.py.
"""
import sys
from pathlib import Path

# Make the code/ package layout importable the same way the orchestrators do.
sys.path.insert(0, str(Path(__file__).resolve().parent / "code"))

from schemas.splitratio_schemas import SplitRatioTask  # noqa: E402
from orchestrator.splitratio import run_split_ratio_solve  # noqa: E402

TARGETS = {
    "splitter_5050": SplitRatioTask(
        task_name="splitter_5050",
        description="50/50 3 dB directional-coupler splitter: shortest L "
                    "achieving equal power split, gap in [150,300] nm.",
        target_cross_fraction=0.5,
        target_tolerance=0.01,
        gap_min_nm=150, gap_max_nm=300,
        length_budget_um=200.0,
        max_iterations=10,
    ),
    "tap_9010": SplitRatioTask(
        task_name="tap_9010",
        description="10% tap: couple 10% of power to the drop port, shortest L, "
                    "gap in [150,300] nm.",
        target_cross_fraction=0.10,
        target_tolerance=0.01,
        gap_min_nm=150, gap_max_nm=300,
        length_budget_um=200.0,
        max_iterations=10,
    ),
    "tap_0199": SplitRatioTask(
        task_name="tap_0199",
        description="1% monitor tap: a weak 1% tap, testing the small-target "
                    "regime where L is short and tolerance is tight.",
        target_cross_fraction=0.01,
        target_tolerance=0.002,
        gap_min_nm=150, gap_max_nm=350,
        length_budget_um=200.0,
        max_iterations=12,
    ),
}


def summarize(report):
    print("\n" + "=" * 72)
    print(f"# RESULT: {report.task.task_name}")
    print("=" * 72)
    print(f"termination     : {report.termination_reason.value}")
    print(f"converged       : {report.converged}")
    if report.converged:
        print(f"solution gap    : {report.solution_gap_nm:.1f} nm")
        print(f"solution length : {report.solution_length_um:.3f} um")
        print(f"branch index    : {report.solution_branch_index}")
        print(f"cross fraction  : {report.solution_cross_fraction:.4f} "
              f"(target {report.task.target_cross_fraction})")
        if report.sensitivity_dP_dgap_per_nm is not None:
            print(f"dP/dgap         : {report.sensitivity_dP_dgap_per_nm:+.5f} /nm")
            print(f"P band (+/-{report.task.process_sigma_nm:.0f} nm): "
                  f"[{report.cross_fraction_low:.4f}, "
                  f"{report.cross_fraction_high:.4f}]")
    print(f"iterations      : {len(report.steps)}")
    print(f"LLM calls       : {report.llm_call_count}")
    print(f"elapsed         : {report.total_elapsed_seconds:.1f} s")


def main():
    args = sys.argv[1:]
    if args and args[0] == "--list":
        for name, t in TARGETS.items():
            print(f"  {name}: {t.description}")
        return
    name = args[0] if args else "splitter_5050"
    if name not in TARGETS:
        print(f"Unknown target '{name}'. Use --list to see options.")
        sys.exit(1)
    task = TARGETS[name]
    print("#" * 72)
    print(f"# SPLIT-RATIO SOLVE: {name}")
    print(f"# target P* = {task.target_cross_fraction}, gap in "
          f"[{task.gap_min_nm}, {task.gap_max_nm}] nm, "
          f"budget {task.length_budget_um} um")
    print("#" * 72)
    report = run_split_ratio_solve(task, verbose=True)
    summarize(report)


if __name__ == "__main__":
    main()

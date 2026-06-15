"""
FEM sweep harness: runs the FEM mode-solver specialist over a list of
cross-section specs, collects results, writes outputs.

Supports parallel execution via multiprocessing (spawn start method to
avoid MEEP/MPI fork issues). Failure-tolerant: one point failing doesn't
kill the whole sweep — failures are logged and the sweep continues.

The harness reports failures in the result; deciding what to do about
them (retry? abandon? flag for human review?) is the orchestrator's job,
not the harness's.
"""
import sys
import time
import multiprocessing as mp
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd

# Make sibling packages importable
sys.path.insert(0, str(Path(__file__).parent.parent))

from schemas.fem_schemas import FEMCrossSectionInput
from schemas.sweep_schemas import (
    FEMSweepRequest,
    FEMSweepPointResult,
    FEMSweepResult,
)


def _worker_compute_one(spec: FEMCrossSectionInput) -> FEMSweepPointResult:
    """
    Worker function called by each parallel process for one spec.

    Imports the FEM specialist *inside* the worker to ensure each process
    has its own clean MEEP/MPB import. This is required for the 'spawn'
    multiprocessing start method.

    Wraps the call in try/except so no exception escapes — failures become
    FEMSweepPointResult(success=False, ...).
    """
    # Re-set up import path inside the worker process
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from specialists.fem_modesolver import compute_fem_supermodes

    point_start = time.time()
    try:
        result = compute_fem_supermodes(spec)
        elapsed = time.time() - point_start
        return FEMSweepPointResult(
            success=True,
            input_spec=spec,
            result=result,
            error_message=None,
            elapsed_seconds=elapsed,
        )
    except Exception as e:
        elapsed = time.time() - point_start
        return FEMSweepPointResult(
            success=False,
            input_spec=spec,
            result=None,
            error_message=f"{type(e).__name__}: {str(e)}",
            elapsed_seconds=elapsed,
        )


def run_fem_sweep(
    request: FEMSweepRequest,
    output_dir: Optional[Path] = None,
    log_dir: Optional[Path] = None,
    verbose: bool = True,
    sleep_between_points_seconds: float = 0.0,
) -> FEMSweepResult:
    """
    Run an FEM sweep over a list of cross-section specs.

    Sequential if request.n_workers == 1. Parallel via multiprocessing.Pool
    with 'spawn' start method if request.n_workers > 1.

    Writes:
      - CSV with one row per successful point: {output_dir}/fem_sweep_{name}.csv
      - JSON log with full provenance: {log_dir}/fem_sweep_{name}.json

    Returns the FEMSweepResult.
    """
    # Resolve output paths
    project_root = Path(__file__).parent.parent.parent
    if output_dir is None:
        output_dir = project_root / "outputs"
    if log_dir is None:
        log_dir = project_root / "logs"
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    total = len(request.specs)
    n_workers = min(request.n_workers, total)  # don't spawn more workers than tasks

    if verbose:
        mode = "sequential" if n_workers == 1 else f"parallel ({n_workers} workers)"
        print(f"Starting FEM sweep '{request.sweep_name}': {total} points, {mode}")
        if request.description:
            print(f"  {request.description}")
        if sleep_between_points_seconds > 0 and n_workers == 1:
            print(f"  inter-point cooldown: {sleep_between_points_seconds:.1f}s")

    start_time = datetime.now()

    point_results: list[FEMSweepPointResult] = []

    if n_workers == 1:
        # Sequential path
        for i, spec in enumerate(request.specs, start=1):
            if verbose:
                print(f"  [{i}/{total}] w={spec.waveguide_width_nm}, "
                      f"h={spec.waveguide_height_nm}, g={spec.gap_nm}, "
                      f"λ={spec.wavelength_nm}... ", end="", flush=True)
            point_result = _worker_compute_one(spec)
            point_results.append(point_result)
            if verbose:
                if point_result.success:
                    print(f"κ={point_result.result.kappa_per_um:.4f} per μm "
                          f"({point_result.elapsed_seconds:.1f}s)")
                else:
                    print(f"FAILED — {point_result.error_message[:60]}")
            # Thermal cooldown: pause between FEM points if requested.
            # Skipped on the last point (no next iteration to cool for).
            if sleep_between_points_seconds > 0 and i < total:
                time.sleep(sleep_between_points_seconds)
    else:
        # Parallel path: use spawn context to avoid MEEP fork issues
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=n_workers) as pool:
            # pool.map preserves input order in its output, so results line up
            # with request.specs without any manual re-indexing.
            point_results = pool.map(_worker_compute_one, request.specs)

            if verbose:
                for i, p in enumerate(point_results, start=1):
                    if p.success:
                        print(f"  [{i}/{total}] κ={p.result.kappa_per_um:.4f} per μm "
                              f"({p.elapsed_seconds:.1f}s)")
                    else:
                        print(f"  [{i}/{total}] FAILED — {p.error_message[:60]}")

    end_time = datetime.now()
    total_elapsed = (end_time - start_time).total_seconds()

    sweep_result = FEMSweepResult(
        sweep_request=request,
        points=point_results,
        start_time=start_time,
        end_time=end_time,
        total_elapsed_seconds=total_elapsed,
        n_workers_used=n_workers,
    )

    # Write CSV (only successful points; failures stay in the JSON log)
    csv_rows = []
    for p in point_results:
        if p.success and p.result is not None:
            csv_rows.append({
                "waveguide_width_nm": p.input_spec.waveguide_width_nm,
                "waveguide_height_nm": p.input_spec.waveguide_height_nm,
                "gap_nm": p.input_spec.gap_nm,
                "wavelength_nm": p.input_spec.wavelength_nm,
                "n_eff_even": p.result.n_eff_even,
                "n_eff_odd": p.result.n_eff_odd,
                "kappa_per_um": p.result.kappa_per_um,
                "well_confined": p.result.well_confined,
                "elapsed_seconds": p.elapsed_seconds,
            })
    csv_path = output_dir / f"fem_sweep_{request.sweep_name}.csv"
    if csv_rows:
        pd.DataFrame(csv_rows).to_csv(csv_path, index=False)
        if verbose:
            print(f"\nWrote {len(csv_rows)} successful results to {csv_path}")
    else:
        if verbose:
            print("\nNo successful results; CSV not written.")

    # Write JSON log with full provenance
    log_path = log_dir / f"fem_sweep_{request.sweep_name}.json"
    with open(log_path, "w") as f:
        f.write(sweep_result.model_dump_json(indent=2))
    if verbose:
        print(f"Wrote sweep log to {log_path}")

    if verbose:
        print(f"\nSweep '{request.sweep_name}' complete:")
        print(f"  Success: {sweep_result.success_count}/{total} "
              f"({sweep_result.success_rate * 100:.1f}%)")
        print(f"  Total time: {total_elapsed:.1f}s")
        if n_workers > 1:
            sequential_estimate = sum(p.elapsed_seconds for p in point_results)
            speedup = sequential_estimate / total_elapsed if total_elapsed > 0 else 0
            print(f"  Speedup: {speedup:.1f}x (sequential estimate: "
                  f"{sequential_estimate:.1f}s)")

    return sweep_result

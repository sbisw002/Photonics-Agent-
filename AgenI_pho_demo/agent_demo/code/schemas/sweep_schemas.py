"""
Pydantic schemas for FEM cross-section sweeps.

The primary input is a list of FEMCrossSectionInput specs — each spec
is one cross-section calculation. This decouples "what to compute" from
"how the parameter space is structured": the orchestrator can build the
list as a Cartesian-product grid, an irregular sampling, named process
corners, or a list of points to retry.

A helper grid_to_specs() builds a Cartesian-product list from per-parameter
lists, for the common case where that's what's wanted.
"""
import itertools
from datetime import datetime
from typing import Optional
from pydantic import BaseModel, Field

from schemas.fem_schemas import FEMCrossSectionInput, FEMSupermodeResult


class FEMSweepRequest(BaseModel):
    """
    A request to run an FEM sweep over a list of cross-section specs.
    """

    specs: list[FEMCrossSectionInput] = Field(
        ..., min_length=1,
        description="List of cross-section specs to compute. Each spec is one "
                    "FEM calculation."
    )
    sweep_name: str = Field(
        default="unnamed_sweep",
        description="Human-readable name for this sweep, used in output filenames."
    )
    description: Optional[str] = Field(
        default=None,
        description="Optional description of what this sweep is for."
    )
    n_workers: int = Field(
        default=1, ge=1, le=32,
        description="Number of parallel worker processes to use. Set to 1 for "
                    "sequential execution. Each worker imports MEEP independently, "
                    "so startup overhead is ~1-2 seconds per worker."
    )


def grid_to_specs(
    waveguide_width_nm: list[float],
    waveguide_height_nm: list[float],
    gap_nm: list[float],
    wavelength_nm: list[float],
    n_silicon: float = 3.476,
    n_oxide: float = 1.444,
    box_width_nm: float = 4000,
    box_height_nm: float = 2000,
    resolution: int = 64,
) -> list[FEMCrossSectionInput]:
    """
    Helper: build a list of FEMCrossSectionInput specs from per-parameter lists,
    taking the Cartesian product of all parameter combinations.

    Example:
      grid_to_specs(waveguide_width_nm=[500], waveguide_height_nm=[220],
                    gap_nm=[150, 200, 250], wavelength_nm=[1550])
      returns 3 specs (one per gap value, all other parameters fixed).
    """
    specs = []
    for w, h, g, lam in itertools.product(
        waveguide_width_nm, waveguide_height_nm, gap_nm, wavelength_nm
    ):
        specs.append(FEMCrossSectionInput(
            waveguide_width_nm=w,
            waveguide_height_nm=h,
            gap_nm=g,
            wavelength_nm=lam,
            n_silicon=n_silicon,
            n_oxide=n_oxide,
            box_width_nm=box_width_nm,
            box_height_nm=box_height_nm,
            resolution=resolution,
        ))
    return specs


class FEMSweepPointResult(BaseModel):
    """Result of a single point in an FEM sweep (one cross-section calculation)."""

    success: bool = Field(
        ...,
        description="True if the FEM calculation completed; False if it errored."
    )
    input_spec: FEMCrossSectionInput = Field(
        ...,
        description="The input spec for this point."
    )
    result: Optional[FEMSupermodeResult] = Field(
        default=None,
        description="The FEM result, if success=True. None if success=False."
    )
    error_message: Optional[str] = Field(
        default=None,
        description="The error message, if success=False. None if success=True."
    )
    elapsed_seconds: float = Field(
        ..., ge=0,
        description="Wallclock time for this single FEM calculation."
    )


class FEMSweepResult(BaseModel):
    """Complete result of a sweep: per-point outcomes plus summary metadata."""

    sweep_request: FEMSweepRequest = Field(
        ...,
        description="The original sweep request (for provenance)."
    )
    points: list[FEMSweepPointResult] = Field(
        ...,
        description="One result per input spec, in order."
    )
    start_time: datetime = Field(
        ...,
        description="When the sweep started."
    )
    end_time: datetime = Field(
        ...,
        description="When the sweep finished."
    )
    total_elapsed_seconds: float = Field(
        ..., ge=0,
        description="Total wallclock time for the entire sweep."
    )
    n_workers_used: int = Field(
        ..., ge=1,
        description="Actual number of worker processes used."
    )

    @property
    def success_count(self) -> int:
        return sum(1 for p in self.points if p.success)

    @property
    def failure_count(self) -> int:
        return sum(1 for p in self.points if not p.success)

    @property
    def success_rate(self) -> float:
        if not self.points:
            return 0.0
        return self.success_count / len(self.points)

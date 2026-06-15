"""
Schemas for Task 2: joint (gap, length) coupler design for a target split ratio.

These follow the same typed-boundary discipline as the Task 1 orchestrator
schemas. The LLM proposes the next gap to try; the orchestrator owns every
single-right-answer quantity (kappa via real MPB, L and P_cross in closed
form, the residual, the convergence test) and bounds the LLM's proposal with
deterministic guards.
"""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator


class SolveTerminationReason(str, Enum):
    """Why the split-ratio solve loop stopped."""
    CONVERGED = "converged"
    TARGET_UNREACHABLE = "target_unreachable"
    OUT_OF_BOUNDS = "out_of_bounds"
    OSCILLATION_CAP = "oscillation_cap"
    DEPTH_CAP = "depth_cap"
    LLM_DECLINED = "llm_declined"


class SplitRatioTask(BaseModel):
    """
    Design a 2x2 directional coupler to a target cross-coupling power ratio,
    solving jointly over gap and interaction length L.
    """
    task_name: str = Field(..., description="Short identifier for the task.")
    description: str = Field(..., description="Human-readable task description.")

    target_cross_fraction: float = Field(
        ..., gt=0.0, lt=1.0,
        description="Target fraction of power coupled to the neighbouring "
                    "waveguide, P* in (0,1). 0.5 = 50/50 splitter; 0.1 = 10% tap."
    )
    target_tolerance: float = Field(
        default=0.01, gt=0.0, lt=0.5,
        description="Absolute tolerance on the cross-coupling fraction. The "
                    "solve converges when |P_cross - P*| <= this."
    )

    # Fixed cross-section parameters (everything except the gap, which is solved).
    waveguide_width_nm: float = Field(default=500, gt=0)
    waveguide_height_nm: float = Field(default=220, gt=0)
    wavelength_nm: float = Field(default=1550, gt=0)

    # Gap search bounds (the first free variable).
    gap_min_nm: float = Field(
        ..., gt=0,
        description="Fabrication-floor gap (nm); the solve will not propose a "
                    "gap below this."
    )
    gap_max_nm: float = Field(
        ..., gt=0,
        description="Upper gap bound (nm); weak-coupling end of the search."
    )

    # Length budget (the second free variable is derived, but bounded here).
    length_budget_um: float = Field(
        default=200.0, gt=0,
        description="Maximum admissible interaction length L (um). A target "
                    "requiring L beyond this on every admissible branch is "
                    "unreachable."
    )

    # Secondary objective that resolves the (gap, L) degeneracy.
    secondary_objective: str = Field(
        default="min_length",
        description="How to choose among the degenerate solutions. "
                    "'min_length' = shortest device L (default)."
    )

    # Solve-loop controls.
    max_iterations: int = Field(default=8, gt=0, le=30)
    process_sigma_nm: float = Field(
        default=5.0, gt=0,
        description="Fabrication 1-sigma on the gap, used for the tolerance "
                    "probe at the converged solution."
    )

    @field_validator("gap_max_nm")
    @classmethod
    def _max_above_min(cls, v, info):
        gmin = info.data.get("gap_min_nm")
        if gmin is not None and v <= gmin:
            raise ValueError("gap_max_nm must be greater than gap_min_nm")
        return v

    @field_validator("secondary_objective")
    @classmethod
    def _known_objective(cls, v):
        allowed = {"min_length"}
        if v not in allowed:
            raise ValueError(f"secondary_objective must be one of {allowed}")
        return v


class GapProposal(BaseModel):
    """The LLM's proposal for the next gap to evaluate (a root-finding step)."""
    next_gap_nm: float = Field(
        ..., gt=0,
        description="The next gap (nm) to evaluate, chosen to drive the "
                    "cross-coupling toward the target under the secondary objective."
    )
    branch_index: int = Field(
        default=0, ge=0,
        description="Which sin^2 branch n to target: kappa*L = asin(sqrt(P*)) "
                    "+ n*pi. n=0 gives the shortest L. Change only deliberately."
    )
    rationale: str = Field(
        ..., description="Brief reason for this gap and branch choice."
    )
    declare_unreachable: bool = Field(
        default=False,
        description="Set True if the LLM judges the target cannot be met within "
                    "the gap bounds and length budget on any admissible branch."
    )


class SolveStep(BaseModel):
    """One propose-verify iteration of the solve loop."""
    iteration: int = Field(..., ge=0)
    gap_nm: float = Field(..., description="Gap evaluated this step.")
    branch_index: int = Field(..., ge=0)
    kappa_per_um: float = Field(..., description="Verified kappa at this gap (real MPB).")
    length_um: float = Field(..., description="L derived from kappa, P*, branch.")
    cross_fraction: float = Field(..., description="Verified P_cross = sin^2(kappa*L).")
    residual: float = Field(..., description="cross_fraction - target.")
    proposal_rationale: str = Field(default="")
    guard_warnings: list[str] = Field(default_factory=list)


class SplitRatioReport(BaseModel):
    """Complete report from the split-ratio solve."""
    task: SplitRatioTask
    steps: list[SolveStep] = Field(default_factory=list)
    termination_reason: SolveTerminationReason

    converged: bool = Field(default=False)
    fell_back_to_best_feasible: bool = Field(
        default=False,
        description="True if the solve did not formally converge (reach the "
                    "shortest-L gap floor) but a feasible in-budget, in-tolerance "
                    "design was found and recorded as the solution."
    )
    solution_gap_nm: Optional[float] = Field(default=None)
    solution_length_um: Optional[float] = Field(default=None)
    solution_branch_index: Optional[int] = Field(default=None)
    solution_cross_fraction: Optional[float] = Field(default=None)

    # Tolerance probe at the solution (+/- process sigma on the gap).
    sensitivity_dP_dgap_per_nm: Optional[float] = Field(default=None)
    cross_fraction_low: Optional[float] = Field(default=None)
    cross_fraction_high: Optional[float] = Field(default=None)

    # FDTD validation of the converged design (independent time-domain check).
    fdtd_validated: bool = Field(
        default=False,
        description="True if an FDTD validation run was performed on the "
                    "converged (gap, L) design."
    )
    fdtd_cross_fraction: Optional[float] = Field(
        default=None,
        description="Cross-coupling fraction measured by FDTD (mode-decomposed) "
                    "at the converged design. Compare to solution_cross_fraction "
                    "(the MPB-predicted sin^2(kappa*L))."
    )
    fdtd_total_transmission: Optional[float] = Field(
        default=None,
        description="(through+cross)/input from FDTD; a loss/radiation diagnostic."
    )
    fdtd_vs_mpb_abs_error: Optional[float] = Field(
        default=None,
        description="|FDTD cross fraction - MPB-predicted cross fraction|. Small "
                    "means the two independent methods agree -- the design is "
                    "validated. Large is a real finding."
    )
    solution_kappa_per_um: Optional[float] = Field(
        default=None,
        description="Design (MPB) coupling coefficient kappa at the solution gap "
                    "(1/um). With slab-2D design this is the slab-model kappa.")
    fdtd_kappa_per_um: Optional[float] = Field(
        default=None,
        description="kappa from a multi-length FDTD sweep fitted to "
                    "m*sin^2(kappa*L + phi) (1/um). Separates kappa from the "
                    "constant phase offset phi, unlike a single-length back-out.")
    fdtd_phi_rad: Optional[float] = Field(
        default=None,
        description="Fitted constant phase offset phi (rad) from the FDTD "
                    "mini-sweep -- coupling accumulated in source/monitor "
                    "lead-ins, analogous to the bend-coupling phi in CMT models.")
    fdtd_fit_m: Optional[float] = Field(
        default=None,
        description="Fitted maximum-coupling coefficient m (<=1) from the FDTD "
                    "mini-sweep. m~1 indicates a near-ideal symmetric coupler.")
    fdtd_fit_r2: Optional[float] = Field(
        default=None,
        description="R^2 of the m*sin^2(kappa*L+phi) fit to the FDTD mini-sweep. "
                    "Near 1.0 confirms the sin^2 model describes the data.")
    fdtd_sweep_lengths_um: Optional[list[float]] = Field(
        default=None,
        description="The coupling lengths (um) used in the FDTD validation sweep.")
    fdtd_sweep_cross_fractions: Optional[list[float]] = Field(
        default=None,
        description="FDTD-measured cross fractions at fdtd_sweep_lengths_um.")
    fdtd_vs_mpb_kappa_ratio: Optional[float] = Field(
        default=None,
        description="fdtd_kappa_per_um / solution_kappa_per_um. ~1.0 means design "
                    "and validation agree on coupling strength -- the robust "
                    "comparison, with phi separated out by the fit.")
    phi_lead_in_length_um: Optional[float] = Field(
        default=None,
        description="The constant lead-in coupling length L_extra (um) used to "
                    "correct for the phase offset phi = kappa * L_extra. Set when "
                    "phi-correction is enabled.")
    corrected_length_um: Optional[float] = Field(
        default=None,
        description="Phi-corrected straight-section length: (asin(sqrt(P*))/kappa) "
                    "- L_extra. The device built at this length should hit the "
                    "target P* once the fixed lead-in coupling is accounted for.")
    corrected_length_basis: Optional[str] = Field(
        default=None,
        description="Which basis the correction used: 'fitted_kappa_phi' "
                    "(closed-loop, FDTD-fitted kappa and phi at this design -- "
                    "most accurate) or 'design_kappa_Lextra' (open-loop fallback "
                    "using design kappa and the characterized lead-in constant).")
    corrected_confirm_cross_fraction: Optional[float] = Field(
        default=None,
        description="FDTD-measured cross fraction at corrected_length_um. Should "
                    "be ~ the target P* if the phi-correction is right.")
    corrected_confirm_abs_error: Optional[float] = Field(
        default=None,
        description="|corrected_confirm_cross_fraction - target P*|. Small confirms "
                    "the phi-correction delivers the intended split.")
    fdtd_elapsed_seconds: Optional[float] = Field(default=None)
    fdtd_notes: str = Field(default="")

    llm_call_count: int = Field(default=0)
    solve_start_time: datetime
    solve_end_time: datetime
    total_elapsed_seconds: float = Field(default=0.0)

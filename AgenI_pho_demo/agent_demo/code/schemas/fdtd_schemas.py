"""
Schemas for the FDTD validation specialist.

The FDTD stage takes a DESIGNED coupler -- a cross-section plus a coupling
length L -- and measures the actual cross-coupling power fraction by
propagating a real field through the device with MEEP's time-domain solver.
This is independent of the MPB eigenmode design: MPB predicts
P_cross = sin^2(kappa * L) from the supermode index split; FDTD measures
P_cross directly from mode-decomposed output flux. Agreement validates the
design; disagreement is a real finding.
"""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field, field_validator

from schemas.fem_schemas import FEMCrossSectionInput


class FDTDCouplerInput(BaseModel):
    """A full 2x2 coupler device to validate: cross-section + coupling length."""

    cross_section: FEMCrossSectionInput = Field(
        ...,
        description="The coupler cross-section (waveguide widths, height, gap, "
                    "wavelength, indices). The same type the MPB solver uses, so "
                    "the FDTD validation runs on exactly the designed geometry."
    )
    coupling_length_um: float = Field(
        ..., gt=0,
        description="Straight interaction length L (um) over which the two "
                    "waveguides run parallel at the design gap."
    )

    # FDTD-specific controls.
    dimensions: int = Field(
        default=2, ge=2, le=3,
        description="2 for a 2D effective-index simulation (fast, laptop-"
                    "friendly; collapses the 220 nm height into an effective "
                    "slab index), 3 for a full 3D simulation (slow but exact)."
    )
    resolution: int = Field(
        default=20, gt=0,
        description="FDTD grid resolution (pixels per um). 20-30 is reasonable "
                    "for 2D validation; 3D needs the same but costs far more."
    )
    pml_um: float = Field(
        default=1.0, gt=0,
        description="PML (absorbing boundary) thickness in um."
    )
    pad_um: float = Field(
        default=1.0, gt=0,
        description="Padding between the waveguides and the PML, in um."
    )
    port_straight_um: float = Field(
        default=2.0, gt=0,
        description="Length of straight input/output waveguide beyond the "
                    "coupling region, for clean source and monitor placement."
    )
    n_eff_slab: Optional[float] = Field(
        default=None,
        description="Effective index of the 220 nm Si slab for the 2D "
                    "approximation. If None, a default for 220 nm SOI at 1550 "
                    "nm (~2.85) is used. Ignored for 3D."
    )

    @field_validator("dimensions")
    @classmethod
    def _supported_dims(cls, v):
        if v not in (2, 3):
            raise ValueError("dimensions must be 2 or 3")
        return v


class FDTDCouplerResult(BaseModel):
    """Measured power split from the FDTD simulation."""

    through_fraction: float = Field(
        ...,
        description="Fraction of output power remaining in the input waveguide "
                    "(the 'bar'/through port), mode-decomposed."
    )
    cross_fraction: float = Field(
        ...,
        description="Fraction of output power coupled to the neighbouring "
                    "waveguide (the 'cross' port), mode-decomposed. This is the "
                    "FDTD-measured analogue of the MPB-predicted sin^2(kappa*L)."
    )
    total_transmission: float = Field(
        ...,
        description="(through + cross) power relative to the input, before "
                    "renormalizing the split. Below ~0.9 signals radiation or "
                    "reflection loss worth noting."
    )
    dimensions: int = Field(..., description="2 or 3, echoing the input.")
    resolution: int = Field(...)
    sim_time_meep: float = Field(
        default=0.0,
        description="MEEP internal simulation time units run."
    )
    elapsed_seconds: float = Field(
        default=0.0,
        description="Wall-clock seconds the FDTD simulation took (its non-zero "
                    "value is itself evidence a real solve happened)."
    )
    notes: str = Field(default="")

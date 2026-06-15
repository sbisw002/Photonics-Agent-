"""
Pydantic schemas for the FEM mode-solver specialist.

Input describes a 2x2 directional-coupler cross-section.
Output reports the even/odd supermode effective indices, the derived
coupling coefficient κ, and diagnostic information.

The strict typing here is deliberate. When the orchestrator (an LLM)
dispatches a task to this specialist, the schema catches any malformed
request (wrong field names, wrong types, missing values) at the boundary,
rather than producing a confidently-wrong result.
"""
from pydantic import BaseModel, Field, field_validator


class FEMCrossSectionInput(BaseModel):
    """A 2x2 directional-coupler cross-section spec for the FEM mode solver."""

    waveguide_width_nm: float = Field(
        ..., gt=0,
        description="Width of each silicon waveguide (nm). "
                    "Typical range: 400-600 nm for 220 nm SOI strip waveguides."
    )
    waveguide_height_nm: float = Field(
        ..., gt=0,
        description="Height (thickness) of the silicon waveguide layer (nm). "
                    "Typical: 220 nm for standard SOI."
    )
    gap_nm: float = Field(
        ..., gt=0,
        description="Gap between the two waveguides at the coupling region (nm). "
                    "Typical range: 100-300 nm for κ ranging from strong to weak coupling."
    )
    wavelength_nm: float = Field(
        ..., gt=0,
        description="Free-space wavelength of the operating optical signal (nm). "
                    "Typical: 1550 nm (C-band) or 1310 nm (O-band)."
    )
    n_silicon: float = Field(
        default=3.476,
        gt=1.0,
        description="Refractive index of silicon at the operating wavelength. "
                    "Default 3.476 is the textbook value at 1550 nm."
    )
    n_oxide: float = Field(
        default=1.444,
        gt=1.0,
        description="Refractive index of silicon dioxide (cladding and BOX). "
                    "Default 1.444 is the textbook value at 1550 nm."
    )
    box_width_nm: float = Field(
        default=4000,
        gt=0,
        description="Computational box width (nm). Should be ~5x waveguide width "
                    "to ensure mode fields decay before reaching the PML/boundary."
    )
    box_height_nm: float = Field(
        default=2000,
        gt=0,
        description="Computational box height (nm). Should be ~5-10x waveguide height."
    )
    resolution: int = Field(
        default=64,
        gt=0,
        description="MPB resolution: number of pixels per micron. "
                    "Higher = more accurate but slower. 64 is a reasonable default."
    )

    @field_validator('n_silicon', 'n_oxide')
    @classmethod
    def index_sanity(cls, v, info):
        # Silicon should be much higher index than oxide
        if info.field_name == 'n_silicon' and v < 3.0:
            raise ValueError(f"n_silicon={v} unusually low for silicon at IR wavelengths")
        if info.field_name == 'n_oxide' and v > 2.0:
            raise ValueError(f"n_oxide={v} unusually high for silicon dioxide")
        return v


class FEMSupermodeResult(BaseModel):
    """Result of the FEM eigenmode calculation on a 2x2 cross-section."""

    n_eff_even: float = Field(
        ...,
        description="Effective index of the even (symmetric) supermode."
    )
    n_eff_odd: float = Field(
        ...,
        description="Effective index of the odd (antisymmetric) supermode."
    )
    kappa_per_um: float = Field(
        ...,
        description="Coupling coefficient κ = π × (n_even - n_odd) / λ, in 1/μm."
    )
    well_confined: bool = Field(
        ...,
        description="True if both supermodes have n_eff > n_oxide (the modes are guided, "
                    "not radiating into the cladding). False indicates the result may not "
                    "be physically meaningful."
    )
    input_spec: FEMCrossSectionInput = Field(
        ...,
        description="The input spec the result was computed for (for provenance / logging)."
    )

    @field_validator('n_eff_even', 'n_eff_odd')
    @classmethod
    def n_eff_sanity(cls, v):
        # Effective indices for guided modes in silicon waveguides are typically
        # in the range 1.4 (close to cladding) to 3.5 (close to bulk silicon)
        if v < 1.0 or v > 3.5:
            raise ValueError(f"n_eff={v} outside physically reasonable range (1.0 to 3.5)")
        return v

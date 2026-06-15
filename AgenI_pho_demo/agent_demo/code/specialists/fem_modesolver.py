"""
FEM mode-solver specialist for 2x2 directional-coupler cross-sections.

Given a cross-section spec (silicon waveguides on SiO2 substrate),
computes the effective indices of the two lowest-order TE supermodes
(even and odd) and derives the coupling coefficient κ.

Uses MEEP's MPB (MIT Photonic Bands) eigenmode solver.

Reference: the FEM cross-section sweep is the §3 row 2 deliverable
of the v8 verification workflow. The 15-cell-per-wavelength threshold
from Liu & Poon [13] applies to FDTD, not MPB — MPB convergence is
controlled by the 'resolution' parameter (pixels per unit length).
"""
import sys
from pathlib import Path
import math
import meep as mp
from meep import mpb

# Make sure schemas/ is importable
sys.path.insert(0, str(Path(__file__).parent.parent))
from schemas.fem_schemas import FEMCrossSectionInput, FEMSupermodeResult

# Default effective slab index for a 220 nm Si slab in SiO2 at 1550 nm (TE-like).
# This MUST match the value used by the FDTD validation (fdtd_coupler.py) so that
# the slab-2D MPB design and the 2D FDTD validation share the same reduced model.
DEFAULT_N_EFF_SLAB_220NM = 2.85


def compute_fem_supermodes_slab2d(
    spec: FEMCrossSectionInput,
    n_eff_slab: float = DEFAULT_N_EFF_SLAB_220NM,
) -> FEMSupermodeResult:
    """
    Compute the even/odd supermode indices in the SAME 2D effective-index model
    used by the FDTD validation stage.

    Rationale: the default compute_fem_supermodes() solves the true vector
    cross-section (real 220 nm height, n_silicon). The FDTD validation, by
    contrast, runs a 2D effective-index simulation in which the height is
    collapsed into a slab index n_eff_slab. Those are different physical models,
    so their coupling coefficients differ (observed ~2.3x). To make the design
    and validation self-consistent, this function reproduces the FDTD's reduced
    model in MPB: a purely lateral (1D-in-y-invariant) index profile where the
    two guides have index n_eff_slab and there is NO vertical confinement.

    Concretely: the waveguide blocks span the full cell height, so the structure
    varies only along x (the lateral/coupling direction). The supermode index
    split computed here is the slab-model split, and the resulting kappa matches
    the FDTD's kappa by construction.
    """
    a_um = 1.0
    w_um = spec.waveguide_width_nm / 1000.0
    g_um = spec.gap_nm / 1000.0
    lam_um = spec.wavelength_nm / 1000.0
    box_w_um = spec.box_width_nm / 1000.0

    freq_target = a_um / lam_um
    n_core = n_eff_slab           # the slab effective index (matches FDTD)
    n_clad = spec.n_oxide

    # k seeded near the core-index end.
    k_guess = freq_target * (n_core * 0.9 + n_clad * 0.1)

    core = mp.Medium(index=n_core)
    clad = mp.Medium(index=n_clad)

    x_left = -(g_um / 2 + w_um / 2)
    x_right = (g_um / 2 + w_um / 2)

    # Cell height: a thin slab is enough since there is no y-structure; use a
    # 1-pixel-tall-equivalent cell. We give it a small finite height and make
    # the blocks span the FULL height (mp.inf), so the profile is y-invariant
    # and the only confinement is lateral (in x) -- exactly the FDTD slab model.
    cell_h_um = 1.0  # arbitrary; modes are y-invariant so this does not matter

    geometry = [
        mp.Block(size=mp.Vector3(w_um, mp.inf, mp.inf),
                 center=mp.Vector3(x_left, 0, 0), material=core),
        mp.Block(size=mp.Vector3(w_um, mp.inf, mp.inf),
                 center=mp.Vector3(x_right, 0, 0), material=core),
    ]
    geometry_lattice = mp.Lattice(
        size=mp.Vector3(box_w_um, cell_h_um, 0),
        basis1=mp.Vector3(1, 0, 0),
        basis2=mp.Vector3(0, 1, 0),
    )
    k_points = [mp.Vector3(0, 0, k_guess)]

    ms = mpb.ModeSolver(
        geometry=geometry,
        geometry_lattice=geometry_lattice,
        k_points=k_points,
        resolution=spec.resolution,
        num_bands=2,
        default_material=clad,
        tolerance=1e-7,
    )
    k_results = ms.find_k(
        p=mp.NO_PARITY,
        omega=freq_target,
        band_min=1,
        band_max=2,
        korig_and_kdir=mp.Vector3(0, 0, 1),
        tol=1e-6,
        kmag_guess=k_guess,
        kmag_min=freq_target * n_clad * 1.01,
        kmag_max=freq_target * n_core * 0.99,
    )
    if len(k_results) < 2:
        raise RuntimeError(
            f"MPB slab-2D find_k returned only {len(k_results)} bands; expected 2. "
            f"The slab modes may be poorly confined at this gap, or the k-search "
            f"bounds are too tight."
        )

    n_eff_band1 = k_results[0] / freq_target
    n_eff_band2 = k_results[1] / freq_target
    n_eff_even = max(n_eff_band1, n_eff_band2)
    n_eff_odd = min(n_eff_band1, n_eff_band2)

    kappa_per_um = math.pi * (n_eff_even - n_eff_odd) / lam_um
    well_confined = (n_eff_even > n_clad) and (n_eff_odd > n_clad)

    return FEMSupermodeResult(
        n_eff_even=n_eff_even,
        n_eff_odd=n_eff_odd,
        kappa_per_um=kappa_per_um,
        well_confined=well_confined,
        input_spec=spec,
    )


def compute_fem_supermodes(spec: FEMCrossSectionInput) -> FEMSupermodeResult:
    """
    Compute the even and odd supermode effective indices for a 2x2
    directional-coupler cross-section.

    Returns a FEMSupermodeResult containing n_eff,even, n_eff,odd,
    derived κ in 1/μm, and a confinement diagnostic.
    """
    # MPB uses dimensionless units. Choose a = 1 μm as the scale.
    # All lengths converted from nm to μm by dividing by 1000.
    a_um = 1.0  # the unit cell scale

    w_um = spec.waveguide_width_nm / 1000.0
    h_um = spec.waveguide_height_nm / 1000.0
    g_um = spec.gap_nm / 1000.0
    lam_um = spec.wavelength_nm / 1000.0
    box_w_um = spec.box_width_nm / 1000.0
    box_h_um = spec.box_height_nm / 1000.0

    # MPB frequency in units of c/a (a = 1 μm here):
    # freq = a/lam, so for a=1μm and lam=1.55μm, freq = 0.645
    freq_target = a_um / lam_um

    # The k-vector along the propagation direction (z) for guided modes
    # is in the range (freq * n_oxide) < k < (freq * n_silicon).
    # We'll seed k near the silicon-index end and let MPB find n_eff.
    # In MPB units, k is in 2π/a (so k = freq * n_eff for a guided mode).
    k_guess = freq_target * (spec.n_silicon * 0.9 + spec.n_oxide * 0.1)

    # Materials
    si = mp.Medium(index=spec.n_silicon)
    sio2 = mp.Medium(index=spec.n_oxide)

    # Geometry: two silicon waveguides centered horizontally, separated by gap_um.
    # Cross-section is in the x-y plane (x = horizontal, y = vertical).
    # The waveguides extend infinitely along z (out of the page).
    # Background is SiO2.
    x_left = -(g_um / 2 + w_um / 2)   # center of left waveguide
    x_right = (g_um / 2 + w_um / 2)   # center of right waveguide

    geometry = [
        mp.Block(
            size=mp.Vector3(w_um, h_um, mp.inf),
            center=mp.Vector3(x_left, 0, 0),
            material=si,
        ),
        mp.Block(
            size=mp.Vector3(w_um, h_um, mp.inf),
            center=mp.Vector3(x_right, 0, 0),
            material=si,
        ),
    ]

    # Cell: cross-section (x,y) plane, infinite along z
    geometry_lattice = mp.Lattice(
        size=mp.Vector3(box_w_um, box_h_um, 0),
        basis1=mp.Vector3(1, 0, 0),
        basis2=mp.Vector3(0, 1, 0),
    )

    # k-point along z (the propagation direction)
    k_points = [mp.Vector3(0, 0, k_guess)]

    # Set up the MPB mode solver
    ms = mpb.ModeSolver(
        geometry=geometry,
        geometry_lattice=geometry_lattice,
        k_points=k_points,
        resolution=spec.resolution,
        num_bands=2,                    # we want 2 supermodes (even, odd)
        default_material=sio2,          # background = oxide
        tolerance=1e-7,
    )

    # Solve for the modes at the target frequency.
    # find_k searches for the k that gives the requested frequency for each band.
    # band_range_data: (band_index, freq_min, freq_max) tuples; we want freq_target.
    # We pass parity=mp.NO_PARITY so MPB doesn't try to enforce symmetry on the modes.
    k_results = ms.find_k(
        p=mp.NO_PARITY,
        omega=freq_target,
        band_min=1,
        band_max=2,
        korig_and_kdir=mp.Vector3(0, 0, 1),  # propagation along z
        tol=1e-6,
        kmag_guess=k_guess,
        kmag_min=freq_target * spec.n_oxide * 1.01,  # must be above cladding cutoff
        kmag_max=freq_target * spec.n_silicon * 0.99,  # must be below silicon
    )

    # find_k returns the k-magnitudes for each band at the requested frequency.
    # n_eff = k / freq for each mode.
    if len(k_results) < 2:
        raise RuntimeError(
            f"MPB find_k returned only {len(k_results)} bands; expected 2. "
            f"This usually means the modes are not well-confined at this geometry, "
            f"or the k-search bounds are too tight."
        )

    # The first band (lowest k for guided modes corresponds to lowest n_eff;
    # but MPB orders bands by frequency at given k, which for find_k at fixed
    # frequency means by k. Lower k = lower n_eff.
    # For weakly-coupled DCs: even mode has HIGHER n_eff (sees more silicon),
    # odd mode has LOWER n_eff. So:
    #   band 1 (lower k, lower n_eff) = odd
    #   band 2 (higher k, higher n_eff) = even
    k_band1, k_band2 = k_results[0], k_results[1]
    n_eff_band1 = k_band1 / freq_target
    n_eff_band2 = k_band2 / freq_target

    # Assign by magnitude: higher n_eff = even, lower = odd
    n_eff_even = max(n_eff_band1, n_eff_band2)
    n_eff_odd = min(n_eff_band1, n_eff_band2)

    # Coupling coefficient: κ = π × (n_even - n_odd) / λ, units of 1/μm
    kappa_per_um = math.pi * (n_eff_even - n_eff_odd) / lam_um

    # Confinement check: both n_eff should be above n_oxide
    well_confined = (n_eff_even > spec.n_oxide) and (n_eff_odd > spec.n_oxide)

    return FEMSupermodeResult(
        n_eff_even=n_eff_even,
        n_eff_odd=n_eff_odd,
        kappa_per_um=kappa_per_um,
        well_confined=well_confined,
        input_spec=spec,
    )

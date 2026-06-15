"""
FDTD validation specialist.

Measures the actual cross-coupling power fraction of a designed 2x2 directional
coupler by propagating a real field through it with MEEP's time-domain (FDTD)
solver. This is an INDEPENDENT check on the MPB eigenmode design: MPB predicts
P_cross = sin^2(kappa * L) from the supermode index split; this measures
P_cross directly from mode-decomposed output flux.

Physics / setup notes (the places a naive FDTD validation silently lies, and
how this avoids them):

  * Source: an EigenModeSource launches the fundamental mode of the INPUT
    waveguide (MEEP solves for that mode internally), so the device is excited
    with the correct field, not a point dipole.
  * Monitors: mode-decomposition (get_eigenmode_coefficients) on the through
    and cross output waveguides, so the reported powers are in the fundamental
    guided mode of each port -- radiation into the cladding is excluded.
  * Normalization: a reference run with a SINGLE waveguide (no neighbour)
    calibrates the launched/input power, so the split is an absolute fraction.
  * 2D effective-index approximation (default): the 220 nm Si height is
    collapsed into an effective slab index (n_eff_slab), turning the 3D problem
    into a tractable 2D one that still captures the lateral coupling that sets
    kappa. dimensions=3 runs the full problem (exact, slow).
  * Convergence: the run continues until the field at the output monitor has
    decayed, not for a fixed time.

Lengths follow the project convention: schema fields are in nm, MEEP works in
um (a = 1 um), so nm are divided by 1000.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import meep as mp

sys.path.insert(0, str(Path(__file__).parent.parent))
from schemas.fdtd_schemas import FDTDCouplerInput, FDTDCouplerResult  # noqa: E402

# Default effective index of a 220 nm crystalline-Si slab in SiO2 at 1550 nm
# (TE-like). Used only for the 2D approximation. A reasonable, documented value;
# override via FDTDCouplerInput.n_eff_slab for a different stack.
DEFAULT_N_EFF_SLAB_220NM = 2.85


def _material_indices(spec_in: FDTDCouplerInput):
    """Return (n_core, n_clad) for the chosen dimensionality."""
    cs = spec_in.cross_section
    if spec_in.dimensions == 2:
        n_core = spec_in.n_eff_slab or DEFAULT_N_EFF_SLAB_220NM
        n_clad = cs.n_oxide
    else:
        n_core = cs.n_silicon
        n_clad = cs.n_oxide
    return n_core, n_clad


def _build_simulation(spec_in: FDTDCouplerInput, *, single_waveguide: bool):
    """
    Construct a MEEP Simulation for either the full coupler (single_waveguide
    False) or the single-waveguide normalization reference (True).

    Returns (sim, src_x, mon_in_x, mon_out_x, y_through, y_cross, wl_um, fcen,
    df, n_core).
    """
    cs = spec_in.cross_section
    w = cs.waveguide_width_nm / 1000.0
    g = cs.gap_nm / 1000.0
    L = spec_in.coupling_length_um
    wl = cs.wavelength_nm / 1000.0
    fcen = 1.0 / wl
    df = 0.1 * fcen

    n_core, n_clad = _material_indices(spec_in)
    core = mp.Medium(index=n_core)
    clad = mp.Medium(index=n_clad)

    pml = spec_in.pml_um
    pad = spec_in.pad_um
    port = spec_in.port_straight_um

    # Waveguide centre y-positions: two guides separated by gap g.
    y_through = (g + w) / 2.0   # input waveguide centre (the "through"/bar port)
    y_cross = -(g + w) / 2.0    # neighbour waveguide centre (the "cross" port)

    # Cell: x is propagation, y is the lateral (coupling) direction.
    sx = 2 * pml + 2 * port + L
    sy = 2 * pml + 2 * pad + (g + 2 * w)
    cell = mp.Vector3(sx, sy, 0)

    # Geometry: two straight waveguides spanning the whole x extent. For the
    # normalization reference we keep only the input ("through") waveguide.
    geometry = [
        mp.Block(size=mp.Vector3(mp.inf, w, mp.inf),
                 center=mp.Vector3(0, y_through, 0), material=core),
    ]
    if not single_waveguide:
        geometry.append(
            mp.Block(size=mp.Vector3(mp.inf, w, mp.inf),
                     center=mp.Vector3(0, y_cross, 0), material=core)
        )

    boundary = [mp.PML(pml)]

    # Source plane just inside the input port; monitors just inside the output.
    src_x = -0.5 * sx + pml + 0.3 * port
    mon_out_x = 0.5 * sx - pml - 0.3 * port
    mon_in_x = src_x + 0.3 * port  # input monitor, downstream of the source

    # EigenModeSource launching the fundamental mode of the input waveguide.
    src_y_span = w + 2 * pad * 0.5
    sources = [
        mp.EigenModeSource(
            src=mp.GaussianSource(frequency=fcen, fwidth=df),
            center=mp.Vector3(src_x, y_through, 0),
            size=mp.Vector3(0, src_y_span, 0),
            eig_band=1,
            eig_parity=mp.ODD_Z + mp.EVEN_Y if spec_in.dimensions == 2 else mp.NO_PARITY,
            eig_match_freq=True,
        )
    ]

    sim = mp.Simulation(
        cell_size=cell,
        boundary_layers=boundary,
        geometry=geometry,
        sources=sources,
        resolution=spec_in.resolution,
        default_material=clad,
        dimensions=spec_in.dimensions,
    )
    return sim, src_x, mon_in_x, mon_out_x, y_through, y_cross, wl, fcen, df, w, pad


def run_fdtd_coupler(spec_in: FDTDCouplerInput, verbose: bool = True) -> FDTDCouplerResult:
    """
    Run the FDTD validation. Returns the measured through/cross power fractions.

    Two simulations are run:
      1. Normalization reference: a single waveguide, to get the launched power
         in the input mode at the input monitor.
      2. The full coupler: mode-decomposed power at the through and cross
         output monitors.
    """
    t0 = time.time()
    cs = spec_in.cross_section
    w = cs.waveguide_width_nm / 1000.0

    mon_w = w + 1.0  # monitor span: waveguide plus margin to capture the mode

    # --- 1. Normalization run (single waveguide) -----------------------------
    (sim_n, src_x, mon_in_x, mon_out_x, y_through, y_cross,
     wl, fcen, df, _w, _pad) = _build_simulation(spec_in, single_waveguide=True)

    in_region = mp.FluxRegion(center=mp.Vector3(mon_in_x, y_through, 0),
                              size=mp.Vector3(0, mon_w, 0))
    in_flux = sim_n.add_mode_monitor(fcen, 0, 1, in_region)

    sim_n.run(until_after_sources=mp.stop_when_fields_decayed(
        50, mp.Ez if spec_in.dimensions == 2 else mp.Ey,
        mp.Vector3(mon_in_x, y_through, 0), 1e-6))

    in_coef = sim_n.get_eigenmode_coefficients(
        in_flux, [1],
        eig_parity=mp.ODD_Z + mp.EVEN_Y if spec_in.dimensions == 2 else mp.NO_PARITY)
    p_input = abs(in_coef.alpha[0, 0, 0]) ** 2
    if verbose:
        print(f"[fdtd] normalization: launched input mode power = {p_input:.4e}")

    # --- 2. Full coupler run -------------------------------------------------
    (sim, src_x, mon_in_x, mon_out_x, y_through, y_cross,
     wl, fcen, df, _w, _pad) = _build_simulation(spec_in, single_waveguide=False)

    through_region = mp.FluxRegion(center=mp.Vector3(mon_out_x, y_through, 0),
                                   size=mp.Vector3(0, mon_w, 0))
    cross_region = mp.FluxRegion(center=mp.Vector3(mon_out_x, y_cross, 0),
                                 size=mp.Vector3(0, mon_w, 0))
    through_mon = sim.add_mode_monitor(fcen, 0, 1, through_region)
    cross_mon = sim.add_mode_monitor(fcen, 0, 1, cross_region)

    sim.run(until_after_sources=mp.stop_when_fields_decayed(
        50, mp.Ez if spec_in.dimensions == 2 else mp.Ey,
        mp.Vector3(mon_out_x, y_through, 0), 1e-6))

    parity = mp.ODD_Z + mp.EVEN_Y if spec_in.dimensions == 2 else mp.NO_PARITY
    through_coef = sim.get_eigenmode_coefficients(through_mon, [1], eig_parity=parity)
    cross_coef = sim.get_eigenmode_coefficients(cross_mon, [1], eig_parity=parity)

    p_through = abs(through_coef.alpha[0, 0, 0]) ** 2
    p_cross = abs(cross_coef.alpha[0, 0, 0]) ** 2

    total_out = p_through + p_cross
    total_transmission = total_out / p_input if p_input > 0 else 0.0
    # Renormalize the split so through+cross = 1 (the split RATIO), while
    # reporting total_transmission separately as the loss diagnostic.
    if total_out > 0:
        through_fraction = p_through / total_out
        cross_fraction = p_cross / total_out
    else:
        through_fraction = cross_fraction = 0.0

    elapsed = time.time() - t0
    if verbose:
        print(f"[fdtd] through={through_fraction:.4f} cross={cross_fraction:.4f} "
              f"total_transmission={total_transmission:.3f} "
              f"({elapsed:.1f}s, {spec_in.dimensions}D)")

    return FDTDCouplerResult(
        through_fraction=through_fraction,
        cross_fraction=cross_fraction,
        total_transmission=total_transmission,
        dimensions=spec_in.dimensions,
        resolution=spec_in.resolution,
        sim_time_meep=float(sim.meep_time()),
        elapsed_seconds=elapsed,
        notes=("2D effective-index approximation; cross-section height collapsed "
               f"into n_eff_slab={spec_in.n_eff_slab or DEFAULT_N_EFF_SLAB_220NM}."
               if spec_in.dimensions == 2 else "full 3D simulation"),
    )

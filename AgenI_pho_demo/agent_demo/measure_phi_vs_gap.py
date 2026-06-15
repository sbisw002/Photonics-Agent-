#!/usr/bin/env python3
"""
Characterize the lead-in coupling length L_extra across several gaps.

The phase offset in the FDTD coupler obeys  phi = kappa * L_extra, where L_extra
is a FIXED lead-in coupling length set by the source/monitor geometry (it should
NOT depend on the gap). This script confirms that: for each gap it runs a short
FDTD length-sweep, fits  P_cross = m * sin^2(kappa*L + phi),  and reports
L_extra = phi / kappa. If L_extra is constant across gaps, the phi-correction
(phi_lead_in_length_um in run_split_ratio_solve) is justified with a single
constant.

Two prior single-gap measurements already agree to 0.3%:
    gap=210 nm: kappa=0.0737, phi=0.2099 -> L_extra=2.848 um
    gap=160 nm: kappa=0.1137, phi=0.3247 -> L_extra=2.856 um
This script adds more gaps so you can put an error bar on L_extra for the paper.

Run from inside the demo folder:  python measure_phi_vs_gap.py
"""
import math
import time
import numpy as np

from _setup import REPO  # puts code/ on path
from schemas.fem_schemas import FEMCrossSectionInput
from schemas.fdtd_schemas import FDTDCouplerInput
from specialists.fdtd_coupler import run_fdtd_coupler
from specialists.fem_modesolver import compute_fem_supermodes_slab2d
from orchestrator.splitratio import _fit_sin2_sweep

# --- configure here -----------------------------------------------------------
GAPS_NM = [160, 185, 210, 235]   # add/remove gaps freely; 4 is a good default
WIDTH_NM = 500
HEIGHT_NM = 220
WAVELENGTH_NM = 1550
DIMENSIONS = 2
RESOLUTION = 20
N_SWEEP = 5                       # FDTD lengths per gap for the fit
# ------------------------------------------------------------------------------


def measure_one_gap(gap_nm):
    spec = FEMCrossSectionInput(waveguide_width_nm=WIDTH_NM,
                                waveguide_height_nm=HEIGHT_NM,
                                gap_nm=gap_nm, wavelength_nm=WAVELENGTH_NM)
    # slab-2D kappa as the design model + a sensible sweep range from it
    kappa_design = compute_fem_supermodes_slab2d(spec).kappa_per_um
    L_full = math.pi / (2.0 * kappa_design)          # full-transfer length
    sweep_L = [round(f * L_full, 3) for f in np.linspace(0.3, 1.2, N_SWEEP)]
    sweep_P = []
    for L in sweep_L:
        r = run_fdtd_coupler(FDTDCouplerInput(
            cross_section=spec, coupling_length_um=float(L),
            dimensions=DIMENSIONS, resolution=RESOLUTION), verbose=False)
        sweep_P.append(r.cross_fraction)
    kappa_fit, m_fit, phi_fit, r2 = _fit_sin2_sweep(sweep_L, sweep_P, kappa_design)
    L_extra = phi_fit / kappa_fit if kappa_fit else float('nan')
    return dict(gap=gap_nm, kappa_design=kappa_design, kappa_fit=kappa_fit,
                m=m_fit, phi=phi_fit, r2=r2, L_extra=L_extra)


def main():
    print(f"Characterizing L_extra across gaps {GAPS_NM} nm\n")
    print(f"{'gap':>5} {'k_design':>9} {'k_fit':>8} {'phi':>7} {'m':>7} "
          f"{'R2':>8} {'L_extra':>8}")
    rows = []
    t0 = time.time()
    for g in GAPS_NM:
        row = measure_one_gap(g)
        rows.append(row)
        print(f"{row['gap']:5.0f} {row['kappa_design']:9.4f} "
              f"{row['kappa_fit']:8.4f} {row['phi']:7.4f} {row['m']:7.4f} "
              f"{row['r2']:8.5f} {row['L_extra']:8.4f}")
    Lx = np.array([r['L_extra'] for r in rows], dtype=float)
    print(f"\nL_extra: mean={Lx.mean():.4f} um, std={Lx.std(ddof=1):.4f} um, "
          f"spread={Lx.max()-Lx.min():.4f} um  ({len(rows)} gaps)")
    print(f"  => quote as L_extra = {Lx.mean():.3f} +/- {Lx.std(ddof=1):.3f} um")
    rel = Lx.std(ddof=1) / Lx.mean() * 100 if Lx.mean() else float('nan')
    print(f"  relative scatter: {rel:.2f}%")
    if rel < 2.0:
        print("  => CONSTANT across gaps: single-constant phi-correction justified.")
    else:
        print("  => VARIES with gap: phi-correction needs a gap-dependent model.")
    print(f"\nTotal wall time: {time.time()-t0:.1f} s")
    # Save for a paper figure
    out = REPO / "results"; out.mkdir(exist_ok=True)
    import json
    p = out / "phi_vs_gap.json"
    p.write_text(json.dumps(rows, indent=2))
    print(f"saved -> {p}")


if __name__ == "__main__":
    main()

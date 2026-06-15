#!/usr/bin/env python3
"""
Standalone calibration check: does the new slab-2D MPB solve match the FDTD kappa?

This isolates the calibration question -- no agent, no FDTD run, just the two
MPB solves compared against the FDTD kappa we measured from the gap=210 length
sweep (peak near L=18um -> kappa_FDTD ~ 0.088/um; 50/50 crossing ~ 0.10/um).

Run from inside the demo folder (so `from _setup import REPO` works), or:
    python calibration_test.py
"""
from _setup import REPO  # puts code/ on the path
from schemas.fem_schemas import FEMCrossSectionInput
from specialists.fem_modesolver import (
    compute_fem_supermodes,
    compute_fem_supermodes_slab2d,
)

spec = FEMCrossSectionInput(waveguide_width_nm=500, waveguide_height_nm=220,
                            gap_nm=210, wavelength_nm=1550)

phys = compute_fem_supermodes(spec)          # original full-vector cross-section
slab = compute_fem_supermodes_slab2d(spec)   # new FDTD-matched slab model

print("PHYSICAL (full 2D vector cross-section):")
print(f"  n_even={phys.n_eff_even:.5f} n_odd={phys.n_eff_odd:.5f} "
      f"kappa={phys.kappa_per_um:.4f}/um")
print("SLAB-2D (matches FDTD effective-index model):")
print(f"  n_even={slab.n_eff_even:.5f} n_odd={slab.n_eff_odd:.5f} "
      f"kappa={slab.kappa_per_um:.4f}/um")
print()
print(f"  kappa_MPB_physical = {phys.kappa_per_um:.4f}/um   (was 0.0382)")
print(f"  kappa_MPB_slab2d   = {slab.kappa_per_um:.4f}/um")
print( "  kappa_FDTD measured ~ 0.088/um (peak) to 0.10/um (50/50 crossing)")
print()
print( "  TARGET: slab-2D kappa should land near 0.088-0.10 to match FDTD")
if 0.07 < slab.kappa_per_um < 0.12:
    print("  => MATCH: slab-2D MPB agrees with FDTD. Safe to wire into the agent.")
else:
    ratio = slab.kappa_per_um / 0.088 if slab.kappa_per_um else 0.0
    print(f"  => MISMATCH: slab-2D kappa is {ratio:.2f}x the FDTD value; "
          f"geometry/index needs adjustment.")

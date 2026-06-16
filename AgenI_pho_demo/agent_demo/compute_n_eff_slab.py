#!/usr/bin/env python3
"""
compute_n_eff_slab.py  --  Derive the effective slab index used by the 2D model.

The 2D effective-index approximation collapses the vertical (y) structure of the
220 nm silicon film into a single effective index, n_eff_slab. Elsewhere in this
project that value is taken as a documented constant (DEFAULT_N_EFF_SLAB_220NM =
2.85). This script *computes* it from first principles by solving the
fundamental-TE-mode dispersion relation of a symmetric three-layer slab
waveguide (oxide / silicon / oxide), so the number is grounded rather than
assumed.

Physics
-------
For a symmetric slab of core index n1, thickness h, with cladding index n2, the
guided TE modes satisfy the transcendental eigenvalue equation

        tan(kappa_y * h / 2) = gamma / kappa_y          (even modes)
       -cot(kappa_y * h / 2) = gamma / kappa_y          (odd  modes)

with, for a mode of effective index n_eff = beta / k0,

        kappa_y = k0 * sqrt(n1^2 - n_eff^2)     (transverse wavenumber in core)
        gamma   = k0 * sqrt(n_eff^2 - n2^2)     (decay constant in cladding)
        k0      = 2*pi / lambda.

A guided mode requires n2 < n_eff < n1. The fundamental TE0 mode is the
even-symmetry solution with the largest n_eff. We bracket and bisect for it.

This is the standard symmetric-slab result; see e.g. Okamoto, *Fundamentals of
Optical Waveguides*, or Yariv & Yeh, *Photonics*. TE is the relevant
polarization for the strip-coupler model used here (field mainly in-plane).

Defaults match the project's material schema (n_silicon = 3.476,
n_oxide = 1.444 at 1550 nm) and the 220 nm SOI film thickness.

Usage
-----
    python compute_n_eff_slab.py
    python compute_n_eff_slab.py --thickness_nm 220 --n_core 3.476 \
                                 --n_clad 1.444 --wavelength_nm 1550
"""
import argparse
import math


def te0_dispersion_residual(n_eff, n_core, n_clad, h_um, lam_um):
    """Residual of the even (TE0) symmetric-slab dispersion relation.

    Zero of this function (for n_clad < n_eff < n_core) is the guided mode.
    We use the form  f(n_eff) = kappa_y*tan(kappa_y*h/2) - gamma, whose root is
    the even mode, written to stay finite across the bracket.
    """
    k0 = 2.0 * math.pi / lam_um
    # transverse wavenumber in core and decay constant in cladding
    kc = k0 * math.sqrt(max(n_core**2 - n_eff**2, 0.0))
    gc = k0 * math.sqrt(max(n_eff**2 - n_clad**2, 0.0))
    # even-mode condition: kappa_y * tan(kappa_y h/2) = gamma
    return kc * math.tan(kc * h_um / 2.0) - gc


def solve_te0_neff(n_core, n_clad, h_um, lam_um, n_samples=20000):
    """Find the fundamental TE0 effective index by scanning + bisection.

    Scans n_eff downward from just below n_core, finds the first sign change of
    the even-mode residual, and bisects. The first root encountered from the
    top is the fundamental (highest-n_eff) mode.
    """
    lo_bound = n_clad + 1e-6
    hi_bound = n_core - 1e-6
    # scan from high n_eff to low, looking for the first bracket
    prev_n = hi_bound
    prev_f = te0_dispersion_residual(prev_n, n_core, n_clad, h_um, lam_um)
    step = (hi_bound - lo_bound) / n_samples
    for i in range(1, n_samples + 1):
        cur_n = hi_bound - i * step
        cur_f = te0_dispersion_residual(cur_n, n_core, n_clad, h_um, lam_um)
        # tan has poles; reject sign changes that are pole crossings by checking
        # the residual magnitude doesn't blow up across the interval
        if (prev_f == 0.0) or (prev_f * cur_f < 0.0 and abs(prev_f) < 1e3
                               and abs(cur_f) < 1e3):
            # bisect on [cur_n, prev_n]
            a, b = cur_n, prev_n
            fa = te0_dispersion_residual(a, n_core, n_clad, h_um, lam_um)
            for _ in range(200):
                m = 0.5 * (a + b)
                fm = te0_dispersion_residual(m, n_core, n_clad, h_um, lam_um)
                if fa * fm <= 0.0:
                    b = m
                else:
                    a, fa = m, fm
                if abs(b - a) < 1e-12:
                    break
            return 0.5 * (a + b)
        prev_n, prev_f = cur_n, cur_f
    raise RuntimeError("No guided TE0 mode found in the bracket; check inputs.")


def main():
    p = argparse.ArgumentParser(
        description="Compute the effective slab index for the 2D model.")
    p.add_argument("--thickness_nm", type=float, default=220.0,
                   help="Silicon film thickness (nm). Default 220.")
    p.add_argument("--n_core", type=float, default=3.476,
                   help="Silicon index at lambda. Default 3.476 (matches schema).")
    p.add_argument("--n_clad", type=float, default=1.444,
                   help="Oxide cladding index. Default 1.444 (matches schema).")
    p.add_argument("--wavelength_nm", type=float, default=1550.0,
                   help="Free-space wavelength (nm). Default 1550.")
    args = p.parse_args()

    h_um = args.thickness_nm / 1000.0
    lam_um = args.wavelength_nm / 1000.0

    n_eff = solve_te0_neff(args.n_core, args.n_clad, h_um, lam_um)

    print("Symmetric slab waveguide, fundamental TE0 mode")
    print(f"  core index   n_core = {args.n_core}")
    print(f"  clad index   n_clad = {args.n_clad}")
    print(f"  thickness    h      = {args.thickness_nm:.1f} nm")
    print(f"  wavelength   lambda = {args.wavelength_nm:.1f} nm")
    print(f"  ---------------------------------------------")
    print(f"  effective slab index  n_eff_slab = {n_eff:.4f}")
    print()
    print(f"  (project uses the rounded value DEFAULT_N_EFF_SLAB_220NM = 2.85)")
    # sanity bounds
    if not (args.n_clad < n_eff < args.n_core):
        print("  WARNING: n_eff outside (n_clad, n_core) -- not a guided mode!")


if __name__ == "__main__":
    main()

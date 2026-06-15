#!/usr/bin/env python3
"""
Generate JQE/IEEE figure notebooks from the agent's saved results JSONs.

Produces figures/*.pdf (vector, for submission) and *.png (600 dpi preview):
  Fig 2  convergence trajectory (sensitivity: relative variation vs level)
  Fig 3  kappa agreement: slab-2D MPB vs FDTD-fit across gaps
  Fig 4  lead-in length L_extra vs gap (validation-method constancy)
  Fig 5  closed-loop: cross fraction vs L with design & corrected points
  Fig 6  the FDTD sweep-fit at the design (sin^2 fit, R^2)

Each cell is defensive: if the needed JSON/field is absent it prints a clear
"no data -- run notebook NN first" message instead of raising. Reads from
<repo>/results/ ; writes to <repo>/figures/.
"""
from pathlib import Path
import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

HERE = Path(__file__).resolve().parent

BOOT = '''\
from _setup import REPO
import json, glob, math
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from ieee_style import set_ieee_style, COL1, COL2, save_ieee, \\
    IEEE_BLUE, IEEE_RED, IEEE_GREEN, IEEE_GRAY, IEEE_ORANGE
set_ieee_style()
RESULTS = REPO / "results"
FIGS = REPO / "figures"; FIGS.mkdir(exist_ok=True)

def load_latest(prefix):
    """Most recent results JSON whose filename starts with prefix, or None."""
    hits = sorted(RESULTS.glob(prefix + "*.json"))
    if not hits:
        return None
    return json.loads(hits[-1].read_text())

def load_all(prefix):
    return [json.loads(p.read_text()) for p in sorted(RESULTS.glob(prefix + "*.json"))]

print("results dir:", RESULTS)
print("found:", [p.name for p in sorted(RESULTS.glob("*.json"))] or "(none yet)")
'''

CONV = '''\
# Fig 2: convergence trajectory of the sensitivity agent.
# Reads a sensitivity report (saved by notebook 02) with .levels[].assessment.
rep = load_latest("sensitivity")
if rep is None:
    print("No sensitivity_*.json in results/. Run notebook 02 first.")
else:
    levels = rep.get("levels", [])
    if not levels:
        print("Report has no levels; nothing to plot.")
    else:
        lv = [L["level"] for L in levels]
        relvar = [L["assessment"]["relative_variation"]*100 for L in levels]
        fig, ax = plt.subplots(figsize=(COL1, COL1*0.72))
        ax.plot(lv, relvar, "o-", color=IEEE_BLUE)
        ax.set_xlabel("Refinement level")
        ax.set_ylabel("Relative variation (%)")
        ax.set_xticks(lv)
        for x, y in zip(lv, relvar):
            ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points",
                        xytext=(0, 5), fontsize=6, ha="center")
        fig.tight_layout()
        save_ieee(fig, "fig2_convergence")
        plt.show()
'''

KAPPA = '''\
# Fig 3: design (slab-2D MPB) kappa vs FDTD-fitted kappa across gaps.
# Reads phi_vs_gap.json (from measure_phi_vs_gap.py).
p = RESULTS / "phi_vs_gap.json"
if not p.exists():
    print("No phi_vs_gap.json. Run measure_phi_vs_gap.py first.")
else:
    rows = json.loads(p.read_text())
    gap = [r["gap"] for r in rows]
    kd = [r["kappa_design"] for r in rows]
    kf = [r["kappa_fit"] for r in rows]
    fig, ax = plt.subplots(figsize=(COL1, COL1*0.72))
    ax.plot(gap, kd, "s--", color=IEEE_BLUE, label="slab-2D MPB (design)")
    ax.plot(gap, kf, "o-", color=IEEE_RED, label="FDTD sweep-fit")
    ax.set_xlabel("Gap (nm)")
    ax.set_ylabel(r"Coupling coefficient $\\kappa$ ($\\mu$m$^{-1}$)")
    ax.legend()
    fig.tight_layout()
    save_ieee(fig, "fig3_kappa_agreement")
    plt.show()
    # also print the ratio (the headline number)
    import numpy as np
    ratio = np.array(kf)/np.array(kd)
    print(f"kappa_fit/kappa_design: mean={ratio.mean():.3f} "
          f"range=[{ratio.min():.3f},{ratio.max():.3f}]")
'''

LEXTRA = '''\
# Fig 4: lead-in length L_extra = phi/kappa vs gap -- the validation-method
# constancy result. Reads phi_vs_gap.json.
p = RESULTS / "phi_vs_gap.json"
if not p.exists():
    print("No phi_vs_gap.json. Run measure_phi_vs_gap.py first.")
else:
    rows = json.loads(p.read_text())
    gap = np.array([r["gap"] for r in rows])
    Lx = np.array([r["L_extra"] for r in rows])
    fig, ax = plt.subplots(figsize=(COL1, COL1*0.72))
    ax.plot(gap, Lx, "o", color=IEEE_GREEN)
    mean = Lx.mean(); std = Lx.std(ddof=1) if len(Lx) > 1 else 0.0
    ax.axhline(mean, color=IEEE_GRAY, lw=0.8, ls="--")
    ax.fill_between([gap.min(), gap.max()], mean-std, mean+std,
                    color=IEEE_GRAY, alpha=0.15, lw=0)
    ax.set_xlabel("Gap (nm)")
    ax.set_ylabel(r"Lead-in length $L_{\\mathrm{extra}}$ ($\\mu$m)")
    ax.set_ylim(mean-6*std-0.01, mean+6*std+0.01)
    ax.annotate(rf"$L_{{\\mathrm{{extra}}}} = {mean:.3f}\\pm{std:.3f}\\,\\mu$m",
                (0.5, 0.9), xycoords="axes fraction", ha="center", fontsize=7)
    fig.tight_layout()
    save_ieee(fig, "fig4_Lextra_vs_gap")
    plt.show()
'''

CLOSED = '''\
# Fig 5: closed-loop result -- cross fraction vs L, with the sin^2(kappa L+phi)
# fit, the uncorrected design point, and the phi-corrected delivered point.
rep = load_latest("full_pipeline")
if rep is None:
    print("No full_pipeline_*.json. Run notebook 05 first.")
else:
    kf = rep.get("fdtd_kappa_per_um"); phi = rep.get("fdtd_phi_rad")
    m = rep.get("fdtd_fit_m"); sw_L = rep.get("fdtd_sweep_lengths_um")
    sw_P = rep.get("fdtd_sweep_cross_fractions")
    Ld = rep.get("solution_length_um"); Pd = rep.get("fdtd_cross_fraction")
    Lc = rep.get("corrected_length_um"); Pc = rep.get("corrected_confirm_cross_fraction")
    target = rep.get("task", {}).get("target_cross_fraction", 0.5)
    if not (kf and phi is not None and sw_L):
        print("Report lacks fitted kappa/phi/sweep. Re-run notebook 05 with "
              "fdtd_sweep_fit=True.")
    else:
        fig, ax = plt.subplots(figsize=(COL1, COL1*0.72))
        Lg = np.linspace(0, max(sw_L+[Ld or 0, Lc or 0])*1.1, 300)
        ax.plot(Lg, (m or 1.0)*np.sin(kf*Lg+phi)**2, "-", color=IEEE_GRAY,
                lw=0.9, label=r"fit $m\\sin^2(\\kappa L+\\phi)$")
        ax.plot(sw_L, sw_P, "o", color=IEEE_BLUE, label="FDTD sweep")
        ax.axhline(target, color="k", lw=0.5, ls=":")
        if Ld and Pd is not None:
            ax.plot([Ld], [Pd], "s", color=IEEE_RED, label="design $L$ (uncorrected)")
        if Lc and Pc is not None:
            ax.plot([Lc], [Pc], "D", color=IEEE_GREEN, label=r"corrected $L^\\star$")
        ax.set_xlabel(r"Coupling length $L$ ($\\mu$m)")
        ax.set_ylabel("Cross fraction")
        ax.set_ylim(0, 1.05)
        ax.legend(loc="lower right")
        fig.tight_layout()
        save_ieee(fig, "fig5_closed_loop")
        plt.show()
        if Pc is not None:
            print(f"delivered cross={Pc:.4f}, target={target:.4f}, "
                  f"err={abs(Pc-target):.4f}, basis={rep.get('corrected_length_basis')}")
'''


def build():
    cells = [
        new_markdown_cell(
            "# JQE/IEEE figures\n\n"
            "Generates submission-ready figures (vector PDF + 600-dpi PNG) from "
            "the agent's saved `results/*.json`, sized to IEEE one-column "
            "(3.5 in) with serif fonts. Each cell degrades gracefully if its "
            "data isn't present yet -- it tells you which notebook/script to run "
            "first instead of erroring.\n\n"
            "Prereqs: run 02 (sensitivity), `measure_phi_vs_gap.py`, and 05 "
            "(full pipeline) so the JSONs exist. Fig 1 (architecture) and the "
            "termination table need no data."),
        new_code_cell(BOOT),
        new_markdown_cell("## Fig 1 — architecture / workflow (structural, no data needed)"),
        new_code_cell(
            "import runpy\n"
            "runpy.run_path(str(REPO / 'build_arch_diagram.py'))"),
        new_markdown_cell("## Fig 2 — convergence trajectory"),
        new_code_cell(CONV),
        new_markdown_cell("## Fig 3 — kappa agreement (MPB vs FDTD)"),
        new_code_cell(KAPPA),
        new_markdown_cell("## Fig 4 — lead-in length constancy"),
        new_code_cell(LEXTRA),
        new_markdown_cell("## Fig 5 — closed-loop delivered split"),
        new_code_cell(CLOSED),
        new_markdown_cell("## Table — termination paths (LaTeX)"),
        new_code_cell(
            "import runpy\n"
            "runpy.run_path(str(REPO / 'make_termination_table.py'))"),
    ]
    nb = new_notebook()
    nb["cells"] = cells
    nb["metadata"] = {"kernelspec": {"display_name": "Python 3",
                      "language": "python", "name": "python3"},
                      "language_info": {"name": "python"}}
    nbformat.write(nb, str(HERE / "06_figures_JQE.ipynb"))
    print("built 06_figures_JQE.ipynb")


if __name__ == "__main__":
    build()

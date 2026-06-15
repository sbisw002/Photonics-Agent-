#!/usr/bin/env python3
"""
Architecture / workflow diagram for the AgenI_pho directional-coupler agent.
A structural (non-data) figure: LLM orchestrator + deterministic solvers +
validation + phi-correction. Vector PDF + 600-dpi PNG, IEEE two-column width.
"""
from _setup import REPO
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from ieee_style import set_ieee_style, COL2, save_ieee, \
    IEEE_BLUE, IEEE_RED, IEEE_GREEN, IEEE_GRAY, IEEE_ORANGE
set_ieee_style()


def box(ax, x, y, w, h, text, fc, ec, tc="white", fs=7.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                 boxstyle="round,pad=0.02,rounding_size=0.04",
                 linewidth=0.8, edgecolor=ec, facecolor=fc, zorder=2))
    ax.text(x + w/2, y + h/2, text, ha="center", va="center",
            fontsize=fs, color=tc, zorder=3, linespacing=1.25)


def arrow(ax, x1, y1, x2, y2, color=IEEE_GRAY, style="-|>", rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2),
                 arrowstyle=style, mutation_scale=8, linewidth=0.8,
                 color=color, zorder=1,
                 connectionstyle=f"arc3,rad={rad}"))


fig, ax = plt.subplots(figsize=(COL2, COL2*0.46))
ax.set_xlim(0, 10); ax.set_ylim(0, 5); ax.axis("off")

# LLM orchestrator (top, spanning)
box(ax, 0.4, 4.0, 9.2, 0.8,
    "LLM orchestrator (Qwen 2.5 7B)  \u2014  proposes next gap, judges convergence",
    IEEE_BLUE, IEEE_BLUE, fs=7.5)

# Design loop (left)
box(ax, 0.4, 2.3, 2.7, 1.0,
    "slab-2D MPB\neigenmode solve\n$\\kappa=\\pi\\,\\Delta n_{\\mathrm{eff}}/\\lambda$",
    "white", IEEE_BLUE, tc="black", fs=7)
box(ax, 0.4, 0.9, 2.7, 0.9,
    "closed-form $L$\n$L=\\theta/\\kappa$", "white", IEEE_GRAY, tc="black", fs=7)

# Guards / deterministic checks (center)
box(ax, 3.6, 1.7, 2.6, 1.6,
    "deterministic guards\n\u2022 progress / bounds\n\u2022 reachability\n\u2022 invariants",
    "#eef2f7", IEEE_GRAY, tc="black", fs=7)

# Validation (right)
box(ax, 6.7, 2.3, 2.9, 1.0,
    "FDTD validation\nlength sweep + fit\n$m\\sin^2(\\kappa L+\\phi)$",
    "white", IEEE_RED, tc="black", fs=7)
box(ax, 6.7, 0.9, 2.9, 0.9,
    "$\\phi$-correction\n$L^\\star=(\\theta-\\phi)/\\kappa$",
    "white", IEEE_GREEN, tc="black", fs=7)

# arrows: LLM <-> design
arrow(ax, 1.75, 4.0, 1.75, 3.3, IEEE_BLUE)            # LLM -> MPB
arrow(ax, 1.75, 3.3, 1.75, 4.0, IEEE_BLUE, rad=0.3)   # MPB -> LLM (feedback)
arrow(ax, 1.75, 2.3, 1.75, 1.8, IEEE_GRAY)            # MPB -> L
# design -> guards
arrow(ax, 3.1, 1.35, 3.6, 1.9, IEEE_GRAY)
# guards -> LLM (feedback)
arrow(ax, 4.9, 3.3, 4.9, 4.0, IEEE_GRAY, rad=0.0)
# guards -> validation
arrow(ax, 6.2, 2.5, 6.7, 2.6, IEEE_GRAY)
# validation -> correction
arrow(ax, 8.15, 2.3, 8.15, 1.8, IEEE_RED)
# correction -> confirm (loop back to FDTD)
arrow(ax, 9.0, 1.35, 9.45, 2.3, IEEE_GREEN, rad=-0.3)

ax.text(5.0, 0.35, "design  \u2192  validate  \u2192  correct  \u2192  confirm",
        ha="center", fontsize=7.5, color="black", style="italic")

fig.tight_layout()
save_ieee(fig, "fig1_architecture")
plt.show()

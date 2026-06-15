"""
IEEE Transactions figure style (JQE is an IEEE journal).

Verified against the IEEE Author Center / Transactions specs:
  - one-column width  = 3.5 in (88.9 mm)
  - two-column width  = 7.16 in (181 mm)
  - max graphic depth = 8.5 in
  - line art at >= 600 dpi; vector PDF/EPS preferred
  - serif typeface (Times), 8-10 pt labels, designed at final print size

Usage:
    from ieee_style import set_ieee_style, COL1, COL2, save_ieee
    set_ieee_style()
    fig, ax = plt.subplots(figsize=(COL1, COL1*0.75))
    ...
    save_ieee(fig, "fig2_convergence")   # writes .pdf (vector) AND .png (600 dpi)
"""
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt

COL1 = 3.5    # one-column width (in)
COL2 = 7.16   # two-column width (in)
MAXDEPTH = 8.5

# A restrained, print-safe palette (distinguishable in grayscale too).
IEEE_BLUE = "#1f4e79"
IEEE_RED = "#a02020"
IEEE_GREEN = "#2e7d32"
IEEE_GRAY = "#555555"
IEEE_ORANGE = "#c8761a"


def set_ieee_style():
    """Apply IEEE Transactions rcParams. Falls back gracefully if Times is
    unavailable (uses the default serif)."""
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "lines.linewidth": 1.0,
        "lines.markersize": 3.5,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "legend.frameon": False,
        "axes.grid": False,
        "figure.dpi": 150,        # screen preview; save at 600
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,       # embed TrueType (editable text, IEEE-safe)
        "ps.fonttype": 42,
    })


def save_ieee(fig, name, outdir="figures"):
    """Save a figure as BOTH vector PDF (preferred for submission) and 600-dpi
    PNG (for quick viewing), into <repo>/figures/. Returns the PDF path."""
    out = Path(outdir)
    out.mkdir(exist_ok=True)
    pdf = out / f"{name}.pdf"
    png = out / f"{name}.png"
    fig.savefig(pdf)            # vector
    fig.savefig(png, dpi=600)   # raster preview
    print(f"saved {pdf}  and  {png}")
    return pdf

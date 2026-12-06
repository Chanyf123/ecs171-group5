"""Shared matplotlib style for every figure (sized for one IEEE column)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

FIG_DIR = Path(__file__).resolve().parents[1] / "results" / "figures"
FIG_DIR.mkdir(exist_ok=True)

BLUE, ORANGE, PURPLE = "#2F5FD0", "#C9601E", "#8E5BB8"   # validated categorical order
GREY, INK = "#8A8F9C", "#1C2130"                          # reference lines / text only
COL_W = 3.45                                              # IEEE column width, inches

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": "#9BA0AE", "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": "#E6E2D8", "grid.linewidth": 0.5, "xtick.color": "#5A6070", "ytick.color": "#5A6070",
    "text.color": INK, "axes.labelcolor": INK, "legend.frameon": False, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02, "lines.linewidth": 1.6, "pdf.fonttype": 42,
})


def save(fig, name):
    fig.savefig(FIG_DIR / f"{name}.pdf")
    fig.savefig(FIG_DIR / f"{name}.png", dpi=200)
    plt.close(fig)
    print("wrote results/figures/" + name)

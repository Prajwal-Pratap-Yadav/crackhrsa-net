# ═══════════════════════ BLOCK 19 — figstyle.py ═══════════════════════
"""Publication figure style + shared helpers.

Sizing follows Elsevier column widths: 90 mm single, 140 mm 1.5-column,
190 mm double. Everything is emitted as both vector PDF (for the manuscript)
and high-dpi PNG (for previews and submission systems that reject vectors).
Fonts are embedded as TrueType so text stays selectable and editable.
"""
import os, json, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

PERSIST = Path("/kaggle/working/persist")
FIGS = Path("/kaggle/working/paper_figures")
CACHE = FIGS / "cache"
FIGS.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)

MM = 1 / 25.4
W1, W15, W2 = 90 * MM, 140 * MM, 190 * MM     # Elsevier column widths (inches)

# Okabe-Ito: colourblind-safe and legible in greyscale print
OKABE = dict(blue="#0072B2", orange="#E69F00", green="#009E73", red="#D55E00",
             purple="#CC79A7", sky="#56B4E9", yellow="#F0E442", black="#000000")
DS_COLOR = {"deepcrack": OKABE["blue"], "crack500": OKABE["orange"],
            "cracktree": OKABE["green"], "crackmix": OKABE["purple"]}
DS_LABEL = {"deepcrack": "DeepCrack", "crack500": "Crack500",
            "cracktree": "CrackTree", "crackmix": "CrackMix"}
DATASETS = ("deepcrack", "crack500", "cracktree", "crackmix")

DCMA = {
    "deepcrack": dict(precision=62.07, iou=57.12, recall=89.84, f1=73.41),
    "crack500":  dict(precision=75.60, iou=59.84, recall=75.68, f1=75.64),
    "cracktree": dict(precision=82.08, iou=69.02, recall=81.41, f1=81.74),
    "crackmix":  dict(precision=71.97, iou=59.38, recall=79.84, f1=75.67),
}
METRICS = [("precision", "Precision"), ("iou", "IoU"),
           ("recall", "Recall"), ("f1", "F1-score")]


def set_style(base=8):
    """Journal-grade defaults. constrained_layout prevents label overlap."""
    rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "mathtext.fontset": "dejavuserif",
        "font.size": base, "axes.labelsize": base, "axes.titlesize": base,
        "xtick.labelsize": base - 1, "ytick.labelsize": base - 1,
        "legend.fontsize": base - 1, "figure.titlesize": base + 1,
        "axes.linewidth": 0.6, "grid.linewidth": 0.4,
        "lines.linewidth": 1.1, "lines.markersize": 3.0,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.direction": "out", "ytick.direction": "out",
        "axes.grid": False,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "legend.handlelength": 1.6,
        "legend.columnspacing": 1.0,
        "figure.constrained_layout.use": True,
        "figure.constrained_layout.h_pad": 0.02,
        "figure.constrained_layout.w_pad": 0.02,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def save(fig, name, dpi=600):
    pdf, png = FIGS/f"{name}.pdf", FIGS/f"{name}.png"
    fig.savefig(pdf); fig.savefig(png, dpi=dpi)
    w, h = fig.get_size_inches()
    plt.close(fig)
    print(f"  saved {name:32s} {w*25.4:5.1f} x {h*25.4:6.1f} mm   "
          f"[{pdf.stat().st_size/1024:6.1f} KB pdf, {png.stat().st_size/1024:7.1f} KB png]")


def load_results():
    out = {}
    for tag in ("final", "final_tta"):
        f = PERSIST/f"logs/{tag}.json"
        out[tag] = json.load(open(f)) if f.exists() else {}
    return out


def load_history(run):
    f = PERSIST/f"logs/{run}.jsonl"
    if not f.exists(): return []
    recs = []
    for line in open(f):
        line = line.strip()
        if not line: continue
        try: recs.append(json.loads(line))
        except Exception: pass
    byep = {}                       # a resumed run can repeat an epoch
    for r in recs: byep[r["epoch"]] = r
    return [byep[k] for k in sorted(byep)]


def load_state():
    f = PERSIST/"run_state.json"
    return json.load(open(f)).get("runs", {}) if f.exists() else {}


def panel_label(ax, s, dx=-0.02, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontweight="bold",
            va="bottom", ha="left")

"""Draw the audited shared-encoder training and fixed-TabPFN readout."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


OUT = Path(__file__).resolve().parents[1] / "figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "mathtext.fontset": "dejavusans",
})

INK = "#243443"
BLUE = "#315C8C"
TEAL = "#28766D"
ORANGE = "#AE642A"
PALE_BLUE = "#ECF2F8"
PALE_TEAL = "#EAF5F2"
PALE_ORANGE = "#FBF1E7"
GREY = "#62717B"

# One data unit is one inch, and the figure is included at 0.80\textwidth,
# so every vertical inch here costs 0.8 in of two-column body space. The
# layout below is as short as the boxes and their gaps allow.
HEIGHT = 2.25
fig, ax = plt.subplots(figsize=(6.75, HEIGHT))
fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
ax.set_xlim(0, 6.75)
ax.set_ylim(0, HEIGHT)
ax.axis("off")


def box(x, y, width, height, label, color=BLUE, fill=PALE_BLUE, size=8.5):
    node = FancyBboxPatch(
        (x, y), width, height,
        boxstyle="round,pad=0.025,rounding_size=0.045",
        linewidth=0.9, edgecolor=color, facecolor=fill,
    )
    ax.add_patch(node)
    ax.text(x + width / 2, y + height / 2, label,
            color=INK, ha="center", va="center", fontsize=size,
            linespacing=1.16)


def arrow(start, end, color=GREY, connectionstyle="arc3,rad=0"):
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=8,
        linewidth=0.85, color=color, connectionstyle=connectionstyle,
        shrinkA=1, shrinkB=1,
    ))


# Neural encoder fitting uses only globally eligible training molecules.
ax.text(0.08, 2.13, "a  Encoder training", ha="left", va="center",
        fontsize=9.2, fontweight="bold", color=INK)
ax.text(6.66, 2.13, "Training molecules only", ha="right", va="center",
        fontsize=8.5, color=GREY)

box(0.10, 1.57, 1.21, 0.42, "CheMeleon\n2,048-D")
box(1.68, 1.57, 1.27, 0.42, "Scale + clip\nfit statistics")
box(3.32, 1.57, 1.25, 0.42, "Temporary head\n128 → 58")
box(4.95, 1.60, 0.63, 0.36, r"$\mathcal{L}_{\rm sup}$",
    color=ORANGE, fill=PALE_ORANGE, size=10)
box(5.91, 1.11, 0.70, 0.42, "Update\n" + r"$\theta,\phi$", color=ORANGE, fill=PALE_ORANGE)

arrow((1.34, 1.78), (1.64, 1.78), BLUE)
arrow((2.98, 1.78), (3.28, 1.78), BLUE)
arrow((4.60, 1.78), (4.91, 1.78), BLUE)
arrow((5.62, 1.78), (6.07, 1.56), ORANGE)

box(0.10, 0.82, 1.21, 0.42, "Frozen MiniMol\n512-D", TEAL, PALE_TEAL)
box(1.68, 0.82, 1.27, 0.42, "Normalize\n" + r"+ donor $\pi$", TEAL, PALE_TEAL)
box(3.32, 0.82, 2.25, 0.42, "Off-diagonal cosine Grams\n" + r"$\mathcal{L}_{\rm rel}=\frac{\|G_S-G_T^\pi\|^2_{\rm off}}{b(b-1)}$",
    ORANGE, PALE_ORANGE)
arrow((1.34, 1.03), (1.64, 1.03), TEAL)
arrow((2.98, 1.03), (3.28, 1.03), TEAL)
arrow((2.32, 1.53), (3.80, 1.28), BLUE)
arrow((5.61, 1.03), (6.08, 1.09), ORANGE)
ax.text(3.08, 1.46, "row norm", ha="center", va="center", fontsize=8, color=BLUE)
ax.text(5.76, 0.87, r"$\lambda=1$", ha="center", va="center", fontsize=8.5, color=ORANGE)
# One line for every donor map, R included: it is the control the
# conclusions rest on, so it must appear where the objective is drawn.
ax.text(0.10, 0.67, r"Donor $\pi$: structure (C), same molecule (D), "
        r"cycle-matched random (R), single cycle (S); B uses Morgan targets",
        ha="left", va="center", fontsize=7.6, color=TEAL)

# Test-time features are raw native encoder outputs, with new context scaling.
ax.axhline(0.55, xmin=0.012, xmax=0.988, color="#CCD3D8", lw=0.7)
ax.text(0.08, 0.43, "b  Readout", ha="left", va="center",
        fontsize=9.2, fontweight="bold", color=INK)
box(1.03, 0.08, 1.40, 0.37, "Fixed encoder\nraw 2,048-D")
box(2.77, 0.08, 1.47, 0.37, "Context scale\n+ clip")
box(4.58, 0.08, 1.12, 0.37, "Fixed TabPFN\n8 members")
arrow((2.46, 0.265), (2.73, 0.265), BLUE)
arrow((4.27, 0.265), (4.54, 0.265), BLUE)
arrow((5.73, 0.265), (6.08, 0.265), BLUE)
ax.text(6.36, 0.265, r"$\hat y$", ha="center", va="center", color=INK, fontsize=11)
ax.text(0.08, 0.175, "Discard\nhead", ha="left", va="center", fontsize=8.5, color=GREY, linespacing=1.10)

fig.savefig(OUT / "method.pdf", metadata={
    "Title": "Shared encoder relational guidance and fixed TabPFN readout",
    "CreationDate": None})   # pinned by the delivery manifest
fig.savefig(OUT / "method.png", dpi=240)
plt.close(fig)

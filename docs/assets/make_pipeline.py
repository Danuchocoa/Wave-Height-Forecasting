#!/usr/bin/env python3
"""make_pipeline.py - the end-to-end study pipeline, as drawn in the README.

Academic block schematic (four stages, left to right), serif text to match the
IEEE body font and the same palette as Fig. 2 of the paper. Writes pipeline.png
(300 dpi) and pipeline.svg next to this script.

    python docs/assets/make_pipeline.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"],
                     "mathtext.fontset": "stix"})

OUT = Path(__file__).resolve().parent

W, H = 9.6, 4.32
INK = "0.15"
EDGE = "0.35"
NOVEL = "#8b1a1a"
NOVEL_FC = "#fbf0ef"
BAND_FC = ["#eef2f7", "#f2f4ef", "#f7f1ea", "#eef4f2"]
BAND_EC = ["#8da2b8", "#9aa98d", "#b89a78", "#8aa8a0"]
BAND_TITLE = ["#2d4a66", "#41562f", "#6b4423", "#2f5a52"]

fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")


def rbox(x0, y0, w, h, fc, ec, lw=0.8, r=0.05, z=0):
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, zorder=z))


def node(cx, cy, title, detail, w, h=0.54, tag=None):
    """Box with a bold title line and a small detail line."""
    novel = tag is not None
    rbox(cx - w / 2, cy - h / 2, w, h, NOVEL_FC if novel else "white",
         NOVEL if novel else EDGE, lw=1.1 if novel else 0.7, r=0.04, z=3)
    ax.text(cx, cy + 0.085, title, ha="center", va="center", fontsize=8.4,
            color=INK, fontweight="bold", zorder=4)
    ax.text(cx, cy - 0.115, detail, ha="center", va="center", fontsize=6.9,
            color="0.35", zorder=4, linespacing=1.15)
    if tag:
        ax.text(cx + w / 2 - 0.03, cy + h / 2, tag, ha="center", va="center",
                fontsize=6.0, color="white", fontweight="bold", zorder=6,
                bbox=dict(boxstyle="round,pad=0.18", fc=NOVEL, ec="none"))
    return h


def arrow(p, q):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7,
                                 color=INK, lw=0.75, shrinkA=0, shrinkB=0, zorder=2))


def line(points):
    xs, ys = zip(*points)
    ax.plot(xs, ys, color=INK, lw=0.75, zorder=2, solid_joinstyle="miter")


# ---------------------------------------------------------------- bands
TOP, BOT = 3.95, 0.35
BANDS = [  # (x0, x1, title)
    (0.12, 2.78, "1 · Archive repair"),
    (2.90, 4.86, "2 · Leak-free representation"),
    (4.98, 7.36, "3 · Learners"),
    (7.48, 9.48, "4 · Feasibility and evaluation"),
]
for (x0, x1, title), fc, ec, tc in zip(BANDS, BAND_FC, BAND_EC, BAND_TITLE):
    rbox(x0, BOT, x1 - x0, TOP - BOT, fc, ec, lw=0.9, r=0.08)
    ax.text((x0 + x1) / 2, TOP + 0.20, title, ha="center", va="center",
            fontsize=9.4, fontweight="bold", color=tc)


def stack(i, boxes, ys, h=0.54, tag_row=None, arrows=True):
    """Draw one column of boxes and the arrows between them."""
    x0, x1 = BANDS[i][0], BANDS[i][1]
    cx = (x0 + x1) / 2
    w = x1 - x0 - 0.26
    heights = [h + 0.08 if tag_row == k else h for k in range(len(boxes))]
    for k, (y, (t, d)) in enumerate(zip(ys, boxes)):
        node(cx, y, t, d, w, h=heights[k],
             tag="proposed" if tag_row == k else None)
    for k in range(len(ys) - 1 if arrows else 0):
        arrow((cx, ys[k] - heights[k] / 2), (cx, ys[k + 1] + heights[k + 1] / 2))
    return cx, w, heights


# ---------------------------------------------------------------- 1 archive repair
A_Y = [3.60, 2.865, 2.13, 1.395, 0.66]
A_BOXES = [
    ("Data acquisition", "5 IMOS NMN exports · 2007–2025"),
    ("Merge and deduplication", "224,676 → 156,679 records"),
    ("Quality control", "QARTOD flags {2, 3, 4} removed"),
    ("Mooring recovery", "complete-linkage clustering"),
    ("Gap-aware imputation", "mooring climatology + scaled noise"),
]
AX_C, AW, _ = stack(0, A_BOXES, A_Y, h=0.50)

# ---------------------------------------------------------------- 2 representation
B_Y = [3.55, 2.665, 1.78, 0.895]
B_BOXES = [
    ("DataGuard features", "causal, per mooring"),
    ("Valid windows", "q = 48 steps · gaps ≤ ν"),
    ("Leak-free split", "80/10/10 · buffer ≥ q"),
    ("Patch tokens", "4 patches × 12 steps"),
]
BX_C, BW, _ = stack(1, B_BOXES, B_Y)

# ---------------------------------------------------------------- 3 learners
C_Y = [3.55, 2.665, 1.78, 0.895]
C_BOXES = [
    ("Reference models", "Persistence · GBR · FPT"),
    ("Patch-Llama", "Llama-3.1-8B · 4-bit NF4\n+ LoRA on q, k, v, o"),
    ("Further backbones", "Qwen3-8B · Gemma-3-4B\n· Ministral-3-8B"),
    ("Training protocol", "AdamW · cosine · 80 epochs"),
]
CX_C, CW, _ = stack(2, C_BOXES, C_Y, tag_row=1, arrows=False)

# ---------------------------------------------------------------- 4 correction + evaluation
D_Y = [3.55, 2.665, 1.78, 0.895]
D_BOXES = [
    ("Physics correction", "$H \\geq 0$ · $H/L \\leq 1/7$\n$H/d \\leq 0.78$ · $|\\Delta H| \\leq 1.5$ m"),
    ("Evaluation", "RMSE · $R^2$ · acc$_{\\pm 0.25}$"),
    ("Ablations", "data guard · physics\narchitecture"),
    ("Efficiency", "quantization · LoRA\nwall-clock"),
]
DX_C, DW, _ = stack(3, D_BOXES, D_Y)

# ---------------------------------------------------------------- band connectors
# 1 -> 2: the repaired archive feeds feature engineering
xa = BANDS[0][1] + 0.06
line([(AX_C + AW / 2, A_Y[4]), (xa, A_Y[4]), (xa, B_Y[0])])
arrow((xa, B_Y[0]), (BANDS[1][0], B_Y[0]))
# 2 -> 3: the patch tokens fan out into the four learner rows
xb = BANDS[1][1] + 0.06
line([(BX_C + BW / 2, B_Y[3]), (xb, B_Y[3]), (xb, C_Y[0])])
for cy in C_Y:
    arrow((xb, cy), (BANDS[2][0], cy))
# 3 -> 4: every learner's forecast is corrected, then evaluated
xd = BANDS[2][1] + 0.06
line([(xd, C_Y[3]), (xd, D_Y[0])])
for cy in C_Y:
    line([(CX_C + CW / 2, cy), (xd, cy)])
arrow((xd, D_Y[0]), (BANDS[3][0], D_Y[0]))

# ---------------------------------------------------------------- footnote
ax.text(W / 2, 0.13,
        "Training on 1 × NVIDIA H100 PCIe (4g.40gb MIG, 42 GB) of the UQ Bunya cluster, "
        "and on a local server with 1 × NVIDIA RTX 5090 (32 GB) and 64 GB of RAM.",
        ha="center", va="center", fontsize=6.8, color="0.42", style="italic")

fig.savefig(OUT / "pipeline.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
fig.savefig(OUT / "pipeline.svg", bbox_inches="tight", pad_inches=0.02)
print("wrote", OUT / "pipeline.png", "and", OUT / "pipeline.svg")

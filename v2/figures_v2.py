"""Figures for Study 2 from results/study2_summary.json. Writes paper/fig_grid.png and paper/fig_forest.png."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent.parent
s = json.loads((ROOT / "results/study2_summary.json").read_text())
INK, INK2, BLUE = "#191919", "#666666", "#257de0"

# Figure: 9 x 9 correlation grid, teachers in blocks
M = np.full((9, 9), np.nan)
for k, v in s["pairs_r"].items():
    i, j = map(int, k.split("-"))
    M[i, j] = M[j, i] = v
cmap = LinearSegmentedColormap.from_list("blue", ["#eaf3fe", "#6aabf1", "#257de0", "#0f4a96"])
cmap.set_bad("#efefef")
fig, ax = plt.subplots(figsize=(6.4, 5.4), dpi=200)
im = ax.imshow(M, cmap=cmap, vmin=-.03, vmax=.25)
for i in range(9):
    for j in range(9):
        if i != j:
            ax.text(j, i, f"{M[i, j]:.2f}".replace("-", "\N{MINUS SIGN}"), ha="center", va="center", fontsize=8, color="white" if M[i, j] > .14 else INK)
for t in range(3):
    ax.add_patch(Rectangle((3 * t - .5, 3 * t - .5), 3, 3, fill=False, ec=INK, lw=1.6, clip_on=False, zorder=5))
lab = [f"{t}, {d}" for t in ("Phi-4", "QwQ", "R1") for d in ("math", "code", "science")]
ax.set_xticks(range(9), lab, rotation=40, ha="right", fontsize=8, color=INK)
ax.set_yticks(range(9), lab, fontsize=8, color=INK)
ax.tick_params(length=0)
for sp in ax.spines.values():
    sp.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=.046, pad=.03)
cb.outline.set_visible(False)
cb.ax.tick_params(labelsize=8, colors=INK2, length=0)
cb.set_label("Difficulty-adjusted error correlation r", fontsize=8, color=INK2)
fig.tight_layout()
fig.savefig(ROOT / "paper/fig_grid.png", facecolor="white")

# Figure: H1 estimate and interval, primary, by task, by check
rb, bt = s["robustness"], s["secondary"]["S4_by_task"]
rows = [("All items (primary)", s["primary"]["H1"]["estimate"], s["primary"]["H1"]["ci95"]), None]
rows += [(f"{t.replace('MMLUPro', 'MMLU-Pro').replace('MATH500', 'MATH-500')}", *bt[t]["H1"]) for t in ("JEEBench", "MATH500", "MMLUPro", "AMC23", "AIME24")] + [None]
rows += [(n, *rb[k]["H1"][:2]) for n, k in [("Finished answers only", "R5_parsed_only"), ("No missing answers", "R3_drop_any_missing"),
         ("One sample per problem", "R4_one_repeat"), ("DeepSeek-R1 students, other batch", "R2_same_batch_r1"), ("Phi-4 students, first upload", "R1_first_uploads")]]
fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=200)
for y, r in enumerate(rows):
    if r:
        ax.plot(r[2], [y, y], color=BLUE, lw=2, solid_capstyle="round")
        ax.plot(r[1], y, "o", ms=9 if y == 0 else 7, color=BLUE, mec="white", mew=1.2)
        ax.text(.41, y, f"{r[1]:+.2f}", va="center", ha="right", fontsize=8, color=INK)
ax.axvline(0, color=INK2, lw=1)
ax.axvline(.03, color=INK2, lw=.8, ls=(0, (4, 3)))
ax.text(.033, -.75, "margin 0.03", fontsize=7, color=INK2, va="center")
ax.set_yticks([y for y, r in enumerate(rows) if r], [r[0] for r in rows if r], fontsize=8, color=INK)
ax.set_ylim(len(rows) - .4, -1.1)
ax.set_xlim(-.06, .415)
ax.set_xlabel("Same teacher minus different teacher, error correlation (95% interval)", fontsize=8, color=INK2)
ax.set_xticks([0, .1, .2, .3])
ax.tick_params(length=0, labelsize=8)
for sp in ax.spines.values():
    sp.set_visible(False)
ax.grid(axis="x", color="#e8e8e8", lw=.6)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(ROOT / "paper/fig_forest.png", facecolor="white")

"""H4 matrix, Robustness 2 (shared truncation) and two figures from results/primary500_summary.json + outputs/.
Writes results/extra.json, paper/fig_matrix.png, paper/fig_acc_vs_r.png."""
import json, itertools
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from analyze import TAGS, S, H4_PAIRS, load

NAME = {"r1_qwen7b": "R1-Qwen-7B", "r1_llama8b": "R1-Llama-8B", "qwen_math7b_it": "Qwen-Math-7B-It",
        "llama31_8b_it": "Llama-3.1-8B-It", "qwen25_7b_it": "Qwen2.5-7B-It", "ot1_7b": "OpenThinker-7B", "ot3_7b": "OpenThinker3-7B"}
R1 = {"r1_qwen7b", "r1_llama8b", "ot1_7b"}  # trained on DeepSeek-R1 traces
INK, INK2 = "#191919", "#666666"

s = json.loads(Path("results/primary500_summary.json").read_text())
pr = s["pairs"]
key = lambda a, b: f"{a}|{b}" if f"{a}|{b}" in pr else f"{b}|{a}"

# Robustness 2: items truncated for both models of a pair
rows, items = load()
TR = {t: np.array([rows[t][i]["truncated"] for i in items]) for t in TAGS}
trunc = {key(a, b): {"both_truncated": int((TR[a] & TR[b]).sum()), "a": int(TR[a].sum()), "b": int(TR[b].sum())}
         for a, b in itertools.combinations(TAGS, 2)}
extra = {"H4": {"same_teacher_diff_arch": {key(*S): pr[key(*S)]["r_adj"]},
                "same_arch_diff_teacher": {key(a, b): pr[key(a, b)]["r_adj"] for a, b in H4_PAIRS}},
         "shared_truncation": trunc}
Path("results/extra.json").write_text(json.dumps(extra, indent=2))

# Figure 1: 7x7 difficulty-adjusted r (sequential blue, single hue)
n = len(TAGS)
M = np.full((n, n), np.nan)
for i, j in itertools.combinations(range(n), 2):
    M[i, j] = M[j, i] = pr[key(TAGS[i], TAGS[j])]["r_adj"]
cmap = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#6aabf1", "#257de0", "#0f4a96"])
cmap.set_bad("#efefef")
fig, ax = plt.subplots(figsize=(6.4, 5.4), dpi=200)
im = ax.imshow(M, cmap=cmap, vmin=0, vmax=0.45)
for i in range(n):
    for j in range(n):
        if i != j:
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white" if M[i, j] > 0.25 else INK)
lab = [NAME[t] for t in TAGS]
ax.set_xticks(range(n), lab, rotation=40, ha="right", fontsize=8, color=INK)
ax.set_yticks(range(n), lab, fontsize=8, color=INK)
ax.tick_params(length=0)
for sp in ax.spines.values():
    sp.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
cb.outline.set_visible(False)
cb.ax.tick_params(labelsize=8, colors=INK2, length=0)
cb.set_label("Difficulty-adjusted error correlation r", fontsize=8, color=INK2)
ax.set_title("Error correlation between model pairs (MATH-500, n = 500)", fontsize=10, color=INK, loc="left")
fig.tight_layout()
fig.savefig("paper/fig_matrix.png", facecolor="white")

# Figure 2: pair accuracy vs r, same-teacher (both R1 traces) vs other pairs
acc = {t: s["models"][t]["accuracy"] for t in TAGS}
fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=200)
for same, col, mk, lbl in [(False, "#f47230", "s", "Different teachers"), (True, "#257de0", "o", "Same teacher (DeepSeek-R1)")]:
    pts = [((acc[a] + acc[b]) / 2, pr[key(a, b)]["r_adj"]) for a, b in itertools.combinations(TAGS, 2)
           if ((a in R1) and (b in R1)) == same]
    x, y = zip(*pts)
    ax.scatter(x, y, s=46, c=col, marker=mk, edgecolors="white", linewidths=1.5, label=lbl, zorder=3)
ax.set_xlabel("Mean accuracy of the pair", fontsize=9, color=INK2)
ax.set_ylabel("Difficulty-adjusted error correlation r", fontsize=9, color=INK2)
ax.grid(color="#e6e6e6", linewidth=0.8)
ax.set_axisbelow(True)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
for sp in ("left", "bottom"):
    ax.spines[sp].set_color("#bbbbbb")
ax.tick_params(colors=INK2, labelsize=8)
ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.set_title("Same-teacher pairs fall within the spread of other pairs (21 pairs)", fontsize=10, color=INK, loc="left")
fig.tight_layout()
fig.savefig("paper/fig_acc_vs_r.png", facecolor="white")
print(json.dumps(extra["H4"], indent=1))
print({k: v for k, v in trunc.items() if v["both_truncated"] > 0})

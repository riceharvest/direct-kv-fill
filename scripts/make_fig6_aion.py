"""Figure 6: Aion-1.0-Instruct-2.3B 32K TTFT vs KL frontier and Q4_0 transfer.
Data from aion_eval_suite.log and results_aion_gaps.json (matched 6-doc stock baseline)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "paper" / "figs"
DATA_DIR = ROOT / "data_release"
INK, MUTED, SPINE, GRID = "#1E293B", "#64748B", "#CBD5E1", "#E2E8F0"
C_INDIGO, C_TEAL, C_CORAL, C_AMBER = "#2C5AA0", "#0F766E", "#D95F43", "#D97706"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Noto Sans", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": SPINE, "axes.linewidth": 0.85,
    "font.size": 8.8, "axes.titlesize": 10.0, "axes.labelsize": 8.8,
    "xtick.labelsize": 8.0, "ytick.labelsize": 8.0, "legend.fontsize": 7.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "figure.dpi": 220, "savefig.bbox": "tight", "savefig.pad_inches": 0.08,
})

# Compute exact same-6-doc stock baselines for s15/s13/s10 from results_aion_gaps.json
ag = json.loads((DATA_DIR / "results_aion_gaps.json").read_text())
idxs = [0, 5, 10, 15, 20, 25]
dp_sum = sum(ag["per_doc"]["drop_prefix"][i]["k2k_sum"] for i in idxs)


def stock6_kr(arm):
    return (1.0 - sum(ag["per_doc"][arm][i]["k2k_sum"] for i in idxs) / dp_sum) * 100.0


# (speedup, KL_all, label)
zero = [(1.30, 0.00075, "s17 exact cone"), (1.48, 0.00095, "s17 zero h0")]
prekn = [(1.58, 0.00204, "s15"), (1.73, 0.00299, "s13"), (2.03, 0.01395, "s10")]
postkn = [(1.58, 0.00703, "s15"), (1.73, 0.02711, "s13 (9.1$\\times$)"), (2.03, 0.03843, "s10")]
Q8 = 0.00141

fig, (a, b) = plt.subplots(1, 2, figsize=(10.3, 3.65), gridspec_kw={"width_ratios": [1.22, 1.0], "wspace": 0.25})
a.axhline(Q8, color=MUTED, lw=0.95, ls="--", zorder=1)
a.text(1.26, Q8 * 1.13, r"block-32 $\mathtt{Q8\_0}$ (no skip) $0.00141$", color=MUTED, fontsize=7.4)

a.plot([p[0] for p in zero], [p[1] for p in zero], "o-", color=C_TEAL, lw=1.8, ms=6.2,
       mec="white", mew=1.0, label="0 MiB (zero base)", zorder=4)
a.plot([p[0] for p in prekn], [p[1] for p in prekn], "s-", color=C_INDIGO, lw=1.8, ms=6.0,
       mec="white", mew=1.0, label="prekn (16/24 MiB)", zorder=4)
a.plot([p[0] for p in postkn], [p[1] for p in postkn], "^--", color=C_CORAL, lw=1.4, ms=6.2,
       mec="white", mew=0.9, label="postkn ablation", zorder=4)

a.annotate("s17 exact cone", (1.30, 0.00075), textcoords="offset points", xytext=(4, -15),
           fontsize=7.3, fontweight="bold", color=C_TEAL, ha="left")
a.annotate("s17 zero h0", (1.48, 0.00095), textcoords="offset points", xytext=(0, -15),
           fontsize=7.3, fontweight="bold", color=C_TEAL, ha="center")
for (x, y, t), off in zip(prekn, [(7, -3), (7, -4), (7, -3)]):
    a.annotate(t, (x, y), textcoords="offset points", xytext=off, fontsize=7.4, fontweight="bold", color=C_INDIGO)
for (x, y, t), off, ha in zip(postkn, [(-8, 6), (-8, 6), (-8, 6)], ("right", "right", "right")):
    a.annotate(t, (x, y), textcoords="offset points", xytext=off, fontsize=7.3, color=C_CORAL, ha=ha)

a.set_yscale("log")
a.set_xlim(1.24, 2.13)
a.set_ylim(0.00045, 0.070)
a.set_xlabel(r"Real Eager 32K TTFT Speedup ($\times$)")
a.set_ylabel(r"32K $\mathrm{KL}_{\mathrm{all}}$ (30$\times$32K, log scale)")
a.set_title("a   Aion-2.3B TTFT vs. Fidelity Frontier", loc="left", fontweight="bold", pad=10)
a.yaxis.grid(True, color=GRID, lw=0.7, zorder=0)
a.legend(frameon=False, loc="upper left")

splits = ["s17*\n(0 MiB)", "s15\n(16 MiB)", "s13\n(24 MiB)", "s10\n(24 MiB)"]
stock = [99.98, stock6_kr("s15_prekn_h0"), stock6_kr("s13_prekn_h0"), stock6_kr("s10_prekn_h0")]
q4 = [99.90, 92.44, 91.36, 46.16]
x = np.arange(4)
w = 0.36
b.bar(x - w / 2, stock, w, color=C_INDIGO, label="stock BF16 (same 6 docs; s17*: 30d)")
b.bar(x + w / 2, q4, w, color=C_AMBER, label=r"block-32 $\mathtt{Q4\_0}$ host (6 docs)")
for xi, v in zip(x - w / 2, stock):
    b.text(xi, v + 1.2, f"{v:.1f}", ha="center", fontsize=6.9, color=INK)
for xi, v in zip(x + w / 2, q4):
    b.text(xi, v + 1.2, f"{v:.1f}", ha="center", fontsize=6.9, color=INK)
b.set_xticks(x)
b.set_xticklabels(splits)
b.set_ylim(0, 120)
b.set_ylabel("Key Recovery (%)")
b.set_title(r"b   Zero-Recalibration Transfer to $\mathtt{Q4\_0}$", loc="left", fontweight="bold", pad=10)
b.yaxis.grid(True, color=GRID, lw=0.7, zorder=0)
b.set_axisbelow(True)
b.legend(frameon=False, loc="upper right", fontsize=7.0)

for ext in ("pdf", "png"):
    kw = {"dpi": 240} if ext == "png" else {}
    fig.savefig(FIG_DIR / f"fig6_aion_pareto_quant.{ext}", facecolor="white", **kw)
plt.close(fig)
print("[fig6] saved fig6_aion_pareto_quant.pdf & .png")

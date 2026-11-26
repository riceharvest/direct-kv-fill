"""Generate Figure 5 (Inkling-2-Mini 5-Tier TTFT-KL Frontier & Zero-Recalibration Quant Transfer)
in the exact editorial visual language of make_figures.py.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "paper" / "figs"
FIG_DIR.mkdir(parents=True, exist_ok=True)
INK_DIR = ROOT / "data_release"

INK = "#1E293B"
MUTED = "#64748B"
SPINE = "#CBD5E1"
GRID = "#E2E8F0"

C_INDIGO = "#2C5AA0"
C_TEAL = "#0F766E"
C_CORAL = "#D95F43"
C_AMBER = "#D97706"
C_PLUM = "#7C3AED"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Noto Sans", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.edgecolor": SPINE,
    "axes.linewidth": 0.85,
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "font.size": 8.8,
    "axes.titlesize": 10.0,
    "axes.labelsize": 8.8,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "figure.dpi": 220,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})


def main():
    ci30 = json.loads((INK_DIR / "full30_bootstrap_ci.json").read_text())
    qx = json.loads((INK_DIR / "results_quant_transfer_and_64k.json").read_text())["quant_transfer"]
    dev6 = json.loads((INK_DIR / "results_prod_c72_dev6.json").read_text())["summary"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.8), gridspec_kw={"wspace": 0.27})

    # --- Panel (a): 32K TTFT Speedup vs KL_all (30x32K) ---
    # Real 3-run median eager 32K TTFT speedups from 11_export_and_full30.sh
    pts = [
        ("s42_zero_h0",  1.16, "s=42\n0 MiB",    (14, -20)),
        ("s36_r512_h0",  1.29, "s=36\n22 MiB",   (8, -24)),
        ("s30_r512_h0",  1.48, "s=30\n33 MiB",   (6, -24)),
        ("s24_r512_h0",  1.70, "s=24\n44 MiB",   (4, -25)),
        ("s18_r512_h1k", 1.93, "s=18 (h1k)\n55 MiB", (0, -29)),
        ("s18_r512_h0",  2.03, "s=18\n(h0)",     (-2, 11)),
    ]
    xs = [p[1] for p in pts]
    ys = [ci30[p[0]]["kl_all"] for p in pts]
    y_lo = [ci30[p[0]]["kl_all"] - ci30[p[0]]["kl_all_ci"][0] for p in pts]
    y_hi = [ci30[p[0]]["kl_all_ci"][1] - ci30[p[0]]["kl_all"] for p in pts]

    # Naive single-state h_s baseline (Pilot 1, 6x32K)
    naive_x = [1.16, 1.48, 1.98]
    naive_y = [0.0523, 0.0615, 0.0621]
    ax1.plot(naive_x, naive_y, "--s", color=C_CORAL, lw=1.4, ms=5.0, mfc=C_CORAL, mec="white", mew=0.9,
             label="Naive single-state $h_s$ (6$\\times$32K)", zorder=3)

    # Drop-prefix ceiling line
    ax1.axhline(ci30["drop_prefix"]["kl_all"], color=MUTED, ls=":", lw=1.0, zorder=1)
    ax1.text(1.11, ci30["drop_prefix"]["kl_all"] * 1.12, "drop_prefix (0.072)", color=MUTED, fontsize=7.3)

    # AttnRes + MessageGate + RRR-SVD frontier
    ax1.errorbar(xs[:-1], ys[:-1], yerr=[y_lo[:-1], y_hi[:-1]], fmt="-o", color=C_TEAL, lw=1.9, ms=6.2,
                 mfc=C_TEAL, mec="white", mew=1.1, capsize=2.5, elinewidth=1.0,
                 label="AttnRes + MessageGate + RRR-SVD (30$\\times$32K)", zorder=5)
    # Connect s18 h1k -> s18 h0 with thin dashed segment
    ax1.plot([xs[-2], xs[-1]], [ys[-2], ys[-1]], ":", color=C_TEAL, lw=1.2, zorder=4)
    ax1.scatter([xs[-1]], [ys[-1]], s=34, facecolors="white", edgecolors=C_TEAL, linewidths=1.5, zorder=6)

    for (key, x, lbl, (dx, dy)) in pts:
        y = ci30[key]["kl_all"]
        ax1.annotate(
            lbl, (x, y), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.3, fontweight="bold" if key in ("s42_zero_h0", "s30_r512_h0") else "normal",
            color=C_TEAL if key != "s18_r512_h0" else MUTED, ha="center",
        )

    ax1.set_yscale("log")
    ax1.set_xlim(1.08, 2.14)
    ax1.set_ylim(0.00013, 0.14)
    ax1.yaxis.grid(True, color=GRID, lw=0.7, zorder=0)
    ax1.set_xlabel("Real Eager 32K TTFT Speedup (3-run median, B70)")
    ax1.set_ylabel(r"32K $\mathrm{KL}(\mathrm{exact}\,\|\,\mathrm{arm})$ (log scale)")
    ax1.set_title("a   Inkling-2-Mini 5-Tier Frontier vs. Naive $h_s$", loc="left", fontweight="bold", pad=10)
    ax1.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.01))

    # --- Panel (b): Zero-Recalibration Cross-Quantization Transfer (6x32K) ---
    tiers = ["s42\n(0 MiB)", "s36\n(22 MiB)", "s30\n(33 MiB)", "s24\n(44 MiB)", "s18\n(55 MiB)"]
    x_pos = np.arange(len(tiers))
    stock_keys = ["s42_zero_ar", "s36_l01_r512", "s30_l01_r512", "s24_l01_r512", "s18_l01_r512_h1k"]
    q_keys = ["s42_zero_h0", "s36_r512_h0", "s30_r512_h0", "s24_r512_h0", "s18_r512_h1k"]

    series = [
        ("Stock NVFP4 / MXFP8 (calib)", [dev6[k]["kl_all"] for k in stock_keys], C_TEAL, "-o", 2.0, 5.8),
        ("Q4_0 MoE + Q8_0 Attn (GGUF)", [qx["gguf_q4_0_moe_q8_0_attn"]["summary"][k]["kl_all"] for k in q_keys], C_INDIGO, "--^", 1.5, 5.2),
        ("Extreme ALL-Q4_0 (4-bit Attn)", [qx["extreme_all_q4_0"]["summary"][k]["kl_all"] for k in q_keys], C_AMBER, "-.s", 1.4, 4.8),
        ("Ultra 3-bit Q3_0 MoE + Q8_0", [qx["ultra_q3_0_moe_q8_0_attn"]["summary"][k]["kl_all"] for k in q_keys], C_PLUM, ":D", 1.4, 4.6),
    ]
    for label, vals, col, fmt, lw, ms in series:
        ax2.plot(x_pos, vals, fmt, color=col, lw=lw, ms=ms, mfc=col, mec="white", mew=0.8, label=label, zorder=4)

    ax2.annotate(
        "Same .safetensors files\n0 re-calibration ($\\leq$0.0011 KL shift)",
        xy=(2.0, 0.0033), xytext=(1.25, 0.024),
        fontsize=7.5, color=INK,
        bbox=dict(boxstyle="round,pad=0.35", fc="#F8FAFC", ec=SPINE, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.0, connectionstyle="arc3,rad=0.15"),
        zorder=6,
    )

    ax2.set_yscale("log")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(tiers)
    ax2.set_ylim(0.00018, 0.08)
    ax2.yaxis.grid(True, color=GRID, lw=0.7, zorder=0)
    ax2.set_xlabel("Adapter Tier (Split Visit & BF16 Size)")
    ax2.set_ylabel(r"32K $\mathrm{KL}(\mathrm{quant\_exact}\,\|\,\mathrm{quant+adapter})$")
    ax2.set_title("b   Zero-Recalibration Quant Transfer (6$\\times$32K)", loc="left", fontweight="bold", pad=10)
    ax2.legend(frameon=False, loc="lower right")

    for ext in ("pdf", "png"):
        kw = {"dpi": 240} if ext == "png" else {}
        fig.savefig(FIG_DIR / f"fig5_inkling2_pareto_quant.{ext}", facecolor="white", **kw)
    plt.close(fig)
    print(f"[fig5] Saved {FIG_DIR / 'fig5_inkling2_pareto_quant.pdf'} & .png")


if __name__ == "__main__":
    main()

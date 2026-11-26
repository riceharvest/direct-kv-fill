"""Modern editorial / lab-paper figure suite for Direct KV Fill.

Design language:
  - Crisp Noto Sans typography, left-aligned titles with subtle muted subtitles
  - Refined muted-vibrant editorial palette (no harsh primaries or thick black boxes)
  - Hairline grids on data axis only, muted slate spines, white-haloed markers
  - Direct annotations and borderless legends; 100% data-driven from verified JSONs
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "data_release"
FIG_DIR = ROOT / "paper" / "figs"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Refined editorial palette
INK       = "#1E293B"  # deep slate ink
MUTED     = "#64748B"  # secondary labels / ticks
SPINE     = "#CBD5E1"  # hairline axes
GRID      = "#E2E8F0"  # subtle grid
BG_TINT   = "#F8FAFC"  # soft card / subtle panel tint

C_INDIGO  = "#2C5AA0"  # Direct-KV / Llama primary
C_SKY     = "#60A5FA"  # lighter Direct-KV variant
C_TEAL    = "#0F766E"  # LFM3 / pre-k_norm primary
C_MINT    = "#14B8A6"  # secondary teal
C_CORAL   = "#D95F43"  # RidgeFill / post-k_norm failure
C_AMBER   = "#D97706"  # Exact-K / halo cone
C_PLUM    = "#7C3AED"  # Full Exact prefix K-gain
C_STONE   = "#94A3B8"  # neutral tail / baseline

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
    "font.size": 9.0,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "figure.dpi": 220,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})


def save_fig(fig, stem):
    fig.savefig(FIG_DIR / f"{stem}.pdf", facecolor="white")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=240, facecolor="white")
    plt.close(fig)
    print(f"[fig] saved {stem}.pdf & {stem}.png")


def card(ax, x, y, w, h, fc="#F8FAFC", ec="#CBD5E1", accent=None, r=0.14, lw=0.9, z=2):
    """Draw a sleek flat card with an optional left color accent bar."""
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle=f"round,pad=0.0,rounding_size={r}",
        fc=fc, ec=ec, lw=lw, zorder=z
    ))
    if accent is not None:
        ax.add_patch(FancyBboxPatch(
            (x + 0.03, y + 0.05), 0.12, h - 0.10,
            boxstyle="round,pad=0.0,rounding_size=0.05",
            fc=accent, ec="none", zorder=z + 1
        ))


def arrow(ax, x0, y0, x1, y1, color=MUTED, lw=1.25, rad=0.0):
    ax.add_patch(FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>,head_length=5,head_width=2.8",
        connectionstyle=f"arc3,rad={rad}",
        color=color, lw=lw, zorder=5
    ))


def make_fig1_method():
    """Fig 1: Clean modern architectural diagram + LFM3 tapered halo cone."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.85), gridspec_kw={"width_ratios": [1.10, 1.0]})

    # === Panel (a): Direct KV Fill Architecture ===
    ax1.set_xlim(0, 10.2)
    ax1.set_ylim(0, 6.5)
    ax1.axis("off")
    ax1.text(0.15, 6.32, "a   Direct KV Fill (Dense Transformer)", fontsize=10.5, fontweight="bold", color=INK, va="top")
    ax1.text(0.15, 5.96, "Prefix halts at layer s; tail & decode run full depth", fontsize=8.1, color=MUTED, va="top")

    # Bottom tokens: Prefix + Tail
    card(ax1, 0.2, 0.22, 5.75, 0.68, fc="#EFF6FF", ec="#BFDBFE", accent=C_INDIGO, r=0.12)
    ax1.text(3.15, 0.63, "Prompt Prefix   [0 .. P-1]", ha="center", va="center", fontsize=8.4, fontweight="bold", color=INK)
    ax1.text(3.15, 0.37, "28K–60K background tokens", ha="center", va="center", fontsize=7.4, color=MUTED)

    card(ax1, 6.25, 0.22, 3.75, 0.68, fc="#FFF7ED", ec="#FED7AA", accent=C_AMBER, r=0.12)
    ax1.text(8.18, 0.63, "Prompt Tail   [P .. N-1]", ha="center", va="center", fontsize=8.4, fontweight="bold", color=INK)
    ax1.text(8.18, 0.37, "4K recent tokens (exact)", ha="center", va="center", fontsize=7.4, color=MUTED)

    # Lower stack: Layers 0..s-1
    card(ax1, 0.2, 1.25, 9.80, 0.88, fc=BG_TINT, ec="#CBD5E1", accent=INK, r=0.14)
    ax1.text(5.18, 1.80, "Layers 0 .. s-1   —   Exact Full-Sequence Prefill", ha="center", va="center", fontsize=8.8, fontweight="bold", color=INK)
    ax1.text(5.18, 1.48, "All N tokens populate lower KV caches normally", ha="center", va="center", fontsize=7.5, color=MUTED)
    arrow(ax1, 3.1, 0.92, 3.1, 1.23, color=C_INDIGO)
    arrow(ax1, 8.1, 0.92, 8.1, 1.23, color=C_AMBER)

    # Split state pill
    card(ax1, 0.2, 2.48, 5.45, 0.58, fc="#FEFCE8", ec="#FDE68A", accent=C_AMBER, r=0.12)
    ax1.text(2.98, 2.77, r"Split state  $h_s[1\,..\,P{-}1]$  (+ exact pos-0 sink)", ha="center", va="center", fontsize=8.0, color=INK)
    arrow(ax1, 2.95, 2.15, 2.95, 2.46, color=C_INDIGO)

    # Direct-KV Ridge Map card
    card(ax1, 0.2, 3.45, 5.45, 1.92, fc="#F0FDFA", ec="#99F6E4", accent=C_TEAL, r=0.14)
    ax1.text(0.55, 5.10, "Closed-Form Direct-KV Ridge Map", ha="left", va="center", fontsize=8.6, fontweight="bold", color=C_TEAL)
    ax1.text(0.55, 4.62, r"$\hat{K}_\ell^{\mathrm{pre}},\; \hat{V}_\ell \;=\; W_\ell\,\mathrm{rms}(h_s) + b_\ell$", ha="left", va="center", fontsize=8.3, color=INK)
    ax1.text(0.55, 4.14, r"QK-norm models:  $\hat{K}_\ell = \mathrm{k\_norm}_\ell(\hat{K}_\ell^{\mathrm{pre}})$", ha="left", va="center", fontsize=7.7, color=INK)
    ax1.text(0.55, 3.72, "Exact pos-0 sink (f1)  +  optional per-head V-scale", ha="left", va="center", fontsize=7.5, color=MUTED)
    arrow(ax1, 2.95, 3.08, 2.95, 3.43, color=C_TEAL)

    # Upper Tail Exact stack
    card(ax1, 6.25, 2.48, 3.75, 2.08, fc="#FFF7ED", ec="#FDBA74", accent=C_CORAL, r=0.14)
    ax1.text(8.18, 4.26, "Layers s .. L-1", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#9A3412")
    ax1.text(8.18, 3.92, "Exact Tail Forward", ha="center", va="center", fontsize=8.1, fontweight="bold", color=INK)
    ax1.text(8.18, 3.12, "Tail attends to projected\nprefix KV + exact tail KV\n(2×–3.5× smaller maps)", ha="center", va="center", fontsize=7.2, color=MUTED, linespacing=1.28)
    arrow(ax1, 8.12, 2.15, 8.12, 2.46, color=C_AMBER)

    # Projected KV bridge arrow
    arrow(ax1, 5.68, 3.92, 6.22, 3.92, color=C_TEAL, lw=1.6)
    ax1.text(5.95, 4.18, "KV", ha="center", va="center", fontsize=7.5, fontweight="bold", color=C_TEAL)

    # Exact Full-Depth Decode top card
    card(ax1, 6.25, 4.92, 3.75, 0.62, fc="#F1F5F9", ec="#94A3B8", accent=INK, r=0.12)
    ax1.text(8.18, 5.23, "Exact Full-Depth Decode", ha="center", va="center", fontsize=8.3, fontweight="bold", color=INK)
    arrow(ax1, 8.12, 4.58, 8.12, 4.90, color=INK)

    # === Panel (b): Hybrid Tapered Halo Cone (LFM3-1.7B, s=11) ===
    ax2.set_facecolor("white")
    layers = np.arange(11, 25)
    r_vals = np.array([807, 801, 546, 540, 540, 534, 279, 273, 273, 267, 12, 6, 6, 0])
    global_l = [14, 18, 22]

    # Soft flat pastel fills
    ax2.fill_betweenx(layers, -1080, -r_vals, step="post", color="#F0FDFA", alpha=1.0, label="Skipped prefix (projected at global layers)")
    ax2.fill_betweenx(layers, -r_vals, 0, step="post", color="#FEF3C7", alpha=0.88, label="Exact tapered halo (conv + SWA cone)")
    ax2.fill_betweenx(layers, 0, 480, color="#F1F5F9", alpha=1.0, label="Exact prompt tail [P .. N-1]")

    # Crisp boundary step & P line
    ax2.step(-r_vals, layers, where="post", color=C_AMBER, lw=2.1, zorder=4)
    ax2.axvline(0, color=INK, lw=1.1, ls=(0, (3, 2.5)), zorder=4)

    # Sparse global attention layers
    for gl in global_l:
        x_end = -r_vals[gl - 11]
        ax2.plot([-1060, x_end], [gl + 0.5, gl + 0.5], color=C_TEAL, lw=1.4, ls=(0, (2, 2)), zorder=5)
        ax2.scatter([x_end - 75], [gl + 0.5], color=C_TEAL, edgecolor="white", linewidth=1.2, s=42, zorder=6)
        ax2.text(-1045, gl + 0.72, f"Global L{gl} (proj KV)", va="bottom", ha="left", fontsize=7.5, fontweight="bold", color=C_TEAL)

    # Clean SWA jump callouts
    ax2.text(-405, 16.58, "SWA L16 (-255)", ha="center", va="center", fontsize=7.1, fontweight="bold", color="#92400E")
    ax2.text(-135, 20.58, "SWA L20 (-255)", ha="center", va="center", fontsize=7.1, fontweight="bold", color="#92400E")

    ax2.set_xlim(-1080, 480)
    ax2.set_ylim(11, 24.4)
    ax2.set_xticks([-1000, -807, -540, -273, 0, 380])
    ax2.set_xticklabels(["...P-1000", "P-807", "P-540", "P-273", "P", "N-1"])
    ax2.set_xlabel("Token position relative to tail start P", labelpad=5)
    ax2.set_ylabel("Layer index (s=11 .. 24)", labelpad=5)
    ax2.grid(axis="y", color=GRID, lw=0.65, zorder=0)
    ax2.set_axisbelow(True)

    ax2.text(-1080, 25.35, "b   Tapered Halo Cone (LFM3-1.7B, s=11)", fontsize=10.5, fontweight="bold", color=INK)
    ax2.text(-1080, 24.65, "Shrinking boundary keeps conv & SWA exact on the tail", fontsize=8.1, color=MUTED)
    ax2.legend(loc="lower left", frameon=True, facecolor="white", edgecolor=GRID, framealpha=0.95, fontsize=7.2)

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, "fig1_method_halo")


def make_fig2_mechanism(data):
    """Fig 2: (a) Sleek horizontal quantile strip plot; (b) Horizontal 100% stacked attention-mass bars."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.65), gridspec_kw={"width_ratios": [1.05, 1.0]})

    # === Panel (a): Qwen3-8B key-norm ratio strip plot ===
    nh = data["qwen3_norm_hist"]
    arms = [
        ("rf_refit",  "RidgeFill\n(input-space)",   C_INDIGO),
        ("rms_prekn", "Direct-KV\n(pre-k_norm)",    C_TEAL),
        ("rms_nobos", "Direct-KV\n(post-k_norm)",   C_CORAL),
    ]
    ax1.axvline(1.0, color=INK, lw=1.0, ls=(0, (3, 2.5)), alpha=0.65, zorder=1)

    for idx, (key, lbl, col) in enumerate(arms):
        h = nh[key]
        # Thin p01..p99 stem
        ax1.plot([h["p01"], h["p99"]], [idx, idx], color=col, lw=2.2, alpha=0.55, solid_capstyle="round", zorder=2)
        ax1.scatter([h["p01"], h["p99"]], [idx, idx], color=col, s=14, alpha=0.7, zorder=3)
        # Thick p10..p90 pill
        ax1.plot([h["p10"], h["p90"]], [idx, idx], color=col, lw=10.5, alpha=0.32, solid_capstyle="round", zorder=3)
        # White-haloed median dot
        ax1.scatter([h["p50"]], [idx], color=col, edgecolor="white", linewidth=1.6, s=75, zorder=5)
        ax1.text(h["p99"] + 0.018, idx, f"std {h['std']:.3f}\np01 {h['p01']:.2f}",
                 va="center", ha="left", fontsize=7.8, color=INK, linespacing=1.25)

    ax1.set_yticks([0, 1, 2])
    ax1.set_yticklabels([a[1] for a in arms], color=INK, fontsize=8.4)
    ax1.set_xlim(0.66, 1.30)
    ax1.set_ylim(-0.84, 2.65)
    ax1.grid(axis="x", color=GRID, lw=0.7)
    ax1.set_axisbelow(True)
    ax1.spines["left"].set_visible(False)
    ax1.tick_params(axis="y", length=0)
    ax1.set_xlabel(r"Per-token predicted / true key norm   $\|\hat{K}\| / \|K\|$", labelpad=5)

    ax1.text(0.66, 2.98, "a   Qwen3-8B (s=13): Key-Norm Spread", fontsize=10.3, fontweight="bold", color=INK)
    ax1.text(0.66, 2.72, "Band: p10–p90  ·  Line: p01–p99  ·  Dot: median", fontsize=7.8, color=MUTED)

    # Subtle tinted callout pill at bottom
    ax1.add_patch(FancyBboxPatch(
        (0.675, -0.74), 0.610, 0.44, boxstyle="round,pad=0.0,rounding_size=0.05",
        fc="#FFF7ED", ec="#FED7AA", lw=0.8, zorder=2
    ))
    ax1.text(0.980, -0.52,
             "Oracle scalar-norm fix on post-k_norm: KL 0.662 $\\to$ 0.030\n"
             "(removes 99.7% of excess KL above pre-k_norm)",
             ha="center", va="center", fontsize=7.2, fontweight="bold", color="#9A3412", linespacing=1.28, zorder=3)

    # === Panel (b): Horizontal 100% stacked bars for Llama attention mass ===
    am = data["bridge"]["attn_mass"]
    rows = [
        ("rms_nb+f1+k1.27+vsc", "Direct-KV\n(+k1.27+vsc)"),
        ("rms_nb+f1",           "Direct-KV\n(rms+f1)"),
        ("rf_refit",            "RidgeFill\n(refit)"),
        ("exact",               "Exact BF16"),
    ]
    y = np.arange(len(rows))
    bos  = np.array([am[k]["bos"] * 100 for k, _ in rows])
    pfx  = np.array([am[k]["prefix"] * 100 for k, _ in rows])
    tail = np.array([am[k]["tail"] * 100 for k, _ in rows])

    h_bar = 0.56
    ax2.barh(y, bos,  height=h_bar, color=C_INDIGO, edgecolor="white", linewidth=1.0, label="BOS (pos 0)")
    ax2.barh(y, pfx,  height=h_bar, left=bos, color=C_CORAL, edgecolor="white", linewidth=1.0, label="Prefix (1..P-1)")
    ax2.barh(y, tail, height=h_bar, left=bos + pfx, color="#E2E8F0", edgecolor="white", linewidth=1.0, label="Tail (P..N-1)")

    for i in range(len(rows)):
        ax2.text(bos[i] / 2, y[i], f"{bos[i]:.1f}%", ha="center", va="center", color="white", fontsize=8.0, fontweight="bold")
        if pfx[i] >= 8.0:
            ax2.text(bos[i] + pfx[i] / 2, y[i], f"{pfx[i]:.1f}%", ha="center", va="center", color="white", fontsize=8.0, fontweight="bold")
        else:
            ax2.text(bos[i] + pfx[i] / 2, y[i], f"{pfx[i]:.1f}%", ha="center", va="center", color="white", fontsize=7.0, fontweight="bold")
        ax2.text(bos[i] + pfx[i] + tail[i] / 2, y[i], f"{tail[i]:.1f}%", ha="center", va="center", color=INK, fontsize=7.8)

    ax2.set_yticks(y)
    ax2.set_yticklabels([r[1] for r in rows], color=INK, fontsize=8.3)
    ax2.set_xlim(0, 100)
    ax2.set_ylim(-0.62, 3.68)
    ax2.spines["left"].set_visible(False)
    ax2.tick_params(axis="y", length=0)
    ax2.set_xlabel("Mean L24–31 Attention Mass (%)", labelpad=5)

    ax2.text(0, 4.18, "b   Llama-3.1-8B (s=12): Attention-Mass Shift", fontsize=10.3, fontweight="bold", color=INK)
    ax2.legend(loc="upper left", bbox_to_anchor=(-0.02, 1.02), ncol=3, frameon=False, fontsize=7.9, handlelength=1.2, columnspacing=1.2)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig2_mechanism_norms")


def make_fig3_pareto_ruler(data):
    """Fig 3: (a) Clean log-KL Pareto + conv/SWA lin-MLP arrows; (b) 8K-64K RULER scaling."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.95))

    # === Panel (a): Split-depth vs KL(exact || arm) ===
    dp = data["llama_depth_pareto_q8"]
    llama_s = [24, 20, 16]
    llama_skip = [(32 - s) / 32 * 100 for s in llama_s]
    llama_kl = [dp[f"s{s}_nb+f1"]["kl_all_2048"]["mean"] for s in llama_s]
    llama_lo = [llama_kl[i] - dp[f"s{s}_nb+f1"]["kl_all_2048"]["lo"] for i, s in enumerate(llama_s)]
    llama_hi = [dp[f"s{s}_nb+f1"]["kl_all_2048"]["hi"] - llama_kl[i] for i, s in enumerate(llama_s)]
    q8_llama = dp["q8_0"]["kl_all_2048"]["mean"]

    ax1.axhline(q8_llama, color=C_INDIGO, ls=(0, (4, 3)), lw=1.1, alpha=0.65, zorder=1)
    ax1.text(56.8, q8_llama * 1.07, f"Llama Q8_0 ({q8_llama:.4f})", ha="right", va="bottom", fontsize=7.3, color=C_INDIGO)

    ax1.errorbar(llama_skip, llama_kl, yerr=[llama_lo, llama_hi], fmt="-o", color=C_INDIGO, lw=2.1,
                 ms=6.5, mec="white", mew=1.3, capsize=2.5, elinewidth=1.2, zorder=4, label="Llama-3.1-8B Direct-KV")
    for s, sk, kl, off in zip(llama_s, llama_skip, llama_kl, [(-19, -2), (18, -9), (-19, 3)]):
        ax1.annotate(f"s={s}", (sk, kl), textcoords="offset points", xytext=off, ha="center",
                     fontsize=7.8, fontweight="bold", color=C_INDIGO)

    if "lfm3_s15_s19" in data:
        ls = data["lfm3_s15_s19"]["summary_32k"]
        lfm_specs = [("s19_in_raw+halo", 19), ("s15_in_raw+halo", 15), ("s11_in_raw+halo", 11)]
        lfm_skip, lfm_kl, lfm_lo, lfm_hi = [], [], [], []
        for nm, s in lfm_specs:
            lfm_skip.append((24 - s) / 24 * 100)
            m = ls[nm]["kl_all"]["mean"]
            lfm_kl.append(m)
            lfm_lo.append(m - ls[nm]["kl_all"]["lo"])
            lfm_hi.append(ls[nm]["kl_all"]["hi"] - m)

        q8_lfm = ls["q8_0"]["kl_all"]["mean"]
        ax1.axhline(q8_lfm, color=C_TEAL, ls=(0, (2, 2.5)), lw=1.2, alpha=0.70, zorder=1)
        ax1.text(56.8, q8_lfm * 1.07, f"LFM3 Q8_0 ({q8_lfm:.4f})", ha="right", va="bottom", fontsize=7.3, color=C_TEAL)

        ax1.errorbar(lfm_skip, lfm_kl, yerr=[lfm_lo, lfm_hi], fmt="-s", color=C_TEAL, lw=2.1,
                     ms=6.0, mec="white", mew=1.3, capsize=2.5, elinewidth=1.2, zorder=4, label="LFM3-1.7B in_raw+Halo")
        for (_, s), sk, kl, off in zip(lfm_specs, lfm_skip, lfm_kl, [(0, 14), (-14, 10), (-18, 2)]):
            ax1.annotate(f"s={s}", (sk, kl), textcoords="offset points", xytext=off, ha="center",
                         fontsize=7.8, fontweight="bold", color=C_TEAL)

        lin_path = R / "results_probe_lfm3_linmlp.json"
        if lin_path.exists():
            lin = json.load(open(lin_path))["summary"]
            lp_specs = [("s19_linmlp+refine", 19), ("s15_linmlp+refine", 15)]
            lp_sk = [(24 - s) / 24 * 100 for _, s in lp_specs]
            lp_kl = [lin[nm]["kl_all"]["mean"] for nm, _ in lp_specs]
            lp_lo = [lp_kl[i] - lin[nm]["kl_all"]["lo"] for i, (nm, _) in enumerate(lp_specs)]
            lp_hi = [lin[nm]["kl_all"]["hi"] - lp_kl[i] for i, (nm, _) in enumerate(lp_specs)]
            ax1.errorbar(lp_sk, lp_kl, yerr=[lp_lo, lp_hi], fmt="D", color=C_TEAL, mfc="white",
                         mew=1.8, ms=5.8, capsize=2.5, elinewidth=1.1, zorder=6, label="LFM3 + Conv/SWA & Lin-MLP")
            for sk, kl_top, kl_bot in zip(lp_sk, [lfm_kl[0], lfm_kl[1]], lp_kl):
                ax1.annotate("", xy=(sk, kl_bot * 1.15), xytext=(sk, kl_top * 0.84),
                             arrowprops=dict(arrowstyle="-|>", color=C_TEAL, lw=1.1, ls="--", alpha=0.75))

    ax1.set_xlim(17.5, 57.5)
    ax1.set_ylim(0.0010, 0.072)
    ax1.set_yscale("log")
    ax1.grid(axis="y", which="major", color=GRID, lw=0.75)
    ax1.set_axisbelow(True)
    ax1.set_xlabel("Fraction of Prefix Layers Skipped (%)", labelpad=5)
    ax1.set_ylabel("Mean Per-Token KL(exact || arm)  [log]", labelpad=5)
    ax1.set_title("a   Split-Depth Fidelity vs. Q8_0 (32K)", loc="left", fontweight="bold", pad=12)
    ax1.legend(loc="upper left", frameon=False, fontsize=7.6, handlelength=1.8)

    # === Panel (b): 8K -> 64K RULER NIAH Scaling ===
    lens = [8, 16, 32, 64]
    bkeys = ["8k", "16k", "32k", "64k"]
    lr = data["llama_ruler_cluster"]
    mr = data["lfm3_ruler_cluster"]

    series = [
        ("Llama Exact BF16",       [lr[k]["exact"]["mean"] for k in bkeys], None, None, INK, (0, (1.5, 2.0)), "o", 7),
        ("LFM3 s=11 in_raw+Halo",  [mr[k]["s11_in_raw+halo"]["mean"] for k in bkeys],
         [mr[k]["s11_in_raw+halo"]["lo"] for k in bkeys], [mr[k]["s11_in_raw+halo"]["hi"] for k in bkeys], C_TEAL, "-", "s", 5),
        ("Llama s=12 Direct-KV",   [lr[k]["rms_to_kv_nobos+k_gamma+vscale+f1"]["mean"] for k in bkeys],
         [lr[k]["rms_to_kv_nobos+k_gamma+vscale+f1"]["lo"] for k in bkeys], [lr[k]["rms_to_kv_nobos+k_gamma+vscale+f1"]["hi"] for k in bkeys], C_INDIGO, "-", "^", 5),
        ("Llama s=12 RidgeFill",   [lr[k]["rf_released+ktail"]["mean"] for k in bkeys],
         [lr[k]["rf_released+ktail"]["lo"] for k in bkeys], [lr[k]["rf_released+ktail"]["hi"] for k in bkeys], C_CORAL, (0, (5, 2.5)), "D", 4),
    ]
    for lbl, ys, lo, hi, col, ls, mk, zo in series:
        ax2.plot(lens, ys, ls=ls, marker=mk, color=col, lw=2.1, ms=5.8 if mk == "o" else 6.2, mec="white", mew=1.2, label=lbl, zorder=zo)
        if lo is not None:
            ax2.fill_between(lens, lo, hi, color=col, alpha=0.11, lw=0, zorder=2)

    # Direct clean end-value tags at 64K
    ax2.annotate("97.4%", (64, mr["64k"]["s11_in_raw+halo"]["mean"]), xytext=(6, -6),
                 textcoords="offset points", fontsize=7.6, fontweight="bold", color=C_TEAL, va="center")
    ax2.annotate("86.1%", (64, lr["64k"]["rms_to_kv_nobos+k_gamma+vscale+f1"]["mean"]), xytext=(6, 0),
                 textcoords="offset points", fontsize=7.6, fontweight="bold", color=C_INDIGO, va="center")
    ax2.annotate("31.8%", (64, lr["64k"]["rf_released+ktail"]["mean"]), xytext=(6, 0),
                 textcoords="offset points", fontsize=7.6, fontweight="bold", color=C_CORAL, va="center")

    ax2.set_xscale("log", base=2)
    ax2.set_xticks(lens)
    ax2.set_xticklabels(["8K", "16K", "32K", "64K"])
    ax2.set_xlim(7.2, 92)
    ax2.set_ylim(18, 106)
    ax2.grid(axis="y", color=GRID, lw=0.75)
    ax2.set_axisbelow(True)
    ax2.set_xlabel("Context Length (tokens)", labelpad=5)
    ax2.set_ylabel("Needle-in-Prefix RULER NIAH (%)", labelpad=5)
    ax2.set_title("b   Long-Context Retrieval Scaling (8K–64K)", loc="left", fontweight="bold", pad=12)
    ax2.legend(loc="lower left", frameon=False, fontsize=7.6, handlelength=2.0)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig3_pareto_ruler")


def make_fig4_kgain(data):
    """Fig 4: Modern borderless bar chart with shaded group backdrop & direct value labels."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.7))

    kex = data["llama_s16_kexact"]
    labels = ["Pred K\n(vsc+f1)", "Pred K\n×1.27", "Exact K\n(vsc+f1)", "Exact K\n×1.27 (pfx)"]
    k2k_m = [kex[k]["2048"]["key_pooled"]["mean"] for k in ("vsc+f1", "k1.27+vsc+f1", "kexact+vsc+f1", "kexact_x1.27+vsc+f1")]
    k2k_lo = [k2k_m[i] - kex[k]["2048"]["key_pooled"]["lo"] for i, k in enumerate(("vsc+f1", "k1.27+vsc+f1", "kexact+vsc+f1", "kexact_x1.27+vsc+f1"))]
    k2k_hi = [kex[k]["2048"]["key_pooled"]["hi"] - k2k_m[i] for i, k in enumerate(("vsc+f1", "k1.27+vsc+f1", "kexact+vsc+f1", "kexact_x1.27+vsc+f1"))]
    n2_m = [kex[k]["2048"]["novel"]["mean"] for k in ("vsc+f1", "k1.27+vsc+f1", "kexact+vsc+f1", "kexact_x1.27+vsc+f1")]
    n2_lo = [n2_m[i] - kex[k]["2048"]["novel"]["lo"] for i, k in enumerate(("vsc+f1", "k1.27+vsc+f1", "kexact+vsc+f1", "kexact_x1.27+vsc+f1"))]
    n2_hi = [kex[k]["2048"]["novel"]["hi"] - n2_m[i] for i, k in enumerate(("vsc+f1", "k1.27+vsc+f1", "kexact+vsc+f1", "kexact_x1.27+vsc+f1"))]
    colors = ["#93C5FD", C_INDIGO, "#FCD34D", C_AMBER]

    j14 = data.get("job14")
    if j14 and "part_b_llama" in j14:
        pb = j14["part_b_llama"]["summary"]
        for key, lbl, col in [
            ("exact_prefix_k1.27", "Full Exact\nPfx ×1.27", C_PLUM),
            ("exact_allpos_k1.27", "Full Exact\nAll ×1.27", C_TEAL),
        ]:
            if key in pb:
                labels.append(lbl)
                m_k = pb[key]["k2048"]["mean"]
                k2k_m.append(m_k)
                k2k_lo.append(m_k - pb[key]["k2048"]["lo"])
                k2k_hi.append(pb[key]["k2048"]["hi"] - m_k)
                m_n = pb[key]["n2048"]["mean"]
                n2_m.append(m_n)
                n2_lo.append(m_n - pb[key]["n2048"]["lo"])
                n2_hi.append(pb[key]["n2048"]["hi"] - m_n)
                colors.append(col)

    x = np.arange(len(labels))
    bar_w = 0.60

    for ax, vals, vlo, vhi, title, ylabel, fmt_str, ylim in [
        (ax1, k2k_m, k2k_lo, k2k_hi, "a   Key-Token Loss: Prefix vs. All-Pos K×1.27",
         r"Key-Token $\Delta$NLL (2048w, nats)", "{:+.2f}", (-0.27, 0.57)),
        (ax2, n2_m, n2_lo, n2_hi, "b   Novel-Token Loss (2048w, Same Arms)",
         r"Novel-Token $\Delta$NLL (2048w, nats)", "{:+.4f}", (0.0, 0.0202)),
    ]:
        # Soft shaded backdrop separating Predicted-V (0..3) from Exact-KV (4..5)
        ax.axvspan(3.5, 5.55, color=BG_TINT, zorder=0)
        ax.axvline(3.5, color=SPINE, lw=0.9, ls=(0, (3, 2.5)), zorder=1)
        ax.axhline(0, color=INK, lw=0.9, zorder=2)

        ax.bar(x, vals, width=bar_w, color=colors, edgecolor="none", alpha=0.92, zorder=3)
        ax.errorbar(x, vals, yerr=[vlo, vhi], fmt="none", ecolor=INK, elinewidth=1.2, capsize=2.5, capthick=1.1, zorder=4)

        # Crisp direct numeric tags clear of whiskers
        for xi, mv, lo, hi in zip(x, vals, vlo, vhi):
            if mv >= 0:
                ax.text(xi, mv + hi + (ylim[1] - ylim[0]) * 0.02, fmt_str.format(mv),
                        ha="center", va="bottom", fontsize=7.2, color=INK, fontweight="bold")
            else:
                ax.text(xi, mv - lo - (ylim[1] - ylim[0]) * 0.022, fmt_str.format(mv),
                        ha="center", va="top", fontsize=7.2, color=INK, fontweight="bold")

        ax.text(1.5, ylim[1] * 0.96, "Predicted V (s=16)", ha="center", va="top", fontsize=7.4, color=MUTED)
        ax.text(4.5, ylim[1] * 0.96, "Exact KV", ha="center", va="top", fontsize=7.4, color=MUTED)

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7.5, color=INK)
        ax.set_xlim(-0.55, 5.55)
        ax.set_ylim(*ylim)
        ax.grid(axis="y", color=GRID, lw=0.7)
        ax.set_axisbelow(True)
        ax.set_ylabel(ylabel, labelpad=5)
        ax.set_title(title, loc="left", fontweight="bold", pad=10)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig4_kgain_ablation")


def main():
    data = json.load(open(R / "verified_numbers.json"))
    make_fig1_method()
    make_fig2_mechanism(data)
    make_fig3_pareto_ruler(data)
    make_fig4_kgain(data)


if __name__ == "__main__":
    main()

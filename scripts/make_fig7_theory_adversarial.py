"""Figure 7: Non-circular Prop. 3 per-token correlation & Decoupled Fresh-Seed Adversarial Fixes.

100% data-driven from verified NVIDIA L4 CUDA BF16 results:
  - colab_review_l4_results.json
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = Path(__file__).resolve().parent.parent
FIG_DIR = R / "paper" / "figs"
FIG_DIR.mkdir(parents=True, exist_ok=True)

INK      = "#1E293B"
MUTED    = "#64748B"
SPINE    = "#CBD5E1"
GRID     = "#E2E8F0"
C_INDIGO = "#2C5AA0"
C_TEAL   = "#0F766E"
C_CORAL  = "#D95F43"
C_AMBER  = "#D97706"
C_PLUM   = "#7C3AED"
C_SLATE  = "#475569"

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
    "font.size": 8.6,
    "axes.titlesize": 10.0,
    "axes.labelsize": 8.6,
    "xtick.labelsize": 7.9,
    "ytick.labelsize": 7.9,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "figure.dpi": 220,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})


def load_j(name):
    for base in (R / "data_release", R / "paper" / "data_release", R):
        p = base / name
        if p.exists():
            return json.loads(p.read_text())
    return None


def make_fig7():
    rev = load_j("colab_review_l4_results.json")
    assert rev is not None, "Missing colab_review_l4_results.json"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.35), gridspec_kw={"width_ratios": [1.0, 1.25]})

    # === Panel (a): Non-circular Prop. 3 per-token Spearman rho (n=49,140 tokens/model) ===
    p3_models = [
        ("Qwen3-8B\n(s=18, L27)",    rev["part3_qwen3"]["prop3_corr"]["s18_L27"]),
        ("Llama-3.1-8B\n(s=16, L24)", rev["part4_llama"]["prop3_corr"]["s16_L24"]),
        ("Qwen2.5-7B\n(s=14, L21)",   rev["part2_qwen25"]["prop3_corr"]["s14_L21"]),
    ]
    labels_a = [m[0] for m in p3_models]
    x = np.arange(len(labels_a))
    w = 0.155

    dom_specs = [
        ("Pooled (49K)",   lambda d: d["pooled"]["spearman_rho"],                   C_SLATE),
        ("Natural",        lambda d: d["per_domain"]["natural"]["spearman_rho"],     C_INDIGO),
        ("Multilingual",   lambda d: d["per_domain"]["multilingual"]["spearman_rho"], C_TEAL),
        ("JSON KV",        lambda d: d["per_domain"]["json_kv"]["spearman_rho"],     C_PLUM),
        ("Hex / B64",      lambda d: d["per_domain"]["hex_b64"]["spearman_rho"],     C_AMBER),
    ]
    offsets = np.linspace(-2 * w, 2 * w, len(dom_specs))
    for off, (lbl, fn, col) in zip(offsets, dom_specs):
        vals = [fn(m[1]) for m in p3_models]
        bars = ax1.bar(x + off, vals, w, color=col, alpha=0.90, label=lbl, zorder=3)
        for bar, v in zip(bars, vals):
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.014, f".{int(round(v*100)):02d}",
                     ha="center", va="bottom", fontsize=6.4, color=INK, fontweight="bold")

    ax1.yaxis.grid(True, color=GRID, lw=0.7, zorder=0)
    ax1.set_axisbelow(True)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_a, color=INK, fontsize=8.2)
    ax1.set_ylabel("Per-token Spearman $\\rho\\,(L_\\lambda(\\tilde{u}),\\ \\mathrm{rel.\\ key\\ MSE})$", fontsize=8.4)
    ax1.set_ylim(0, 0.70)
    ax1.set_title("a   Prop. 3: non-circular leverage-vs.-error correlation", loc="left", fontweight="bold", pad=16)
    ax1.text(0.0, 1.03, "Natural-calibrated maps tested on 49,140 tokens/model (12,285/domain); all $\\rho > 0$",
             transform=ax1.transAxes, fontsize=7.3, color=MUTED)
    ax1.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.50, -0.15),
               handlelength=1.0, columnspacing=0.9)

    # === Panel (b): Decoupled fresh-seed larger-N adversarial fixes with Wilson 95% CIs ===
    q3_adv = rev["part3_qwen3"]["adv_fresh_16k"]
    ll_adv = rev["part4_llama"]["adv_fresh_16k"]
    q25_adv = rev["part2_qwen25"]["adv_fresh_16k"]

    def get_metric(adv, arm, cat):
        if cat in ("json_kv", "hex_b64"):
            d = adv[arm]["ood"][cat]
            return d["acc"], d["wilson_95"]
        elif cat == "near_collision":
            d = adv[arm]["near_collision"]
            return d["acc"], d["wilson_95"]
        else:
            d = adv[arm]["state_overwrite"]
            return d["correct_new"], d["wilson_95"]

    tasks = [
        ("Qwen3\nNear-Coll. (25)",  q3_adv,  "s13", "s18", "near_collision"),
        ("Qwen3\nHex OOD (15)",     q3_adv,  "s13", "s18", "hex_b64"),
        ("Qwen3\nJSON OOD (15)",    q3_adv,  "s13", "s18", "json_kv"),
        ("Llama\nHex OOD (15)",     ll_adv,  "s12", "s16", "hex_b64"),
        ("Llama\nJSON OOD (15)",    ll_adv,  "s12", "s16", "json_kv"),
        ("Qwen2.5\nNear-Coll. (25)", q25_adv, "s10", "s14", "near_collision"),
        ("Qwen2.5\nHex OOD (15)",   q25_adv, "s10", "s14", "hex_b64"),
    ]

    arm_specs = [
        ("Shallow nat",      lambda s_lo, s_hi: f"{s_lo}_nat",  C_CORAL),
        ("Shallow +str",     lambda s_lo, s_hi: f"{s_lo}_+str", C_AMBER),
        ("50% depth nat",    lambda s_lo, s_hi: f"{s_hi}_nat",  C_INDIGO),
        ("50% depth +str",   lambda s_lo, s_hi: f"{s_hi}_+str", C_TEAL),
    ]

    y = np.arange(len(tasks))
    hb = 0.19
    y_offs = np.linspace(-1.5 * hb, 1.5 * hb, 4)

    for y_off, (lbl, arm_fn, col) in zip(y_offs, arm_specs):
        vals, err_lo, err_hi = [], [], []
        for _, adv, s_lo, s_hi, cat in tasks:
            v, (lo, hi) = get_metric(adv, arm_fn(s_lo, s_hi), cat)
            vals.append(v)
            err_lo.append(max(0.0, v - lo))
            err_hi.append(max(0.0, hi - v))
        ax2.barh(y + y_off, vals, hb, color=col, alpha=0.90, label=lbl, zorder=3)
        ax2.errorbar(vals, y + y_off, xerr=[err_lo, err_hi], fmt="none",
                     ecolor=INK, elinewidth=0.75, capsize=1.5, alpha=0.65, zorder=4)

    ax2.xaxis.grid(True, color=GRID, lw=0.7, zorder=0)
    ax2.set_axisbelow(True)
    ax2.set_yticks(y)
    ax2.set_yticklabels([t[0] for t in tasks], color=INK, fontsize=7.6)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 108)
    ax2.set_xlabel("Fresh-seed 16K exact-match accuracy (%, Wilson 95% CI)", fontsize=8.4)
    ax2.set_title("b   Decoupled +str vs. 50%-depth fixes (fixed default $\\lambda$)", loc="left", fontweight="bold", pad=16)
    ax2.text(0.0, 1.03, "+str adds zero inference cost; 50% depth trades ~0.25-0.30x 32K TTFT for routing margin",
             transform=ax2.transAxes, fontsize=7.2, color=MUTED)
    ax2.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.48, -0.14),
               handlelength=1.1, columnspacing=0.9)

    plt.tight_layout(w_pad=2.0)
    out_dir = Path(__file__).resolve().parent / "figs"
    if not out_dir.exists():
        out_dir = Path(__file__).resolve().parent.parent / "paper" / "figs"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig7_theory_adversarial.pdf", facecolor="white")
    fig.savefig(out_dir / "fig7_theory_adversarial.png", dpi=240, facecolor="white")
    plt.close(fig)
    print(f"[fig] saved {out_dir / 'fig7_theory_adversarial.pdf'} & .png")


if __name__ == "__main__":
    make_fig7()

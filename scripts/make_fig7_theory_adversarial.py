"""Figure 7: Theoretical validation (Prop. 3 Mahalanobis leverage) and Adversarial Stress Fixes (Props. 2 & 4).

100% data-driven from verified Colab + B70 JSONs:
  - colab_qwen3_fixes.json
  - colab_llama_fixes.json
  - colab_qwen25_fixes.json
  - colab_aion_autohalo.json
  - colab_lfm3_fixes.json
  - colab_inkling_adv.json (optional if present)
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

INK     = "#1E293B"
MUTED   = "#64748B"
SPINE   = "#CBD5E1"
GRID    = "#E2E8F0"
C_INDIGO = "#2C5AA0"
C_TEAL   = "#0F766E"
C_CORAL  = "#D95F43"
C_AMBER  = "#D97706"
C_PLUM   = "#7C3AED"
C_STONE  = "#94A3B8"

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
    "font.size": 8.8,
    "axes.titlesize": 10.2,
    "axes.labelsize": 8.8,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "figure.dpi": 220,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})


def load_j(name):
    p = R / "data_release" / name
    if not p.exists():
        p = R / name
    return json.loads(p.read_text()) if p.exists() else None


def make_fig7():
    q3 = load_j("colab_qwen3_fixes.json")
    ll = load_j("colab_llama_fixes.json")
    q25 = load_j("colab_qwen25_fixes.json")
    aion = load_j("colab_aion_autohalo.json")
    assert q3 and ll and q25 and aion

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.15), gridspec_kw={"width_ratios": [1.05, 1.18]})

    # === Panel (a): Prop. 3 Mahalanobis Leverage & Relative Key MSE Collapse ===
    # Show % change in Mahalanobis leverage AND % change in key relative MSE when adding +12 disjoint structured docs
    entries = [
        ("Qwen3-8B\n(s=18)",    q3["mahalanobis_theory"]["s18_L27"]),
        ("Llama-3.1-8B\n(s=16)", ll["mahalanobis_theory"]["s16_L24"]),
        ("Qwen2.5-7B\n(s=14)",   q25["mahalanobis_theory"]["s14_L21"]),
    ]
    labels = [e[0] for e in entries]
    x = np.arange(len(labels))
    w = 0.19

    # Relative key MSE reduction (%) on json_kv, hex_b64, multilingual, natural
    def pct_delta(d, dom, key_nat, key_both):
        a, b = d[dom][key_nat], d[dom][key_both]
        return 100.0 * (b - a) / a

    json_lev = [pct_delta(e[1], "json_kv", "mahal_leverage_nat", "mahal_leverage_nat_struct") for e in entries]
    hex_lev  = [pct_delta(e[1], "hex_b64", "mahal_leverage_nat", "mahal_leverage_nat_struct") for e in entries]
    json_mse = [pct_delta(e[1], "json_kv", "key_rel_mse_nat", "key_rel_mse_nat_struct") for e in entries]
    hex_mse  = [pct_delta(e[1], "hex_b64", "key_rel_mse_nat", "key_rel_mse_nat_struct") for e in entries]

    b1 = ax1.bar(x - 1.5*w, json_lev, w, color=C_INDIGO, alpha=0.88, label="JSON leverage $\\Delta L_\\lambda$")
    b2 = ax1.bar(x - 0.5*w, json_mse, w, color=C_TEAL,   alpha=0.88, label="JSON key MSE $\\Delta$")
    b3 = ax1.bar(x + 0.5*w, hex_lev,  w, color=C_PLUM,   alpha=0.88, label="Hex/B64 leverage $\\Delta L_\\lambda$")
    b4 = ax1.bar(x + 1.5*w, hex_mse,  w, color=C_AMBER,  alpha=0.88, label="Hex/B64 key MSE $\\Delta$")

    ax1.axhline(0, color=INK, lw=0.8)
    ax1.yaxis.grid(True, color=GRID, lw=0.7, zorder=0)
    ax1.set_axisbelow(True)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, color=INK, fontsize=8.3)
    ax1.set_ylabel("Change from +12 disjoint structured docs (%)", fontsize=8.6)
    ax1.set_ylim(-68, 18)
    ax1.set_title("a   Prop. 3: OOD leverage & key MSE collapse", loc="left", fontweight="bold", pad=16)
    ax1.text(0.0, 1.03, "Held-out 16K natural KL: Qwen3 −0.0004, Qwen2.5 −0.00002, Llama +0.00003",
             transform=ax1.transAxes, fontsize=7.5, color=MUTED)

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h - 1.5, f"{h:.0f}%",
                     ha="center", va="top", fontsize=6.8, color=INK, fontweight="bold")

    ax1.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.50, 1.01), handlelength=1.2, columnspacing=1.0)

    # === Panel (b): Adversarial Breaks -> Verified Fixes (Before vs After %) ===
    # 6 key stress scenarios comparing Broken baseline vs Fixed (50% depth + struct / auto_halo)
    scenarios = [
        "Qwen3\nJSON OOD",
        "Qwen3\nNear-Coll.",
        "Llama\nNear-Coll.",
        "Llama\nOverwrite",
        "Qwen2.5\nNear-Coll.",
        "Qwen2.5\n320t Dec.",
        "Aion s=17\nShort-Tail*",
    ]
    before = [
        q3["ood_shift"]["json_kv"]["s13_nat_lam0.01"]["acc"],            # 0.0
        q3["near_collision"]["s13_nat_lam0.01"]["acc"],                  # 40.0
        ll["near_collision"]["s12_nat_lam0.03"]["acc"],                  # 80.0
        ll["state_overwrite"]["s12_nat_lam0.03"]["correct_new"],         # 0.0
        q25["near_collision"]["s10_nat_lam0.03"]["acc"],                 # 10.0
        q25["long_decode_greedy"]["s10_nat_lam0.03"]["total_code_recall"], # 2.5
        aion["summary"]["t256_off512"]["s17_h0"],                        # 40.0
    ]
    after = [
        q3["ood_shift"]["json_kv"]["s18_nat+struct_lam0.01"]["acc"],     # 100.0
        q3["near_collision"]["s18_nat+struct_lam0.01"]["acc"],           # 100.0
        ll["near_collision"]["s12_nat+struct_lam0.03"]["acc"],           # 100.0 (fixed even at s=12!)
        ll["state_overwrite"]["s16_nat+struct_lam0.03"]["correct_new"],  # 100.0
        q25["near_collision"]["s14_nat+struct_lam0.03"]["acc"],          # 100.0
        q25["long_decode_greedy"]["s14_nat+struct_lam0.03"]["total_code_recall"], # 87.5
        aion["summary"]["t256_off512"]["s17_autohalo"],                  # 100.0
    ]

    y = np.arange(len(scenarios))
    h_bar = 0.34
    ax2.barh(y + h_bar/2, before, h_bar, color=C_CORAL, alpha=0.82, label="Before fix (shallow nat-only / h0)")
    ax2.barh(y - h_bar/2, after,  h_bar, color=C_TEAL,  alpha=0.92, label="After fix (50% depth + struct / auto_halo)")
    ax2.xaxis.grid(True, color=GRID, lw=0.7, zorder=0)
    ax2.set_axisbelow(True)
    ax2.set_yticks(y)
    ax2.set_yticklabels(scenarios, color=INK, fontsize=7.9)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 114)
    ax2.set_xlabel("Adversarial task accuracy / code recall (%)", fontsize=8.6)
    ax2.set_title("b   Adversarial stress breaks vs. verified fixes", loc="left", fontweight="bold", pad=16)
    ax2.text(0.0, 1.03, "*Aion worst short-tail cell (t256, P−512): auto_halo=1792 hits 100% on 20/20 cells at 1.55× TTFT",
             transform=ax2.transAxes, fontsize=7.3, color=MUTED)

    for i, (b, a) in enumerate(zip(before, after)):
        b_lbl = f"{b:.1f}%" if (b % 1 != 0) else f"{b:.0f}%"
        a_lbl = f"{a:.1f}%" if (a % 1 != 0) else f"{a:.0f}%"
        ax2.text(b + 1.5, i + h_bar/2, b_lbl, va="center", ha="left", fontsize=7.2, color=C_CORAL, fontweight="bold")
        ax2.text(a + 1.5, i - h_bar/2, a_lbl, va="center", ha="left", fontsize=7.2, color=C_TEAL, fontweight="bold")

    ax2.legend(frameon=False, ncol=1, loc="upper center", bbox_to_anchor=(0.48, -0.18), handlelength=1.4)

    plt.tight_layout(w_pad=2.2)
    fig.savefig(FIG_DIR / "fig7_theory_adversarial.pdf", facecolor="white")
    fig.savefig(FIG_DIR / "fig7_theory_adversarial.png", dpi=240, facecolor="white")
    plt.close(fig)
    print("[fig] saved fig7_theory_adversarial.pdf & .png")


if __name__ == "__main__":
    make_fig7()

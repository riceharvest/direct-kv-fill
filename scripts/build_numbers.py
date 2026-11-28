"""Compile every single paper number & 95% bootstrap CI directly from raw result JSONs.

Writes data_release/verified_numbers.json and prints a clean human-readable audit
so zero paper numbers are ever transcribed by hand.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent.parent
OUT = R / "data_release" / "verified_numbers.json"


def load(name):
    p = R / "data_release" / name
    if not p.exists():
        p = R / name
    return json.load(open(p)) if p.exists() else None


def boot_doc_diff(per_doc_a, arm_a, per_doc_b, arm_b, metric="delta_novel", win="512", n_boot=10000, seed=20261125):
    """Paired document-level bootstrap CI (stratified by domain when domain exists)."""
    assert len(per_doc_a) == len(per_doc_b)
    diffs = []
    domains = defaultdict(list)
    for i, (ra, rb) in enumerate(zip(per_doc_a, per_doc_b)):
        assert ra.get("doc_id") == rb.get("doc_id"), f"Doc mismatch at {i}"
        va = ra["arms"][arm_a][win][metric]
        vb = rb["arms"][arm_b][win][metric]
        d = va - vb
        diffs.append(d)
        domains[ra.get("domain", "all")].append(d)
    pt = float(np.mean(diffs))
    rng = np.random.default_rng(seed)
    dom_arrs = [np.asarray(v, dtype=float) for v in domains.values()]
    n_tot = len(diffs)
    boots = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        s = 0.0
        for arr in dom_arrs:
            idx = rng.integers(0, len(arr), size=len(arr))
            s += arr[idx].sum()
        boots[b] = s / n_tot
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return dict(mean=round(pt, 4), lo=round(float(lo), 4), hi=round(float(hi), 4), n=n_tot)


def boot_pooled_key_diff(per_doc_a, arm_a, per_doc_b, arm_b, win="2048", n_boot=10000, seed=20261125):
    """Pooled token-weighted bootstrap over documents (resample docs with replacement)."""
    assert len(per_doc_a) == len(per_doc_b)
    nums, dens = [], []
    domains = defaultdict(list)
    for i, (ra, rb) in enumerate(zip(per_doc_a, per_doc_b)):
        assert ra.get("doc_id") == rb.get("doc_id")
        ka = ra["arms"][arm_a][win]
        kb = rb["arms"][arm_b][win]
        nk = int(ka.get("n_key", 0))
        if nk == 0:
            val_num = 0.0
        else:
            val_num = (ka["delta_key"] - kb["delta_key"]) * nk
        nums.append(val_num)
        dens.append(nk)
        domains[ra.get("domain", "all")].append((val_num, nk))
    tot_k = sum(dens)
    pt = float(sum(nums) / tot_k) if tot_k > 0 else float("nan")
    rng = np.random.default_rng(seed)
    dom_arrs = [np.asarray(v, dtype=float) for v in domains.values()]
    boots = []
    for _ in range(n_boot):
        sn = 0.0
        sd = 0.0
        for arr in dom_arrs:
            idx = rng.integers(0, len(arr), size=len(arr))
            sn += arr[idx, 0].sum()
            sd += arr[idx, 1].sum()
        if sd > 0:
            boots.append(sn / sd)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return dict(mean=round(pt, 3), lo=round(float(lo), 3), hi=round(float(hi), 3), n_tok=int(tot_k))


def cluster_ruler_ci(records, arm_a, arm_b=None, n_boot=10000, seed=20261125):
    """Cluster bootstrap by (task, base_prompt_idx) to account for shared haystack/needle seeds."""
    clusters = defaultdict(list)
    for r in records:
        rid = r["id"]
        # Match Opus analyze_ruler_cpu.py cluster key: (task, trailing index)
        key = (r["task"], rid.rsplit("_", 1)[-1])
        va = r["arms"][arm_a]["score"]
        val = va if arm_b is None else (va - r["arms"][arm_b]["score"])
        clusters[key].append(val)
    c_vals = list(clusters.values())
    pt = float(np.mean([x for cl in c_vals for x in cl]) * 100.0)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=float)
    n_c = len(c_vals)
    for b in range(n_boot):
        idx = rng.integers(0, n_c, size=n_c)
        s, cnt = 0.0, 0
        for ii in idx:
            cl = c_vals[ii]
            s += sum(cl)
            cnt += len(cl)
        boots[b] = (s / cnt) * 100.0
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return dict(mean=round(pt, 2), lo=round(float(lo), 2), hi=round(float(hi), 2), n=len(records), n_clusters=n_c)


def main():
    out = {}

    # 1. Llama-3.1-8B s=12 30x32K & 18x64K & RULER
    sa = load("results_stage_a_s12.json")
    sb64 = load("results_stage_b_64k.json")
    sbr = load("results_stage_b_ruler.json")
    s16 = load("results_s16.json")
    dp = load("results_depth_pareto_q8_32k.json")
    q8b = load("results_probe_q8_bar.json")
    kex = load("results_probe_s16_kexact.json")
    ora = load("results_probe_s16_oracle_rows.json")
    q3 = load("results_stage_c_qwen3.json")
    q3k = load("results_probe_qwen3_knorm.json")
    q25 = load("results_stage_c_qwen25.json")
    l7 = load("results_gate_lfm3_s7.json")
    l11 = load("results_gate_lfm3_s11.json")
    lf = load("results_lfm3_full.json")
    fs = load("results_screen_features_v2.json")
    br = load("results_bridge.json")
    j14 = load("results_probe_job14_final.json")
    j14b = load("results_probe_job14_partb.json")
    j14c = load("results_probe_job14_partc.json")
    l15 = load("results_lfm3_s15.json")

    out["llama_s12_32k"] = {
        arm: dict(
            n512=sa["summary_all30"][arm]["512"]["novel"],
            k2k=sa["summary_all30"][arm]["2048"]["key_pooled"],
        )
        for arm in ["drop_prefix", "rf_released", "rf_refit", "rf_refit+ktail", "raw_to_kv+f1", "rms_to_kv_nobos+f1", "rms_to_kv_nobos+vscale+f1"]
        if arm in sa["summary_all30"]
    }
    out["llama_s12_64k"] = {
        arm: dict(
            n512=sb64["summary"][arm]["512"]["novel"],
            k2k=sb64["summary"][arm]["2048"]["key_pooled"],
        )
        for arm in sb64["summary"]
    }
    out["llama_s16_32k"] = {
        arm: dict(
            n512=s16["summary"][arm]["512"]["novel"],
            k2k=s16["summary"][arm]["2048"]["key_pooled"],
        )
        for arm in s16["summary"]
    }
    out["llama_s16_contrasts"] = {
        "nb+f1_vs_rf+ktail": dict(
            n512=boot_doc_diff(s16["per_doc"], "rms_to_kv_nobos+f1", s16["per_doc"], "rf_released_s16+ktail"),
            k2k=boot_pooled_key_diff(s16["per_doc"], "rms_to_kv_nobos+f1", s16["per_doc"], "rf_released_s16+ktail"),
        ),
        "kgam+vsc_vs_rf+ktail": dict(
            n512=boot_doc_diff(s16["per_doc"], "rms_to_kv_nobos+k_gamma+vscale+f1", s16["per_doc"], "rf_released_s16+ktail"),
            k2k=boot_pooled_key_diff(s16["per_doc"], "rms_to_kv_nobos+k_gamma+vscale+f1", s16["per_doc"], "rf_released_s16+ktail"),
        ),
        "k127+vsc_vs_rf+ktail": dict(
            n512=boot_doc_diff(s16["per_doc"], "rms_to_kv_nobos+k1.27+vscale+f1", s16["per_doc"], "rf_released_s16+ktail"),
            k2k=boot_pooled_key_diff(s16["per_doc"], "rms_to_kv_nobos+k1.27+vscale+f1", s16["per_doc"], "rf_released_s16+ktail"),
        ),
    }

    # Llama Depth Pareto + Q8_0
    out["llama_depth_pareto_q8"] = dp["summary"]
    out["llama_q8_64k"] = q8b["summary_64k"]
    out["llama_oracle_rows"] = ora["summary"]
    out["llama_s16_kexact"] = kex["part1_s16"]["summary"]
    out["llama_s16_kexact_contrasts"] = kex["part1_s16"]["contrasts"]

    # Llama RULER (213/213) cluster-bootstrapped
    recs = sbr["records"]
    ruler_arms = ["exact", "drop_prefix", "rf_released", "rf_released+ktail", "raw_to_kv+f1",
                  "rms_to_kv_nobos+f1", "rms_to_kv_nobos+vscale+f1",
                  "rms_to_kv_nobos+k_gamma+vscale+f1", "rms_to_kv_nobos+k1.27+vscale+f1"]
    out["llama_ruler_cluster"] = {}
    for bucket, sub in [("8k", [r for r in recs if r["length"] == 8192]),
                        ("16k", [r for r in recs if r["length"] == 16384]),
                        ("32k", [r for r in recs if r["length"] == 32768]),
                        ("64k", [r for r in recs if r["length"] == 65536]),
                        ("8k_64k", recs)]:
        out["llama_ruler_cluster"][bucket] = {a: cluster_ruler_ci(sub, a) for a in ruler_arms if a in sub[0]["arms"]}
    out["llama_ruler_cluster"]["contrasts_8k_64k"] = {
        "kgam+vsc_minus_rf+ktail": cluster_ruler_ci(recs, "rms_to_kv_nobos+k_gamma+vscale+f1", "rf_released+ktail"),
        "raw+f1_minus_rf+ktail": cluster_ruler_ci(recs, "raw_to_kv+f1", "rf_released+ktail"),
        "kgam+vsc_minus_k127+vsc": cluster_ruler_ci(recs, "rms_to_kv_nobos+k_gamma+vscale+f1", "rms_to_kv_nobos+k1.27+vscale+f1"),
        "kgam+vsc_minus_rf+ktail_64k": cluster_ruler_ci([r for r in recs if r["length"] == 65536], "rms_to_kv_nobos+k_gamma+vscale+f1", "rf_released+ktail"),
    }

    # Qwen3-8B s=13 + Job 12 prekn+vscale + cross-file contrasts
    out["qwen3_s13"] = {
        arm: dict(
            n512=q3["summary"][arm]["512"]["novel"],
            k2k=q3["summary"][arm]["2048"]["key_pooled"],
        )
        for arm in ["drop_prefix", "rf_released", "rf_refit", "rf_refit+ktail", "raw_to_kv+f1",
                    "rms_to_kv_nobos+f1", "rms_to_kv_nobos+vscale+f1", "rms_to_kv_nobos+k1.27+vscale+f1",
                    "rms_prekn_nobos+f1"]
        if arm in q3["summary"]
    }
    out["qwen3_knorm_probe"] = {
        arm: dict(n512=q3k["summary"][arm]["512"]["novel"], k2k=q3k["summary"][arm]["2048"]["key_pooled"])
        for arm in q3k["summary"]
    }
    out["qwen3_cross_contrasts"] = {
        "prekn_vs_rf_refit": dict(
            n512=boot_doc_diff(q3["per_doc"], "rms_prekn_nobos+f1", q3["per_doc"], "rf_refit"),
            k2k=boot_pooled_key_diff(q3["per_doc"], "rms_prekn_nobos+f1", q3["per_doc"], "rf_refit"),
        ),
        "prekn_vs_postkn": dict(
            n512=boot_doc_diff(q3["per_doc"], "rms_prekn_nobos+f1", q3["per_doc"], "rms_to_kv_nobos+f1"),
            k2k=boot_pooled_key_diff(q3["per_doc"], "rms_prekn_nobos+f1", q3["per_doc"], "rms_to_kv_nobos+f1"),
        ),
        "prekn+vsc_vs_prekn": dict(
            n512=boot_doc_diff(q3k["per_doc"], "rms_prekn+vscale+f1", q3k["per_doc"], "rms_prekn_nobos+f1"),
            k2k=boot_pooled_key_diff(q3k["per_doc"], "rms_prekn+vscale+f1", q3k["per_doc"], "rms_prekn_nobos+f1"),
        ),
        "prekn+vsc_vs_rf_refit+ktail": dict(
            n512=boot_doc_diff(q3k["per_doc"], "rms_prekn+vscale+f1", q3["per_doc"], "rf_refit+ktail"),
            k2k=boot_pooled_key_diff(q3k["per_doc"], "rms_prekn+vscale+f1", q3["per_doc"], "rf_refit+ktail"),
        ),
    }
    out["qwen3_norm_hist"] = q3k["norm_hist"]

    # Qwen2.5-7B s=10
    out["qwen25_s10"] = {
        arm: dict(
            n512=q25["summary"][arm]["512"]["novel"],
            k2k=q25["summary"][arm]["2048"]["key_pooled"],
        )
        for arm in ["drop_prefix", "rf_refit", "rf_refit+ktail", "raw_to_kv", "raw_to_kv+f1",
                    "rms_to_kv", "rms_to_kv_nobos+f1", "rms_to_kv_nobos+vscale+f1",
                    "rms_to_kv_nobos+k1.27+vscale+f1", "rms_to_kv_nobos+k_gamma+vscale+f1",
                    "rms_nobos+f1+rf_knorm"]
        if arm in q25["summary"]
    }
    out["qwen25_contrasts"] = q25["contrasts"]

    # LFM3-1.7B s=7, s=11, and RULER
    out["lfm3_gate_s7"] = {
        arm: dict(n512=l7["summary"][arm]["512"]["novel"], k2k=l7["summary"][arm]["2048"]["key_pooled"])
        for arm in l7["summary"]
    }
    out["lfm3_gate_s11"] = {
        arm: dict(n512=l11["summary"][arm]["512"]["novel"], k2k=l11["summary"][arm]["2048"]["key_pooled"])
        for arm in l11["summary"]
    }
    out["lfm3_timings"] = lf["timings_eager"]
    out["lfm3_tail2048_s7"] = {
        arm: dict(n512=lf["tail2048"]["s7"]["summary"][arm]["512"]["novel"],
                  k2k=lf["tail2048"]["s7"]["summary"][arm]["2048"]["key_pooled"])
        for arm in lf["tail2048"]["s7"]["summary"]
    }
    out["lfm3_tail2048_s7_contrasts"] = lf["tail2048"]["s7"]["contrasts"]
    out["lfm3_64k_s11"] = {
        arm: dict(n512=lf["coherent64k"]["s11"]["summary"][arm]["512"]["novel"],
                  k2k=lf["coherent64k"]["s11"]["summary"][arm]["2048"]["key_pooled"])
        for arm in lf["coherent64k"]["s11"]["summary"]
    }
    lrecs = lf["ruler"]["records"]
    larms = list(lrecs[0]["arms"].keys())
    out["lfm3_ruler_cluster"] = {}
    for bucket, sub in [("8k", [r for r in lrecs if r["length"] == 8192]),
                        ("16k", [r for r in lrecs if r["length"] == 16384]),
                        ("32k", [r for r in lrecs if r["length"] == 32768]),
                        ("64k", [r for r in lrecs if r["length"] == 65536]),
                        ("8k_64k", lrecs)]:
        out["lfm3_ruler_cluster"][bucket] = {a: cluster_ruler_ci(sub, a) for a in larms}

    # Feature screen v2
    out["feature_screen_v2"] = fs

    # Bridge attention mass
    out["bridge"] = br

    # Optional Job 14 & Job 15 (populated once complete)
    if j14 is not None:
        out["job14"] = j14
    else:
        j14_merged = {}
        if j14b is not None:
            j14_merged["part_b_llama"] = j14b
        if j14c is not None:
            j14_merged["part_c_qwen3"] = j14c.get("part_c_qwen3", j14c)
        if j14_merged:
            out["job14"] = j14_merged
    if l15 is not None:
        out["lfm3_s15_s19"] = {
            "timings_eager": l15["timings_eager"],
            "summary_32k": l15["summary_32k"],
            "ruler_summary": l15["ruler_summary"],
        }

    # Additional 6-model & gap-fill results from data_release/
    dr = R / "data_release"
    def load_dr(name):
        p = dr / name
        return json.load(open(p)) if p.exists() else None

    lg15 = load_dr("results_gate_lfm3_s15.json")
    if lg15 is not None:
        out["lfm3_gate_s15"] = {
            arm: dict(n512=lg15["summary"][arm]["512"]["novel"], k2k=lg15["summary"][arm]["2048"]["key_pooled"])
            for arm in lg15["summary"]
        }
        out["lfm3_gate_s15_contrasts"] = lg15.get("contrasts", {})
    lfm_c = load_dr("lfm3_s15_contrasts.json")
    if lfm_c is not None:
        out["lfm3_s11_s15_contrasts"] = lfm_c
    linmlp = load_dr("results_probe_lfm3_linmlp.json")
    if linmlp is not None:
        out["lfm3_linmlp"] = linmlp.get("summary", {})
    lfm_lc = load_dr("results_lfm3_longctx_cpu.json")
    if lfm_lc is not None:
        out["lfm3_longctx_cpu"] = lfm_lc

    ink_ci = load_dr("full30_bootstrap_ci.json")
    if ink_ci is not None:
        out["inkling_full30_ci"] = ink_ci
    ink_q = load_dr("results_quant_transfer_and_64k.json")
    if ink_q is not None:
        out["inkling_quant_transfer"] = ink_q.get("quant_transfer", {})
    ink_r = load_dr("results_inkling_ruler_final.json")
    if ink_r is not None:
        out["inkling_ruler"] = ink_r.get("summary", {})
    ink_dev = load_dr("results_prod_c72_dev6.json")
    if ink_dev is not None:
        out["inkling_prod_c72_dev6"] = ink_dev.get("summary", {})

    aion_g = load_dr("results_aion_gaps.json")
    if aion_g is not None:
        out["aion_gaps_summary"] = aion_g.get("summary", {})
        out["aion_gaps_contrasts"] = aion_g.get("contrasts", {})
    aion_t = load_dr("results_aion_ttft_gaps.json")
    if aion_t is not None:
        out["aion_ttft_gaps"] = aion_t
    aion_r = load_dr("results_aion_ruler_final.json")
    if aion_r is not None:
        out["aion_ruler"] = aion_r.get("summary", {})

    # v2 strengthening experiments
    dense_ttft = load_dr("results_dense_ttft.json")
    if dense_ttft is not None:
        out["dense_ttft_32k"] = {
            k: dict(model=v["model"], doc_id=v["doc_id"], domain=v["domain"], arms=v["arms"])
            for k, v in dense_ttft["models"].items()
        }
    q25_bias = load_dr("results_qwen25_l27h1_ablation.json")
    if q25_bias is not None:
        out["qwen25_l27h1_ablation"] = dict(
            top5_bias_heads=q25_bias["top5_bias_heads"],
            summary=q25_bias["summary"],
            contrasts=q25_bias["contrasts"],
        )
    llama_refit64 = load_dr("results_llama_64k_ruler_refit.json")
    if llama_refit64 is not None:
        out["llama_64k_ruler_refit"] = dict(
            n_items=llama_refit64["n_items"],
            summary_64k=llama_refit64["summary_64k"],
            by_task_64k=llama_refit64["by_task_64k"],
            contrasts_64k=llama_refit64["contrasts_64k"],
        )
    non_niah = load_dr("results_non_niah_ruler.json")
    if non_niah is not None:
        out["non_niah_ruler"] = {
            m: dict(
                model=md["model"],
                arm_names=md["arm_names"],
                summary=md["summary"],
                contrasts=md["contrasts"],
            )
            for m, md in non_niah["models"].items()
        }
    pkg_chk = load_dr("results_public_pkg_qwen3_check.json")
    if pkg_chk is not None:
        out["public_pkg_qwen3_check"] = dict(
            split=pkg_chk["split"],
            fit=pkg_chk["fit"],
            short_prompt_parity=pkg_chk["short_prompt_parity"],
            eval_6x32k={k: v for k, v in pkg_chk["eval_6x32k"].items() if k != "per_doc"},
            ttft_32k=pkg_chk["ttft_32k"],
        )

    # v3 adversarial stress, Inkling 64K, Aion HF parity, and Colab theory+fix verifications
    aion_hf = load_dr("results_aion_hf_long_parity.json")
    if aion_hf is not None:
        out["aion_hf_long_parity"] = aion_hf
    ink_64k = load_dr("results_inkling_64k_and_adv.json")
    if ink_64k is not None:
        out["inkling_64k_chunked"] = dict(
            chunked_parity_8k=ink_64k["chunked_parity_8k"],
            nll_64k={k: v for k, v in ink_64k["nll_64k"].items() if k != "per_doc"},
            ruler_64k={k: v for k, v in ink_64k["ruler_64k"].items() if k != "records"},
        )
    adv_b70 = load_dr("results_adversarial_suite.json")
    if adv_b70 is not None:
        out["adversarial_b70_suite"] = {
            m: {k: ({sk: sv for sk, sv in v.items() if sk != "records"} if isinstance(v, dict) else v)
                for k, v in md.items()}
            for m, md in adv_b70.get("models", {}).items()
        }
    for key, fname in [
        ("colab_aion_autohalo", "colab_aion_autohalo.json"),
        ("colab_lfm3_fixes", "colab_lfm3_fixes.json"),
        ("colab_qwen3_fixes", "colab_qwen3_fixes.json"),
        ("colab_llama_fixes", "colab_llama_fixes.json"),
        ("colab_qwen25_fixes", "colab_qwen25_fixes.json"),
        ("colab_inkling_adv", "colab_inkling_adv.json"),
        ("colab_review_l4_results", "colab_review_l4_results.json"),
    ]:
        val = load_dr(fname)
        if val is not None:
            out[key] = val

    # Strictly disjoint 24-doc Inkling complement (excluding the 6-doc dev slice)
    if ink_ci is not None and "per_doc_30" in ink_ci:
        dev_ids = {r["doc_id"] for r in ink_ci["per_doc_30"] if r["doc_id"].endswith("_00")}
        held24 = [r for r in ink_ci["per_doc_30"] if r["doc_id"] not in dev_ids]
        if len(held24) == 24:
            drop_k = sum(r["arms"]["drop_prefix"]["k2k"] * r["arms"]["drop_prefix"]["n_key"] for r in held24) / sum(r["arms"]["drop_prefix"]["n_key"] for r in held24)
            n_key24 = sum(r["arms"]["drop_prefix"]["n_key"] for r in held24)
            out["inkling_held24_disjoint"] = {"n_docs": 24, "n_key_toks": int(n_key24), "arms": {}}
            for arm in ink_ci["per_doc_30"][0]["arms"]:
                kl_m = float(np.mean([r["arms"][arm]["kl_all"] for r in held24]))
                k2k_m = float(sum(r["arms"][arm]["k2k"] * r["arms"][arm]["n_key"] for r in held24) / n_key24)
                kr = 100.0 * (1.0 - k2k_m / drop_k) if drop_k > 0 else 0.0
                out["inkling_held24_disjoint"]["arms"][arm] = dict(kl_all=round(kl_m, 5), k2k=round(k2k_m, 4), key_rec_pct=round(kr, 2))

    out["sources"] = {
        "llama_s12_32k": "results_stage_a_s12.json",
        "llama_s12_64k": "results_stage_b_64k.json",
        "llama_s16_32k": "results_s16.json",
        "llama_s16_contrasts": "results_s16.json",
        "llama_depth_pareto_q8": "results_depth_pareto_q8_32k.json",
        "llama_q8_64k": "results_probe_q8_bar.json",
        "llama_oracle_rows": "results_probe_s16_oracle_rows.json",
        "llama_s16_kexact": "results_probe_s16_kexact.json",
        "llama_s16_kexact_contrasts": "results_probe_s16_kexact.json",
        "llama_ruler_cluster": "results_stage_b_ruler.json",
        "qwen3_s13": "results_stage_c_qwen3.json",
        "qwen3_knorm_probe": "results_probe_qwen3_knorm.json",
        "qwen3_cross_contrasts": "results_stage_c_qwen3.json + results_probe_qwen3_knorm.json",
        "qwen3_norm_hist": "results_probe_qwen3_knorm.json",
        "qwen25_s10": "results_stage_c_qwen25.json",
        "qwen25_contrasts": "results_stage_c_qwen25.json",
        "lfm3_gate_s7": "results_gate_lfm3_s7.json",
        "lfm3_gate_s11": "results_gate_lfm3_s11.json",
        "lfm3_gate_s15": "results_gate_lfm3_s15.json",
        "lfm3_gate_s15_contrasts": "results_gate_lfm3_s15.json",
        "lfm3_s11_s15_contrasts": "lfm3_s15_contrasts.json",
        "lfm3_timings": "results_lfm3_full.json",
        "lfm3_tail2048_s7": "results_lfm3_full.json",
        "lfm3_tail2048_s7_contrasts": "results_lfm3_full.json",
        "lfm3_64k_s11": "results_lfm3_full.json",
        "lfm3_ruler_cluster": "results_lfm3_full.json",
        "lfm3_s15_s19": "results_lfm3_s15.json",
        "lfm3_linmlp": "results_probe_lfm3_linmlp.json",
        "lfm3_longctx_cpu": "results_lfm3_longctx_cpu.json",
        "feature_screen_v2": "results_screen_features_v2.json",
        "bridge": "results_bridge.json",
        "job14": "results_probe_job14_partb.json + results_probe_job14_partc.json",
        "inkling_full30_ci": "full30_bootstrap_ci.json",
        "inkling_quant_transfer": "results_quant_transfer_and_64k.json",
        "inkling_ruler": "results_inkling_ruler_final.json",
        "inkling_prod_c72_dev6": "results_prod_c72_dev6.json",
        "aion_gaps_summary": "results_aion_gaps.json",
        "aion_gaps_contrasts": "results_aion_gaps.json",
        "aion_ttft_gaps": "results_aion_ttft_gaps.json",
        "aion_ruler": "results_aion_ruler_final.json",
        "aion_main_log": "logs/aion_eval_suite.log",
        "inkling_main_log": "logs/inkling_export_and_full30.log",
        "dense_ttft_32k": "results_dense_ttft.json",
        "qwen25_l27h1_ablation": "results_qwen25_l27h1_ablation.json",
        "llama_64k_ruler_refit": "results_llama_64k_ruler_refit.json",
        "non_niah_ruler": "results_non_niah_ruler.json",
        "public_pkg_qwen3_check": "results_public_pkg_qwen3_check.json",
        "aion_hf_long_parity": "results_aion_hf_long_parity.json",
        "inkling_64k_chunked": "results_inkling_64k_and_adv.json",
        "adversarial_b70_suite": "results_adversarial_suite.json",
        "colab_aion_autohalo": "colab_aion_autohalo.json",
        "colab_lfm3_fixes": "colab_lfm3_fixes.json",
        "colab_qwen3_fixes": "colab_qwen3_fixes.json",
        "colab_llama_fixes": "colab_llama_fixes.json",
        "colab_qwen25_fixes": "colab_qwen25_fixes.json",
        "colab_inkling_adv": "colab_inkling_adv.json",
        "colab_review_l4_results": "colab_review_l4_results.json",
        "inkling_held24_disjoint": "full30_bootstrap_ci.json (24 docs excluding 6-doc dev slice)",
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))
    (dr / "verified_numbers.json").write_text(json.dumps(out, indent=2))
    print(f"[ok] wrote {OUT} & data_release/verified_numbers.json ({OUT.stat().st_size // 1024} KB, {len(out)} keys)")
    print("  job14 included:", j14 is not None, "| lfm3_s15_s19 included:", l15 is not None)
    print("\n--- Quick sanity check: Llama RULER 8k_64k (cluster-bootstrapped) ---")
    for a, v in out["llama_ruler_cluster"]["8k_64k"].items():
        print(f"  {a:36s}: {v['mean']:5.2f} [{v['lo']:5.2f}, {v['hi']:5.2f}] (n={v['n']}, c={v['n_clusters']})")
    print("\n--- Quick sanity check: LFM3 RULER 8k_64k (cluster-bootstrapped) ---")
    for a, v in out["lfm3_ruler_cluster"]["8k_64k"].items():
        print(f"  {a:26s}: {v['mean']:5.2f} [{v['lo']:5.2f}, {v['hi']:5.2f}] (n={v['n']}, c={v['n_clusters']})")


if __name__ == "__main__":
    main()

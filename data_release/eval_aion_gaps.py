"""Aion-1.0-Instruct-2.3B: fill the claim-matrix gaps (vscale, AC K-gain on post-norm, s=13 postkn).

Refits the 72-doc prekn/postkn maps with extra second-moment statistics, builds the folded variants
  prekn+vscale, postkn+vscale, postkn+kAC+vscale (same closed forms as gate_lfm3.py),
and evaluates them together with the base arms (prekn, postkn, in_raw) on the same 30x32K held-out documents
(tail 4096, h0) so every contrast is paired per document. Writes results_aion_gaps.json.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "<repo>")
sys.path.insert(0, "<repo>")
from eval_aion_suite import (  # noqa: E402
    AION_SNAP, AionEngine, CholeskyRidgeStats, bootstrap_summary, forward_exact_with_splits,
    forward_from_split, kl_exact_arm, make_kv_fn, mem_gib, score_logits, unweighted_rms_norm,
)

ROOT = Path("<repo>")
OUT = ROOT / "results_aion_gaps.json"
SPLITS = (10, 13, 15)
LAM = 0.01
GAMMA_CAP = 1.4


def main():
    dev = torch.device("xpu")
    eng = AionEngine(AION_SNAP, device=dev, dtype=torch.bfloat16)
    corpus = torch.load(ROOT / "corpus_aion.pt", map_location="cpu", weights_only=False)
    calib_docs, eval_docs = corpus["calib"], corpus["eval"]
    D = eng.hidden
    KV2 = 2 * eng.n_kv * eng.head_dim
    KD = eng.n_kv * eng.head_dim
    hd, Hkv = eng.head_dim, eng.n_kv
    g_for = {s: [g for g in eng.global_layers if g >= s] for s in SPLITS}
    cached = torch.load(ROOT / "maps_aion_c72.pt", map_location="cpu", weights_only=False)

    # ---- Step 1: refit prekn/postkn with sum-of-squares of targets ----
    st = {m: {s: CholeskyRidgeStats(D, {g: KV2 for g in g_for[s]}) for s in SPLITS} for m in ("prekn", "postkn")}
    yy = {m: {s: {g: torch.zeros(KV2, dtype=torch.float64) for g in g_for[s]} for s in SPLITS} for m in ("prekn", "postkn")}
    t0 = time.time()
    for idx, doc in enumerate(calib_docs):
        ids = torch.tensor(doc["ids"], dtype=torch.long, device=dev)
        cur_u = {}

        def lh(li, h):
            if li in SPLITS:
                u = unweighted_rms_norm(h[1:], eng.eps)
                cur_u[li] = u.detach()
                for m in st:
                    st[m][li].add_x(u)

        def kvh(li, d):
            if li < 13:
                return
            y = {"prekn": torch.cat([d["k_pre"][1:], d["v"][1:]], dim=-1),
                 "postkn": torch.cat([d["k_post"][1:], d["v"][1:]], dim=-1)}
            for s in SPLITS:
                if li in g_for[s]:
                    for m in st:
                        st[m][s].add_xy(li, cur_u[s], y[m])
                        yy[m][s][li] += y[m].float().pow(2).sum(0).cpu().double()

        eng.forward_exact(ids, keep_last=1, layer_hook=lh, kv_hook=kvh, q_chunk=1024)
        cur_u.clear()
        if (idx + 1) in (1, 36, 72):
            print(f"  [fit] doc {idx+1}/72 elapsed={time.time()-t0:.1f}s vram={mem_gib(dev)}G", flush=True)

    maps = {s: {} for s in SPLITS}
    diag = {}
    for s in SPLITS:
        maps[s]["in_raw"] = cached[s]["in_raw"]
        for m in ("prekn", "postkn"):
            W_d, B_d = st[m][s].solve(LAM)["full"]
            # sanity: refit must reproduce the cached maps used in the main suite
            dmax = max(float((W_d[g].float() - cached[s][m][0][g].float()).abs().max()) for g in g_for[s])
            diag[f"refit_vs_cached_maxabs_{m}_s{s}"] = dmax
            print(f"  [check] s={s} {m}: max|W_refit - W_cached| = {dmax:.3e}", flush=True)
            maps[s][m] = (W_d, B_d)
            n = st[m][s].n
            sxx, sx = st[m][s].sxx, st[m][s].sx
            wv, bv, wk, bk = {}, {}, {}, {}
            for g in g_for[s]:
                W = W_d[g].double()      # [out, in]
                b = B_d[g].double()
                f_tot = ((W @ sxx) * W).sum(1) + 2 * b * (W @ sx) + n * b * b
                t_tot = yy[m][s][g]
                mu = st[m][s].sy[g] / n
                dc = n * mu * mu
                f_ac = (f_tot - dc).clamp_min(1e-30)
                t_ac = (t_tot - dc).clamp_min(1e-30)
                sc_v = (t_tot[KD:].view(Hkv, hd).sum(-1) / f_tot[KD:].view(Hkv, hd).sum(-1).clamp_min(1e-30)).sqrt().float()
                g_k = (t_ac[:KD].view(Hkv, hd).sum(-1) / f_ac[:KD].view(Hkv, hd).sum(-1).clamp_min(1e-30)).sqrt().float()
                g_kc = g_k.clamp(max=GAMMA_CAP)
                diag[f"{m}_s{s}_L{g}"] = dict(v_scale=[round(float(x), 3) for x in sc_v], k_gamma=[round(float(x), 3) for x in g_k])
                sve = sc_v[:, None].expand(Hkv, hd).reshape(-1)
                gke = g_kc[:, None].expand(Hkv, hd).reshape(-1)
                w1, b1 = W.float().clone(), b.float().clone()
                w1[KD:] *= sve[:, None]
                b1[KD:] *= sve
                wv[g], bv[g] = w1.to(torch.bfloat16).contiguous(), b1.to(torch.bfloat16).contiguous()
                w2, b2 = w1.clone(), b1.clone()
                w2[:KD] *= gke[:, None]
                b2[:KD] = gke * b2[:KD] + (1.0 - gke) * mu[:KD].float()
                wk[g], bk[g] = w2.to(torch.bfloat16).contiguous(), b2.to(torch.bfloat16).contiguous()
            maps[s][f"{m}_vsc"] = (wv, bv)
            if m == "postkn":
                maps[s]["postkn_kac_vsc"] = (wk, bk)
    del st, yy

    # ---- Step 2: paired 30x32K evaluation ----
    mode_of = {"prekn": "prekn", "prekn_vsc": "prekn", "postkn": "postkn", "postkn_vsc": "postkn",
               "postkn_kac_vsc": "postkn", "in_raw": "in_raw"}
    arms = []
    for s in (15, 13, 10):
        for v in ("prekn", "prekn_vsc", "postkn", "postkn_vsc", "postkn_kac_vsc", "in_raw"):
            arms.append((f"s{s}_{v}_h0", s, v))
    arm_names = [a[0] for a in arms]
    per_doc = {k: [] for k in ["drop_prefix"] + arm_names}
    tail, scored = 4096, 2048
    total_key = 0
    t_eval = time.time()
    for d_idx, doc in enumerate(eval_docs):
        ids = torch.tensor(doc["ids"], dtype=torch.long, device=dev)
        N = ids.shape[0]
        tgt = ids[-scored:]
        lg_ex, saved_h, _ = forward_exact_with_splits(eng, ids, splits=(10, 13, 15, 17), keep_last=scored + 1)
        nll_ex, lp_ex = score_logits(lg_ex[:-1], tgt)
        del lg_ex
        lg_drop = eng.forward_exact(ids[-tail:], keep_last=scored + 1)[:-1]
        nll_drop, lp_drop = score_logits(lg_drop, tgt)
        del lg_drop
        km = (nll_drop - nll_ex) > 1.0
        nk = int(km.sum().item())
        total_key += nk
        kl_d = kl_exact_arm(lp_ex, lp_drop)
        per_doc["drop_prefix"].append(dict(
            domain=doc["domain"], nk=nk, kl_all=float(kl_d.mean()), n512=float((nll_drop - nll_ex)[-512:].mean()),
            k2k_sum=float((nll_drop - nll_ex)[km].sum()) if nk > 0 else 0.0,
            kl_key_sum=float(kl_d[km].sum()) if nk > 0 else 0.0))
        del lp_drop
        for name, s, v in arms:
            fn = make_kv_fn(eng, {s: {mode_of[v]: maps[s][v]}}, s, mode_of[v], dev)
            lg_a, _ = forward_from_split(eng, N, s, tail, saved_h[s], prefix_kv_fn=fn, max_halo=0, keep_last=scored + 1)
            nll_a, lp_a = score_logits(lg_a[:-1], tgt)
            del lg_a
            kl = kl_exact_arm(lp_ex, lp_a)
            dnll = nll_a - nll_ex
            per_doc[name].append(dict(
                domain=doc["domain"], nk=nk, kl_all=float(kl.mean()), n512=float(dnll[-512:].mean()),
                k2k_sum=float(dnll[km].sum()) if nk > 0 else 0.0,
                kl_key_sum=float(kl[km].sum()) if nk > 0 else 0.0))
            del lp_a
        del saved_h, lp_ex, ids
        torch.xpu.empty_cache()
        print(f"  [30x32K] doc {d_idx+1:2d}/30 elapsed={time.time()-t_eval:.0f}s", flush=True)

    summ = bootstrap_summary(per_doc, arm_names, total_key)

    # ---- Step 3: paired contrasts (per-document differences, stratified / document bootstrap) ----
    rng = np.random.default_rng(42)
    B = 10000
    n_docs = len(per_doc["drop_prefix"])
    domains = sorted(set(r["domain"] for r in per_doc["drop_prefix"]))
    dom_idx = {d: [i for i, r in enumerate(per_doc["drop_prefix"]) if r["domain"] == d] for d in domains}
    strat = np.concatenate([rng.choice(dom_idx[d], size=(B, len(dom_idx[d])), replace=True) for d in domains], axis=1)
    docb = rng.integers(0, n_docs, size=(B, n_docs))
    nk_arr = np.array([r["nk"] for r in per_doc["drop_prefix"]])

    def contrast(a, b):
        n5 = np.array([x["n512"] - y["n512"] for x, y in zip(per_doc[a], per_doc[b])])
        ks = np.array([x["k2k_sum"] - y["k2k_sum"] for x, y in zip(per_doc[a], per_doc[b])])
        kl = np.array([x["kl_all"] - y["kl_all"] for x, y in zip(per_doc[a], per_doc[b])])
        n5ci = np.quantile(n5[strat].mean(axis=1), [0.025, 0.975])
        kb = ks[docb].sum(axis=1) / np.maximum(1, nk_arr[docb].sum(axis=1))
        klci = np.quantile(kl[strat].mean(axis=1), [0.025, 0.975])
        return dict(n512=float(n5.mean()), n512_ci=[float(x) for x in n5ci],
                    k2k=float(ks.sum() / max(1, total_key)), k2k_ci=[float(x) for x in np.quantile(kb, [0.025, 0.975])],
                    kl_all=float(kl.mean()), kl_all_ci=[float(x) for x in klci])

    contrasts = {}
    for s in (15, 13, 10):
        contrasts[f"s{s}_prekn_minus_inraw"] = contrast(f"s{s}_prekn_h0", f"s{s}_in_raw_h0")
        contrasts[f"s{s}_vscale_effect_prekn"] = contrast(f"s{s}_prekn_vsc_h0", f"s{s}_prekn_h0")
        contrasts[f"s{s}_kgain_effect_postkn"] = contrast(f"s{s}_postkn_kac_vsc_h0", f"s{s}_postkn_vsc_h0")
        contrasts[f"s{s}_prekn_minus_postkn"] = contrast(f"s{s}_prekn_h0", f"s{s}_postkn_h0")

    json.dump(dict(total_key=total_key, summary=summ, contrasts=contrasts, diag=diag, per_doc=per_doc,
                   elapsed_secs=round(time.time() - t0, 1)), open(OUT, "w"))
    print("\n=== SUMMARY ===")
    for n in ["drop_prefix"] + arm_names:
        s = summ[n]
        print(f"{n:28s} KL={s['kl_all']:.5f} KLkey={s['kl_key']:.4f} n512={s['n512']:+.5f} k2k={s['k2k']:+.4f} rec={s['key_rec']:.2f}%", flush=True)
    for k, c in contrasts.items():
        print(f"{k:34s} n512={c['n512']:+.4f} {c['n512_ci']}  k2k={c['k2k']:+.3f} {c['k2k_ci']}", flush=True)


if __name__ == "__main__":
    main()

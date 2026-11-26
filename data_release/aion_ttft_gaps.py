"""Aion TTFT for the arms the main run never timed (in_raw, postkn, s13 prekn h2k); same protocol as eval_aion_suite step 4."""
import json, sys, time
import numpy as np, torch
sys.path.insert(0, "<repo>"); sys.path.insert(0, "<repo>")
from eval_aion_suite import AION_SNAP, AionEngine, make_kv_fn, sync
from pathlib import Path
ROOT = Path("<repo>")
dev = torch.device("xpu")
eng = AionEngine(AION_SNAP, device=dev, dtype=torch.bfloat16)
corpus = torch.load(ROOT / "corpus_aion.pt", map_location="cpu", weights_only=False)
maps = torch.load(ROOT / "maps_aion_c72.pt", map_location="cpu", weights_only=False)
ids32 = torch.tensor(corpus["eval"][0]["ids"], dtype=torch.long, device=dev)
cfgs = [("exact", None, "exact", 4096, 0),
        ("s15_prekn_h0_t4096", 15, "prekn", 4096, 0),
        ("s15_inraw_h0_t4096", 15, "in_raw", 4096, 0), ("s15_inraw_h2k_t4096", 15, "in_raw", 4096, 2048), ("s15_postkn_h0_t4096", 15, "postkn", 4096, 0),
        ("s13_prekn_h0_t4096", 13, "prekn", 4096, 0), ("s13_prekn_h2k_t4096", 13, "prekn", 4096, 2048),
        ("s13_inraw_h0_t4096", 13, "in_raw", 4096, 0), ("s13_postkn_h0_t4096", 13, "postkn", 4096, 0),
        ("s10_prekn_h0_t4096", 10, "prekn", 4096, 0),
        ("s10_inraw_h0_t4096", 10, "in_raw", 4096, 0), ("s10_inraw_h2k_t4096", 10, "in_raw", 4096, 2048), ("s10_postkn_h0_t4096", 10, "postkn", 4096, 0)]
ttft = {}
eng.forward_exact(ids32, keep_last=1); sync(dev)
for name, sv, mode, tl, mh in cfgs:
    fn = None if sv is None else make_kv_fn(eng, maps, sv, mode, dev)
    times = []
    for _ in range(3):
        sync(dev); t0 = time.perf_counter()
        if sv is None: eng.forward_exact(ids32, keep_last=1)
        else: eng.forward_prefill_skip(ids32, sv, tl, prefix_kv_fn=fn, max_halo=mh, keep_last=1)
        sync(dev); times.append(time.perf_counter() - t0)
    med = float(np.median(times)); base = med if sv is None else ttft["exact"]["median_s"]
    ttft[name] = dict(median_s=round(med, 4), runs=[round(x, 4) for x in times], speedup=round(base / med, 2))
    print(f"  {name:<22s}: {med:6.3f}s ({base/med:4.2f}x) runs={[round(x,3) for x in times]}", flush=True)
json.dump(ttft, open(ROOT / "results_aion_ttft_gaps.json", "w"))

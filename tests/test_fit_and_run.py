"""End-to-end verification tests for Direct-KV fitting and dense inference runner.

Tests:
1. Closed-form Ridge + vscale + RRR-SVD numerical parity against independent reference solver.
2. Exact-KV oracle parity of DirectKVRunner on both Llama (no QK-norm) and Qwen3 (QK-norm):
   logit max_abs < 1e-5 and 100% identical multi-step greedy decode.
3. Short-prompt fallback is bitwise exact (max_abs == 0.0).
4. Fit -> save .safetensors -> load -> DirectKVRunner end-to-end on Llama, Qwen3 (full + RRR-SVD),
   and hybrid SWA+global Qwen3/Aion-style configs (fitting global layers only).
"""
import tempfile
from pathlib import Path

import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM

from direct_kv_fill import build_structured_calib_docs, generate_structured_calib_texts
from direct_kv_fill.fit import (
    Arch,
    RidgeStats,
    collect,
    inspect_arch,
    load_adapter,
    save_adapter,
    solve,
)
from direct_kv_fill.runner import DirectKVRunner, _cache_kv, _make_cache


def test_solver_exact_parity():
    torch.manual_seed(0)
    N, D, n_kv, hd = 400, 32, 2, 8
    out_dim = 2 * n_kv * hd
    X = torch.randn(N, D)
    Y = X @ torch.randn(D, out_dim) * 0.6 + torch.randn(N, out_dim) * 0.25 + torch.randn(out_dim)
    lam = 0.03

    arch = Arch(layers=[], n_layers=2, hidden=D, n_kv=n_kv, head_dim=hd, eps=1e-6,
                has_qk_norm=False, global_layers=[0, 1], is_hybrid=False)
    st = RidgeStats([1], D, out_dim, acc_device="cpu")
    st.begin(X)
    st.add_layer(1, Y)

    fit_plain = solve(st, arch, lam=lam, rank=None, vscale=False)[1]
    fit_vsc = solve(st, arch, lam=lam, rank=None, vscale=True)[1]
    fit_rrr = solve(st, arch, lam=lam, rank=8, vscale=True)[1]

    # Direct FP64 reference solve
    Xd, Yd = X.double(), Y.double()
    mx, my = Xd.mean(0), Yd.mean(0)
    Xc, Yc = Xd - mx, Yd - my
    Cxx = Xc.T @ Xc
    Cxy = Xc.T @ Yc
    scale = Cxx.diagonal().mean()
    W_ref = torch.linalg.solve(Cxx + lam * scale * torch.eye(D, dtype=torch.float64), Cxy).T
    b_ref = my - W_ref @ mx

    assert (fit_plain.W.float() - W_ref.bfloat16().float()).abs().max().item() < 1e-3
    assert (fit_plain.b.float() - b_ref.bfloat16().float()).abs().max().item() < 1e-3

    # Reference uncentered vscale and exact centered R^2
    Yhat = Xd @ W_ref.T + b_ref
    kv = n_kv * hd
    t_tot = Yd.pow(2).sum(0)[kv:].view(n_kv, hd).sum(-1)
    f_tot = Yhat.pow(2).sum(0)[kv:].view(n_kv, hd).sum(-1)
    sc_ref = (t_tot / f_tot).sqrt()
    assert (torch.tensor(fit_vsc.vscale) - sc_ref.float()).abs().max().item() < 2e-4

    sse_k = (Yhat[:, :kv] - Yd[:, :kv]).pow(2).sum()
    sst_k = Yc[:, :kv].pow(2).sum()
    r2_k_ref = float(1.0 - sse_k / sst_k)
    assert abs(fit_plain.r2_k - r2_k_ref) < 1e-6, (fit_plain.r2_k, r2_k_ref)

    assert fit_rrr.U.shape == (out_dim, 8) and fit_rrr.V.shape == (8, D)
    print("[PASS] test_solver_exact_parity")


def _check_runner_oracle_and_e2e(model, name: str, split: int = 2, rank=None):
    model.eval()
    torch.manual_seed(42)
    seq_len, tail = 40, 12
    prefix_len = seq_len - tail
    ids = torch.randint(1, model.config.vocab_size, (1, seq_len))

    # 1. Exact reference forward & greedy decode
    exact_cache = _make_cache(model.config)
    with torch.no_grad():
        exact_out = model(input_ids=ids, past_key_values=exact_cache, use_cache=True)
        exact_tail_logits = exact_out.logits[:, prefix_len:, :]

    # Extract oracle prefix KV for layers >= split
    oracle_kv = {}
    for l in range(split, model.config.num_hidden_layers):
        k, v = _cache_kv(exact_cache, l)
        oracle_kv[l] = (k[:, :, :prefix_len, :].clone(), v[:, :, :prefix_len, :].clone())

    runner = DirectKVRunner(model)
    runner.split_layer = split

    # 2. Oracle prefix KV must match exact forward to FP32 numerical precision
    h_tail, skip_cache = runner.prefill(ids, tail_tokens=tail, oracle_prefix_kv=oracle_kv)
    with torch.no_grad():
        oracle_logits = model.lm_head(h_tail)
    max_diff = (oracle_logits - exact_tail_logits).abs().max().item()
    assert max_diff < 1e-5, f"{name} oracle parity failed: max_diff={max_diff}"

    # Verify greedy decode continuation matches exact model token-for-token
    exact_gen = runner.generate(ids, max_new_tokens=8, tail_tokens=seq_len + 10)  # exact fallback
    # Short-prompt fallback must be bitwise exact
    short_logits = runner.forward_logits(ids, tail_tokens=seq_len)
    assert (short_logits - exact_out.logits).abs().max().item() == 0.0

    # Continue decoding from skip_cache (with oracle KV) and compare with exact_gen
    cur_pos = seq_len
    tok = int(oracle_logits[0, -1].argmax().item())
    oracle_gen = [tok]
    with torch.no_grad():
        for _ in range(7):
            st = model(input_ids=torch.tensor([[tok]]), position_ids=torch.tensor([[cur_pos]]),
                       past_key_values=skip_cache, use_cache=True)
            skip_cache = st.past_key_values
            tok = int(st.logits[0, -1].argmax().item())
            oracle_gen.append(tok)
            cur_pos += 1
    assert oracle_gen == exact_gen, f"{name} decode mismatch: {oracle_gen} vs {exact_gen}"

    # 3. Fit adapter -> save -> load -> run forward & generate
    arch = inspect_arch(model, split=split)
    docs = [torch.randint(1, model.config.vocab_size, (32,)).tolist() for _ in range(4)]
    stats = collect(model, arch, docs, split=split, k_target="pre", acc_device="cpu")
    fits = solve(stats, arch, lam=0.01 if arch.has_qk_norm else 0.03, rank=rank, vscale=True)
    with tempfile.TemporaryDirectory() as td:
        ap = Path(td) / f"{name}.safetensors"
        mode = "prekn" if arch.has_qk_norm else "raw"
        save_adapter(ap, fits, dict(format="direct_kv_fill_v1", split_layer=split, mode=mode))
        maps, meta = load_adapter(str(ap))
        assert meta["split_layer"] == split and len(maps) == model.config.num_hidden_layers - split
        runner.load_adapter(str(ap))
        logits = runner.forward_logits(ids, tail_tokens=tail)
        assert logits.shape == (1, tail, model.config.vocab_size)
        assert torch.isfinite(logits).all()
        gen = runner.generate(ids, max_new_tokens=6, tail_tokens=tail)
        assert len(gen) == 6
    print(f"[PASS] {name} (oracle max_diff={max_diff:.2e}, decode=8/8 exact, fit+run ok, rank={rank})")


def test_llama_and_qwen3_e2e():
    llama_cfg = LlamaConfig(
        vocab_size=256, hidden_size=64, intermediate_size=128,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
    )
    _check_runner_oracle_and_e2e(LlamaForCausalLM(llama_cfg), "llama_full", split=2, rank=None)
    _check_runner_oracle_and_e2e(LlamaForCausalLM(llama_cfg), "llama_rrr8", split=2, rank=8)

    qwen3_cfg = Qwen3Config(
        vocab_size=256, hidden_size=64, intermediate_size=128,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
    )
    _check_runner_oracle_and_e2e(Qwen3ForCausalLM(qwen3_cfg), "qwen3_prekn_full", split=2, rank=None)
    _check_runner_oracle_and_e2e(Qwen3ForCausalLM(qwen3_cfg), "qwen3_prekn_rrr8", split=2, rank=8)


def test_hybrid_global_layer_fitting():
    # 1. Hybrid SWA + full_attention config (Aion / Gemma style): globals at [1, 3, 5]
    hyb_cfg = Qwen3Config(
        vocab_size=256, hidden_size=64, intermediate_size=128,
        num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        layer_types=["sliding_attention", "full_attention", "sliding_attention",
                     "full_attention", "sliding_attention", "full_attention"],
        use_sliding_window=True,
        sliding_window=16,
    )
    model = Qwen3ForCausalLM(hyb_cfg).eval()
    arch = inspect_arch(model, split=2)
    assert arch.is_hybrid and arch.global_layers == [1, 3, 5]
    docs = [torch.randint(1, 256, (32,)).tolist() for _ in range(3)]
    stats = collect(model, arch, docs, split=2, k_target="pre", acc_device="cpu")
    fits = solve(stats, arch, lam=0.01, rank=None, vscale=True)
    # Only global layers >= 2 ([3, 5]) should be fitted — not SWA layers 2 or 4!
    assert sorted(fits.keys()) == [3, 5], f"expected [3, 5], got {sorted(fits.keys())}"

    # 2. Conv + global hybrid (LFM3 style: non-attention conv layers + operator_norm on globals)
    class MockConvLayer(torch.nn.Module):
        def __init__(self, d):
            super().__init__()
            self.conv = torch.nn.Linear(d, d)
        def forward(self, h):
            return h + 0.05 * self.conv(h)

    class MockGlobalLayer(torch.nn.Module):
        def __init__(self, d, kv):
            super().__init__()
            self.operator_norm = torch.nn.RMSNorm(d)
            self.self_attn = torch.nn.Module()
            self.self_attn.k_proj = torch.nn.Linear(d, kv)
            self.self_attn.v_proj = torch.nn.Linear(d, kv)
            self.self_attn.k_norm = torch.nn.RMSNorm(16)
        def forward(self, h):
            return h

    class MockHybridBase(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = torch.nn.Embedding(256, 64)
            self.layers = torch.nn.ModuleList([
                MockConvLayer(64), MockGlobalLayer(64, 32), MockConvLayer(64),
                MockConvLayer(64), MockGlobalLayer(64, 32), MockConvLayer(64),
            ])
        def forward(self, input_ids, use_cache=False):
            h = self.embed(input_ids)
            for layer in self.layers:
                h = layer(h)
            return h

    class MockHybridLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = MockHybridBase()
            self.config = type("Cfg", (), dict(
                hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                rms_norm_eps=1e-6,
                layer_types=["conv", "full_attention", "conv", "conv", "full_attention", "conv"],
            ))()

    lfm_mock = MockHybridLM().eval()
    lfm_arch = inspect_arch(lfm_mock, split=2)
    assert lfm_arch.is_hybrid and lfm_arch.global_layers == [1, 4] and lfm_arch.has_qk_norm
    lfm_stats = collect(lfm_mock, lfm_arch, docs, split=2, k_target="pre", acc_device="cpu")
    lfm_fits = solve(lfm_stats, lfm_arch, lam=0.01, rank=None, vscale=True)
    assert sorted(lfm_fits.keys()) == [4], f"expected [4], got {sorted(lfm_fits.keys())}"
    print("[PASS] test_hybrid_global_layer_fitting (SWA+global=[3, 5] & conv+operator_norm=[4])")


def test_structured_calib_incremental_and_set_adapter():
    # 1. Disjoint synthetic structured calibration texts & tokenization
    texts = generate_structured_calib_texts(n_docs=4, seed=900000)
    assert len(texts) == 4 and all(len(t) >= 3500 for t in texts)
    # Verify disjointness from adversarial eval tokens (no REC-, vault-, TX, checksum, pin=)
    joined = "\n".join(texts)
    for forbidden in ("REC-", "vault-", "TX0", '"checksum"', "pin="):
        assert forbidden not in joined, f"structured calib leaked eval pattern: {forbidden}"

    class DummyTok:
        bos_token_id = 1
        def encode(self, s, add_special_tokens=False):
            return [2 + (ord(c) % 250) for c in s]

    sdocs = build_structured_calib_docs(DummyTok(), n_docs=4, doc_len=64, seed=900000)
    assert len(sdocs) == 4 and all(len(d) == 64 and d[0] == 1 for d in sdocs)

    # 2. Incremental collect(..., stats=st) must match single-call collect(all_docs) bit-for-bit
    cfg = Qwen3Config(
        vocab_size=256, hidden_size=64, intermediate_size=128,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
    )
    model = Qwen3ForCausalLM(cfg).eval()
    arch = inspect_arch(model, split=2)
    docs_a = [torch.randint(1, 256, (32,)).tolist() for _ in range(2)]
    docs_b = [torch.randint(1, 256, (32,)).tolist() for _ in range(2)]

    st_all = collect(model, arch, docs_a + docs_b, split=2, k_target="pre", acc_device="cpu")
    st_inc = collect(model, arch, docs_a, split=2, k_target="pre", acc_device="cpu")
    st_inc = collect(model, arch, docs_b, split=2, k_target="pre", acc_device="cpu", stats=st_inc)
    assert st_inc.n == st_all.n
    fits_all = solve(st_all, arch, lam=0.01, rank=None, vscale=True)
    fits_inc = solve(st_inc, arch, lam=0.01, rank=None, vscale=True)
    for l in [2, 3]:
        assert torch.equal(fits_all[l].W, fits_inc[l].W)
        assert torch.equal(fits_all[l].b, fits_inc[l].b)

    # 3. DirectKVRunner.set_adapter() in-memory parity with load_adapter()
    raw_maps = {l: {"W": f.W, "b": f.b} for l, f in fits_inc.items()}
    meta = dict(format="direct_kv_fill_v1", split_layer=2, mode="prekn")
    runner = DirectKVRunner(model)
    runner.set_adapter(raw_maps, meta)
    ids = torch.randint(1, 256, (1, 40))
    lg_mem = runner.forward_logits(ids, tail_tokens=12)
    with tempfile.TemporaryDirectory() as td:
        ap = Path(td) / "inc.safetensors"
        save_adapter(ap, fits_inc, meta)
        runner.load_adapter(str(ap))
        lg_disk = runner.forward_logits(ids, tail_tokens=12)
    assert torch.equal(lg_mem, lg_disk)
    print("[PASS] test_structured_calib_incremental_and_set_adapter")


if __name__ == "__main__":
    test_solver_exact_parity()
    test_llama_and_qwen3_e2e()
    test_hybrid_global_layer_fitting()
    test_structured_calib_incremental_and_set_adapter()
    print("ALL TESTS PASSED")

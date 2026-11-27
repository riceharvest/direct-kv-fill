"""Closed-form Direct-KV calibration for Hugging Face decoder and hybrid LLMs, in one pass.

For a split layer ``s`` the fitter learns, for each target attention layer ``l >= s`` (all late
layers on dense models, or the global full-attention layers ``>= s`` on hybrid models), one ridge
map from the unit-RMS split state ``u_s = rmsnorm(h_s)`` to the concatenated pre-RoPE target
``[K_l, V_l]`` (paper, Section 2.1):

    (W_l, b_l) = argmin  sum_{t>0} |W u_s(t) + b - Y_l(t)|^2 + lam * mean(diag(Cxx)) |W|_F^2

with the closed-form components used in the paper:

* nobos    position 0 is excluded from the fit (attention sink; refill it at inference with a
           single-token exact forward pass, ``f1``).
* prekn    on QK-norm models the key target is the key *before* ``k_norm`` (default); the
           model's own ``k_norm`` and RoPE are applied after the map at inference time.
* vscale   per-layer, per-KV-head uncentered RMS scaling of the V block folded into W and b:
           ``sqrt(sum target^2 / sum fitted^2)`` over calibration tokens (unclamped).
* RRR-SVD  optional data-optimal reduced-rank ridge: top-r eigenvectors U_r of ``W Cxx W^T``,
           ``W_r = U_r (U_r^T W)``, stored as two thin factors.

Supported:
* Dense decoders (Llama, Qwen2/2.5, Qwen3, Mistral, Gemma, ...).
* Hybrid SWA / conv + global-attention models exposing ``layer_types`` or ``full_attn_idxs``
  (e.g., Aion-1.0-2.3B, LFM3-1.7B, Gemma-2/3): automatically selects global attention layers
  ``>= split`` and supports both ``input_layernorm`` and ``operator_norm``.

Example:
    direct-kv-fit --model meta-llama/Llama-3.1-8B-Instruct \\
        --calib calib_texts/ --split 12 --out llama31-8b-s12.safetensors --device cuda
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

FORMAT = "direct_kv_fill_v1"

_GLOBAL_LAYER_TYPES = {"full_attention", "global_attention", "attention"}


# --------------------------------------------------------------------------------------
# model access
# --------------------------------------------------------------------------------------
def _attn_norm(layer):
    for name in ("input_layernorm", "operator_norm"):
        mod = getattr(layer, name, None)
        if mod is not None:
            return mod
    return None


def _has_kv_attn(layer) -> bool:
    attn = getattr(layer, "self_attn", None)
    return (
        attn is not None
        and _attn_norm(layer) is not None
        and hasattr(attn, "k_proj")
        and hasattr(attn, "v_proj")
    )


@dataclass
class Arch:
    layers: list
    n_layers: int
    hidden: int
    n_kv: int
    head_dim: int
    eps: float
    has_qk_norm: bool
    global_layers: List[int]
    is_hybrid: bool

    @property
    def kv_dim(self) -> int:
        return self.n_kv * self.head_dim

    @property
    def out_dim(self) -> int:
        return 2 * self.kv_dim


def inspect_arch(model, split: Optional[int] = None, all_layers: bool = False) -> Arch:
    cfg = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    base = getattr(model, "model", None)
    layers = getattr(base, "layers", None)
    if layers is None:
        raise NotImplementedError("expected model.model.layers (Llama/Qwen/Mistral/hybrid decoder)")
    layers = list(layers)
    n_layers = len(layers)

    layer_types = getattr(cfg, "layer_types", None)
    full_attn_idxs = getattr(cfg, "full_attn_idxs", None)

    if layer_types is not None and len(layer_types) == n_layers:
        global_all = [i for i, t in enumerate(layer_types) if t in _GLOBAL_LAYER_TYPES]
        is_hybrid = len(global_all) < n_layers
    elif full_attn_idxs is not None:
        global_all = sorted(int(i) for i in full_attn_idxs)
        is_hybrid = len(global_all) < n_layers
    else:
        global_all = [i for i in range(n_layers) if _has_kv_attn(layers[i])]
        is_hybrid = len(global_all) < n_layers

    candidates = list(range(n_layers)) if all_layers else global_all
    check_layers = [i for i in candidates if split is None or i >= split]
    if not check_layers:
        raise ValueError(
            f"no target attention layers found at or above split={split} "
            f"(global layers: {global_all}; zero-byte skipping applies when no global layers remain)"
        )
    for i in check_layers:
        if not _has_kv_attn(layers[i]):
            raise NotImplementedError(
                f"target layer {i} does not expose input_layernorm/operator_norm + self_attn.{{k_proj,v_proj}}"
            )

    ref_attn = layers[check_layers[0]].self_attn
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    n_kv = getattr(cfg, "num_key_value_heads", None) or cfg.num_attention_heads
    # Derive n_kv from weight shape when config omits or differs on global layers
    if hasattr(ref_attn.k_proj, "out_features"):
        kv_out = int(ref_attn.k_proj.out_features)
        if kv_out != n_kv * head_dim and kv_out % head_dim == 0:
            n_kv = kv_out // head_dim

    return Arch(
        layers=layers,
        n_layers=n_layers,
        hidden=int(cfg.hidden_size),
        n_kv=int(n_kv),
        head_dim=int(head_dim),
        eps=float(getattr(cfg, "rms_norm_eps", getattr(cfg, "norm_eps", 1e-6))),
        has_qk_norm=hasattr(ref_attn, "k_norm"),
        global_layers=global_all,
        is_hybrid=is_hybrid,
    )


def unit_rms(x: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)


@torch.no_grad()
def kv_targets(arch: Arch, layer_idx: int, h: torch.Tensor, k_target: str) -> torch.Tensor:
    """[K_l, V_l] (pre-RoPE) computed from the layer's own input hidden state ``h`` [n, D]."""
    layer = arch.layers[layer_idx]
    attn = layer.self_attn
    norm = _attn_norm(layer)
    xh = norm(h)
    k = attn.k_proj(xh)
    v = attn.v_proj(xh)
    if arch.has_qk_norm and k_target == "post":
        k = attn.k_norm(k.view(k.shape[0], arch.n_kv, arch.head_dim)).reshape(k.shape[0], -1)
    return torch.cat((k, v), dim=-1).float()


# --------------------------------------------------------------------------------------
# sufficient statistics (shifted sums, fp32 products accumulated into fp64)
# --------------------------------------------------------------------------------------
class RidgeStats:
    def __init__(self, layers: Sequence[int], dim: int, out_dim: int, acc_device: str = "cpu"):
        f64 = dict(dtype=torch.float64, device=acc_device)
        self.layers = list(layers)
        self.dim, self.out_dim = dim, out_dim
        self.n = 0
        self.cx: Optional[torch.Tensor] = None
        self.cy: Dict[int, torch.Tensor] = {}
        self.sx = torch.zeros(dim, **f64)
        self.sxx = torch.zeros(dim, dim, **f64)
        self.sy = {l: torch.zeros(out_dim, **f64) for l in self.layers}
        self.syy = {l: torch.zeros(out_dim, **f64) for l in self.layers}  # sum (y - cy)^2
        self.sxy = {l: torch.zeros(dim, out_dim, **f64) for l in self.layers}
        self._x: Optional[torch.Tensor] = None
        self._acc = acc_device

    @torch.no_grad()
    def begin(self, x: torch.Tensor, block: int = 8192) -> None:
        """x [n, D] float32 split-state rows of one document (position 0 already removed)."""
        if self.cx is None:
            self.cx = x[:block].mean(0)
        self._x = x - self.cx
        self.n += x.shape[0]
        for r in range(0, x.shape[0], block):
            xc = self._x[r:r + block]
            self.sx += xc.sum(0).double().to(self._acc)
            self.sxx += (xc.T @ xc).double().to(self._acc)

    @torch.no_grad()
    def add_layer(self, l: int, y: torch.Tensor, block: int = 8192) -> None:
        if l not in self.cy:
            self.cy[l] = y[:block].mean(0)
        for r in range(0, y.shape[0], block):
            yc = y[r:r + block] - self.cy[l]
            self.sy[l] += yc.sum(0).double().to(self._acc)
            self.syy[l] += yc.pow(2).sum(0).double().to(self._acc)
            self.sxy[l] += (self._x[r:r + block].T @ yc).double().to(self._acc)

    def centered(self) -> Tuple[torch.Tensor, torch.Tensor]:
        sx = self.sx.cpu()
        cxx = self.sxx.cpu() - torch.outer(sx, sx) / self.n
        cxx = 0.5 * (cxx + cxx.T)
        mean_x = self.cx.cpu().double() + sx / self.n
        return cxx, mean_x


# --------------------------------------------------------------------------------------
# closed-form solve
# --------------------------------------------------------------------------------------
@dataclass
class LayerFit:
    W: Optional[torch.Tensor]  # [out, D] bf16 (dense) or None
    U: Optional[torch.Tensor]  # [out, r] bf16 (reduced rank) or None
    V: Optional[torch.Tensor]  # [r, D] bf16 (reduced rank) or None
    b: torch.Tensor            # [out] bf16
    vscale: List[float]
    r2_k: float
    r2_v: float


def solve(stats: RidgeStats, arch: Arch, lam: float, rank: Optional[int], vscale: bool) -> Dict[int, LayerFit]:
    cxx, mean_x = stats.centered()
    scale = cxx.diagonal().mean().item()
    evals, evecs = torch.linalg.eigh(cxx)
    inv = 1.0 / (evals.clamp_min(0.0) + lam * scale)
    n = float(stats.n)
    kv = arch.kv_dim
    out: Dict[int, LayerFit] = {}
    for l in stats.layers:
        sy = stats.sy[l].cpu()
        cy = stats.cy[l].cpu().double()
        cxy = stats.sxy[l].cpu() - torch.outer(stats.sx.cpu(), sy) / n
        mean_y = cy + sy / n
        wt = evecs @ (inv[:, None] * (evecs.T @ cxy))  # [D, out]
        W = wt.T.contiguous()                         # [out, D] fp64
        if rank is not None and rank < min(W.shape):
            pred_cov = W @ (cxx @ wt)
            pred_cov = 0.5 * (pred_cov + pred_cov.T)
            _, U_all = torch.linalg.eigh(pred_cov)
            U = U_all[:, -rank:].contiguous()         # [out, r]
            V = U.T @ W                               # [r, D]
            W_eff = U @ V
        else:
            U = V = None
            W_eff = W
        b = mean_y - W_eff @ mean_x

        # Exact centered SSE/SST R^2 and uncentered total second moments before vscale
        f_ac = ((W_eff @ cxx) * W_eff).sum(1)
        t_ac = stats.syy[l].cpu() - sy * sy / n
        cross = (W_eff * cxy.T).sum(1)
        sse = (t_ac + f_ac - 2.0 * cross).clamp_min(0.0)

        f_tot = f_ac + n * mean_y * mean_y
        t_tot = t_ac + n * mean_y * mean_y
        sc = torch.ones(arch.n_kv, dtype=torch.float64)
        if vscale:
            tv = t_tot[kv:].view(arch.n_kv, arch.head_dim).sum(-1)
            fv = f_tot[kv:].view(arch.n_kv, arch.head_dim).sum(-1).clamp_min(1e-30)
            sc = (tv / fv).sqrt()
            row = sc[:, None].expand(arch.n_kv, arch.head_dim).reshape(-1)
            if U is not None:
                U = U.clone()
                U[kv:] *= row[:, None]
            else:
                W_eff = W_eff.clone()
                W_eff[kv:] *= row[:, None]
            b = b.clone()
            b[kv:] *= row

        r2 = lambda lo, hi: float(1.0 - sse[lo:hi].sum() / t_ac[lo:hi].sum().clamp_min(1e-30))  # noqa: E731
        bf = lambda t: t.to(torch.bfloat16).contiguous()  # noqa: E731
        out[l] = LayerFit(
            W=None if U is not None else bf(W_eff),
            U=None if U is None else bf(U),
            V=None if V is None else bf(V),
            b=bf(b),
            vscale=[round(float(x), 4) for x in sc],
            r2_k=r2(0, kv),
            r2_v=r2(kv, 2 * kv),
        )
    return out


# --------------------------------------------------------------------------------------
# calibration data
# --------------------------------------------------------------------------------------
def iter_texts(paths: Sequence[str], text_key: str) -> List[str]:
    texts: List[str] = []
    for p in map(Path, paths):
        files = sorted(f for f in p.rglob("*") if f.is_file()) if p.is_dir() else [p]
        for f in files:
            if f.suffix == ".jsonl":
                for line in f.read_text().splitlines():
                    if line.strip():
                        texts.append(json.loads(line)[text_key])
            elif f.suffix in (".txt", ".md"):
                texts.append(f.read_text())
    return texts


def build_docs(tok, texts: Sequence[str], doc_len: int, min_len: int, max_docs: Optional[int]) -> List[List[int]]:
    docs: List[List[int]] = []
    bos = tok.bos_token_id
    for text in texts:
        ids = tok(text, add_special_tokens=True)["input_ids"]
        starts_bos = bos is not None and ids[:1] == [bos]
        for i in range(0, len(ids), doc_len):
            chunk = ids[i:i + doc_len]
            if i > 0 and starts_bos:
                chunk = [bos] + chunk[: doc_len - 1]
            if len(chunk) >= min_len:
                docs.append(chunk)
        if max_docs and len(docs) >= max_docs:
            break
    return docs[:max_docs] if max_docs else docs


# --------------------------------------------------------------------------------------
# fit driver
# --------------------------------------------------------------------------------------
@torch.no_grad()
def collect(
    model,
    arch: Arch,
    docs: Sequence[Sequence[int]],
    split: int,
    k_target: str,
    acc_device: str,
    target_layers: Optional[Sequence[int]] = None,
    stats: Optional[RidgeStats] = None,
) -> RidgeStats:
    if target_layers is None:
        target_layers = [l for l in arch.global_layers if l >= split]
    target_set = set(target_layers)
    hook_layers = sorted(target_set | {split})
    if stats is None:
        stats = RidgeStats(list(target_layers), arch.hidden, arch.out_dim, acc_device)
    dev = next(model.parameters()).device
    handles = []

    def make_hook(l: int):
        def pre(_mod, args, kwargs):
            h = args[0] if args else kwargs["hidden_states"]
            h = h[0, 1:]  # nobos: drop position 0
            if l == split:
                stats.begin(unit_rms(h, arch.eps))
            if l in target_set:
                stats.add_layer(l, kv_targets(arch, l, h, k_target))
        return pre

    for l in hook_layers:
        handles.append(arch.layers[l].register_forward_pre_hook(make_hook(l), with_kwargs=True))
    base = model.model
    t0 = time.time()
    try:
        for i, ids in enumerate(docs):
            x = torch.tensor([list(ids)], dtype=torch.long, device=dev)
            base(input_ids=x, use_cache=False)
            if i == 0 or (i + 1) % 8 == 0 or i + 1 == len(docs):
                print(f"[fit] doc {i + 1}/{len(docs)} rows={stats.n:,} elapsed={time.time() - t0:.0f}s", flush=True)
    finally:
        for h in handles:
            h.remove()
    return stats


def save_adapter(path: Path, fits: Dict[int, LayerFit], meta: dict) -> None:
    tensors = {}
    for l, f in fits.items():
        tensors[f"L{l}.b"] = f.b
        if f.W is not None:
            tensors[f"L{l}.W"] = f.W
        else:
            tensors[f"L{l}.U"] = f.U
            tensors[f"L{l}.V"] = f.V
    save_file(tensors, str(path), metadata={k: json.dumps(v) if not isinstance(v, str) else v for k, v in meta.items()})


def load_adapter(path: str) -> Tuple[Dict[int, dict], dict]:
    """Returns ({layer: {'W'|('U','V'): tensor, 'b': tensor}}, metadata)."""
    maps: Dict[int, dict] = {}
    with safe_open(path, framework="pt") as f:
        raw_meta = f.metadata() or {}
        meta = {}
        for k, v in raw_meta.items():
            try:
                meta[k] = json.loads(v)
            except (json.JSONDecodeError, TypeError):
                meta[k] = v
        for key in f.keys():
            layer, name = key.split(".")
            maps.setdefault(int(layer[1:]), {})[name] = f.get_tensor(key)
    return maps, meta


def predict_kv(entry: dict, u_s: torch.Tensor) -> torch.Tensor:
    """[K_pre | V] prediction for unit-RMS split states ``u_s`` [n, D] (BF16 maps, FP32 math)."""
    u = u_s.float()
    if "W" in entry:
        return F.linear(u, entry["W"].float(), entry["b"].float())
    return F.linear(F.linear(u, entry["V"].float()), entry["U"].float(), entry["b"].float())


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, help="HF model id or local path (unmodified base checkpoint)")
    ap.add_argument("--calib", required=True, nargs="+", help=".txt/.md files, .jsonl files, or directories of them")
    ap.add_argument("--split", type=int, required=True, help="split layer s: prefix tokens stop here")
    ap.add_argument("--out", required=True, help="output .safetensors path")
    ap.add_argument("--lam", type=float, default=None, help="relative ridge (default 0.03, or 0.01 for QK-norm models)")
    ap.add_argument("--rank", type=int, default=None, help="reduced-rank ridge (RRR-SVD) rank; default full rank")
    ap.add_argument("--k-target", choices=["pre", "post"], default="pre",
                    help="QK-norm models: regress pre-k_norm keys (default, 'prekn') or post-norm keys (ablation)")
    ap.add_argument("--no-vscale", action="store_true", help="do not fold per-head V RMS scaling")
    ap.add_argument("--all-layers", action="store_true",
                    help="fit all attention layers >= split even on hybrid models (default: global layers only)")
    ap.add_argument("--trust-remote-code", action="store_true", help="pass trust_remote_code=True to transformers")
    ap.add_argument("--doc-len", type=int, default=12288, help="tokens per calibration document (long texts are chunked)")
    ap.add_argument("--min-len", type=int, default=1024)
    ap.add_argument("--max-docs", type=int, default=72)
    ap.add_argument("--add-structured-calib", type=int, default=0,
                    help="append N synthetic structured docs (JSON/CSV/hex/YAML) for OOD covariance coverage")
    ap.add_argument("--text-key", default="text")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--acc-device", default="cpu", help="device of the fp64 accumulators (cpu works everywhere)")
    args = ap.parse_args(argv)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=getattr(torch, args.dtype), trust_remote_code=args.trust_remote_code
    ).to(args.device).eval()
    arch = inspect_arch(model, split=args.split, all_layers=args.all_layers)
    if not 0 < args.split < arch.n_layers:
        raise SystemExit(f"--split must be in [1, {arch.n_layers - 1}]")
    target_layers = [l for l in (range(arch.n_layers) if args.all_layers else arch.global_layers) if l >= args.split]
    lam = args.lam if args.lam is not None else (0.01 if arch.has_qk_norm else 0.03)

    docs = build_docs(tok, iter_texts(args.calib, args.text_key), args.doc_len, args.min_len, args.max_docs)
    if args.add_structured_calib > 0:
        from .structured_calib import build_structured_calib_docs
        docs.extend(build_structured_calib_docs(tok, n_docs=args.add_structured_calib, doc_len=args.doc_len))
    if not docs:
        raise SystemExit("no calibration documents found (check --calib / --min-len)")
    n_tok = sum(len(d) for d in docs)
    kind = "hybrid (global layers only)" if (arch.is_hybrid and not args.all_layers) else "dense"
    print(f"[fit] {kind}: {len(docs)} docs, {n_tok:,} tokens; target layers={target_layers}; lam={lam}", flush=True)

    stats = collect(model, arch, docs, args.split, args.k_target, args.acc_device, target_layers=target_layers)
    del model
    t0 = time.time()
    fits = solve(stats, arch, lam, args.rank, vscale=not args.no_vscale)
    print(f"[fit] solved {len(fits)} layers in {time.time() - t0:.0f}s", flush=True)

    mode = "raw" if not arch.has_qk_norm else ("prekn" if args.k_target == "pre" else "postkn")
    meta = dict(
        format=FORMAT, base_model=args.model, split_layer=args.split, layers=sorted(fits),
        is_hybrid=arch.is_hybrid, mode=mode, ridge_lambda=lam, rank=args.rank,
        vscale=not args.no_vscale, nobos=True, n_docs=len(docs), n_tokens=n_tok,
        n_rows=int(stats.n), hidden_size=arch.hidden, n_kv_heads=arch.n_kv, head_dim=arch.head_dim,
        note="fill position 0 with a single-token exact forward (f1); apply the model's own k_norm (if any) and RoPE to the predicted keys",
    )
    out = Path(args.out)
    save_adapter(out, fits, meta)
    report = dict(meta, size_mib=round(out.stat().st_size / 2**20, 2),
                  train_r2={str(l): dict(k=round(f.r2_k, 4), v=round(f.r2_v, 4)) for l, f in fits.items()},
                  vscale={str(l): f.vscale for l, f in fits.items()})
    out.with_suffix(".report.json").write_text(json.dumps(report, indent=1))
    print(f"[fit] wrote {out} ({report['size_mib']} MiB) and {out.with_suffix('.report.json').name}")


if __name__ == "__main__":
    main()

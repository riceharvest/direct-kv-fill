"""Hugging Face dense-model inference runner for Direct KV Fill adapters.

Executes unmodified HF decoder models (Llama, Qwen2/2.5, Qwen3, Mistral style) with any
``.safetensors`` adapter produced by ``direct-kv-fit``:

1. Short prompts (``N <= tail_tokens``) or ``adapter=None`` fall back bitwise to exact HF forward.
2. Long prompts (``N > tail_tokens``):
   - Single-token exact forward pass on position 0 (``f1``) to capture exact sink K/V for layers >= s.
   - Exact lower-stack forward (layers ``0 .. s-1``) on all ``N`` tokens into a ``DynamicCache``.
   - Prefix KV prediction on positions ``1 .. P-1`` from ``rmsnorm(h_s)`` (plus model ``k_norm`` on
     QK-norm ``prekn`` adapters and exact RoPE), prepended with exact ``f1`` sink K/V.
   - Exact upper-stack forward (layers ``s .. L-1``) on the prompt tail ``[P .. N-1]`` attending to
     the filled prefix KV + causal tail KV.
   - Exact full-depth decode (all ``L`` layers) using the populated ``DynamicCache``.
"""
from __future__ import annotations

import argparse
from typing import Dict, Optional, Sequence, Tuple, Union

import torch
from transformers.cache_utils import DynamicCache

from .fit import Arch, inspect_arch, load_adapter, predict_kv, unit_rms


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rope_k(k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply RoPE to keys ``k`` [B, n_kv, T, head_dim] using ``cos/sin`` [B, T, head_dim]."""
    c = cos.unsqueeze(1).to(k.dtype)
    s = sin.unsqueeze(1).to(k.dtype)
    return (k * c) + (_rotate_half(k) * s)


def _make_cache(config) -> DynamicCache:
    try:
        return DynamicCache(config=config)
    except TypeError:
        return DynamicCache()


def _cache_kv(cache: DynamicCache, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
    if hasattr(cache, "layers") and layer_idx < len(cache.layers):
        layer = cache.layers[layer_idx]
        return layer.keys, layer.values
    return cache.key_cache[layer_idx], cache.value_cache[layer_idx]


def _build_4d_causal_mask(q_len: int, kv_len: int, past_len: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Additive 4D causal mask [1, 1, q_len, kv_len]: query i attends to keys <= past_len + i."""
    q_pos = torch.arange(past_len, past_len + q_len, device=device)[:, None]
    k_pos = torch.arange(kv_len, device=device)[None, :]
    allow = k_pos <= q_pos
    mask = torch.zeros((1, 1, q_len, kv_len), dtype=dtype, device=device)
    mask.masked_fill_(~allow.unsqueeze(0).unsqueeze(0), torch.finfo(dtype).min)
    return mask


class DirectKVRunner:
    """Prefill-skipping wrapper around an unmodified HF dense ``AutoModelForCausalLM``."""

    def __init__(self, model, adapter_path: Optional[str] = None):
        self.model = model.eval()
        self.base = model.model
        self.arch: Arch = inspect_arch(model, all_layers=True)
        if self.arch.is_hybrid:
            raise NotImplementedError(
                "DirectKVRunner is for dense full-attention decoders (Llama/Qwen/Mistral). "
                "Hybrid models need their tapered-halo engines in the Hugging Face repos."
            )
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self.maps: Optional[Dict[int, dict]] = None
        self.meta: dict = {}
        self.split_layer: Optional[int] = None
        self.mode: str = "raw"
        if adapter_path is not None:
            self.load_adapter(adapter_path)

    @classmethod
    def from_pretrained(
        cls,
        model_id: str,
        adapter_path: Optional[str] = None,
        device: Optional[str] = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> "DirectKVRunner":
        from transformers import AutoModelForCausalLM

        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(dev).eval()
        return cls(model, adapter_path=adapter_path)

    def clear_adapter(self) -> None:
        self.maps = None
        self.meta = {}
        self.split_layer = None

    def load_adapter(self, adapter_path: str) -> None:
        raw_maps, meta = load_adapter(adapter_path)
        self.set_adapter(raw_maps, meta)

    def set_adapter(self, raw_maps: Dict[int, dict], meta: dict) -> None:
        """Load an in-memory adapter map dict + metadata (avoids disk round-trips in sweeps)."""
        split = int(meta["split_layer"])
        expected = list(range(split, self.arch.n_layers))
        missing = [l for l in expected if l not in raw_maps]
        if missing:
            raise ValueError(f"adapter missing layers {missing} for split={split}")
        self.maps = {
            l: {k: v.to(device=self.device) for k, v in entry.items()}
            for l, entry in raw_maps.items()
        }
        self.meta = meta
        self.split_layer = split
        self.mode = str(meta.get("mode", "prekn" if self.arch.has_qk_norm else "raw"))

    @torch.no_grad()
    def prefill(
        self,
        input_ids: torch.Tensor,
        tail_tokens: int = 4096,
        oracle_prefix_kv: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, DynamicCache]:
        """Run prefill and return ``(last_hidden_state_tail, full_depth_cache)``.

        When ``input_ids.shape[1] <= tail_tokens`` or no adapter (and no ``oracle_prefix_kv``) is
        loaded, executes the exact unmodified HF forward pass.
        """
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        input_ids = input_ids.to(self.device)
        bsz, seq_len = input_ids.shape
        if bsz != 1:
            raise ValueError(f"DirectKVRunner expects batch size 1, got {bsz}")

        use_skip = (self.maps is not None or oracle_prefix_kv is not None) and (seq_len > tail_tokens)
        if not use_skip:
            cache = _make_cache(self.base.config)
            out = self.base(input_ids=input_ids, past_key_values=cache, use_cache=True)
            return out.last_hidden_state, out.past_key_values

        assert self.split_layer is not None
        s = self.split_layer
        prefix_len = seq_len - tail_tokens

        # 1. Exact position-0 sink pass (f1) across all L layers
        f1_cache = _make_cache(self.base.config)
        self.base(input_ids=input_ids[:, :1], past_key_values=f1_cache, use_cache=True)

        # 2. Exact lower layers 0 .. s-1 on all N tokens
        cache = _make_cache(self.base.config)
        h = self.base.embed_tokens(input_ids)
        pos_all = torch.arange(seq_len, device=self.device).unsqueeze(0)
        cos_all, sin_all = self.base.rotary_emb(h, position_ids=pos_all)
        # For SDPA / FlashAttention with no past KV on layers 0..s-1, passing attention_mask=None
        # enables the fused is_causal=True kernel (avoiding an O(N^2) 4D mask materialization).
        attn_impl = getattr(self.base.config, "_attn_implementation", None)
        mask_all = (
            _build_4d_causal_mask(seq_len, seq_len, 0, h.dtype, self.device)
            if attn_impl == "eager"
            else None
        )
        for l in range(s):
            h = self.arch.layers[l](
                h,
                attention_mask=mask_all,
                position_ids=pos_all,
                past_key_values=cache,
                use_cache=True,
                position_embeddings=(cos_all, sin_all),
            )
            if isinstance(h, tuple):
                h = h[0]

        # 3. Fill prefix KV [0 .. P-1] for skipped layers s .. L-1
        h_tail = h[:, prefix_len:, :].contiguous()
        if oracle_prefix_kv is not None:
            del h
            for l in range(s, self.arch.n_layers):
                k_pre, v_pre = oracle_prefix_kv[l]
                cache.update(k_pre.to(self.device, self.dtype), v_pre.to(self.device, self.dtype), l)
        else:
            assert self.maps is not None
            kv_dim = self.arch.kv_dim
            n_kv, hd = self.arch.n_kv, self.arch.head_dim
            u_s = unit_rms(h[0, 1:prefix_len], self.arch.eps) if prefix_len > 1 else None
            del h
            cos_p = cos_all[:, 1:prefix_len, :] if prefix_len > 1 else None
            sin_p = sin_all[:, 1:prefix_len, :] if prefix_len > 1 else None
            kv_chunk = 8192
            for l in range(s, self.arch.n_layers):
                k0, v0 = _cache_kv(f1_cache, l)
                if prefix_len == 1:
                    cache.update(k0, v0, l)
                    continue
                if u_s.shape[0] <= kv_chunk:
                    kv = predict_kv(self.maps[l], u_s)
                else:
                    kv = torch.cat(
                        [predict_kv(self.maps[l], u_s[c : c + kv_chunk]) for c in range(0, u_s.shape[0], kv_chunk)],
                        dim=0,
                    )
                k_pred = kv[:, :kv_dim].view(1, prefix_len - 1, n_kv, hd).to(self.dtype)
                v_pred = kv[:, kv_dim:].view(1, prefix_len - 1, n_kv, hd).to(self.dtype)
                del kv
                if self.arch.has_qk_norm and self.mode == "prekn":
                    k_pred = self.arch.layers[l].self_attn.k_norm(k_pred)
                k_pred = _apply_rope_k(k_pred.transpose(1, 2), cos_p, sin_p)
                v_pred = v_pred.transpose(1, 2).contiguous()
                cache.update(torch.cat((k0, k_pred), dim=2), torch.cat((v0, v_pred), dim=2), l)
            del u_s, cos_p, sin_p
        del f1_cache

        # 4. Exact upper layers s .. L-1 on prompt tail [P .. N-1]
        pos_tail = pos_all[:, prefix_len:]
        cos_tail = cos_all[:, prefix_len:, :]
        sin_tail = sin_all[:, prefix_len:, :]
        mask_tail = _build_4d_causal_mask(tail_tokens, seq_len, prefix_len, h_tail.dtype, self.device)
        for l in range(s, self.arch.n_layers):
            h_tail = self.arch.layers[l](
                h_tail,
                attention_mask=mask_tail,
                position_ids=pos_tail,
                past_key_values=cache,
                use_cache=True,
                position_embeddings=(cos_tail, sin_tail),
            )
            if isinstance(h_tail, tuple):
                h_tail = h_tail[0]

        h_tail = self.base.norm(h_tail)
        return h_tail, cache

    @torch.no_grad()
    def forward_logits(
        self,
        input_ids: Union[Sequence[int], torch.Tensor],
        tail_tokens: int = 4096,
        keep_last: Optional[int] = None,
    ) -> torch.Tensor:
        ids = torch.as_tensor(input_ids, dtype=torch.long)
        h_tail, _ = self.prefill(ids, tail_tokens=tail_tokens)
        if keep_last is not None:
            h_tail = h_tail[:, -keep_last:, :]
        return self.model.lm_head(h_tail)

    @torch.no_grad()
    def generate(
        self,
        input_ids: Union[Sequence[int], torch.Tensor],
        max_new_tokens: int = 64,
        tail_tokens: int = 4096,
        eos_token_ids: Optional[Sequence[int]] = None,
    ) -> list[int]:
        """Greedy decode: prefill with Direct-KV skip, then exact full-depth decode."""
        ids = torch.as_tensor(input_ids, dtype=torch.long)
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        seq_len = ids.shape[1]
        h_tail, cache = self.prefill(ids, tail_tokens=tail_tokens)
        logits = self.model.lm_head(h_tail[:, -1:, :])
        next_tok = int(logits[0, 0].argmax().item())
        stop = set(eos_token_ids) if eos_token_ids is not None else set()
        out = [next_tok]
        if next_tok in stop or max_new_tokens <= 1:
            return out

        cur_pos = seq_len
        for _ in range(max_new_tokens - 1):
            step_ids = torch.tensor([[next_tok]], dtype=torch.long, device=self.device)
            pos_ids = torch.tensor([[cur_pos]], dtype=torch.long, device=self.device)
            step = self.model(
                input_ids=step_ids,
                position_ids=pos_ids,
                past_key_values=cache,
                use_cache=True,
            )
            cache = step.past_key_values
            next_tok = int(step.logits[0, -1].argmax().item())
            out.append(next_tok)
            cur_pos += 1
            if next_tok in stop:
                break
        return out


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Run a Direct-KV adapter on an unmodified HF dense decoder LLM.")
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None, help="path to .safetensors adapter (omit for exact baseline)")
    ap.add_argument("--prompt-file", required=True, help="text file containing the prompt")
    ap.add_argument("--tail", type=int, default=4096)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    args = ap.parse_args(argv)

    from pathlib import Path
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    runner = DirectKVRunner.from_pretrained(args.model, adapter_path=args.adapter, device=args.device, dtype=getattr(torch, args.dtype))
    ids = tok.encode(Path(args.prompt_file).read_text(), add_special_tokens=True)
    stop = [tok.eos_token_id] if tok.eos_token_id is not None else []
    gen = runner.generate(ids, max_new_tokens=args.max_new_tokens, tail_tokens=args.tail, eos_token_ids=stop)
    print(tok.decode(gen, skip_special_tokens=True))


if __name__ == "__main__":
    main()

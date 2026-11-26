# direct-kv-fill

Code and data for **Direct KV Fill: Mid-Depth KV Prediction, Normalization Geometry, and Hybrid Prefill Skipping Across Six Open LLMs** (Dario Albers, 2026).

Prefix tokens stop at a split layer `s`. One closed-form ridge map per skipped layer predicts that layer's pre-RoPE keys and values from the split state. The prompt tail and all decoding run every layer exactly.

This repo has three parts:

1. `direct_kv_fill/fit.py`: a standalone fitter. Point it at any supported Hugging Face model and a folder of text, and it writes an adapter in one pass.
2. `data_release/` plus `scripts/`: every table number and figure in the paper, rebuilt with one command.
3. `paper/`: the PDF and LaTeX source.

Paper: [`paper/main.pdf`](paper/main.pdf).

Released adapters and runners (each loads the unmodified base checkpoint from the Hub):

| Model | Repository |
|---|---|
| LFM3-1.7B | https://huggingface.co/darioooooo0o/lfm3-1.7b-prefill-skip |
| Inkling-2-Mini | https://huggingface.co/darioooooo0o/inkling-2-mini-prefill-skip |
| Aion-1.0-Instruct-2.3B | https://huggingface.co/darioooooo0o/aion-1.0-2.3b-prefill-skip |

## 1. Fit an adapter on your own model

```bash
pip install -e .
direct-kv-fit --model meta-llama/Llama-3.1-8B-Instruct \
    --calib calib_texts/ --split 12 --out llama31-8b-s12.safetensors --device cuda
```

`--calib` takes `.txt` / `.md` files, `.jsonl` files (field `text`) or directories of them. Texts are tokenized and cut into `--doc-len` (12288) token documents. The paper used 72 zero-overlap documents averaging 11.6K tokens across 6 domains; `--max-docs 72` is the default.

What the fit does, with the paper's names:

| Flag / default | Meaning |
|---|---|
| nobos | position 0 is left out of the fit (attention sink) |
| `--k-target pre` (default) | QK-norm models: regress the key before `k_norm` (`prekn`); `post` gives the ablation |
| vscale (default on, `--no-vscale` to disable) | per layer and KV head, V is scaled by `sqrt(sum target^2 / sum fitted^2)` over calibration tokens and folded into `W` and `b` |
| `--lam` | relative ridge; default 0.03, or 0.01 on QK-norm models |
| `--rank r` | data-optimal reduced-rank ridge (RRR-SVD): top-`r` eigenvectors of `W Cxx W^T`, stored as two thin factors |

Statistics are accumulated in FP64 (FP32 products, shifted sums) and solved by symmetric eigendecomposition. Calibration cost is one forward pass per document.

Output: a `.safetensors` file with `L{l}.W` `[2*Hkv*dh, D]` and `L{l}.b` per skipped layer (or `L{l}.U`, `L{l}.V`, `L{l}.b` with `--rank`), BF16, plus a metadata block and a `.report.json` with per-layer training R^2 for K and V. `direct_kv_fill.load_adapter` and `predict_kv` read it back.

At inference the adapter predicts `[K_pre | V]` from `rmsnorm(h_s)`. Apply the model's own `k_norm` (QK-norm models) and RoPE to the keys, and fill position 0 from a single-token exact forward pass (`f1`).

Scope:

- Supported: decoder models with `model.model.layers[i].{input_layernorm, self_attn.k_proj, self_attn.v_proj}` (Llama, Qwen2/2.5, Qwen3, Mistral style).
- Not supported here: hybrid and looped models (LFM3, Inkling, Aion). Their fitters and runners are model specific and live in the three Hugging Face repositories above.
- This repo does not ship an inference runner for dense models. It ships the fit, and the raw results of the paper's evaluation runs for Llama-3.1-8B, Qwen3-8B and Qwen2.5-7B (`data_release/`).

## 2. Reproduce every number and figure

```bash
pip install numpy matplotlib
make numbers     # data_release/results_*.json -> data_release/verified_numbers.json
make figures     # -> paper/figs/fig1..fig6 (.pdf and .png)
```

`verified_numbers.json` compiles every number quoted in the paper, with bootstrap intervals recomputed from the per-document values, plus a `sources` manifest mapping each section to its raw file. Nothing in the paper text is transcribed by hand. `data_release/README.txt` describes the files: per-experiment JSONs for all six models, per-item RULER outcomes, and the run logs for Inkling-2-Mini and Aion-2.3B.

All six figures are built from these files only; no GPU or model weights are needed.

`make paper` rebuilds the PDF from `paper/main.tex` (needs a LaTeX install).

## Layout

```
direct_kv_fill/fit.py   standalone closed-form fitter (CLI: direct-kv-fit)
scripts/                build_numbers.py, make_figures.py, make_fig5_inkling.py, make_fig6_aion.py
data_release/           raw result JSONs, logs, verified_numbers.json
paper/                  main.tex, refs.bib, main.pdf, figs/
```

## Citation

```bibtex
@misc{albers2026directkv,
  title  = {Direct KV Fill: Mid-Depth KV Prediction, Normalization Geometry, and Hybrid Prefill Skipping Across Six Open LLMs},
  author = {Dario Albers},
  year   = {2026}
}
```

License: Apache-2.0.

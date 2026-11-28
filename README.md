# direct-kv-fill

Code and data for **Closed-Form Prefill Skipping Across Six Open LLMs: Direct KV Prediction, Normalization Geometry, and Architecture-Aware Hybrids** (Dario Albers, 2026).

Prefix tokens stop at a split layer `s`. One closed-form ridge map per skipped layer predicts that layer's pre-RoPE keys and values from the split state. The prompt tail and all decoding run every layer exactly.

This repo has four parts:

1. `direct_kv_fill/fit.py`: standalone closed-form fitter (`direct-kv-fit`) for Hugging Face dense and hybrid (SWA/conv + global attention) models.
2. `direct_kv_fill/runner.py`: Hugging Face dense-model inference runner (`DirectKVRunner` / `direct-kv-run`) with exact `f1` sink preservation, `prekn` QK-norm + RoPE, `DynamicCache` prefill skipping, bitwise-exact short-prompt fallback, and full-depth decode.
3. `data_release/` plus `scripts/`: every table number and figure in the paper, rebuilt with one command.
4. `paper/`: the PDF and LaTeX source.

Paper: [`paper/main.pdf`](paper/main.pdf).

Released hybrid/looped adapters and tapered-halo runners (each loads the unmodified base checkpoint from the Hub):

| Model | Repository |
|---|---|
| LFM3-1.7B | https://huggingface.co/darioooooo0o/lfm3-1.7b-prefill-skip |
| Inkling-2-Mini | https://huggingface.co/darioooooo0o/inkling-2-mini-prefill-skip |
| Aion-1.0-Instruct-2.3B | https://huggingface.co/darioooooo0o/aion-1.0-2.3b-prefill-skip |

## 1. Fit and run an adapter on your own model

```bash
pip install -e .

# 1. Fit a closed-form Direct-KV adapter in one pass
direct-kv-fit --model meta-llama/Llama-3.1-8B-Instruct \
    --calib calib_texts/ --split 12 --out llama31-8b-s12.safetensors --device cuda

# 2. Run it on a long prompt (prefill skip + exact tail + exact full-depth decode)
direct-kv-run --model meta-llama/Llama-3.1-8B-Instruct \
    --adapter llama31-8b-s12.safetensors --prompt-file long_prompt.txt --tail 4096
```

Or from Python:

```python
import torch
from transformers import AutoTokenizer
from direct_kv_fill import DirectKVRunner

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
runner = DirectKVRunner.from_pretrained("Qwen/Qwen3-8B", adapter_path="qwen3-8b-s13.safetensors")

ids = tok.encode(long_prompt, add_special_tokens=True)
gen_ids = runner.generate(ids, max_new_tokens=128, tail_tokens=4096, eos_token_ids=[tok.eos_token_id])
print(tok.decode(gen_ids, skip_special_tokens=True))
```

`--calib` takes `.txt` / `.md` files, `.jsonl` files (field `text`) or directories of them. Texts are tokenized and cut into `--doc-len` (12288) token documents. The paper used 72 zero-overlap documents averaging 11.6K tokens across 6 domains; `--max-docs 72` is the default.

What the fit does, with the paper's names:

| Flag / default | Meaning |
|---|---|
| nobos | position 0 is left out of the fit (attention sink; filled at inference by exact single-token pass `f1`) |
| `--k-target pre` (default) | QK-norm models: regress the key before `k_norm` (`prekn`); `post` gives the ablation |
| vscale (default on, `--no-vscale` to disable) | per layer and KV head, V is scaled by uncentered `sqrt(sum target^2 / sum fitted^2)` over calibration tokens (unclamped) and folded into `W` and `b` |
| `--lam` | relative ridge; default 0.03, or 0.01 on QK-norm models |
| `--rank r` | covariance-weighted reduced-rank truncation (RRR-SVD): top-`r` eigenvectors of `W S_cal W^T` (`m x m` eigendecomposition after solving `W`), stored as two thin factors |
| `--add-structured-calib N` | append `N` disjoint synthetic structured docs (JSON, hex/base64, CSV, YAML) to improve structured-OOD robustness |

Statistics are accumulated in FP64 (FP32 products, shifted sums) and solved by symmetric eigendecomposition. Calibration cost is one forward pass per document.

Output: a `.safetensors` file with `L{l}.W` `[2*Hkv*dh, D]` and `L{l}.b` per target layer (or `L{l}.U`, `L{l}.V`, `L{l}.b` with `--rank`), BF16, plus a metadata block and a `.report.json` with exact centered training `R^2` (`1 - SSE/SST`) for K and V.

### Model support

- **Fitter (`direct-kv-fit`):**
  - Supports **dense decoders** (`Llama`, `Qwen2/2.5`, `Qwen3`, `Mistral`, `Gemma`, ...) and **hybrid SWA/conv + global-attention models** exposing `layer_types` or `full_attn_idxs` (`Aion-1.0-2.3B`, `LFM3-1.7B`, `Gemma-2/3`), automatically selecting global attention layers `>= split` and supporting both `input_layernorm` and `operator_norm`.
  - Looped-MoE `Inkling-2-Mini` uses a custom 4-block `AttnRes` + `MessageGate` + pre-`sconv` residual architecture (Section 2.3 of the paper) rather than single-state `h_s` regression; its pre-fitted adapters and engine spec live in its HF repository above.
- **Inference runner (`DirectKVRunner` / `direct-kv-run`):**
  - Supports **dense HF decoders** (`Llama`, `Qwen2/2.5`, `Qwen3`, `Mistral`, ...) using native `DynamicCache`.
  - Hybrid models require tapered local halo cones (conv/SWA) at inference time and use the model-specific runners in the three HF repositories above.

## 2. Run verification tests

```bash
make test   # solver parity, oracle-KV runner parity (0.00e+00 diff, 8/8 decode), Llama/Qwen3/hybrid fit+run
```

End-to-end validation on real **`Qwen/Qwen3-8B` (`s=13`, Intel Arc Pro B70, BF16, stock HF `AutoModelForCausalLM`)** (`data_release/results_public_pkg_qwen3_check.json`):
- `direct_kv_fill.fit`: 72 calibration docs (`835,128` rows) fitted in `375.4s` -> `368.09 MiB` `.safetensors` (`mean_r2_k = 0.7425`, `mean_r2_v = 0.5892`).
- `DirectKVRunner`: `0.0` bitwise short-prompt parity (`N = 512 <= 4096`), matches the paper's 6-domain 32K accuracy (`k2k +1.194` vs. drop-prefix `+4.351`, `KL_all = 0.03697`), and achieves **`1.67x` 32K TTFT** (`5.173s` vs. `8.634s` exact, `tail=4096`) with no custom SDPA kernel.

## 3. Reproduce every number and figure

```bash
pip install numpy matplotlib
make numbers     # data_release/results_*.json -> data_release/verified_numbers.json
make figures     # -> paper/figs/fig1..fig7 (.pdf and .png)
```

`verified_numbers.json` compiles every number quoted in the paper, with bootstrap intervals recomputed from the per-document values, plus a `sources` manifest mapping each section to its raw file. `data_release/README.txt` describes the files: per-experiment JSONs for all six models, per-item RULER outcomes, and the run logs for Inkling-2-Mini and Aion-2.3B.

All seven figures are built from these files only; no GPU or model weights are needed. `make paper` rebuilds the PDF from `paper/main.tex`.

## Layout

```
direct_kv_fill/fit.py              standalone closed-form fitter (CLI: direct-kv-fit)
direct_kv_fill/runner.py           HF dense-model prefill-skipping runner (CLI: direct-kv-run)
direct_kv_fill/structured_calib.py synthetic disjoint structured calibration generator
notebooks/                         self-contained Colab CUDA verification notebook
tests/test_fit_and_run.py          solver parity, oracle-KV runner parity, hybrid & RRR-SVD tests
scripts/                           build_numbers.py, make_figures.py, make_fig5_inkling.py, make_fig6_aion.py
data_release/                      raw result JSONs, logs, verified_numbers.json
paper/                             main.tex, refs.bib, main.pdf, figs/
```

## Citation

```bibtex
@misc{albers2026directkv,
  title  = {Closed-Form Prefill Skipping Across Six Open LLMs: Direct KV Prediction, Normalization Geometry, and Architecture-Aware Hybrids},
  author = {Dario Albers},
  year   = {2026}
}
```

License: Apache-2.0.

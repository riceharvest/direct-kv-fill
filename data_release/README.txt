Raw result files behind the paper's tables (JSON, one per experiment) plus the two B70 run logs for Inkling-2-Mini and Aion-1.0-Instruct-2.3B.
results_*.json: per-experiment summaries and per-document values for Llama-3.1-8B, Qwen3-8B, Qwen2.5-7B, LFM3-1.7B, Inkling-2-Mini, Aion-1.0-Instruct-2.3B.
verified_numbers.json: every number quoted in the paper text, with its source file.
full30_bootstrap_ci.json: Inkling 30x32K bootstrap intervals. results_*ruler*.json: per-item RULER outcomes.
logs/: stdout of the Inkling export+30x32K+TTFT run and the Aion 30x32K+TTFT+Q4_0+RULER run (timings, per-document KL).
gap-filling reruns (2026-11-26): eval_aion_gaps.py / aion_ttft_gaps.py (Aion vscale, AC key gain, postkn, in_raw TTFT), results_gate_lfm3_s15.json (LFM3 s=15 full arm set), lfm3_s15_contrasts.json (paired contrasts for the matrix).

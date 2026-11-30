# Plan v1: two small, fully open models on one RTX 4090 (prepare now, train later)

Status: **preparation**. Nothing is trained yet. Written 2026-11-30. Supersedes the size choice in `LLM_PLAN.md` §1/§6
(0.6B code model) for v1; the rest of `LLM_PLAN.md` (ops, autonomy, teacher) still applies. Data side:
`../mop/DS_SCALE_PLAN.md` §6, `../mop/RECIPE_V0.md`, `../mop/ISSUE_V0_TRAINING.md`. Evidence: zoo catalogue
(`#/recipe`, `#/trends` modern canon, `#/idea/<slug>` evidence, `#/open`).

## 1. The two models
| | **NeuroSlop-Air-dense** | **NeuroSlop-Air-moe** |
|---|---|---|
| Type | dense decoder | sparse MoE decoder |
| Size | **~150M** params | **~1B total / ~0.2B active** (e.g. 16 experts, top-2, + 1 shared expert) |
| Tokens | **~25B** | **~25B** (same data, same order) |
| Training FLOPs | 6·N·D ≈ 2.3e19 | 6·N_active·D ≈ 3e19 |
| 4090 time (est.) | **~4 days** at ~66 eff. TFLOPS | **~6–8 days** (MoE MFU lower, ~30%) |
| Memory | trivial | ~16 GB states (bf16 + fp32 master + Adam) + activations with checkpointing → fits 24 GB |
| Peers to beat (per FLOP) | SmolLM2-135M, Pythia-160M, DataDecide 150M recipes | OLMoE-1B-7B scaled down, Pythia-410M (dense, ~equal active compute) |

Why these sizes: each run finishes in about a week, so we can do it more than once and learn from it. The 150M dense model
sits exactly on the DataDecide arena size (free baselines for 25 data recipes). The MoE uses about the same active
compute as the dense model, so the pair answers a real question with our own data: **does MoE beat dense at equal
compute and equal data at this scale?**

## 2. What "best" means (pre-registered, written before any run)
- **B1 (data):** at the 150M arena size, our data mix beats the Dolma 3 Mix sample and the SmolLM3 stage-1 sample on the
  OLMES macro average outside seed noise, with no loss beyond noise on code (DS_SCALE_PLAN §6 win condition).
- **B2 (per FLOP):** both models sit at or above the frontier of fully open models on the zoo "eval vs training FLOPs"
  plot for their size class.
- **B3 (MoE vs dense):** report the MoE − dense gap at equal active FLOPs, with seeds; either answer is a result.
- **B4 (fully open):** weights, data (or exact reconstruction scripts), code, configs, logs: all public (true-OSS bar).
- **B5 (reproducible):** a stranger reruns the dense model from the repo and lands within seed noise.

## 3. Recipe (from zoo evidence; contested items become arena experiments)
| Choice | Default | Evidence / status |
|---|---|---|
| Norm, activation, position | RMSNorm (pre-norm), SwiGLU, RoPE | modern canon: RMSNorm ~97%, SwiGLU 81–100% of new open models since 2023 (`#/trends`) |
| Attention | GQA (dense), QK-norm | GQA 67→90% of new models 2023–25; MLA only matters at larger KV sizes → not used |
| Embeddings | tied | standard at <1B (SmolLM2) |
| MoE | 16 experts top-2 + 1 shared, aux-loss-free load balancing, router z-loss | DeepSeek-V3 / OLMoE line; MoE 69% of new open models (most are large) — granularity is an **ablation** |
| Optimizer | Muon (matrices) + AdamW (embeddings, norms) | ablate vs AdamW-only on the 60M proxy |
| Schedule | WSD (warmup–stable–decay), decay 10–20% | anytime cooldowns (LLM_PLAN §6) |
| Context | 2K pretrain → 8K in the decay phase | |
| Tokenizer | **arena: OLMo tokenizer** (needed to compare with DataDecide); **main runs: own BPE ~49k** or SmolLM's 49k | decided in P7 by tokens/byte and arena bits-per-byte |
| Data mix (v0) | DCLM-style web base + FineWeb-Edu + Stack-Edu + FineMath (`../mop/RECIPE_V0.md`) | DataDecide: quality-filtered DCLM wins at 150M and 1B; **filter strictness does not transfer across scale** (top-3% wins at 150M, 9th at 1B) |
| Our edge (ablations) | PDF long-docs via OCR, modern machine-text filter, rewrite mid-quality instead of drop, better code mix, best-member dedup | DS_SCALE_PLAN §6 "where we try to win" |
| Post-training | small SFT (open sets) for both; no RL in v1 | |

## 4. Evals (same for both, same as the arena)
OLMES/DataDecide set: MMLU, ARC-E/C, HellaSwag, PIQA, WinoGrande, CSQA, SIQA, OBQA, BoolQ, plus HumanEval, MBPP;
likelihood-based **and** accuracy-based scores; bits-per-byte on held-out web/code/math. Every 1k steps cheap evals
(bpb + 3 tasks), full suite per checkpoint release. 13-gram decontamination report = 0 hits. Results go to zoo
(`obs` + eval_results with source = own run, flagged as ours).

## 5. Compute plan (ryzen 4090, only with the owner's go)
| Step | GPU time (est.) |
|---|---|
| Arena: ~10 data recipes × 3 seeds × 60M (~6B tokens) | ~11 GPU-days |
| Arena: 3–4 finalists × 150M (~15B tokens) | ~10 GPU-days |
| Optimizer / MoE-granularity ablations on 60M | ~3 GPU-days |
| **Dense 150M × 25B** | **~4 days** |
| **MoE 1B-A0.2B × 25B** | **~6–8 days** |
| SFT + evals | ~2 days |
| **Total** | **~5–6 weeks of GPU**, in about a week per block |
The arena can be trimmed (fewer recipes/seeds) if time matters more than the data result.

## 6. Prepare now (no training, no ryzen) — each item has an acceptance test
| # | Work | Acceptance |
|---|---|---|
| P1 | **Training code**: pick nanochat vs OLMo-core (single GPU, MoE support decides; OLMo-core has OLMoE MoE layers). Dense + MoE configs, resumable checkpoints, deterministic seeds, metrics to zoo obs | 10M dense and 30M-total MoE run end to end on the Mac (MPS) for 50M tokens; resume gives identical loss |
| P2 | **Arena configs**: DataDecide 60M/150M configs reproduced exactly; import all DataDecide results (all sizes) into zoo | config diff vs published = 0; zoo shows the 25 recipes × sizes |
| P3 | **Eval harness** (OLMES via lm-eval/olmes) | reproduces SmolLM2-135M and Pythia-160M published scores within noise on the Mac |
| P4 | **Data pipeline** (mop conveyor): extract → heuristics → dedup → decon → mix → tokenize → shards with manifests | 100M-token sample rebuilt bit-for-bit from manifests |
| P5 | **Classifiers**: quality (embedding-based) + modern machine-text detector trained on Haiku labels (subscription) | quality F1 ≥ FineWeb-Edu classifier on a held-out set; detector false-positive rate on 2019 human pages < 5% |
| P6 | **Baseline mixes**: Dolma 3 Mix and SmolLM3 stage-1 sample manifests at exact published proportions | proportions match zoo rows 196 / 417 within 0.1 pp |
| P7 | **Tokenizer** candidates (own 32k/49k vs SmolLM 49k vs OLMo) | tokens/byte per domain, round-trip exact on 10k docs |
| P8 | **Decision table**: every recipe choice → zoo idea page with evidence; contested → arena experiment | table in this file, each row clickable in zoo |
| P9 | **Frontier page** in zoo: eval vs training FLOPs for open models ≤ 2B (dense vs MoE) | our targets placed on it |
| P10 | **ryzen readiness checklist** (env, disk 1.4 TB SSD + 16 TB HDD, power cap, resume after power cut, obs heartbeats) — written, not executed | checklist reviewed with the owner |
| P11 | **Download plan**: ~4–5 TB Common Crawl for the web share (ryzen's link, not the Mac), Stack-Edu, FineMath, peS2o | sizes and sources listed; nothing downloaded on mobile data |

## 7. Order
P1, P3, P6, P8, P9 can start now on the Mac. P2, P7 need small downloads (wifi). P4, P5, P11 need ryzen for scale.
Then: arena (60M) → finalists (150M) → dense main run → MoE main run → SFT → release.

## 8. Risks
- Filter strictness flips between 150M and 1B (DataDecide): keep the MoE run's data choice conservative.
- MoE on one GPU: load-balancing instability and low MFU; mitigate with the 60M MoE proxy first.
- Web data volume: ~4–5 TB download needs ryzen's link; Mac on mobile data must not download.
- Teacher/synthetic data from open-weights-only models (e.g. Qwen) would weaken the fully-open claim: v1 uses no synthetic
  pretraining data; SFT only from open sets.

## 9. Decisions (2026-11-30)
1. **GPU window: 08:00–22:00** on ryzen (~14 GPU-h/day). Runs checkpoint and pause at 22:00, resume at 08:00 (scheduler +
   resume test in P1/P10). Calendar: dense ~7 days, MoE ~10–14 days.
2. **Arena: trimmed** — ~5 data recipes (ours, Dolma 3 sample, SmolLM3 sample, DCLM-baseline, FineWeb-Edu) × 2 seeds at
   60M, then 2 finalists at 150M: ~7 GPU-days ≈ 2 weeks. Full arena (~21 GPU-days) can follow v1.
3. **Weights: GitHub Release assets** of the open sloppylab repo (safetensors; MoE split into < 2 GiB shards; no Git LFS).
4. **Code share: general model, ~12% code** (SmolLM3-like), comparable with the baselines; code-first = later continued training.

## 10. Fast plan (adopted 2026-11-30, owner: "is it possible to make it faster?")
| Change | Effect |
|---|---|
| Arena reuses DataDecide's published baselines (25 recipes × sizes × seeds); we train only ours, the Dolma 3 sample, the SmolLM3 sample: 3 recipes × 2 seeds × 60M (~6B tokens) | arena ~2.3 GPU-days |
| No 150M arena finalists; decide at 60M + DataDecide's measured 60M/150M→1B transfer | −5 GPU-days |
| Main runs **10B tokens** each (judged per FLOP vs the frontier; 150M × 10B = 3× Chinchilla) | dense ~1.6, MoE ~2.8 GPU-days |
| FP8 (torchao, Ada) measured in P1 on the 10M/30M runs; adopt only if loss matches bf16 within noise | ~1.3–1.4× |
Calendar at 08:00–22:00: arena ~4 days, dense ~3 days, MoE ~5 days ≈ **12 days** (≈ 8–9 with FP8; ≈ 5–6 with nights too).
Sections 1 and 5 numbers (25B tokens, full arena) are superseded by this table; B1–B5 unchanged.

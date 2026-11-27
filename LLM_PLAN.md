# LLM_PLAN — our own small code LLM, trained from scratch on one RTX 4090, autonomously for 3 months

Written 2026-11-26 (Opus planning session). Status: **plan, nothing built**.
This is the **single plan for the model**. The other plan in this folder, [BENCH_PLAN.md](../sloppybench/BENCH_PLAN.md), is about verifying
the benchmark numbers in `registry.db`, which is separate work. Labels: **measured** = read from a file or DB on 2026-11-26;
**estimate** = calculation to replace with pilot numbers; **(check)** = verify before relying on it.

---

## 0. Read me first (for the implementing session)

### 0.1 What the owner decided (2026-11-26)
1. **Make our own LLM**: train a small code model **from scratch** (own tokenizer, weights, recipe). This is the main job.
2. **Qwen3.8-27B** (fine-tuned) is the **reference** we measure against and the **teacher** that generates data. Use the **Qwen3.8**
   generation, **not 3.6** (outdated).
3. **Free open-source software only.** No SaaS: W&B, Modal, HF Hub *hosting*, paid APIs and LangChain are all out. Exceptions are D3 in §15.
4. **Own hardware only**: ryzen (RTX 4090). No cloud GPUs.
5. **Separate from rawa.** rawa-play is a **read-only** data source. Add nothing to rawa hosts (RAT Mac, Pi `baby14`) except, at most,
   using the Pi's existing `wake-ryzen`.
6. Must run **unattended ~3 months** and improve itself.

### 0.2 Rules for the implementer
- **Don't power on / wake ryzen without asking the owner** in that session (it's noisy; the owner decides when).
- Work in `~/disk/sloppylab/llm/` (layout §16). Python ≥3.12 with `uv`, one locked env per component. Run scripts the way the repo
  already does (`python3 -I script.py …`). Results go to `~/disk/sloppylab/zoo/runs.db` (SQLite; never deleted by `build.sh`).
- Do the work packages in §12 **in order**. Each has an acceptance test; don't start the next until it passes.
- Every number written into a report says whether it's measured or estimated.
- Decisions D1–D7 (§15) have defaults. Use the default unless the owner answered differently; record the answer in this file.
- `whyds` isn't a git repo yet. **WP0 does `git init`** so everything after it is versioned.

### 0.3 Machines (measured; docs: `~/disk/rawa/rawa-play/docs/RAT/ryzen.md`, `docs/local/ryzen-inference.md`)
| Box | Spec | Role here |
|---|---|---|
| **ryzen** (`ssh ryzen`, via baby14; LAN 192.168.2.15) | Ryzen 9 5950X 16C/32T, 128 GB DDR4, **RTX 4090 24 GB** (power cap 380 W), Samsung 980 PRO 2 TB (1.4 TB free), Seagate 20 TB HDD at `/mnt/github` (16 TB free; has `cloned`, `commoncrawl`), Ubuntu 26.04, kernel 7.0, NVIDIA driver 595, passwordless sudo | everything: data processing, training, teacher, evals, controller |
| baby14 (Pi) | always on; `ssh baby14 wake-ryzen` (WoL, 10–18 h, `--force` otherwise; only after a clean shutdown) | fallback waker only |
| M5 Mac (`rawa-forge`, this machine) | 32 GB | dev; final speed test of the exported model (MLX / llama.cpp) |

Already on ryzen: Ollama (`qwen3.8:27b` Q4_K_M, 96K ctx, 70 tok/s), `~/vllm-test` (vLLM 0.31, `RedHatAI/Qwen3.8-27B-INT4`:
54 tok/s single, **175 tok/s at 4 parallel**, **64K max context per request**), `~/rawa-lora-train` (Unsloth, 2026-07, not inspected),
Postgres 18 with DB `github-crawler` (7 GB), ComfyUI. Missing: Docker (use Podman), gh, Rust/Flutter toolchains.

---

## 1. Goal and honest expectations

**Model `NeuroSlop-Breeze-<YY.WW>`** (naming: github.com/sloppylab/.github profile — tiers Air<Breeze<Gale<Storm<Hurricane, ISO year-week): decoder-only transformer, **~0.6B params, ~85B tokens**, code-first (Rust, Dart, SQL, Python, TS, shell…)
plus some English text and math. Everything reproducible from this repo.

- **Good at (realistic):** fill-in-the-middle **autocomplete** and short function generation, specialised for Rust + Dart;
  hundreds of tok/s on the Mac or the 4090.
- **Not:** an agent that solves rawa issues. Expect roughly StarCoder-1B-class quality (HumanEval-class ~10–20%, estimate),
  far below Qwen3.8-27B. The goal is owning the model and being best-in-class *for its size* on our domain.

### Pre-registered success criteria
| # | Criterion |
|---|---|
| S1 | final model beats **SmolLM2-360M and OpenCoder-1.5B** on rawa-FIM compile-rate, at equal or smaller size |
| S2 | on the eval-vs-training-FLOPs plot, our releases sit **at or above** the open peers' curve |
| S3 | each release beats the previous one on rawa-FIM; the run survives ≥1 crash/power cut with automatic resume |
| S4 | runs as editor autocomplete (Tabby or Continue) on the Mac with p50 latency < 150 ms for a single-line completion |
| S5 | zero eval contamination (13-gram report = 0 hits after filtering) |

---

## 2. Compute budget (estimate)
- 4090 bf16 dense ≈ 165 TFLOPS (registry); at ~40% MFU ≈ **66 TFLOPS** effective.
- 16 weeks × ~22 h/day (needs night runs, D1) ≈ **2,400 GPU-h ≈ 5.7e20 FLOP**. Without nights ≈ 1/3.
- Training ≈ 6·N·D FLOP. For 0.6B: 3.6e9 FLOP/token → ~18k tok/s → **~65M tokens per GPU-hour**.

| Use | GPU-h | Result |
|---|---|---|
| Stage A: proxy ablations + scaling fit | 150 | recipe + final N/D chosen by data |
| Teacher work (eval, QLoRA, synthetic data, quality labels) | 300 | references + ~0.5B synthetic tokens |
| **Stage B: main pretraining run** | **1,500** | **~0.6B × ~85–95B tokens** |
| Cooldown branches (anytime releases) | 150 | 4–5 releases during the run |
| Stage C: long context, FIM midtrain, SFT, small RL | 150 | final model |
| Evals | 150 | |
| **Total** | **~2,400** | |

Chinchilla-optimal for this compute would be ~1.6B × 32B tokens. We pick smaller and over-trained (~140 tokens/param) because a small
model is cheaper to run. Stage A's scaling fit makes the final call between ~0.35B, 0.6B and 1B (D5).

---

## 3. Evals — "how good is it, and is it getting better?" (build first)

### 3.1 During training (every ~1k steps, automatic, cheap)
- **bits-per-byte** on held-out sets: rawa Rust, rawa Dart, public Rust, Dart, Python, SQL, English. Tokenizer-independent; the main signal.
- Monitors: loss spikes, NaN, grad-norm, throughput, GPU temperature (these trigger the robustness rules, §8.4).

### 3.2 On each release (~1–2 GPU-h)
| Suite | Measures | Tool |
|---|---|---|
| **rawa-FIM** (own) | autocomplete on held-out rawa-play files merged after T0: single line, multi-line, function body; exact match + **compiles** (`cargo check` / `dart analyze` with the completion inserted) | own (§3.4) |
| HumanEval+ / MBPP+ | short Python generation, executed | EvalPlus |
| MultiPL-E (Rust + others) | generation in other languages | MultiPL-E |
| SAFIM | syntax-aware FIM on public code | SAFIM |
| CRUXEval-O | code reasoning | CRUXEval |
| HellaSwag, ARC-easy, PIQA | basic language sanity | lm-evaluation-harness |

### 3.3 References (same harness, same settings)
- Ceiling: **Qwen3.8-27B** base and our fine-tune.
- Peers: **SmolLM2-360M, SmolLM2-1.7B, OpenCoder-1.5B, Instella-3B**, plus registry models `minicpm5-2b`, `aion-1.0-instruct-2.3b`, `gemma-4-e4b`.
- Progress plot: every release as eval-vs-training-FLOPs next to the peers.

### 3.4 rawa-FIM construction
- Source: `~/disk/rawa/rawa-play` (private repo → no public model has seen it). **T0** = the day autonomy starts.
  Eval files = `.rs` / `.dart` files added or changed in commits **after T0**, never used for training.
- Sample spans with tree-sitter: a whole line, 2–8 lines, a function body. Prompt = prefix + suffix (≤4K tokens), target = middle.
- Grade: exact match; **compile check**: insert the completion and run `cargo check -p <crate>` / `dart analyze <file>` in a snapshot
  of that commit, with no network. Report both.
- Rust in rawa uses sqlx compile-time checks → Postgres with migrations at that commit, or skip crates needing it (report how many).
- Sanity: gold middle → 100% compile, empty → baseline rate, re-runs identical (greedy decoding).

### 3.5 Gates before any long run
The harness reproduces a peer's published score within error bars; the rawa-FIM sanity checks hold; evals are deterministic.

---

## 4. Datasets — what they are and how we build them

### 4.1 What "the dataset" is: five different things
| # | Set | Contents | Size | Used in |
|---|---|---|---|---|
| 1 | **Pretraining corpus** | raw documents (code files, web pages, math), no labels: the model predicts the next token | **~85B tokens** (~340 GB text) | Stage B |
| 2 | **Cooldown set** | the best few % of #1 + teacher synthetic data | ~2–5B | cooldown branches, final cooldown |
| 3 | **SFT set** | instruction → ideal answer, chat format | 50–200k examples | Stage C |
| 4 | **RL set** | problems + unit tests that check answers | 5–20k | Stage C |
| 5 | **Eval sets** | held out, **never** trained on | thousands of items | §3 |

**One example.** A Rust file becomes a document; files of one repo are concatenated in dependency order:
```
<repo_name>tokio-rs/axum<file_sep>axum/src/routing/mod.rs
//! Routing between [`Service`]s and handlers.
pub struct Router<S = ()> { ... }
```
~50% of code documents are turned into **fill-in-the-middle** form on the fly (so the FIM rate is a training setting, not baked into the data):
```
<fim_prefix>fn add(a: i32, b: i32) -> i32 {\n    <fim_suffix>\n}<fim_middle>a + b
```
Tokenized documents are packed into **shards**: flat `uint16` files (~100M tokens, ~200 MB each), plus an index and a sha256.
The **mixture** is a YAML of weights per source; the loader samples by weight deterministically, so the mix can change mid-run with no re-tokenizing.

### 4.2 We mostly select and mix, not crawl
| Source | What | Size | Licence / terms | Notes |
|---|---|---|---|---|
| **Stack-Edu** (`HuggingFaceTB/stack-edu`) | educational code filtered from The Stack v2 (SmolLM2 recipe) | **125B tokens**, 15 languages incl. Rust, SQL, Shell, TS, Python, Markdown | inherits The Stack v2 terms | **no Dart**; backbone of the code share |
| The Stack v2 / StarCoder2 data | permissive code, 600+ languages | (check) | per-file licences + terms | **Dart** + extra Rust only; contents via Software Heritage (check access) |
| OpenCoder data (RefineCode, annealing corpus, SFT) | fully open code-LLM data | RefineCode ~960B (paper) | open (check which parts are downloadable) | annealing → cooldown, SFT → Stage C |
| Common Corpus (Pleias), code part | uncopyrighted / permissive only | ~283B code tokens | permissive | extra code |
| FineWeb-Edu | educational English web | 1.3T; use `sample-100BT` | ODC-By | text |
| FineMath | math pages | tens of B | ODC-By | math |
| Dolmino / Olmo 3 mid-training mixes | high-quality cooldown mixes | B-scale | ODC-By | cooldown candidates |

### 4.3 What we build ourselves (Rust and Dart live here)
| Source | How |
|---|---|
| **crates.io** | latest version of every crate: `.crate` tarballs from static.crates.io via the public index; licence from `Cargo.toml`; rate-limited, resumable |
| **pub.dev** | Dart/Flutter package archives via the pub API; licence from `LICENSE` / `pubspec.yaml` |
| `ryzen:/mnt/github/cloned`, Postgres `github-crawler` | inventory first (contents unknown); permissive repos only |
| **Teacher synthetic** (§9) | explained examples, exercises + tests, Rust/Dart idioms, FIM pairs; **kept only if it compiles / tests pass** |
| rawa-play | **eval only** by default (D2: it's largely Claude-written; using it for training is the owner's call) |

### 4.4 Build pipeline (ryzen CPU, 32 threads; GPU stays free)
| Step | What | Tool | Output |
|---|---|---|---|
| 1 | Inventory: sources, sizes, licences → `llm/data/sources.yaml` | — | source registry |
| 2 | Download to HDD `/mnt/github/llm-raw/` (resumable) | `huggingface-cli`, `datasets`, own crates.io / pub.dev downloaders | ~1.5–3 TB raw |
| 3 | Normalise to one schema `id, source, repo, path, lang, licence, text, sha256` | datatrove | parquet |
| 4 | Licence filter: keep MIT/Apache/BSD/ISC/MPL/CC0/Unlicense, drop unknown | askalono / SPDX | permissive docs |
| 5 | Junk filter: generated (`*.g.dart`, `*.freezed.dart`, `*.pb.rs`), lock files, minified, vendored, huge, low alnum ratio | datatrove + own rules | clean docs |
| 6 | Dedup: exact sha256, then MinHash LSH (5-grams, Jaccard ≥ 0.7) across **all** sources | datatrove | unique docs |
| 7 | Quality: teacher labels ~50k files 0–5 → train a small classifier → score everything | vLLM + small embedding model / fastText | `quality` column |
| 8 | Decontaminate: drop docs sharing a 13-gram with any eval item | own n-gram index | contamination report |
| 9 | Secrets / PII scrub | gitleaks / detect-secrets patterns | scrubbed docs |
| 10 | Repo grouping + `<repo_name>`/`<file_sep>` headers, dependency order | own | repo documents |
| 11 | Train the tokenizer on a ~10 GB sample of the final mix (§5) | HF `tokenizers` / rustbpe | `tokenizer.json` |
| 12 | Tokenise → `uint16` shards per source + sha256 manifest | own, multi-process | ~170 GB on NVMe |
| 13 | Held-out validation shards per domain, split **by repo** | own | val shards |
| 14 | Data report: tokens per source/language, dedup rates, quality histograms, contamination, licences | own → HTML | `llm/data/report.html` |
Every step writes a new directory with a manifest, so a fix re-runs from that step, not from scratch.

### 4.5 Starting mixture (Stage A decides the final one)
| Share | Source | Tokens in 85B | Epochs |
|---|---|---|---|
| 38% | Stack-Edu (upweight Rust/SQL/Shell/TS/Python) | ~32B | ~0.3 |
| 8% | crates.io Rust | ~7B | ~1–3 |
| 5% | pub.dev + Stack v2 Dart | ~4B | ~2–4 |
| 7% | other code (Common Corpus, Stack v2 extras, cloned repos) | ~6B | ≤1 |
| 3% | code docs / READMEs / Markdown (permissive) | ~2.5B | 1–2 |
| 27% | FineWeb-Edu | ~23B | <1 |
| 6% | FineMath | ~5B | <1 |
| 6% | cooldown only: OpenCoder annealing, Dolmino, teacher synthetic | ~5B | 2–4 |
Up to ~4 epochs of repeated data costs little; beyond that, add sources.

### 4.6 SFT and RL sets
| Set | Sources | Format |
|---|---|---|
| SFT general | smoltalk, OpenCoder SFT stage 1/2, Olmo 3 / Tülu SFT mixes | `{"messages":[{"role":"user",…},{"role":"assistant",…}]}` |
| SFT Rust/Dart | teacher: explain / fix / write test / refactor on crates.io and pub.dev code; kept only if it compiles and tests pass | same |
| RL | teacher problems + hidden tests (`cargo test`, `dart test`, Python); mutation-repair tasks (cargo-mutants on crates) | `{prompt, tests, language}`; reward = tests pass |

### 4.7 Disk and bandwidth
Raw ~1.5–3 TB → HDD. Tokenised ~170 GB → NVMe. Bandwidth unknown: 2 TB ≈ 2 days at 100 Mbit/s, ≈ 5 h at 1 Gbit/s. Start downloads in WP2.

---

## 5. Tokenizer (own)
BPE, ~49k vocab (small embedding table for a 0.6B model); digits split; whitespace runs kept (indentation); special tokens
`<fim_prefix> <fim_suffix> <fim_middle> <fim_pad> <repo_name> <file_sep> <|endoftext|>` + chat tokens for SFT. Acceptance: tokens/byte per
language reported, round-trip exact on 10k random files. (Reusing Qwen's ~150k tokenizer would allow logit distillation, but costs ~0.2B
params of embeddings at this size; default is our own + text-level distillation.)

---

## 6. Model and recipe (defaults; Stage A may change them)
| Item | Default | Ablated |
|---|---|---|
| Architecture | Llama-style: RMSNorm, SwiGLU, RoPE, GQA, QK-norm, tied embeddings | depth/width, GQA ratio, RoPE base |
| Size | ~0.6B (e.g. 24 layers × 1536) | 0.35B / 0.6B / 1B |
| Context | 4K pretraining → 16–32K in Stage C | — |
| Objective | next token + FIM on ~50% of code docs (PSM/SPM) | FIM rate |
| Optimiser | Muon (matrices) + AdamW (embeddings, norms) | vs AdamW only |
| LR schedule | **WSD** (warmup–stable–decay) | decay length |
| Precision | bf16, `torch.compile`, SDPA/FlashAttention | FP8 via torchao (Ada supports it; maybe ~1.3–1.5×, risky) |
| Memory | 0.6B full training state ≈ 10 GB + activations (activation checkpointing) → fits 24 GB | micro-batch size |
**Why WSD:** the stable phase can run as long as there's compute, and a short decay branch ("cooldown") produces a finished model at any
point without stopping the main run. That's the basis of anytime releases and in-flight self-improvement (§8.3).

---

## 7. Training code
Start from **nanochat** (MIT; tokenizer → pretrain → midtrain → SFT → RL → eval in one small codebase), scaled down to one GPU.
Harden it for 3 months: resumable data-loader position inside the checkpoint, checkpoint every 30–60 min, deterministic seeds,
per-domain validation, structured metrics into `runs.db`. Fallback if nanochat fights single-GPU use: litgpt (Apache-2.0).

---

## 8. Autonomous, self-improving loop

### 8.1 Stage A: automatic recipe search (~150 GPU-h)
- Proxy runs: 30–150M params, 1–3B tokens, ~1–3 h each, all scored on bits-per-byte + a small rawa-FIM.
- Search: mixture weights, quality threshold, FIM rate, tokenizer variant, depth/width, optimiser, LR (Optuna, bounded).
- **Mixture by regression (RegMix-style):** fit "mixture → target loss" over the proxy runs, pick the predicted best. Deterministic.
- **Scaling fit:** 3–4 sizes on the best recipe → loss-vs-compute → final N and D for the 1,500 GPU-h budget.

### 8.2 Stage B: main run
One long, resumable job. It yields the GPU only to scheduled evals, cooldown branches and teacher jobs.

### 8.3 Self-improvement during the run (every ~2 weeks)
1. Take the latest stable checkpoint.
2. Launch 2–3 **cooldown branches** (~1–2% of tokens so far each) with different high-quality mixes: more synthetic, more Rust/Dart, more FIM.
3. Evaluate (§3.2). The best is the **release** (`rawa-0-r1`, `r2`, …), exported to GGUF.
4. Feedback: domains whose bits-per-byte improve slowest get more weight in the next trunk segment, within fixed bounds
   (no domain below ½× or above 2× its Stage A weight).
5. The release's failure analysis (failed rawa-FIM cases, compile-error types) picks what the teacher generates next.

### 8.4 Robustness
| Event | Automatic response |
|---|---|
| Loss spike (z > 4) or NaN | roll back to previous checkpoint, skip that shard, LR × 0.8 for 1k steps; 3 in a day → pause + alert |
| Crash / power cut / reboot | systemd auto-resume from the last checkpoint (last 3 on NVMe, every 10th on HDD) |
| Throughput −20% or GPU > 83 °C | alert; > 87 °C → lower the power limit |
| Disk > 85% | prune non-release checkpoints, alert |
| Release regresses | not promoted; trunk continues; flagged in the report |
| bits-per-byte flat for 2 weeks | stop branch experiments, keep the trunk, alert |

### 8.5 Who decides
- **Controller** (plain Python, deterministic): job queue, GPU scheduling, rollback, promotion, budget in `runs.db`.
- **Local research agent** (teacher model in opencode), weekly: may only choose cooldown mixes and teacher topics within a `jsonschema`.
  It can't touch evals, held-out data, the controller or the trunk recipe outside the bounds.
- **Owner:** weekly HTML report; alerts on release, pause or failure (ntfy over Tailscale, D3).

### 8.6 Unattended-ops checklist (done in WP0 with the owner)
BIOS power-on after AC loss + RTC wake; `apt-mark hold` NVIDIA driver / CUDA / kernel; unattended-upgrades security only; smartmontools
with weekly SMART; journald size cap; UPS if available; backups (restic) of `runs.db` + releases to HDD + a second disk; pulled-plug test.

---

## 9. Teacher and fully open models

### 9.1 Open-weights vs fully open
Qwen3.8, DeepSeek, Gemma: **open weights**. You can run them, but training data and pipeline are secret.
**Fully open**: weights + data + code. Only these are "100% OSS".

| Model | By | Sizes | Licence | Use for us |
|---|---|---|---|---|
| **Olmo 3** (Nov 2025) | Ai2 | 7B, 32B | Apache-2.0 | strongest fully open; **32B = 100%-open teacher candidate**; Dolma 3 / Dolmino data |
| **SmolLM2 / SmolLM3** | Hugging Face | 135M–1.7B; 3B | Apache-2.0 | **closest to our project**; main peer; their datasets are ours |
| **OpenCoder** | INF / M-A-P | 1.5B, 8B | open (check) | fully open code LLM; peer (1.5B), code teacher candidate (8B), data |
| **Instella / Instella-MoE** | AMD | 3B; 16B-A2.8B (2026) | open | MoE is fast enough as a teacher on a 4090 |
| **Apertus 1.5** (Jul 2026) | Swiss AI | 8B, 70B | Apache-2.0 | fully open |
| **Marin** | Stanford | 8B, 32B | Apache-2.0 | fully open, documented experiments |
| **LLM360 K2 / Amber** | LLM360 | 65B / 7B | Apache-2.0 | fully open; too big for us |
| StarCoder2 | BigCode | 3–15B | OpenRAIL-M (not OSI) | open data, reference only |
| nanochat | Karpathy | small | MIT | our training skeleton |
These dates and licences come from web search on 2026-11-26; confirm on each model page before downloading.

### 9.2 Teacher tasks (~300 GPU-h)
| Step | What | GPU-h |
|---|---|---|
| T1 | Evaluate the teacher candidates on §3.2: Qwen3.8-27B vs a fully open one (Olmo 3 32B / OpenCoder-8B / Instella-MoE) → D7 | ~15 |
| T2 | QLoRA (Unsloth) on permissive Rust/Dart (crates.io, pub.dev) → better domain teacher | ~20–40 |
| T3 | Synthetic data in vLLM (INT4, short contexts, batched; ~600 tok/s aggregate is an estimate vs 175 measured at 4 parallel): explanations, exercises + tests (kept only if they pass), idioms, FIM pairs | ~250 → **~0.5B tokens** |
| T4 | Quality labels: ~50k files scored 0–5 (§4.4 step 7) | ~10 |
| T5 | SFT + RL data for Stage C (verified by execution) | in T3 |
The teacher's throughput is the scarce resource: ~0.5B tokens is <1% of pretraining, so spend it on cooldowns and SFT, where it matters most.

---

## 10. Stage C: finishing (last ~2 weeks)
1. Final cooldown on the best mix.
2. Long context 4K → 16–32K: RoPE base change + ~2–3B tokens of repo-level documents.
3. FIM midtraining with repo context.
4. SFT (§4.6); small GRPO on unit-test tasks (short episodes, cheap at 0.6B).
5. Export safetensors + GGUF + MLX; serve as autocomplete via Tabby or Continue; speed test on the Mac (S4).
6. Model card: data, recipe, compute, evals, limits.

---

## 11. Stack (free OSS)
| Layer | Tools |
|---|---|
| Training | PyTorch, `torch.compile`, SDPA/FlashAttention, nanochat (skeleton), litgpt (fallback), Muon/AdamW, torchao (FP8 ablation) |
| Data | datatrove, HF `datasets` (library), askalono, gitleaks patterns, tree-sitter, own crates.io / pub.dev downloaders |
| Tokenizer | HF `tokenizers` or rustbpe |
| Teacher | vLLM, Unsloth + TRL + PEFT + bitsandbytes |
| Evals | EvalPlus, MultiPL-E, SAFIM, CRUXEval, lm-evaluation-harness, own rawa-FIM; rustup (1.99) + Flutter/Dart for compile checks; Podman rootless, no network |
| Search | Optuna, own RegMix-style regression |
| Tracking | `runs.db` (SQLite), MLflow (curves), static HTML weekly report |
| Ops | systemd (auto-resume, timers), `rtcwake`, Prometheus + node_exporter + DCGM exporter, smartmontools, restic, ntfy |
| Deploy | llama.cpp (GGUF), mlx-lm, Tabby or Continue |
| Not used | LangChain (no LLM app here), Langfuse (heavy; MLflow is enough), DeepEval (execution is ground truth), W&B / any SaaS |

---

## 12. Work packages (implement in order; each ends with its acceptance test)

| WP | Where | Task | Acceptance |
|---|---|---|---|
| **WP0** | Mac + ryzen (owner present) | `git init` whyds; ops checklist §8.6; install uv, Podman, rustup 1.99, Flutter (fvm), smartmontools, Prometheus exporters; inventory `/mnt/github/cloned` + `github-crawler` | pulled-plug test: ryzen powers on and the test job resumes; inventory written to `llm/data/sources.yaml` |
| **WP1** | ryzen | `runs.db` schema for runs/evals/releases (extend BENCH_PLAN §6 tables or add `llm_*` tables); controller skeleton (queue, GPU lock, budget, systemd units, ntfy) | dummy GPU job runs, is killed by reboot, resumes; report page renders |
| **WP2** | ryzen CPU | Data pipeline steps 1–6 (§4.4) for Stack-Edu, FineWeb-Edu sample-100BT, FineMath, crates.io, pub.dev; downloads resumable | data report: tokens per source after dedup; licence table; no unknown licences |
| **WP3** | ryzen | Eval harness: EvalPlus, MultiPL-E, SAFIM, CRUXEval, lm-eval guard; **rawa-FIM** builder + compile grader (§3.4) | a peer (SmolLM2-360M) reproduces its published HumanEval within error bars; rawa-FIM gold = 100%, deterministic re-runs |
| **WP4** | ryzen GPU | Teacher T1 (D7) + reference scores of peers and Qwen3.8-27B | reference table in the report |
| **WP5** | ryzen | Data pipeline steps 7–14: quality classifier (teacher labels), decontamination, secrets, repo grouping, tokenizer, shards | contamination report = 0 hits; tokenizer round-trip exact; shards + manifest verified by sha256 |
| **WP6** | ryzen GPU | Training code from nanochat: model (§6), FIM loader, WSD, Muon, resume, rollback, per-domain bits-per-byte | 50M-param run on 1B tokens: loss curve sane, kill-and-resume gives an identical next-step loss |
| **WP7** | ryzen GPU | Stage A (§8.1): proxy sweeps, RegMix mixture, scaling fit → **frozen recipe file** | written recipe + predicted final loss with an interval |
| **WP8** | ryzen GPU | Teacher T2–T3 starts (synthetic data, verified) in GPU slots between proxy runs | ≥100M verified synthetic tokens; pass-rate stats |
| **WP9** | ryzen GPU (owner watching ~1 week) | **Start Stage B**; resume + rollback tests mid-run; first eval cycle | 7 days stable; loss on the predicted curve |
| **WP10** | autonomous | Cooldown branches + releases every ~2 weeks (§8.3); weekly report; research agent with schema | first release r1 beats peers' curve or the report says why not |
| **WP11** | autonomous | Stage C (§10) | final model meets S1–S5 or the report says which failed |
| **WP12** | Mac | Export, Tabby/Continue setup, model card | S4 measured |

---

## 13. Timeline (16 weeks: ~4 with owner, ~12 unattended)
| Week | WPs |
|---|---|
| 0 | WP0, WP1 |
| 1 | WP2 (downloads run for days), WP3 |
| 2 | WP4, WP5, WP6 |
| 3 | WP7, WP8 |
| 4 | WP9 (owner watching) |
| 5–14 | WP10 (unattended) |
| 15–16 | WP11, WP12 |

---

## 14. Risks
| Risk | Mitigation |
|---|---|
| No night runs (D1) → ~1/3 compute | Stage A picks ~0.35B on ~50B tokens instead; the plan still works |
| Too little public Rust/Dart | crates.io + pub.dev, ≤4 epochs, synthetic data, cloned repos |
| Instability over weeks | WSD, QK-norm, rollback rules, frequent checkpoints |
| Silent data bugs | sha256 manifests, per-shard loss outliers, per-domain validation |
| Contamination | 13-gram decontamination; rawa-FIM is private and temporally held out |
| Teacher too slow | spend synthetic tokens only on cooldowns/SFT; consider Instella-MoE or a small Qwen3.8 MoE if one exists |
| Hardware failure / power | BIOS auto-on, RTC wake, Pi fallback, backups, auto-resume |
| Weak absolute quality | expected; success is per-FLOP vs peers + usefulness as rawa autocomplete |

---

## 15. Decisions (record answers here)
| # | Question | Default | Answer |
|---|---|---|---|
| D1 | Night runs on ryzen while the owner is away (noise, ~0.4 kW, ~3× compute) | yes, 24/7 | |
| D2 | May rawa-play code (largely written by Claude agents) be **training** data, given Anthropic's terms on using outputs to build models? Owner's call | eval only (rawa-FIM) | |
| D3 | Exceptions to OSS-only: downloading datasets/weights from Hugging Face, read-only GitHub token if needed, Tailscale to reach reports | yes | |
| D4 | Leave date (sets T0 and the unattended weeks) | 4 weeks from start | |
| D5 | Model size: Stage A chooses (0.35B / 0.6B / 1B) or fixed now | Stage A chooses | |
| D6 | This project owns the GPU 24/7, except 05:00–06:00 for rawa's i18n Ollama jobs | yes | |
| D7 | Teacher: Qwen3.8-27B (best code, open weights) or 100%-open (Olmo 3 32B / OpenCoder-8B / Instella-MoE) | measure both in WP4; take the 100%-open one if within ~10 pts on code evals | |

---

## 16. Layout (`~/disk/sloppylab`)
```
README.md            index
db/                  registry + ../sloppybench/BENCH_PLAN.md + this file; runs.db
llm/
  data/              sources.yaml, downloaders, datatrove configs, quality classifier, decontam, manifests, report
  tokenizer/         training, vocab, tests
  model/             architecture, configs (proxy + final), training loop (from nanochat), resume, rollback
  evals/             suite runners, rawa-FIM builder + grader, reference scores
  teacher/           eval, QLoRA, generation jobs, verification
  controller/        queue, GPU lock, budget, branches, promotion, monitors, systemd units
  report/            weekly HTML
```

---

## Appendix A. Later, optional: a local coding *agent* on Qwen3.8 for rawa (from the earlier draft)
Not part of this plan's scope; kept because the facts were expensive to gather.
- rawa-play (measured): private; Rust (5,952 files, 141 crates, toolchain 1.99) + Dart (3,552); Scala deleted 2026-11-09; 4,574 merged PRs;
  ~117 merged per day lately; ~15.5k Rust test attributes, 2,649 Dart test files.
- RAT flash lane: `scripts/rat/flash_solve.py` runs opencode with `FLASH_MODEL=opencode-go/deepseek-v4.1-flash`; `flash_replay.py` replays an
  issue from its base commit with the same prompt; the lane is off (`flash-lane.conf`). Ledger `~/.rat/flash-ledger.jsonl` (measured):
  360 runs, 86% ok; 195 merged / 19 closed PRs `writer:deepseek-flash@4.1`; context per turn p50 53K / p90 126K; turns p50 34.
- Idea: benchmark = replay merged PRs from their base commit, grade with the PR's own tests. Sandbox must be a snapshot with **no git history**
  and **no network**. A local model would be served as an OpenAI-compatible endpoint that rawa's opencode config could point at later.

## Appendix B. Sources (web, 2026-11-26)
[Olmo 3 overview](https://cameronrwolfe.substack.com/p/olmo-3) · [OLMo 2](https://arxiv.org/pdf/2501.00656) · [SmolLM2](https://arxiv.org/pdf/2502.02737) ·
[Stack-Edu](https://huggingface.co/datasets/HuggingFaceTB/stack-edu) · [OpenCoder](https://arxiv.org/html/2411.04905) · [Instella](https://arxiv.org/pdf/2511.10628) ·
[Instella-MoE](https://arxiv.org/pdf/2609.00791) · [Apertus](https://en.wikipedia.org/wiki/Apertus_(LLM)) · [LLM360 K2](https://arxiv.org/pdf/2501.07124) ·
[Common Corpus](https://arxiv.org/html/2506.01732v3) · [Open Language Models lecture](https://natolambert.com/slides/2026/harvard/lecture.pdf)

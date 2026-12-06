#set page(margin: 1.2in)
#set text(font: "DejaVu Sans", size: 11pt)
#set heading(numbering: "1.")

#align(center)[#text(size: 24pt, weight: "bold")[GRPO for Small Language Models]]
#align(center)[#text(size: 14pt)[Group Relative Policy Optimization on DeepMath-103K]]

#line(length: 100%, stroke: 1pt)
#v(1em)

#outline()

#v(1em)

= Project Overview

This codebase implements *Group Relative Policy Optimization (GRPO)* — a reinforcement learning technique from the DeepSeek-R1 lineage — to fine-tune small language models (0.5B–1B parameters) on mathematical reasoning tasks. It compares multiple GRPO loss variants on the DeepMath-103K dataset, scaling from local CPU debugging to massively parallel hyperparameter sweeps on Modal GPUs.

= Key Components

== Core RL Logic

- *train_grpo.py* — The primary training script. Parses CLI args and YAML configs, loads a HuggingFace dataset, selects a reward function, creates a HuggingFace `GRPOTrainer`, and runs training. Supports LoRA (PEFT), multiple loss variants, gradient checkpointing, mixed precision, and vLLM generation.

- *eval_grpo.py* — Standalone evaluation for both baseline and GRPO-tuned models. Generates completions on a test set and computes accuracy/format metrics. Outputs `metrics.json` and `predictions.jsonl`.

- *reward_fns.py* — Reward (scoring) functions used during training and evaluation:

  ```
  accuracy_reward         — exact match
  robust_accuracy_reward  — flexible boxed answer matching
  format_reward           — binary boxed format check
  accuracy_format_reward  — 80% accuracy + 20% format
  ```

- *grpo_config.py* — Single `TrainingConfig` dataclass with all hyperparameter defaults (model, dataset, loss type, reward function, LoRA config).

== Pipeline Orchestration

Located in the `pipeline/` module:

- *runner.py* — The heart of experiment management. Runs the full baseline, train, tuned eval, compare workflow for each (model, loss_type) combination. Logs every run into a `manifest.json` and aggregates results into a leaderboard.

- *reporter.py* — Comparison/reporting module. Computes accuracy/format deltas and outputs comparison JSON, markdown summaries, and CSV leaderboards.

- *config.py* — `PrelimConfig` dataclass defining pipeline-level parameters (models, dataset splits, loss variants to sweep, parallel execution settings).

== Cloud Dispatch

- *modal_train.py* — Modal cloud entrypoint. Reads a sweep YAML config, extracts all (model, loss_type) combinations, and dispatches them concurrently to separate Modal GPU (A10G) containers. Each container runs the pipeline as a subprocess, writing results to a shared persistent volume at `/workspace/outputs`.

== Visual Analytics

- *ui/app.py* — Streamlit frontend with panels for browsing experiment results, viewing a leaderboard, and an interactive prompt playground.

- *ui/core.py* — Backend data loading: scans `outputs/` for experiment directories, reads manifest/metrics JSON, and loads models with auto PEFT adapter detection.

= GRPO Loss Variants

#table(
  columns: (auto, auto),
  [], [],
  [*Variant*], [*Description*],
  [GRPO], [Standard group-relative policy optimization],
  [DAPO], [Dynamic sampling — more stable than vanilla GRPO],
  [DR_GRPO], [Disentangled regularization variant],
  [BNP], [Bayesian non-parametric variant],
  [CISPO], [Contrastive importance sampling],
  [SAPO], [Scale-adaptive advantage],
  [LUSPO], [Learned update scaling],
  [VESPO], [Variance-exploding baseline],
)

Empirical findings from `training_notes.md` show *DAPO is more stable than GRPO* — it prevents accuracy degradation that standard GRPO sometimes causes (likely due to reward hacking on the format signal).

= Data Flow

```
YAML Configs
    |
    v
pipeline/runner.py  -->  eval baseline
    |                     (eval_grpo.py)
    |
    |--  train GRPO per model/loss
    |      (train_grpo.py -> trl.GRPOTrainer -> reward_fns.py)
    |
    |--  eval tuned model
    |      (eval_grpo.py)
    |
    +--  compare baseline vs tuned
           (pipeline/reporter.py)
              |
              v
         output/manifest.json, leaderboard.csv,
         summary.md, metrics.json
```

= Architecture Decisions

- *LoRA by default* — Targets all linear projection layers (`q_proj` through `gate_proj`) with `r=16`, `alpha=32` to keep memory usage low.

- *Context length critical* — DeepMath requires chain-of-thought reasoning. A `max_completion_length` of 768–1024 tokens is needed; 512 tokens causes 65% truncation for Qwen 0.5B and 99.5% for Gemma 1B.

- *Acceleration* — Training uses HuggingFace `accelerate` and optionally `vLLM` for faster generation during training.

- *Auto-resume* — Supports checkpoint-based auto-resume and graceful SIGTERM/SIGINT handling.

= CLI Entrypoints

#table(
  columns: (auto, auto, auto),
  [], [], [],
  [*Command*], [*Entrypoint*], [*Purpose*],
  [`grpo-train`], [`train_grpo:main`], [Single GRPO training job],
  [`grpo-eval`], [`eval_grpo:main`], [Model evaluation],
  [`grpo-prelim`], [`run_prelim:main`], [Full pipeline],
  [`grpo-compare`], [`compare_runs:main`], [Compare two evaluation runs],
)

Usage via `uv run python run_prelim.py` or shell scripts like `scripts/run_smoke.sh`, `scripts/run_prelim.sh`, and `scripts/run_ui.sh`.

= Key Findings

- #rect(fill: rgb(0, 180, 255).lighten(80%))[DAPO is the recommended loss function] — it provides the most stable improvements in mathematical reasoning accuracy.

- Parallel GPU execution requires `CUDA_VISIBLE_DEVICES` isolation to prevent OOM crashes.

- Checkpoints and evaluation artifacts are written to `outputs/`, which is mounted as a persistent Modal volume in cloud runs.

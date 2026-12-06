# Project Insights: Reinforcement Learning for Small Language Models

This document tells the story of our engineering journey to train small language models (like Qwen 0.5B and Gemma 1B) on complex mathematical reasoning tasks using Reinforcement Learning (RL). 

## 1. The Approach: GRPO vs DAPO

In standard RLHF (Reinforcement Learning from Human Feedback), algorithms like PPO (Proximal Policy Optimization) are the industry standard. However, PPO is computationally expensive because it requires loading a separate "Value Model" into memory to estimate baseline rewards.

For this project, we explored **GRPO** and **DAPO** to train our models efficiently under severe hardware and budget constraints:

* **GRPO (Group Relative Policy Optimization):** Instead of using a separate value model, GRPO samples multiple generations (e.g., 4 or 8) for the exact same prompt. It evaluates all of them, computes the average score, and uses that average as the baseline. Generations that score *above* the group average are reinforced positively, while those *below* are penalized.
* **DAPO (Direct Advantage Preference Optimization):** DAPO is an alternative formulation designed specifically to act as a stronger regularizer. Its goal is to stabilize training and prevent "reward hacking"—a common failure mode in RL where the model finds a way to get a high reward without actually solving the underlying problem.

Our objective was to run a true apples-to-apples ablation study on the `DeepMath-103K` dataset, rewarding the models for correctly formatting their answers (inside a `\boxed{}` tag) and for getting the mathematically correct answer.

---

## 2. The Roadblocks Encountered

### Roadblock 1: The Parallel Execution Trap
Early in the project, we attempted to rapidly evaluate multiple models by running parallel child processes on our cloud GPUs. Without strict `CUDA_VISIBLE_DEVICES` isolation, the models immediately clashed over VRAM and Accelerate ports. The Qwen model OOM-crashed instantly, leaving only Gemma to train. This forced us to rethink our pipeline dispatcher and switch to a more resilient cloud-native execution model (Modal).

### Roadblock 2: Constrained Compute vs. Ambitious Goals
Operating on a strict $30 budget meant we couldn't just throw A100s at the problem indefinitely. We had to optimize the stack aggressively:
* We shifted from standard HuggingFace generation to **vLLM** for rollouts, netting a ~3x speedup.
* We enabled **Gradient Checkpointing** and **LoRA** (Parameter-Efficient Fine-Tuning) targeting the attention modules, cutting memory usage enough to drop down from $3.20/hr A100s to **$1.10/hr A10G** GPUs.
* We built a highly parallelized concurrent runner (`modal_train.py`) that spun up 4 containers simultaneously to maximize wall-clock efficiency.

### Roadblock 3: The "Truncation Wall"
Our biggest analytical breakthrough came during our 100-step pre-sweep. We initially set the `max_completion_length` to 512 tokens to save memory. 
However, DeepMath requires step-by-step Chain-of-Thought (CoT) reasoning. The results were catastrophic:
* **Gemma 1B** suffered a **99.5% truncation rate**. It hit the 512-token ceiling every single time before it could write `\boxed{answer}`. Zero reward meant zero learning.
* **Qwen 0.5B** was slightly more concise, but still suffered a **65% truncation rate**. 

![Truncation Wall](context_impact.png)

*Insight: You cannot optimize a policy if the environment (context length) physically prevents the agent from reaching the goal state.*

---

## 3. Overcoming the Bottlenecks & Final Results

Armed with the pre-sweep data, we pivoted. We dropped Gemma (which required massive, expensive context lengths just to format properly) and doubled down on Qwen 0.5B. We expanded the context length to **768 tokens** and pushed the training to 250 steps.

The results were immediate: simply giving Qwen enough room to breathe nearly doubled its baseline accuracy (from 5.5% to 9.4%) and dropped truncation rates to a manageable 37%.

### The Reward Hacking Phenomenon

With the truncation wall removed, we finally got a clear signal comparing GRPO and DAPO. 

![Reward Hacking](reward_hacking.png)

The data revealed a classic RL phenomenon in early-stage training: **Reward Hacking**.
* **Standard GRPO** learned how to cheat. Its format success rate climbed (from 61.8% to 63.2%), but its actual mathematical accuracy regressed (9.4% down to 8.8%). The model learned that outputting *any* `\boxed{}` tag gave it partial points, so it began sacrificing logic for formatting.
* **DAPO**, designed specifically for stability, acted as a robust regularizer. It entirely prevented the accuracy degradation, holding the baseline performance steady (9.4%) while still navigating the formatting constraints safely.

## 4. Conclusion

Training reasoning models requires delicate balancing of hardware constraints and mathematical objectives. If the context window is too small, models face the "Truncation Wall" and learn nothing. If the loss function is too naive, models will "Reward Hack" and prioritize formatting over logic.

By diagnosing our hardware constraints, migrating to an optimized A10G Modal pipeline, and identifying the truncation bottleneck, we were able to prove that under tight step constraints, **DAPO acts as a superior regularizer compared to standard GRPO**, preserving reasoning capabilities while still optimizing for human-aligned formatting.
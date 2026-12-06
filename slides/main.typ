#import "@local/amrita-ppt:0.2.0": *
#import "@preview/fletcher:0.5.5" as fletcher: diagram, node, edge

#show: slides.with(
  title: "A Comparative Analysis Of Post-Training Optimization Methods For Small Language Models",
    subtitle: "Presented By Group 02",
  authors: (
      (name: "Adithya Nair", email: ""),
      (name: "Avighna Reddy Katipally", email: ""),
      (name: "Kausik Muthukumar", email: ""),
      (name: "P Ananthapadmanabhan Nair", email: ""),
  ),
  affiliations: (
    "Amrita Vishwa Vidyapeetham Bengaluru",
  ),
  // dense-mode: true,
   title-theme: "minimal",
  // team-logo: image("team-logo.svg"),
)

== Introduction & Problem Statement

- *The Paradigm Shift:* Industry focus is shifting towards sub-billion parameter Small Language Models (SLMs) for efficient, on-device deployments.
- *The Problem:* SLMs struggle with complex mathematical reasoning. 
- *The RLHF Bottleneck:* Standard Reinforcement Learning from Human Feedback (like PPO) requires maintaining four models in memory, making it too memory-heavy for constrained environments.
- *Our Goal:* Apply and compare modern, memory-efficient RL algorithms (GRPO and DAPO) on sub-1B models (Qwen 0.5B, Gemma 1B) trained on the DeepMath-103K dataset.

== Literature Survey

To bypass the memory overhead of PPO, recent literature has proposed critic-free RL frameworks. Furthermore, empirical studies on sub-1B architectures have revealed unique training dynamics:

#table(
  columns: (auto, 1fr, auto),
  align: (left, left, left),
  [*Topic / Algorithm*], [*Key Finding / Idea*], [*Origin*],
  [PPO], [Industry standard; requires a massive separate Critic network], [OpenAI, 2017],
  [GRPO], [Group relative baseline; drops critic, uses peer-group averaging], [DeepSeekMath, 2024],
  [DAPO], [Decoupled clip ($epsilon_"high" != epsilon_"low"$); entropy bonus for stability], [ByteDance, 2025],
  [Capacity Boundaries], [Sub-1B models plateau on "High" difficulty tiers. Filtering out hard data improves efficiency without losing accuracy.], [Yadav et al., 2026],
  [Cross-Dataset Gen.], [Training SLMs on easier data (GSM8K) yields better numerical reasoning than training directly on hard data (MATH).], [Yadav et al., 2026]
)

== Gaps and Challenges

- *The "Truncation Wall":* CoT math reasoning requires long sequence lengths. Hardware bounds often force small context limits, physically preventing models from reaching verifiable goal states.
- *Compute Constraints:* VRAM limitations make parallel rollouts and hyperparameter sweeps prohibitively expensive without advanced engineering (vLLM, LoRA).
- *Reward Hacking:* In composite reward setups (e.g., Format + Accuracy), models often exploit the easier proxy metric (formatting) while sacrificing the harder objective (logic).

== Project Outcomes

- *Infrastructure:* Engineered a highly parallelized, cloud-native Modal pipeline using vLLM and Gradient Checkpointing to train Qwen 0.5B on cost-effective A10G GPUs.
- *Context Scaling:* Demonstrated that expanding sequence length to 768 tokens broke the "Truncation Wall", doubling baseline accuracy to 9.4%.
- *Ablation Results:* Proved that standard GRPO suffers from format-based reward hacking, whereas DAPO acts as a robust regularizer, stabilizing the optimization process.

== RL Problem Formulation

The fine-tuning process is cast as a Markov Decision Process:

 #table(
  columns: (auto, 1fr),
  align: (left, left),
  [*Component*], [*Definition*],
  [State $s_t$], [Concatenation of question tokens and all tokens generated so far: $(q, o_(<t))$],
  [Action $a_t$], [Next token sampled from the vocabulary $cal(V)$],
  [Policy $pi_theta$], [The language model parameterised by $theta$],
  [Transition], [Deterministic: $s_(t+1) = (s_t, a_t)$],
  [Episode end], [Generation of $chevron.l "EOS" chevron.r$ token or max-length reached],
  [Reward $R$], [Sparse: $R = r(o, a^*)$ assigned at episode end; 0 at all intermediate steps],
)

== Reward Model

Reward is rule-based and verifiable — no learned reward model needed.

$ r(o, a^*) = cases(
  1.0 "if answer extracted from" o "matches" a^* "exactly",
  0.5 "if response follows required format but answer is wrong",
  0.0 "otherwise"
) $

*Format reward:* checks that the model uses the expected chain-of-thought structure (e.g., reasoning inside `<think>` tags, answer inside `\boxed{}`).

*Correctness reward:* deterministic string-match or numeric equivalence on DeepMath answers.

== System Architecture 
#align(center)[
  #scale(x: 50%, y: 50%)[
    #diagram(
      node-stroke: 1pt,
      spacing: (2.5em, 2em),
      
      // Input phase
      node((0,1), [*Problem Formulation* \ - Policy: Qwen 0.5B \ - Env: DeepMath-103K \ - Rewards: Format + Math], corner-radius: 3pt),
      
      edge((0,1), (1,1), "->"),
      
      // Infrastructure
      node((1,1), [*Distributed Training* \ (Modal Cloud Infrastructure)], corner-radius: 3pt, fill: luma(240)),
      
      edge((1,1), (2,0), "->", label: "Ablate"),
      edge((1,1), (2,2), "->", label: "Ablate"),
      
      // Ablation branches
      node((2,0), [*GRPO Objective* \ (Standard Clipping)], corner-radius: 3pt),
      node((2,2), [*DAPO Objective* \ (Decoupled Clipping)], corner-radius: 3pt),
      
      edge((2,0), (3,1), "->"),
      edge((2,2), (3,1), "->"),
      
      // Analysis
      node((3,1), [*Comparative Analysis* \ - Reward Hacking Dynamics \ - Optimization Stability], corner-radius: 3pt),
    )
  ]
]

== Qwen 2.5 (0.5B) Architecture Overview

Selected as the base policy ($pi_theta$), Qwen2.5-0.5B represents a state-of-the-art SLM highly optimized for reasoning:
- *Core Architecture:* Dense decoder-only transformer utilizing SwiGLU activations and Rotary Positional Embeddings (RoPE).
- *Pre-training Paradigm:* Extensively pre-trained on massive-scale math and coding corpora, providing strong foundational arithmetic priors.
- *Dimensionality:* 24 layers, 14 attention heads, and a hidden size of 896. This keeps the VRAM footprint optimal for concurrent RL exploration.
- *Vocabulary:* Expanded 151,643 token vocabulary, highly efficient for mathematical symbol and code encoding.

== Proximal Policy Optimization (PPO)

Before examining GRPO, we must understand the baseline standard for RLHF: PPO.
- *Actor-Critic Architecture:* PPO relies on separate "Critic" (Value) network to estimate the expected baseline reward of any given state, which is used to compute the Advantage.
- *Memory Problems:* PPO requires simultaneously loading four models into VRAM:
  1. *Actor Model* (The policy being trained)
  2. *Reference Model* (To calculate KL divergence penalty)
  3. *Reward Model* (To score the output)
  4. *Critic Model* (To estimate state values, typically the same size as the Actor)


- *Constraint:* For SLMs, loading a critic network that mirrors the parameter count of the main model doubles the gradient memory requirements, making PPO computationally prohibitive on constrained hardware.

*Objective Function Formulation:*
PPO optimizes the surrogate objective using a clipped probability ratio to prevent destructively large policy updates:
$ L^"CLIP"(theta) = EE_t [min(r_t (theta) hat(A)_t, "clip"(r_t (theta), 1-epsilon, 1+epsilon) hat(A)_t)] $
Where the probability ratio is $ r_t (theta) = (pi_theta (a_t | s_t)) / (pi_"old" (a_t | s_t)) $, and the advantage $ hat(A)_t $ is estimated via the Critic network.

== Group Relative Policy Optimization

GRPO eliminates the memory-heavy Critic (Value) network by using peer-group statistical evaluation:

#align(center)[
  #scale(x: 80%, y: 80%)[
    #diagram(
      node-stroke: 1pt,
      spacing: (3em, 1.5em),
      
      node((0,1), [Prompt $q$], corner-radius: 3pt),
      edge("->"),
      
      node((1,1), [*Policy* \ $pi_theta$], corner-radius: 3pt, fill: luma(240)),
      
      edge((1,1), (2,0), "->", label: [Sample $G$]),
      edge((1,1), (2,1), "->"),
      edge((1,1), (2,2), "->"),
      
      node((2,0), [Output $o_1$], corner-radius: 3pt),
      node((2,1), [Output $o_2$], corner-radius: 3pt),
      node((2,2), [Output $o_G$], corner-radius: 3pt),
      
      edge((2,0), (3,0), "->", label: "Score"),
      edge((2,1), (3,1), "->"),
      edge((2,2), (3,2), "->"),
      
      node((3,0), [Reward $r_1$], corner-radius: 3pt),
      node((3,1), [Reward $r_2$], corner-radius: 3pt),
      node((3,2), [Reward $r_G$], corner-radius: 3pt),
      
      edge((3,0), (4,1), "->"),
      edge((3,1), (4,1), "->"),
      edge((3,2), (4,1), "->"),
      
      node((4,1), [*Advantage Normalization* \ $A_i = (r_i - mu_r) / (sigma_r + epsilon)$], corner-radius: 3pt, fill: luma(240)),
      
      edge((4,1), (1,1), "->", bend: 40deg, label: [Policy Update])
    )
  ]
]

By normalizing rewards strictly within the sampled group ($mu_r, sigma_r$), GRPO inherently identifies which specific generations were above or below average for that exact prompt, bypassing the need for a separate value estimator entirely.

*Mathematical Objective:*
For each question $q$, GRPO samples a group of $G$ outputs. The objective maximizes the advantage while penalizing deviation from a reference policy via KL-divergence:
$ cal(J)_"GRPO" (theta) = bb(E)_[q tilde P(Q), {o_i}_(i=1)^G tilde pi_"old" (O | q)] [ 1/G sum_(i=1)^G ( cal(L)^"CLIP"_(q, o_i) ) - beta "KL"(pi_theta || pi_"ref") ] $

Where the clipped advantage for each sampled output $o_i$ is:

$ cal(L)^"CLIP"_(q, o_i) = min(
  (pi_theta (o_i | q)) / (pi_"old" (o_i | q)) hat(A)_i,
  op("clip")((pi_theta (o_i | q)) / (pi_"old" (o_i | q)), 1 - epsilon, 1 + epsilon) hat(A)_i
) $
== Direct Advantage Preference Optimization

DAPO refines the group-relative framework to aggressively prevent "reward hacking":

#align(center)[
  #scale(x: 70%, y: 70%)[
    #diagram(
      node-stroke: 1pt,
      spacing: (2.5em, 2em),
      
      node((1,0), [*Advantage $A_i$* \ (From Peer Group)], corner-radius: 3pt),
      
      edge((1,0), (0,1), "->", label: [$A_i > 0$]),
      edge((1,0), (2,1), "->", label: [$A_i < 0$]),
      
      node((0,1), [Clip with $epsilon_"high"$ \ (Restricts lucky guesses)], corner-radius: 3pt),
      node((2,1), [Clip with $epsilon_"low"$ \ (Stronger penalty)], corner-radius: 3pt),
      
      edge((0,1), (1,2), "->"),
      edge((2,1), (1,2), "->"),
      
      node((1,2), [*Decoupled Objective*], corner-radius: 3pt, fill: luma(240)),
      
      node((3,2), [*Reference Policy* $pi_"ref"$], corner-radius: 3pt, stroke: (dash: "dashed")),
      
      edge((3,2), (1,3), "->", label: [Distributional Anchor], bend: 15deg),
      edge((1,2), (1,3), "->"),
      
      node((1,3), [*Robust Policy Update* $pi_theta$], corner-radius: 3pt, fill: rgb("e6f2ff"))
    )
  ]
]

- *Decoupled Clipping:* Asymmetric bounds ($epsilon_"high" != epsilon_"low"$) explicitly prevent the model from over-optimizing on superficially high-scoring samples.
- *Distributional Alignment:* Strictly anchors the learned policy to the reference policy distribution, preventing collapse into repetitive formatting loops.

*Mathematical Formulation:*
DAPO modifies the clipping bounds based on the sign of the advantage, introducing independent hyperparameters for positive and negative advantages:
$ L_"DAPO" (theta) = EE_t [ min( r_t(theta) hat(A)_t, "clip"(r_t(theta), 1-epsilon_"low", 1+epsilon_"high") hat(A)_t ) ] $
By setting a tighter $epsilon_"high"$ and a looser $epsilon_"low"$, DAPO heavily penalizes policy deviation for unexpected high rewards (often resulting from reward hacking), while remaining permissive for penalizing negative behaviours.

== Challenges Faced
- Standard local parallelism caused VRAM OOMs. Migrated to cloud-native execution model on Modal.
- Integrated vLLM (~3x generation speedup), Gradient Checkpointing, and attention-targeted LoRA, enabling training on cost-effective A10G GPUs instead of A100s.
- At a 512-token limit, Gemma 1B suffered a 99.5% truncation rate and Qwen 0.5B hit 65%. Sequence length budget proved as critical as parameter count, physically preventing the agent from reaching the goal state.

= Results and Analysis

== Performance Metrics

An ablation study on Qwen 0.5B comparing standard GRPO vs. DAPO regularization, leveraging a sequence budget of 768 tokens:

#align(center)[
  #table(
    columns: (auto, auto, auto, auto),
    align: (left, center, center, center),
    [*Model Configuration*], [*Format Success*], [*Math Accuracy*], [*Truncation Rate*],
    [Baseline (Pre-RL)], [61.8%], [9.4%], [37.0%],
    [Tuned w/ GRPO], [63.2%], [8.8%], [35.1%],
    [Tuned w/ DAPO], [61.5%], [9.4%], [36.2%],
  )
]

- *Reward Hacking under GRPO:* GRPO exploited the format reward (`\\boxed{}`) at the expense of logical reasoning, dropping math accuracy from 9.4% down to 8.8%.
- *DAPO as a Mitigator:* Enforcing stricter distributional alignment prevented this exploitation, holding the baseline performance steady.
#figure(
  image("reward_hacking.png", width: 85%),
)
= Training

#figure(
  image("accuracy_over_time.png", width: 85%),

)

== Hyperparameter Tuning

Initial tuning revealed that adjusting the context length hyperparameter was far more critical than learning rate or batch size for CoT reasoning.

#grid(
  columns: (1fr, 1fr),
  gutter: 1em,
  [
    *The Truncation Wall:*
    At `max_completion_length = 512`, truncation hit 65% for Qwen, preventing the model from outputting `\\boxed{}`.
    
    *Fixed Hyperparameters (Full Sweep):*
    #table(
      columns: (auto, auto),
      align: (left, left),
      [*Parameter*], [*Value*],
      [Learning Rate], [`1e-6`],
      [KL Beta ($beta$)], [`0.01`],
      [Generations ($G$)], [`4`],
      [Max Completion], [`768`],
      [Grad Acc.], [`8 steps`],
    )
  ],
  [
    #figure(
      image("context_impact.png", width: 100%),
      caption: [Impact of scaling the `max_completion_length` hyperparameter on truncation.]
    )
  ]
)

===

== Conclusion & Future Scope
- *Conclusion:* In highly constrained SLM environments, sequence budget is paramount, and DAPO demonstrates superior stability against reward hacking compared to standard GRPO.
- *Future Scope:* Experiments need to be done on more sub-1B models, including varying the hyperparameters of KL beta, generations and learning rate.
- Perform complete training runs over 1024+ steps to truly see emergent math behaviour of these models.

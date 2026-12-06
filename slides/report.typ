#import "@preview/fletcher:0.5.5" as fletcher: diagram, node, edge

#set page(paper: "a4", margin: 2.5cm)
#set text(size: 11pt)
#set heading(numbering: "1.")

#align(center)[
  #text(size: 18pt, weight: "bold")[
    A Comparative Analysis Of Post-Training Optimization Methods For Small Language Models
  ]
  #v(0.8em)
  #text(size: 11pt)[
    Adithya Nair, Avighna Reddy Katipally, Kausik Muthukumar, P Ananthapadmanabhan Nair
  ]
  #text(size: 10pt)[
    Amrita Vishwa Vidyapeetham Bengaluru
  ]
  #v(2em)
]

= Problem Statement

Industry focus is shifting toward sub-billion parameter Small Language Models (SLMs) for efficient, on-device deployments. The central problem is that these models struggle with complex mathematical reasoning. Standard Reinforcement Learning from Human Feedback (RLHF), specifically Proximal Policy Optimization (PPO), requires maintaining four models in memory simultaneously. This memory overhead makes PPO impractical for constrained environments. Our goal is to apply and compare modern, memory-efficient RL algorithm, Group Relative Policy Optimization (GRPO) and Direct Advantage Preference Optimization (DAPO) on sub-1B models (Qwen 0.5B, Gemma 1B) trained on the DeepMath-103K dataset.

= Literature Survey

Recent literature has proposed critic-free RL frameworks to bypass the memory overhead of PPO. Empirical studies on sub-1B architectures have also revealed distinct training dynamics:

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

= Gaps and Challenges

- *The Truncation Wall:* Chain-of-Thought math reasoning requires long sequence lengths. Hardware bounds often force small context limits, physically preventing models from reaching verifiable goal states.
- *Compute Constraints:* VRAM limitations make parallel rollouts and hyperparameter sweeps prohibitively expensive without advanced engineering such as vLLM and LoRA.
- *Reward Hacking:* In composite reward setups (e.g., format + accuracy), models often exploit the easier proxy metric (formatting) while sacrificing the harder objective (logic).

= RL Model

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

Reward is rule-based and verifiable; no learned reward model is needed.

$ r(o, a^*) = cases(
  1.0 "if answer extracted from" o "matches" a^* "exactly",
  0.5 "if response follows required format but answer is wrong",
  0.0 "otherwise"
) $

The *format reward* checks that the model uses the expected chain-of-thought structure (e.g., reasoning inside `<think>` tags, answer inside `\boxed{}`). The *correctness reward* applies deterministic string-match or numeric equivalence on DeepMath answers.

== Proximal Policy Optimization

PPO is the baseline standard for RL. It relies on an Actor-Critic architecture where a separate Critic (Value) network estimates the expected baseline reward of any given state to compute the Advantage. PPO requires loading four models into VRAM: the Actor, the Reference model, the Reward model, and the Critic model.

The Actor model is the policy that is being trained, the main language model which is fine tuned.

Because the Critic typically mirrors the Actor's parameter count, it doubles gradient memory requirements. For SLMs, this makes PPO computationally expensive for constrained hardware.

*Mathematical Formulation of PPO:*
The core of PPO relies on maximizing a surrogate objective function that penalizes excessively large policy updates. This is achieved using a clipped probability ratio:
$L^"CLIP" (theta) = EE_t [min(r_t (theta) hat(A)_t, "clip"(r_t (theta), 1-epsilon, 1+epsilon) hat(A)_t)]$

Here, the probability ratio is $ r_t (theta) = (pi_theta (a_t | s_t)) / (pi_"old" (a_t | s_t)) $, representing the change in the policy. The advantage estimate $hat(A)_t$, computed using the Critic network, indicates how much better an action was compared to the expected baseline. The clipping function ensures the new policy does not deviate significantly from the old policy, maintaining stable training.

== Group Relative Policy Optimization

GRPO eliminates the memory-heavy Critic network by using peer-group statistical evaluation:

#align(center)[
  #scale(x: 70%, y: 70%)[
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

In this diagram given here, GRPO acts like so: Given a prompt $q$, A set of G outputs are sampled from the policy $pi_theta$. Absolute rewards are scored for each output. The real benefit of the algorithm comes into play here, the advantage is computed by normalizing against the mean and standard deviation of the computed rewards.

The reason this works so well is that rewards are scored relative to the group itself.

*Mathematical Formulation of GRPO:*
For a given question $q$, GRPO samples a group of $G$ distinct outputs. The algorithm computes a clipped surrogate objective similar to PPO but computes the advantage by standardizing the rewards within the sampled group $G$, and explicitly includes a KL-divergence penalty against a reference policy $pi_"ref"$:
$ cal(J)_"GRPO" (theta) = bb(E)_[q tilde P(Q), {o_i}_(i=1)^G tilde pi_"old" (O | q)] [ 1/G sum_(i=1)^G ( cal(L)^"CLIP"_(q, o_i) ) - beta "KL"(pi_theta || pi_"ref") ] $

Where the clipped advantage for each sampled output $o_i$ is:

$ cal(L)^"CLIP"_(q, o_i) = min(
  (pi_theta (o_i | q)) / (pi_"old" (o_i | q)) hat(A)_i,
  op("clip")((pi_theta (o_i | q)) / (pi_"old" (o_i | q)), 1 - epsilon, 1 + epsilon) hat(A)_i
) $
This formulation allows GRPO to optimize the policy directly based on comparative performance within the current generation batch, completely removing the reliance on a separate Critic model for the advantage $hat(A)_i$.

== Direct Advantage Preference Optimization

DAPO refines the group-relative framework to aggressively prevent reward hacking:

#align(center)[
  #scale(x: 60%, y: 60%)[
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
reference 
*Mathematical Formulation of DAPO:*
To counteract reward hacking, DAPO introduces an asymmetric, advantage-aware clipping mechanism. The objective function dynamically sets the clipping boundaries based on whether the advantage $hat(A)_t$ is positive or negative:
$ L_"DAPO" (theta) = EE_t [ min( r_t(theta) hat(A)_t, "clip"(r_t(theta), 1-epsilon_"low", 1+epsilon_"high") hat(A)_t ) ] $
By enforcing $epsilon_"high" < epsilon_"low"$, DAPO applies a stronger penalty for deviating from the reference policy when the model achieves an unexpectedly high advantage (often indicative of exploiting formatting heuristics rather than true reasoning). In contrast, it allows a larger margin for penalizing actions that yield negative advantages, fostering robust learning without catastrophic forgetting.

= System Architecture

#align(center)[
  #scale(x: 60%, y: 60%)[
    #diagram(
      node-stroke: 1pt,
      spacing: (2.5em, 2em),
      node((0,1), [*Problem Formulation* \ - Policy: Qwen 0.5B \ - Env: DeepMath-103K \ - Rewards: Format + Math], corner-radius: 3pt),
      edge((0,1), (1,1), "->"),
      node((1,1), [*Distributed Training* \ (Modal Cloud Infrastructure)], corner-radius: 3pt, fill: luma(240)),
      edge((1,1), (2,0), "->", label: "Ablate"),
      edge((1,1), (2,2), "->", label: "Ablate"),
      node((2,0), [*GRPO Objective* \ (Standard Clipping)], corner-radius: 3pt),
      node((2,2), [*DAPO Objective* \ (Decoupled Clipping)], corner-radius: 3pt),
      edge((2,0), (3,1), "->"),
      edge((2,2), (3,1), "->"),
      node((3,1), [*Comparative Analysis* \ - Reward Hacking Dynamics \ - Optimization Stability], corner-radius: 3pt),
    )
  ]
]

The pipeline begins with problem formulation, moves into distributed training on Modal cloud infrastructure, and branches into GRPO and DAPO ablations. The outputs of both branches feed into a comparative analysis of reward hacking dynamics and optimization stability.

= Implementation Details

Standard local parallelism caused VRAM out-of-memory errors. We migrated to a cloud-native execution model on Modal. Integrating vLLM provided roughly 3x generation speedup. Gradient Checkpointing (Instead of storing all weights in memory, store 'checkpoint layers' and recompute intermediate activations during the forward and backward pass) and attention-targeted LoRA (freeze weights and learn parameters of two low rank matrices) enabled training on cost-effective A10G GPUs instead of requiring A100s.

At a 512-token limit, Gemma 1B suffered a 99.5% truncation rate and Qwen 0.5B hit 65%. The sequence length budget was important for the low parameter count, physically preventing the agent from reaching the goal state.

Thus we moved to a 768 `max_completion_length` token limit.

= Training

Training targeted Qwen 0.5B on the DeepMath-103K dataset. We established a sequence length of 768 tokens after observing that 512 tokens caused a 65% truncation rate for Qwen 0.5B. At this shorter length, the model could not complete its reasoning chain or output the final `\boxed{}` answer, making correct solutions impossible regardless of parameter updates.

The plot below tracks the mean training reward (Format + Math Accuracy) over the 250 steps for both GRPO and DAPO runs. Because training was conducted with small batch sizes, step-by-step variance is inherently high. However, by applying a moving average, we can observe the broader trajectory. DAPO demonstrates a more resilient and consistent progression without falling into the destructive exploitation spikes seen in GRPO.

#figure(
  image("accuracy_over_time.png", width: 80%),
  caption: [Smoothed mean training reward progression over 250 steps.]
)

= Hyperparameter Tuning

Initial tuning revealed that adjusting the context length hyperparameter was far more critical than learning rate or batch size for CoT reasoning.

*The Truncation Wall:* At `max_completion_length = 512`, truncation hit 65% for Qwen and 99.5% for Gemma 1B. The sequence budget is as critical as parameter count for reaching verifiable goal states.

*Fixed Hyperparameters (Full Sweep):*
#figure(
table(
  columns: (auto, auto),
  align: (left, left),
  [*Parameter*], [*Value*],
  [Learning Rate], [`1e-6`],
  [KL Beta ($beta$)], [`0.01`],
  [Generations ($G$)], [`4`],
  [Max Completion], [`768`],
  [Grad Acc.], [`8 steps`],
)
)

#figure(
  image("context_impact.png", width: 70%),
  caption: [Impact of scaling the `max_completion_length` hyperparameter on truncation.]
)

= Demo

The demo runs through a simple Streamlit interface in `ui/app.py`. On the left side, you can browse experiment outputs, compare baseline and tuned metrics side by side, and inspect actual model predictions in a table. On the right side, there is a prompt playground where you can pick a model, tweak settings like temperature and max tokens, type in a math problem, and see the generated chain-of-thought and boxed answer live. It is a straightforward way to check if the model is formatting things correctly and getting the logic right without digging through JSON files.

= Results and Discussion

An ablation study on Qwen 0.5B compared standard GRPO against DAPO regularization, leveraging a sequence budget of 768 tokens:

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

- *Reward Hacking under GRPO:* GRPO exploited the format reward at the expense of logical reasoning, dropping math accuracy from 9.4% down to 8.8%.
- *DAPO as a Mitigator:* Enforcing stricter distributional alignment prevented this exploitation, holding baseline performance steady.

#figure(
  image("reward_hacking.png", width: 80%),
  caption: [Reward component trends comparing GRPO and DAPO.]
)

= Conclusion

What we found is that DAPO does exactly what it says. DAPO was designed to overcome the shortcomings of GRPO, especially around token length and answer accuracy. We obtained near baseline results on our DAPO finetuned model.

= Future Scope and Reference

Future experiments should extend to more sub-1B models and vary hyperparameters such as KL beta, generation count, and learning rate. Complete training runs exceeding 1024 steps are necessary to observe emergent mathematical behaviour in these models.

== References

1. OpenAI. (2017). *Proximal Policy Optimization Algorithms*.
2. DeepSeekMath. (2024). *GRPO: Group Relative Policy Optimization*.
3. ByteDance. (2025). *DAPO: Direct Advantage Preference Optimization*.
4. Yadav et al. (2026). *Capacity Boundaries and Cross-Dataset Generalization in Small Language Models*.

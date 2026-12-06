# Speech Script: AVIGHNA

**(Slide: Introduction / Problem Statement)**
There is a massive push towards deploying sub-billion parameter models—SLMs—on edge devices like phones and laptops for computational efficiency and privacy. 

However, there is a critical problem: SLMs are notoriously bad at complex, multi-step reasoning, specifically in mathematics. Our proposition was to see if we could use Reinforcement Learning to close this gap. But standard RLHF pipelines, like PPO, are too memory-intensive. They require running four separate models simultaneously... including a massive 'critic' network. You simply cannot fit that onto cost-effective or local hardware for an SLM.

**(Slide: Literature Survey)**
"This hardware constraint led us to our literature survey. Over the past year, the industry has innovated past PPO. DeepSeek introduced GRPO, or Group Relative Policy Optimization, which drops the critic network entirely and instead grades a model against its own peer group of responses. 

ByteDance proposed a refinement called DAPO, or Direct Advantage-Based Policy Optimization, designed to stabilize training by decoupling the clipping mechanics. Our goal was to perform a study comparing these two cutting-edge algorithms on a 0.5 Billion parameter model.

**(Slide: Gaps & Challenges in SLM Alignment)**
This is filled with challenges. The current research highlights several gaps:
First, the 'Truncation Wall.' Mathematical reasoning requires a long 'Chain-of-Thought.' If your hardware constraints force a small context window, the model physically cannot reach the end of its thought process, and it learns nothing.
Second, compute constraints make hyperparameter sweeps painfully expensive.
And third, the phenomenon of 'Reward Hacking,' where an RL model finds a shortcut to get points without actually solving the math problem.

**(Slide: Project Outcomes)**
"So, what were the outcomes of our current project? 

We successfully deployed a distributed, highly parallelized pipeline on Modal cloud infrastructure to train Qwen 0.5B on the DeepMath dataset. We proved that expanding the sequence length from 512 to 768 tokens broke through the 'Truncation Wall,' immediately doubling baseline accuracy. 
More importantly, our ablation proved that in a dual-reward environment—where models are rewarded for both formatting and accuracy—standard GRPO suffers heavily from reward hacking. It learned to format correctly but forgot how to do math. DAPO, on the other hand, acted as a superior regularizer, mitigating the reward hacking and stabilizing the learning process entirely.

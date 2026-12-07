# 11 DeepSeek-R1: learn to reason from answers that can be checked

Paper: [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948), DeepSeek-AI (2025). [DeepSeek-R1 PDF](https://arxiv.org/pdf/2501.12948)

## What was broken

Step 10's chains of thought are written by people, either as examples in the prompt or as training data. The DeepSeek-R1 authors write that this success is "heavily contingent upon extensive human-annotated demonstrations", which does not scale, and that a model taught to copy human reasoning is capped by the examples it was shown (pages 1 and 2).

## The idea

Reward only the result. DeepSeek-R1-Zero starts from a pre-trained model, skips supervised fine-tuning entirely, and trains with reinforcement learning (pages 2 and 3). The reward is a rule, not a model: an accuracy reward for a correct final answer, checked against the known answer or by running test cases, plus an equally weighted format reward for putting the reasoning between `<think>` tags (Equation 4, pages 3 and 4). Nobody tells the model how to reason. It is the difference between teaching a junior developer your style and simply running the tests on their code.

The model taught itself to think longer. Its average answer grew steadily through training (Figure 1b, page 4), and it started to stop, re-check and try again, including an "aha moment" where an intermediate version writes "Wait, wait. Wait." and re-evaluates its own work (Table 2, page 5). R1-Zero's reasoning was hard to read and mixed English with Chinese, so the final DeepSeek-R1 adds thousands of readable examples before reinforcement learning and further training stages after it (pages 2 and 6, Figure 2).

## Run it

```bash
python papers/11-deepseek-r1/demo.py
```

Run time on an Apple M5 Pro: 271 s for a full run on the GPU, 872 s on the CPU (`--device cpu`).

The first run downloads two models of the same size (about 6.7 GB together, each pinned to one revision): Qwen2.5-1.5B-Instruct, told to work step by step as in step 10, and DeepSeek-R1-Distill-Qwen-1.5B, a small model trained on DeepSeek-R1's reasoning. Both get the same four competition-style problems and the same prompt. Qwen uses greedy decoding and up to 1,024 tokens; R1 samples with temperature 0.6, the value DeepSeek's model card recommends, and top-p 0.95, as in DeepSeek's evaluations, with a fixed seed and up to 4,096 tokens. The problems and their answer keys, computed in code, were committed before either model saw them.

Measured on an Apple M5 Pro (48 GB) GPU, 16 November 2026:

```text
4 problems on mps
  instruct  1  want 38  got 38.0  right  (418 tokens)
  instruct  2  want 97  got 97.0  right  (724 tokens)
  instruct  3  want 927  got 18.0  wrong  (940 tokens)
  instruct  4  want 49  got 49.0  right  (547 tokens)
instruct: 3/4 right, 2,629 tokens, 51 s
  r1        1  want 38  got 38.0  right  (2,141 tokens)
  r1        2  want 97  got 97.0  right  (2,248 tokens)
  r1        3  want 927  got 927.0  right  (2,421 tokens)
  r1        4  want 49  got 49.0  right  (3,860 tokens)
r1: 4/4 right, 10,670 tokens, 213 s
--- R1 checking itself, problem 1 ---
...the largest integer n such that n squared is less than or equal to 1000.

Let me compute the square root of 1000. The square root of 1000 is approximately 31.622. Since n has to be an integer, the largest n is 31, because 31 squared is 961, and 32 squared is 1024, which is over 1000. So, A is 31.

Wait, hold on. Is 1 counted? Yes, because 1 is 1 squared. So, from 1 to 31 squared, which is 961, up to 1000, that's 31 numbers. So, A = 31.

Now, moving on to B: How many perfect cubes are there between 1 and 1000?

Similarly, the smallest perfect cube is 1, and the largest is 1000. So, I need to f...
---
RESULT before=3 after=4 seconds=271 device=mps instruct_tokens=2629 r1_tokens=10670
```

R1 solves all four, Qwen three. The difference is the staircase problem: Qwen's working went wrong and it answered 18 instead of 927. R1 got there, but it used about four times as many tokens overall (10,670 against 2,629) and took four times as long. The excerpt shows why: it stops to ask itself whether 1 counts as a square before moving on. Four problems is a small test, and R1 samples its answers, so another run can land differently; the paper's own numbers below come from full benchmarks, with each score averaged over several samples (page 41).

On the CPU (`--device cpu`, 27 November 2026), the result reversed. Qwen solved all four, the staircase problem included. R1 solved three: on the staircase problem it was still working when it reached its 4,096-token limit. R1 samples its answers, and the same seed draws different random numbers on the CPU than on the GPU. Qwen decodes greedily, but the CPU rounds its arithmetic slightly differently, so its working can change too. One run on four problems cannot rank the two models.

## The paper's numbers

R1-Zero on AIME 2024, an American high-school math competition: average single-try accuracy rose from 15.6% to 77.9% during training, and to 86.7% with a majority vote over many tries (pages 4 and 5).

Single-try accuracy against other models (Table 8, page 41):

| Model | AIME 2024 | MATH-500 |
|---|---|---|
| GPT-4o (May 2024) | 9.3% | 74.6% |
| Claude 3.5 Sonnet (Oct 2024) | 16.0% | 78.3% |
| DeepSeek-V3, built on the same base model without reasoning training (Table 12, page 56) | 39.2% | 90.2% |
| OpenAI o1-1217 | 79.2% | 96.4% |
| DeepSeek-R1 | 79.8% | 97.3% |

Small models can inherit the skill. Fine-tuned on 800,000 samples generated by DeepSeek-R1 (page 60), the 1.5-billion-parameter DeepSeek-R1-Distill-Qwen-1.5B scores 28.9% on AIME 2024 and 83.9% on MATH-500, ahead of GPT-4o on both (Table 15, page 61). At 32 billion parameters, distillation beat running the same reinforcement learning on the small model directly: 72.6% against 47.0% on AIME 2024 (Table 16, page 61).

## What broke next

This method needs an answer a rule can check. The authors note that for tasks such as writing, a reliable reward is hard to build, and a learned reward model invites the policy to find shortcuts, so "scaling up pure RL methods remains an open challenge" there (page 11). They also list missing tool use, such as search engines and calculators (page 10).

This is the last step in the repo. The [reading list](../../docs/reading-list.md) has all 14 papers in order, and [the list of 45 papers](../../docs/all-45-papers.md) has the ones around them.

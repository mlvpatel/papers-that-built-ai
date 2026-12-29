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

Before you run it, guess which model solves more of the 30 problems. R1 may write up to 4,096 tokens per problem and Qwen 1,024.

Run time on an Apple M5 Pro: 2,461 s (41 minutes) for a full run on the GPU, 7,328 s (122 minutes) on the CPU (`--device cpu`). With `--quick`, 728 s (12 minutes) and 2,438 s (41 minutes).

The first run downloads two models of the same size (about 6.7 GB together, each pinned to one revision): Qwen2.5-1.5B-Instruct, told to work step by step as in step 10, and DeepSeek-R1-Distill-Qwen-1.5B, a small model fine-tuned on DeepSeek-R1's reasoning. Both get the same prompt and the same 30 problems: the first 30 problems of MATH-500 at level 5, the hardest, whose answer is a whole number. MATH-500 is one of the benchmarks the paper reports. The problems and their answer keys are copied unchanged into [data/math500-level5-first30.jsonl](../../data/math500-level5-first30.jsonl), and were fixed before the first run. Qwen uses greedy decoding and up to 1,024 tokens; R1 samples with temperature 0.6, the value DeepSeek's model card recommends, and top-p 0.95, as in DeepSeek's evaluations, with a fixed seed and up to 4,096 tokens. A reply that reaches its limit before any boxed answer counts as no answer.

Measured on an Apple M5 Pro (48 GB) GPU, 13 December 2026:

```text
30 MATH-500 level 5 problems on mps
  instruct   1  want 4  got 1.0  wrong  (916 tokens)
  instruct   2  want 284  got 286.0  wrong  (477 tokens)
  instruct   3  want 5  got 0.0  wrong  (856 tokens)
  instruct   4  want 10  got 48.5  wrong  (408 tokens)
  instruct   5  want 144  got 5760.0  wrong  (542 tokens)
  instruct   6  want 5  got 5.0  right  (419 tokens)
  instruct   7  want 203  got 203.0  right  (356 tokens)
  instruct   8  want 12  got 12.0  right  (366 tokens)
  instruct   9  want 4  got 13.0  wrong  (921 tokens)
  instruct  10  want 10  got 2.0  wrong  (944 tokens)
  instruct  11  want 501  got 1.0  wrong  (784 tokens)
  instruct  12  want 2  got 2.0  right  (557 tokens)
  instruct  13  want 80  got 75.0  wrong  (604 tokens)
  instruct  14  want 850  got 196.0  wrong  (959 tokens)
  instruct  15  want 81  got 80.0  wrong  (890 tokens)
  instruct  16  want 9  got 9.0  right  (390 tokens)
  instruct  17  want 64  got 9.0  wrong  (722 tokens)
  instruct  18  want 28800  got 28800.0  right  (454 tokens)
  instruct  19  want -2  got None  wrong  (1,024 tokens, cut off)
  instruct  20  want 16  got None  wrong  (1,024 tokens, cut off)
  instruct  21  want 1  got 3.0  wrong  (857 tokens)
  instruct  22  want 144  got None  wrong  (1,024 tokens, cut off)
  instruct  23  want 8  got 4.0  wrong  (768 tokens)
  instruct  24  want 19  got None  wrong  (1,024 tokens, cut off)
  instruct  25  want 1736  got 0.288  wrong  (670 tokens)
  instruct  26  want 4  got None  wrong  (1,024 tokens, cut off)
  instruct  27  want 6  got 2.0  wrong  (615 tokens)
  instruct  28  want 160  got None  wrong  (1,024 tokens, cut off)
  instruct  29  want 6  got 10.0  wrong  (692 tokens)
  instruct  30  want 0  got None  wrong  (1,024 tokens, cut off)
instruct: 6/30 right, 22,335 tokens, 479 s
  r1         1  want 4  got None  wrong  (4,096 tokens, cut off)
  r1         2  want 284  got 284.0  right  (1,645 tokens)
  r1         3  want 5  got None  wrong  (4,096 tokens, cut off)
  r1         4  want 10  got 10.0  right  (2,884 tokens)
  r1         5  want 144  got None  wrong  (4,096 tokens, cut off)
  r1         6  want 5  got 5.0  right  (1,542 tokens)
  r1         7  want 203  got 1603.0  wrong  (2,766 tokens)
  r1         8  want 12  got 12.0  right  (2,957 tokens)
  r1         9  want 4  got None  wrong  (4,096 tokens, cut off)
  r1        10  want 10  got 10.0  right  (3,380 tokens)
  r1        11  want 501  got None  wrong  (4,096 tokens, cut off)
  r1        12  want 2  got None  wrong  (4,096 tokens, cut off)
  r1        13  want 80  got None  wrong  (4,096 tokens, cut off)
  r1        14  want 850  got None  wrong  (4,096 tokens, cut off)
  r1        15  want 81  got None  wrong  (4,096 tokens, cut off)
  r1        16  want 9  got 9.0  right  (1,571 tokens)
  r1        17  want 64  got None  wrong  (4,096 tokens, cut off)
  r1        18  want 28800  got 28800.0  right  (1,709 tokens)
  r1        19  want -2  got None  wrong  (4,096 tokens, cut off)
  r1        20  want 16  got None  wrong  (4,096 tokens, cut off)
  r1        21  want 1  got None  wrong  (4,096 tokens, cut off)
  r1        22  want 144  got 144.0  right  (2,894 tokens)
  r1        23  want 8  got None  wrong  (4,096 tokens, cut off)
  r1        24  want 19  got None  wrong  (4,096 tokens, cut off)
  r1        25  want 1736  got None  wrong  (4,096 tokens, cut off)
  r1        26  want 4  got 4.0  right  (2,744 tokens)
  r1        27  want 6  got 6.0  right  (4,096 tokens, cut off)
  r1        28  want 160  got 160.0  right  (4,096 tokens, cut off)
  r1        29  want 6  got 6.0  right  (4,096 tokens, cut off)
  r1        30  want 0  got None  wrong  (4,096 tokens, cut off)
r1: 12/30 right, 106,012 tokens, 1975 s
--- R1 checking itself, problem 1 ---
..., 5) and one plus sign, I can think about how to group these numbers with parentheses.

Let me try to list all possible parenthetical insertions. The expression can be parenthesized in several ways:

1. ((2·3)·4)·5 + 1
2. (2·(3·4))·(5 + 1)
3. 2·((3·4)·5) + 1
4. 2·3·(4·(5 + 1))
5. (2·(3·(4·5))) + 1

Wait, let me verify each one because sometimes different groupings can result in the same value, so I need to compute each case.

Case 1: ((2·3)·4)·5 + 1

Compute innermost first: (2·3) = 6, then 6·4 = 24, then 24·5 = 120, then add 1: 121.

Case 2: (2·(3·4))·(5 + 1)

Compute innermost: (3·4) = 12, t...
---
RESULT before=6 after=12 seconds=2461 device=mps instruct_tokens=22335 r1_tokens=106012
```

R1 solves 12 of the 30 problems, Qwen 6. R1 used almost five times as many tokens (106,012 against 22,335) and took four times as long. The token limit decided much of the result. Twenty of R1's 30 replies reached 4,096 tokens: three had already written a boxed answer, all of them right, and the other 17 were still working. Of the 10 replies R1 finished, 9 were right. Qwen reached its 1,024-token limit 7 times, each before an answer, and got 6 of the 23 it finished.

The excerpt shows the habit the paper describes: R1 lists five ways to place the parentheses, then stops with "Wait, let me verify each one" before working them out.

The paper's 83.9% for this model on MATH-500 (below) comes from a different test. It covers all 500 problems at every level, lets the model write up to 32,768 tokens, and averages 16 samples per problem (page 40). Here R1 gets one sample per problem and an eighth of the tokens, on the hardest level only. MATH-500 comes from OpenAI's [Let's Verify Step by Step](https://arxiv.org/abs/2305.20050) (2023), and the authors say benchmarks released before 2024 may be contaminated, since their filter for test text cannot catch reworded copies (page 40). R1-Distill-Qwen-1.5B was fine-tuned from Qwen2.5-Math-1.5B (Table 6, page 35), not from the Qwen Instruct model it is compared with here.

On the CPU (`--device cpu`, 13 December 2026), R1 solved 9 of the 30 problems and Qwen 6, using 110,646 and 21,279 tokens. Qwen picks its tokens greedily, so it changes only where the CPU's slightly different rounding tips a near tie: it solved problem 3 instead of problem 6, and reached its 1,024-token limit 7 times again, 4 of them on the same problems as on the GPU. R1 samples its tokens, and on the CPU both its random numbers and its rounding differ from the GPU's, even with the same seed. It reached 4,096 tokens on 21 problems. Four of those it had solved on the GPU: problems 2 and 22, which the GPU run finished, and problems 27 and 28, where the GPU run had written its boxed answer before the limit and the CPU run had not. Problem 9 went the other way. R1 came out ahead of Qwen on both devices, by 6 problems on the GPU and 3 on the CPU. With one sample per problem and most replies cut off, a gap of a few problems moves with the device.

For a shorter run, `--quick` asks only the first 10 problems, a number chosen before its first run. On 17 December 2026 it gave the same answers to them as the full runs, on the GPU and on the CPU:

```text
RESULT before=3 after=5 seconds=728 device=mps instruct_tokens=6205 r1_tokens=31558
RESULT before=3 after=5 seconds=2438 device=cpu instruct_tokens=5665 r1_tokens=34196
```

Ten problems are enough to watch R1 check itself, but too few to rank the two models; for that, use the full run.

On an NVIDIA Tesla T4 in Google Colab, 15 December 2026, [colab.ipynb](../../colab.ipynb) gave R1 15 of the 30 problems and Qwen 4, using 104,310 and 21,927 tokens:

```text
RESULT before=4 after=15 seconds=6120 device=cuda instruct_tokens=21927 r1_tokens=104310
```

Qwen lost problems 6 and 18 and reached its 1,024-token limit 6 times; 16 of its 30 answers were the same as on the Mac's GPU. R1 reached 4,096 tokens on 17 problems, against 20 on the Mac's GPU. It solved problems 3, 9, 19, 21 and 23, which the Mac's GPU run had not, and missed 26 and 28, which it had. The T4 has no bfloat16 arithmetic in its hardware, so PyTorch emulates it; the rounding and R1's random numbers both differ from the Mac's. R1 came out ahead of Qwen again, by 11 problems. R1's part took 5,015 s, against 1,975 s on the Mac's GPU.

On 24 December 2026 the demo ran again on the Mac with `transformers` 5.25.0 instead of 5.23.0. The full GPU run gave the same 60 answers and token counts (2,169 s), and `--quick` gave the same scores and token counts on the GPU (730 s) and on the CPU (2,490 s). On 28 December the T4 ran it again with 5.25.0 and gave the same 60 answers and token counts as on 15 December (6,180 s). On 29 December the full CPU run gave the same scores and token counts as on 13 December, and differed from the GPU run on the same problems (8,851 s).

### Check your run

Runs so far: Qwen 6 and R1 12 of 30 on the M5 Pro's GPU, 6 and 9 on its CPU, and 4 and 15 on an NVIDIA T4. With `--quick`: 3 and 5 of 10 on both the Mac's GPU and its CPU. R1 samples its answers, so its count moves with the device even with the same seed; it came out ahead in every run. If yours lands far from these, [open an issue](https://github.com/mlvpatel/papers-that-built-ai/issues/new/choose) with your output.

### Changed on 13 December 2026

Until 13 December 2026 the demo used four competition-style problems written for it. On the GPU (271 s, 16 November 2026), Qwen solved 3 and R1 all 4, using 2,629 against 10,670 tokens. On the CPU (872 s, 27 November 2026) the result reversed, 4 against 3: R1 was still working on the staircase problem when it reached its token limit. One run on four problems could not rank the two models, so the demo now uses 30 problems from a benchmark the paper reports. The old run's full output is in the repo's history.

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

## Questions

1. How did the token limit shape R1's result on the Mac's GPU?
2. The paper reports 83.9% for this model on MATH-500. Why is the demo's result so much lower?
3. What does R1-Zero's reward check?

<details>
<summary>Answers</summary>

1. Twenty of its 30 replies reached 4,096 tokens, and 17 of those were still working, so they count as no answer. Of the 10 replies R1 finished, 9 were right.
2. The paper's test covers all 500 problems at every level, allows 32,768 tokens and averages 16 samples per problem (page 40). The demo uses the hardest level only, one sample and an eighth of the tokens.
3. A correct final answer, and the right format, with the reasoning between `<think>` tags, weighted equally. It is a rule, not a learned model (Equation 4, pages 3 and 4).

</details>

## What broke next

This method needs an answer a rule can check. The authors note that for tasks such as writing, a reliable reward is hard to build, and a learned reward model invites the policy to find shortcuts, so "scaling up pure RL methods remains an open challenge" there (page 11). They also list missing tool use, such as search engines and calculators (page 10).

This is the last step in the repo. The [reading list](../../docs/reading-list.md) has all 14 papers in order, and [the list of 45 papers](../../docs/all-45-papers.md) has the ones around them.

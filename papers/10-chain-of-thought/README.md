# 10 Chain of Thought: write the steps before the answer

Paper: [Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://arxiv.org/abs/2201.11903), Wei et al. (Google, 2022). [Chain of Thought PDF](https://arxiv.org/pdf/2201.11903)

## What was broken

Bigger models and few-shot prompts helped on most tasks but not on multi-step problems. The authors write that "scaling up model size alone has not proved sufficient" for arithmetic, commonsense and symbolic reasoning, and that the few-shot prompting of step 08 "works poorly on tasks that require reasoning abilities" (page 2). A math word problem asks the model to produce a number in one go, with every intermediate step done silently.

## The idea

Let the model show its working. Each example in the prompt becomes a triple: the question, a chain of thought written in plain language, and the answer (page 2). The paper's first example (Figure 1, page 1):

```text
Q: Roger has 5 tennis balls. He buys 2 more cans of tennis balls.
   Each can has 3 tennis balls. How many tennis balls does he have now?
A: Roger started with 5 balls. 2 cans of 3 tennis balls each is 6 tennis
   balls. 5 + 6 = 11. The answer is 11.
```

Writing the steps breaks a problem into parts and leaves a trace you can read when an answer is wrong (page 3), much like adding print statements to a function. Extra tokens alone are not the reason: when the model writes a row of dots as long as the equation it needs, instead of the steps, it does about as well as with no help at all (page 6; Table 6, page 23). The authors wrote eight such examples by hand and used the same eight for every math benchmark except one (pages 3 and 4).

## Run it

```bash
python papers/10-chain-of-thought/demo.py
```

Before you run it, guess how many of the 100 problems the model gets right when it answers at once, and how many when it writes its steps first.

Run time on an Apple M5 Pro: 684 s (11 minutes) for a full run on the GPU, 1,801 s (30 minutes) on the CPU (`--device cpu`). With `--quick`, 60 s and 188 s.

The first run downloads Qwen2.5-1.5B-Instruct (about 3.1 GB, pinned to one revision so results repeat). The same model answers the first 100 test problems of GSM8K, the benchmark in the paper's Figure 2, twice: first told to give only the final number, then told to reason step by step and put the answer in `\boxed{}`. The problems and their answer keys are copied unchanged into [data/gsm8k-test-1-100.jsonl](../../data/gsm8k-test-1-100.jsonl), and were fixed before the first run. Decoding is greedy, so a rerun on the same machine prints the same text. A step-by-step reply that reaches the 768-token limit before any boxed answer counts as no answer, since its last number comes from the middle of its working.

Measured on an Apple M5 Pro (48 GB) GPU, 13 December 2026. The demo prints a line for every problem; problems 6 to 100 of each part are cut from the listing here:

```text
Qwen/Qwen2.5-1.5B-Instruct on mps; 100 GSM8K test problems
  direct    1  want 18  got 48.0  wrong  (3 tokens)
  direct    2  want 3  got 7.0  wrong  (2 tokens)
  direct    3  want 70000  got 240000.0  wrong  (7 tokens)
  direct    4  want 540  got 540.0  right  (4 tokens)
  direct    5  want 20  got 10.0  wrong  (3 tokens)
  ...
direct: 11/100 right, 362 tokens, 13 s
  steps     1  want 18  got 18.0  right  (306 tokens)
  steps     2  want 3  got 3.0  right  (247 tokens)
  steps     3  want 70000  got 70000.0  right  (387 tokens)
  steps     4  want 540  got 540.0  right  (276 tokens)
  steps     5  want 20  got 40.0  wrong  (325 tokens)
  ...
steps : 72/100 right, 31,460 tokens, 668 s
--- step-by-step reply to problem 100 ---
To determine how many potted plants Mary will remain with after giving some away, we can follow these steps:

1. **Calculate the total number of potted plants Mary currently has:**
   - She has 2 potted plants on each of the 40 window ledges.
   - Therefore, the total number of potted plants is \( 2 \times 40 = 80 \).

2. **Determine how many potted plants Mary plans to give away:**
   - Mary decides to give 1 potted plant from each of the 40 window ledges to friends and family.
   - So, she will give away \( 1 \times 40 = 40 \) potted plants.

3. **Calculate the number of potted plants Mary will have left:**
   - Subtract the number of potted plants given away from the total number of potted plants she initially had.
   - This gives us \( 80 - 40 = 40 \).

Therefore, the number of potted plants Mary will remain with is \(\boxed{40}\).
---
RESULT before=11 after=72 seconds=684 device=mps direct_tokens=362 step_tokens=31460
```

Told to answer at once, the model gets 11 of 100. Told to write the steps, it gets 72 of 100, using about 315 tokens per problem instead of 4. Two step-by-step replies reached the 768-token limit before giving an answer (problems 47 and 63). One problem went the other way: on problem 94 the direct answer, 36, was right, and the working ended at 36.36.

The reply the demo prints, to the last problem, is a wrong one, and it shows what a written chain is good for. Mary gets 18 new plants, has 2 on each of 40 ledges, and gives one away from each ledge. The reply works out 80 and 40 correctly but never adds the 18, so it answers 40 instead of 58. A bare number would not show where it went wrong.

Qwen reports 73.2% for this model on the whole GSM8K test set ([Qwen2.5 technical report](https://arxiv.org/abs/2412.15115), Table 10, page 13), which has 1,319 problems; that is close to the 72 of 100 here. GSM8K was published in 2021, so its test problems may have been in the text these models trained on. Qwen removed training text that closely matched test questions (page 7), but a filter like that cannot catch a reworded copy, as the DeepSeek-R1 authors say of their own (DeepSeek-R1, page 40).

On the CPU (`--device cpu`, 13 December 2026), answering at once scored the same 11 of 100 with the same 362 tokens. Of the 100 answers, 96 were the same number, and the four that changed were wrong both times. Step by step scored 70 of 100, against 72 on the GPU, with 30,808 tokens. Problems 4, 14, 28 and 64 were right only on the GPU, and 66 and 86 only on the CPU. One reply, to problem 47, reached the 768-token limit, against two on the GPU. The CPU rounds its arithmetic slightly differently from the GPU, so where two tokens are nearly tied greedy decoding can take the other one, and the rest of the reply follows from that token. Both runs put step by step about 60 problems ahead of answering at once.

For a shorter run, `--quick` asks only the first 10 problems, a number chosen before its first run. On 17 December 2026 it gave the same answers to them as the full runs, on the GPU and on the CPU:

```text
RESULT before=2 after=6 seconds=60 device=mps direct_tokens=40 step_tokens=3071
RESULT before=2 after=5 seconds=188 device=cpu direct_tokens=40 step_tokens=3180
```

Ten problems are enough to watch the steps at work, but too few to measure the gap; for that, use the full run.

On an NVIDIA Tesla T4 in Google Colab, 15 December 2026, [colab.ipynb](../../colab.ipynb) scored 12 of 100 answering at once and 73 of 100 step by step:

```text
RESULT before=12 after=73 seconds=1456 device=cuda direct_tokens=370 step_tokens=30770
```

Answering at once, 94 of the 100 answers were the same number as on the Mac's GPU, and problem 8 was right only on the T4. Step by step, 91 were the same; problems 65 and 66 were right only on the T4, and 71 only on the Mac. One reply reached the 768-token limit, against two on the Mac. The T4 has no bfloat16 arithmetic in its hardware, so PyTorch emulates it, and the results round slightly differently from the Mac's. The step-by-step part took 1,420 s, against 668 s on the Mac's GPU; whether the emulation is why was not tested. The gap between the two ways of answering stayed about 60 problems.

On 22 December 2026 the demo ran again on the Mac with `transformers` 5.25.0 instead of 5.23.0. The full GPU run gave the same scores and token counts (613 s), and so did `--quick` on the GPU (61 s) and on the CPU (210 s). On 28 December the T4 ran it again with 5.25.0 and gave the same 200 answers and token counts as on 15 December (1,503 s). On 29 December the full CPU run gave the same scores and token counts as on 13 December, and differed from the GPU run on the same problems (1,382 s).

The paper puts worked examples in the prompt; the demo asks in words, which an instruction-trained model (step 09) understands.

### Check your run

Runs so far: 11 → 72 of 100 on the M5 Pro's GPU, 11 → 70 on its CPU and 12 → 73 on an NVIDIA T4, so writing the steps was about 60 problems ahead each time. With `--quick`: 2 → 6 of 10 on the Mac's GPU and 2 → 5 on its CPU. If yours lands far from these, [open an issue](https://github.com/mlvpatel/papers-that-built-ai/issues/new/choose) with your output.

### Changed on 13 December 2026

Until 13 December 2026 the demo used 12 word problems written for it on 15 November 2026. The model got 2 of them answering at once and 11 step by step, both on the GPU (69 s, 16 November 2026) and on the CPU (295 s, 27 November 2026). Twelve problems written by one person are a small and narrow test, so the demo now uses the paper's own benchmark. The same change made a cut-off reply count as no answer. In the old CPU run, the reply to problem 8 ran past the limit and was scored on 13, a number from the middle of its working. It was wrong either way, but a number like that could match the key by chance. The old run's full output is in the repo's history.

## The paper's numbers

GSM8K, a benchmark of grade-school math word problems (Figure 2, page 2):

| Model | Solve rate |
|---|---|
| PaLM 540B, ordinary prompting | 18% |
| GPT-3 175B, fine-tuned for the task | 33% |
| Previous best | 55% |
| PaLM 540B, chain-of-thought prompting | 57% |

It only works in big models. Chain-of-thought prompting gives no gain for small models and helps only at around 100 billion parameters (page 4), and it actually hurts most models under 10 billion (page 16). Smaller models wrote fluent but illogical chains (page 4). The demo's 1.5-billion-parameter model does not contradict this: Qwen2.5-1.5B-Instruct was fine-tuned on step-by-step math solutions, the chain-of-thought data of Qwen2.5-Math ([Qwen2.5 technical report](https://arxiv.org/abs/2412.15115), page 5), so it learned to write the steps in training rather than from examples in the prompt.

It is not only math. With PaLM 540B, StrategyQA went from 68.6% to 77.8% and sports understanding from 80.5% to 95.4% (Table 4, page 22).

## Questions

1. How many tokens does a step-by-step reply use, against an answer given at once?
2. When does a step-by-step reply count as no answer?
3. The paper found no gain from chain of thought in small models. Why does this 1.5B model gain?

<details>
<summary>Answers</summary>

1. About 315 per problem, against 4.
2. When it reaches the 768-token limit before any boxed answer, since its last number comes from the middle of its working.
3. Qwen2.5-1.5B-Instruct was fine-tuned on step-by-step math solutions (Qwen2.5 technical report, page 5), so it learned to write the steps in training rather than from examples in the prompt.

</details>

## What broke next

The authors list the limits themselves: "there is no guarantee of correct reasoning paths", and writing chains of thought by hand, cheap for a few prompt examples, could cost too much for fine-tuning (page 9). DeepSeek-R1 puts it more sharply: reasoning built this way is "heavily contingent upon extensive human-annotated demonstrations", and a model copying human reasoning is capped by the examples it was given (DeepSeek-R1, pages 1 and 2). [Step 11](../11-deepseek-r1/) lets the model learn to reason by checking its answers.

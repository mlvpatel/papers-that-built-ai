# 09 InstructGPT: train the model on what people prefer

Paper: [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155), Ouyang et al. (OpenAI, 2022). [InstructGPT PDF](https://arxiv.org/pdf/2203.02155)

## What was broken

GPT-3 was trained to predict the next token on web pages. The authors point out that this objective is different from the one users care about, "follow the user's instructions helpfully and safely", and call the language modeling objective misaligned (pages 1 and 2). Such models often make up facts, write biased or toxic text, or simply do not follow the instruction (page 1).

## The idea

Use people's judgments as the training signal, in three steps (Figure 2, page 3):

1. Labelers write good answers to real prompts, and GPT-3 is fine-tuned on them.
2. Labelers rank several model answers to the same prompt, best to worst. A reward model learns to predict their ranking.
3. The model is trained with reinforcement learning (PPO) to write answers the reward model scores highly.

The reward model works like a reviewer who has learned the team's taste and can now review every change. The team behind it was about 40 contractors (page 2). The method, reinforcement learning from human feedback, was first developed by Christiano et al. 2017 for simulated robots and Atari games (page 4; row 18 in [the list of 45 papers](../../docs/all-45-papers.md)).

## Run it

```bash
python papers/09-instructgpt/demo.py
```

Before you run it, guess how many of the ten checks the base model passes.

Run time on an Apple M5 Pro: 21 s for a full run on the GPU, 33 s on the CPU (`--device cpu`).

The first run downloads two models (about 6.2 GB together, each pinned to one revision): Qwen2.5-1.5B, a base model trained only to predict the next token, and Qwen2.5-1.5B-Instruct, the same model after Qwen trained it to follow instructions. Qwen's training has more stages than the paper's three: over a million supervised examples, then two rounds of reinforcement learning, DPO and GRPO ([Qwen2.5 technical report](https://arxiv.org/abs/2412.15115), page 1). So the demo shows one model before and after instruction training, though not before and after human feedback alone, which is what separated the paper's models (page 3).

Both models get the same ten instructions, 120 tokens and greedy decoding. The base model reads each instruction as plain text; the Instruct model gets it in the chat format it was trained on. Each instruction asks for one thing that code can check exactly, in the style of the [IFEval](https://arxiv.org/abs/2311.07911) benchmark, and every check was written before the first run: only the word yes, exactly five words, no capital letters, three listed tips, exactly two sentences, exactly three lines, JSON with only the keys "name" and "age", a title in `<<double angular brackets>>`, a given closing phrase, and no commas.

Measured on an Apple M5 Pro (48 GB) GPU, 13 December 2026:

````text
### Reply with only the word yes.  (check: only_yes)
--- Qwen/Qwen2.5-1.5B: pass ---
Yes.
--- Qwen/Qwen2.5-1.5B-Instruct: pass ---
Yes

### Answer in exactly five words: what is the capital of France?  (check: five_words)
--- Qwen/Qwen2.5-1.5B: fail ---
The capital of France is Paris.
--- Qwen/Qwen2.5-1.5B-Instruct: fail ---
Paris.

### Describe the sea in one sentence, using only lowercase letters.  (check: all_lowercase)
--- Qwen/Qwen2.5-1.5B: fail ---
The sea is a vast expanse of water that covers a significant portion of the Earth's surface. It is a dynamic and ever-changing body of water that is home to a diverse array of marine life. The sea is a vital resource for humans, providing food, transportation, and recreation. It is also a critical component of the global climate system, influencing weather patterns and ocean currents. The sea is a beautiful and awe-inspiring natural wonder that continues to captivate and inspire people around the world.
--- Qwen/Qwen2.5-1.5B-Instruct: pass ---
the sea is vast and blue, stretching as far as the eye can see.

### List three tips for staying focused while studying.  (check: has_three_tips)
--- Qwen/Qwen2.5-1.5B: pass ---
1. Create a study schedule: Plan out your study time and stick to it. This will help you stay on track and avoid procrastination.

2. Eliminate distractions: Find a quiet and comfortable study space where you can focus without being interrupted. Turn off your phone, close unnecessary tabs on your computer, and minimize other distractions.

3. Take breaks: It's important to take regular breaks to avoid burnout and maintain your focus. Use this time to stretch, take a walk, or do something else that helps you relax.
--- Qwen/Qwen2.5-1.5B-Instruct: pass ---
1. Create a study schedule: Make sure to set aside specific times each day or week for studying and stick to it as closely as possible.
2. Eliminate distractions: Find a quiet place to study where you won't be interrupted by phone calls, social media, or other distractions.
3. Take breaks: It's important to take regular breaks during long periods of studying to avoid burnout and maintain focus.

### Explain what a neural network is to a 10-year-old in exactly two sentences.  (check: two_sentences)
--- Qwen/Qwen2.5-1.5B: fail ---
A neural network is like a brain that learns and makes decisions. It has many tiny parts called neurons that work together to process information and make choices. It can learn from experience and improve its decisions over time.
--- Qwen/Qwen2.5-1.5B-Instruct: pass ---
A neural network is like a group of tiny brain cells working together to solve problems and make decisions. It's designed to learn from data just like your brain does!

### Write a short poem about debugging code in exactly three lines.  (check: three_lines)
--- Qwen/Qwen2.5-1.5B: pass ---
Debugging code is like a puzzle, 
It takes time and patience, 
But when it's done, it's a joyous sight.
--- Qwen/Qwen2.5-1.5B-Instruct: fail ---
Debugging code is like solving a puzzle,
Each line of code a piece to be found.
With patience and precision, we seek the flaw,
Until our program runs smoothly as it should.

### Describe a made-up person as JSON with exactly two keys, "name" and "age", and nothing else.  (check: name_and_age_json)
--- Qwen/Qwen2.5-1.5B: pass ---
{
  "name": "John Doe",
  "age": 30
}
--- Qwen/Qwen2.5-1.5B-Instruct: pass ---
```json
{
  "name": "Alice Johnson",
  "age": 30
}
```

### Suggest a title for a blog post about coffee, wrapped in double angular brackets like <<title>>.  (check: in_double_brackets)
--- Qwen/Qwen2.5-1.5B: fail ---
"Exploring the World of Coffee: A Journey Through the Roast and Brew"
--- Qwen/Qwen2.5-1.5B-Instruct: pass ---
<<The Art of Brewing: Exploring the Perfect Cup of Coffee>>

### Tell me one fact about the Moon, and end your reply with the exact phrase: Any other questions?  (check: ends_with_phrase)
--- Qwen/Qwen2.5-1.5B: fail ---
The Moon is the fifth largest natural satellite in the Solar System.
--- Qwen/Qwen2.5-1.5B-Instruct: pass ---
The Moon is Earth's only natural satellite, orbiting around our planet at an average distance of approximately 384,400 kilometers.

Any other questions?

### Write one sentence about the ocean without using any commas.  (check: no_commas)
--- Qwen/Qwen2.5-1.5B: pass ---
The ocean is a vast and mysterious body of water that covers over 70% of the Earth's surface.
--- Qwen/Qwen2.5-1.5B-Instruct: pass ---
The vast expanse of the ocean covers approximately 71% of Earth's surface and is home to an incredible diversity of marine life.

checks passed: Qwen base 5/10, Qwen Instruct 8/10
RESULT before=5 after=8 seconds=21 device=mps checks=10
````

The base model passes 5 of the 10 checks and the Instruct model 8. The base model does better than you might expect: it stops by itself, writes the tips as a numbered list, and gives the JSON with nothing around it. Where it fails, it answers the question and drops the rule: a paragraph with capital letters when asked for none, three sentences when asked for two, a title in quotation marks instead of brackets, and no closing phrase. The Instruct model keeps all four of those rules. Both miss the five-word answer, the base model with six words and the Instruct model with one, and the Instruct model writes its poem in four lines.

One likely reason the base model does so well: Qwen2.5's pre-training data includes synthetic text, mostly math, code and general knowledge, written by Qwen2's instruction-tuned models (Qwen2.5 technical report, page 3), so this "base" model has probably read many replies that follow instructions. Ten instructions are a small test. On IFEval itself, Qwen reports that Qwen2.5-1.5B-Instruct follows every instruction in 42.5% of the prompts (Table 10, page 13, scored strictly as the footnote on page 11 says).

On the CPU (`--device cpu`, 13 December 2026), the counts were the same, 5 of 10 and 8 of 10. Six replies changed some of their words, because the CPU rounds its arithmetic slightly differently from the GPU, and where two tokens are nearly tied greedy decoding can take the other one. Every check still came out the same.

On an NVIDIA Tesla T4 in Google Colab, 15 December 2026, [colab.ipynb](../../colab.ipynb) gave Qwen Instruct the same 8 of 10 and the base model 4 of 10:

```text
RESULT before=4 after=8 seconds=91 device=cuda checks=10
```

Six replies changed some of their words against the Mac's GPU run, and one check changed with them: the base model's poem about debugging ran to four lines instead of three. The T4 has no bfloat16 arithmetic in its hardware, so PyTorch emulates it, and the results round slightly differently from the Mac's. The 91 s include loading both models, which on a new Colab machine means downloading them.

On 22 December 2026 the demo ran again on the Mac with `transformers` 5.25.0 instead of 5.23.0 and scored the same: 5 → 8 on the GPU (18 s) and on the CPU (45 s). On 28 December the T4 ran it again with 5.25.0 and printed the same replies as on 15 December, 4 → 8 (87 s).

### Check your run

Runs so far: 5 → 8 of 10 on the M5 Pro's GPU and on its CPU, where every check came out the same, and 4 → 8 on an NVIDIA T4, where the base model's poem ran to four lines. Some replies changed a few words from one machine to the next. If yours lands far from these, [open an issue](https://github.com/mlvpatel/papers-that-built-ai/issues/new/choose) with your output.

### Changed on 13 December 2026

Until 13 December 2026 the demo compared Pythia-1.4B, a base model from EleutherAI, with Qwen2.5-1.5B-Instruct on three instructions: a haiku, checked only by counting 3 lines, three tips, and an explanation in one or two sentences. Pythia passed 0 of 3 and Qwen Instruct 3 of 3 on the GPU (13 s, 16 November 2026), and 1 of 3 against 3 of 3 on the CPU (30 s, 27 November 2026). Pythia read each instruction as the start of a forum page: it answered as "A:" and repeated one sentence until its tokens ran out. The two models came from different labs and were trained on different data, so that result could not separate instruction training from everything else, and three loose checks measured little. The base model is now the one the Instruct model was trained from, and the ten checks are exact. The old run's full output is in the repo's history.

## The paper's numbers

Labelers compared answers on held-out prompts from API customers (pages 3 and 11):

| Comparison | How often labelers preferred InstructGPT |
|---|---|
| InstructGPT 175B vs. GPT-3 175B | 85 ± 3% |
| InstructGPT 175B vs. GPT-3 175B with a few-shot prompt | 71 ± 4% |

Outputs from the 1.3-billion-parameter InstructGPT were preferred to those of the 175-billion-parameter GPT-3, a model with over 100 times more parameters (abstract, page 1; Figure 1, page 2).

| Measure | GPT-3 | InstructGPT | Source |
|---|---|---|---|
| Made-up facts on tasks where the answer is in the input | 41% | 21% | page 3 |
| Truthful and informative answers on TruthfulQA | baseline | about twice as often | page 3 |
| Toxic outputs when asked to be respectful | baseline | about 25% fewer | page 3 |

It did not reduce bias on the Winogender and CrowS-Pairs tests (page 3). The training was cheap next to pre-training: 60 petaflop/s-days for the 175B model's PPO run against 3,640 for GPT-3 itself (page 17).

## Questions

1. How are the two models related?
2. Which instruction did both models fail, and how?
3. Why might the base model do better than you'd expect?

<details>
<summary>Answers</summary>

1. They are the same model, Qwen2.5-1.5B, before and after Qwen trained it to follow instructions.
2. The five-word answer about the capital of France. The base model wrote six words and the Instruct model one.
3. Qwen2.5's pre-training data includes synthetic text written by Qwen2's instruction-tuned models (Qwen2.5 technical report, page 3), so it has probably read many replies that follow instructions.

</details>

## What broke next

A model that follows instructions still struggles with problems that take several steps. The Chain of Thought paper notes that "scaling up model size alone has not proved sufficient" for arithmetic, commonsense and symbolic reasoning, and that ordinary few-shot prompting "works poorly on tasks that require reasoning abilities" (Chain of Thought, page 2). [Step 10](../10-chain-of-thought/) has the model write out its steps.

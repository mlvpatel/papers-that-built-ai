<div align="center">

# Papers That Built Modern AI

How today's AI was built, one research paper at a time.<br/>
14 landmark papers from 1986 to 2025, in 12 steps that each have a short page and a demo you run on your own machine.

[![CI](https://github.com/mlvpatel/papers-that-built-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/mlvpatel/papers-that-built-ai/actions/workflows/ci.yml)
![Python 3.12 or 3.13](https://img.shields.io/badge/python-3.12%20%7C%203.13-3776AB)
![PyTorch 2.15](https://img.shields.io/badge/PyTorch-2.15-EE4C2C)
[![Code: MIT](https://img.shields.io/badge/code-MIT-2EA44F)](LICENSE)
[![Pages: CC BY 4.0](https://img.shields.io/badge/pages-CC%20BY%204.0-lightgrey)](LICENSE-CONTENT)

**14 papers · 12 steps · 13 runnable demos · every paper number cited to its page**

[What this is](#what-this-is) · [Pick your path](#pick-your-path) · [The story](#the-story-in-12-steps) · [The 14 papers](#the-14-papers) · [Results](#results) · [Run it](#run-it) · [The math](#the-math-behind-each-step) · [Glossary](#glossary)

**[Start here: 00 AlexNet](papers/00-alexnet/)**

</div>

## What this is

The chatbots, photo apps and coding assistants of today run on ideas that were first published as research papers. This repo takes 14 of those papers and gives each one two things:

- **A short page** in plain words: what was broken before the paper, the one idea that fixed it, the numbers the paper itself reported, and what broke next.
- **A small program** that runs the same experiment twice, once without the paper's idea and once with it, and prints a score for each. You see the problem and the fix on your own computer.

You may know eight of these papers by name: Word2Vec, the Transformer, GPT-1, BERT, the scaling laws, GPT-3, InstructGPT and Chain of Thought. The other six are the ones around them that rarely make the list: AlexNet, backpropagation, attention (Bahdanau et al.), ResNet, Chinchilla and DeepSeek-R1.

## Pick your path

- If you're new to AI and don't write code, read [the story in 12 steps](#the-story-in-12-steps) below, then the first two sections of any step page, "What was broken" and "The idea". The [glossary](#glossary) explains the terms, and a web browser is all you need.
- If you can run commands in a terminal, go to [Run it](#run-it): install once, run any step, and compare the before and after it prints with the [results](#results). You need Python 3.12 or 3.13 and a laptop, with 16 GB of memory for Act 2.
- If you work in machine learning, start with [the math](#the-math-behind-each-step), [annotated_gpt.py](papers/annotated_gpt.py), and "The paper's numbers" on each page, where every number is cited by table, figure or page. The papers are linked in the [reading list](docs/reading-list.md).

Every step page has the same five parts: what was broken, the idea, run it, the paper's numbers, and what broke next. Each one also asks you to guess before you run the demo, says where runs so far have landed, and ends with a few questions, answers folded away.

## The story in 12 steps

```mermaid
flowchart TB
    accTitle: The 12 steps in order
    accDescr: Act 1, steps 00 to 07, trains small models on a laptop: AlexNet 2012, backpropagation 1986, Word2Vec 2013, attention 2014, the Transformer 2017, ResNet 2015, GPT-1 and BERT 2018, and the scaling laws and Chinchilla 2020 and 2022. Act 2, steps 08 to 11, runs open models: GPT-3 2020, InstructGPT 2022, Chain of Thought 2022 and DeepSeek-R1 2025.
    subgraph act1 ["Act 1: run it on a laptop"]
        direction TB
        subgraph row1 [" "]
            direction LR
            A00["00 AlexNet<br/>2012"] --> A01["01 Backprop<br/>1986"] --> A02["02 Word2Vec<br/>2013"] --> A03["03 Attention<br/>2014"]
        end
        subgraph row2 [" "]
            direction LR
            A04["04 Transformer<br/>2017"] --> A05["05 ResNet<br/>2015"] --> A06["06 GPT-1 + BERT<br/>2018"] --> A07["07 Scaling laws<br/>+ Chinchilla<br/>2020, 2022"]
        end
        row1 --> row2
    end
    subgraph act2 ["Act 2: what made it talk"]
        direction LR
        B08["08 GPT-3<br/>2020"] --> B09["09 InstructGPT<br/>2022"] --> B10["10 Chain of Thought<br/>2022"] --> B11["11 DeepSeek-R1<br/>2025"]
    end
    act1 --> act2
    style row1 fill:none,stroke:none
    style row2 fill:none,stroke:none
```

The steps are numbered 00 to 11, so there are 12 of them, and steps 06 and 07 each cover two papers: 14 papers in all. They follow the order in which the ideas build on each other, not the order they were published. Step 00 starts with the 2012 result that began the deep learning era, and step 01 goes back to 1986 for how such a network learns at all. ResNet (2015) comes after the Transformer (2017) because the demo needs its fix only once the model gets deep.

Each step below says what was broken before the paper, the idea that fixed it, and what the demo shows on your computer.

### Act 1: the building blocks

Small models trained from scratch on your own computer: photos for step 00, four points for step 01, random strings for step 03, and the plays of Shakespeare for the rest.

- [00 AlexNet](papers/00-alexnet/), 2012. A plain network reads a photo as one long list of pixels, so it has to learn an edge separately for every spot it could appear in. AlexNet slides small learned filters across the image, so a pattern learned once is found anywhere, and trains on GPUs. In the demo, the share of test photos labeled right goes from 52% to 74%.
- [01 Backpropagation](papers/01-backprop/), 1986. A hidden layer lets a network solve harder problems, but nobody had a reliable way to train it. Backpropagation measures the error at the output and sends it backwards, layer by layer, to work out how each weight should change. In the demo, a network learns XOR, which no straight line can split, and goes from 2 of 4 points right to all 4.
- [02 Word2Vec](papers/02-word2vec/), 2013. To a computer a word was an ID number, with no sense that *king* and *queen* are related. Word2Vec learns a list of numbers for each word by predicting its neighbours, so words used in similar places end up close. In the demo, related pairs such as day and night start no closer than random pairs (a score of -0.02, where 0 is chance) and end clearly closer (0.25).
- [03 Attention](papers/03-attention/), 2014. Translation models squeezed a whole sentence into one fixed-size summary first, so long sentences lost detail. Attention lets the model look back at every input word while it writes each output word, and weigh which ones matter. In the demo, a model reversing 32-letter strings gets 26% of the letters right without attention and 94% with it.
- [04 Transformer](papers/04-transformer/), 2017. Language models read text one position at a time, so training could not run in parallel. The Transformer drops the one-at-a-time reading: every position looks at every other one at once, through attention. In the demo, the same 1,500 training steps take 11 s instead of 28 s on a Mac's GPU, at slightly lower quality per step at this tiny size.
- [05 ResNet](papers/05-resnet/), 2015. Past a certain depth, adding layers made a network train worse, not better. ResNet has each block add a small change to its input instead of replacing it, which is called a skip connection. In the demo, a 24-block model ends at a loss of 3.36 without skip connections and 1.67 with them, where lower is better.
- [06 GPT-1 and BERT](papers/06-pretraining/), 2018. Each task needed its own examples labeled by people, and every model started out knowing nothing. These papers first let the model learn the language from plain text, then teach it the task. In the demo, a model trained on the 300 task lines alone tells a real Shakespeare line from the same words shuffled 60% of the time, and one trained on the rest of the plays as well does it 91% of the time, where 50% is chance.
- [07 Scaling laws and Chinchilla](papers/07-scaling/), 2020 and 2022. Nobody could say in advance how big a model should be or how much text it should read. Kaplan et al. measured it and found that loss falls along a predictable curve as models grow; Chinchilla added that a fixed budget should grow model and data together. In the demo, with the same training steps the loss falls from 2.35 for the smallest model to 1.70 for the largest, and with the same budget the biggest model no longer wins.

### Act 2: what made it talk

Four small open language models, downloaded once (12.7 GB). Each step asks the same questions twice, without and with the paper's idea.

- [08 GPT-3](papers/08-gpt3/), 2020. Every new task meant training the model again on thousands of labeled examples. GPT-3 showed that a large enough model picks up a task from a few solved examples in the prompt, with no retraining. In the demo, a base model gets 3 of 16 items right from the task description alone, and all 16 once a few examples sit above the question.
- [09 InstructGPT](papers/09-instructgpt/), 2022. A model trained to continue web text often ignores the instruction or makes things up. People rank the model's answers, a reward model learns their preferences, and the model is trained to score well with it. In the demo, one small model passes 5 of 10 exact instruction checks before instruction training and 8 of 10 after it.
- [10 Chain of Thought](papers/10-chain-of-thought/), 2022. Models answered multi-step problems in one go, with every step done silently. Chain of Thought has the model write out its working before the answer. In the demo, the same model gets 11 of 100 GSM8K math word problems right when it answers at once, and 72 of 100 when it writes its steps first.
- [11 DeepSeek-R1](papers/11-deepseek-r1/), 2025. Teaching a model to reason needed many worked examples written by people. DeepSeek-R1 rewards only answers a rule can check, and lets the model find its own way to reason. In the demo, a small model fine-tuned on R1's own reasoning solves 12 of 30 hard MATH-500 problems, where an instruction model working step by step solves 6, and it uses almost five times the tokens. Most of its misses were still working when they reached the demo's token limit.

## The 14 papers

Twelve steps, numbered 00 to 11, cover 14 papers, because steps 06 and 07 each cover two. The first column counts the papers.

| # | Step | Year | Paper | Authors | What it made possible |
|---|---|---|---|---|---|
| 1 | [00](papers/00-alexnet/) | 2012 | [ImageNet Classification with Deep Convolutional Neural Networks](https://papers.nips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html) (AlexNet) | Krizhevsky, Sutskever, Hinton. NeurIPS | A network learns its own image filters on GPUs. ImageNet top-5 error fell from 25.7% to 17.0% |
| 2 | [01](papers/01-backprop/) | 1986 | [Learning representations by back-propagating errors](https://doi.org/10.1038/323533a0) | Rumelhart, Hinton, Williams. Nature | The output error flows back through every layer, so hidden units learn their own features. Every model in this repo was trained this way |
| 3 | [02](papers/02-word2vec/) | 2013 | [Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781) (Word2Vec) | Mikolov, Chen, Corrado, Dean. Google | Words become vectors learned from raw text, and vector arithmetic answers analogies: King − Man + Woman ≈ Queen |
| 4 | [03](papers/03-attention/) | 2014 | [Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473) | Bahdanau, Cho, Bengio. ICLR 2015 | The decoder looks back at every input word with learned weights, instead of one fixed-length summary |
| 5 | [04](papers/04-transformer/) | 2017 | [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (Transformer) | Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser, Polosukhin. Google, NeurIPS | Self-attention replaces recurrence, so every position reaches every other in one step and training runs in parallel |
| 6 | [05](papers/05-resnet/) | 2015 | [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385) (ResNet) | He, Zhang, Ren, Sun. Microsoft Research | Skip connections let a 152-layer network train. Adding depth made models better instead of worse |
| 7 | [06](papers/06-pretraining/) | 2018 | [Improving Language Understanding by Generative Pre-Training](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf) (GPT-1) | Radford, Narasimhan, Salimans, Sutskever. OpenAI | Learn the language from unlabeled text first, then the task. GPT-1 scored 74.7 with pre-training and 59.9 without |
| 8 | [06](papers/06-pretraining/) | 2018 | [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/abs/1810.04805) | Devlin, Chang, Lee, Toutanova. Google | The same recipe with a different pre-training task: hide some words and predict them from both sides, where GPT-1 reads only left to right |
| 9 | [07](papers/07-scaling/) | 2020 | [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361) | Kaplan et al. OpenAI | Loss falls along a power law as parameters, data and compute grow, so a big run can be predicted from small ones |
| 10 | [07](papers/07-scaling/) | 2022 | [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) (Chinchilla) | Hoffmann et al. DeepMind | For a fixed budget, grow model size and training data in equal proportion. A 70B model beat the 280B Gopher |
| 11 | [08](papers/08-gpt3/) | 2020 | [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165) (GPT-3) | Brown et al. OpenAI | A 175B model picks up a task from examples in the prompt, with no weight updates |
| 12 | [09](papers/09-instructgpt/) | 2022 | [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) (InstructGPT) | Ouyang et al. OpenAI | A reward model learned from human rankings steers the model. People preferred the 1.3B InstructGPT to the 175B GPT-3 |
| 13 | [10](papers/10-chain-of-thought/) | 2022 | [Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://arxiv.org/abs/2201.11903) | Wei et al. Google | Writing the steps before the answer took PaLM 540B from 18% to 57% on grade-school math |
| 14 | [11](papers/11-deepseek-r1/) | 2025 | [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948) | DeepSeek-AI | Reinforcement learning on answers a rule can check teaches long reasoning with no human-written traces |

Every number above comes from the paper and is cited with its table or page on the step's page. PDF links for all 14 are in the [reading list](docs/reading-list.md), and the [full list of 45 papers](docs/all-45-papers.md) covers the ones this repo leaves out.

## Results

Measured on an Apple M5 Pro (48 GB), 16 November 2026, for steps 02, 04, 05 and 07 again on 11 December 2026, and for steps 09 to 11 again on 13 December 2026, after the changes listed under each table. Lower loss is better; for accuracy and the counts in Act 2, higher is better. Each page shows the full output.

### Act 1: small models trained from scratch

| Step | Before → after | Full run, GPU | `--quick`, CPU |
|---|---|---|---|
| [00 AlexNet](papers/00-alexnet/) | Test accuracy 52.2% → 74.4% | 40 s | 52.0% → 73.6% in 76 s |
| [01 Backprop](papers/01-backprop/) | XOR solved 50% → 100% | 1 s (CPU) | same run |
| [02 Word2Vec](papers/02-word2vec/) | Pair score -0.016 → 0.253 | 12 s | -0.016 → 0.255 in 3 s |
| [03 Attention](papers/03-attention/) | Characters right at length 32: 26.0% → 94.2% | 63 s | 23.4% → 65.3% in 17 s |
| [04 Transformer](papers/04-transformer/) | Loss 1.61 → 1.72, training 28 s → 11 s | 40 s | 1.85 → 2.13 in 12 s |
| [05 ResNet](papers/05-resnet/) | Loss of a 24-block model 3.36 → 1.67 | 152 s | 3.36 → 2.10 in 117 s |
| [06 Pre-training](papers/06-pretraining/) | Picks the real line 59.8% → 91.4% | 84 s | 63.8% → 72.6% in 41 s |
| [07 Scaling](papers/07-scaling/) | Loss 2.35 → 1.70 as size grows | 115 s | 2.69 → 2.16 in 55 s |
| [annotated_gpt.py](papers/annotated_gpt.py) | Held-out loss 4.195 → 1.794 | 54 s | 4.195 → 2.262 in 35 s |

Step 04's Transformer is slightly worse after the same number of steps but trains more than twice as fast on the Mac's GPU; its page explains why that speed was the paper's argument, and shows that an NVIDIA T4 had no gap. GPU runs are not bit-for-bit repeatable, so steps 03, 05 and 06 and annotated_gpt.py can land a little differently each time. The `--quick` CPU runs repeated exactly when re-run. They train for fewer steps, so most end short of the full run; step 07's budget is too small to show the valley, as its page explains.

Re-measured on 11 December 2026: steps 04, 05 and 07 now score every model on the same validation batches, step 02 drops tokens that were a lone quote mark, and step 07 lowers its learning rate tenfold over each run, as Chinchilla did. Each change was fixed before the new run. Until then this table showed, for the full run and then `--quick`: 02, -0.016 → 0.258 and 0.259; 04, training 29 s → 12 s and 1.85 → 2.12; 05, 3.36 → 1.67 and 3.35 → 2.08; 07, 2.21 → 1.66 and 2.54 → 2.02, with the best size at a fixed budget 64 wide, where it is now the smallest, 32 wide. Steps 03, 05 and 06 and annotated_gpt.py were also run with five seeds each; their pages, and the section on annotated_gpt.py below, show the spread.

### Act 2: small open models

| Step | Before → after | Full run, GPU | On the CPU |
|---|---|---|---|
| [08 GPT-3](papers/08-gpt3/) | Items right, no examples → a few examples: 3/16 → 16/16 | 12 s | 4/16 → 16/16 in 48 s |
| [09 InstructGPT](papers/09-instructgpt/) | Checks passed, Qwen base → Qwen Instruct: 5/10 → 8/10 | 21 s | 5/10 → 8/10 in 33 s |
| [10 Chain of Thought](papers/10-chain-of-thought/) | GSM8K problems right, answer at once → step by step: 11/100 → 72/100 | 684 s | 11/100 → 70/100 in 1,801 s |
| [11 DeepSeek-R1](papers/11-deepseek-r1/) | MATH-500 level 5 problems right, Qwen step by step → R1-distill: 6/30 → 12/30 | 2,461 s | 6/30 → 9/30 in 7,328 s |

The CPU column was measured with `--device cpu` on the same machine, on 27 November 2026 for step 08 and on 13 December 2026 for steps 09 to 11. Greedy decoding picks the most likely next token every time, and the CPU rounds its arithmetic slightly differently from the GPU, so where two tokens are nearly tied the reply can change. In step 08 that raised the "before" count by one. Step 09 scored the same, and step 10 solved two fewer problems step by step. In step 11, R1 samples its answers and draws different random numbers on the CPU: it reached its 4,096-token limit before an answer on four problems it solved on the GPU, solved one the GPU run had not, and finished with 9 to Qwen's 6. Each step page compares the two runs.

With `--quick`, steps 10 and 11 ask only their first 10 problems. On 17 December 2026 step 10 went from 2/10 to 6/10 in 60 s on the GPU and from 2/10 to 5/10 in 188 s on the CPU, and step 11 from 3/10 to 5/10 on both, in 728 s and 2,438 s.

Run again on 22 and 24 December 2026, after `transformers` moved from 5.23.0 to 5.25.0 for a security fix in a part these demos don't use. On the same Mac, every score and token count came out the same: all four steps at full length on the GPU, steps 08 and 09 on the CPU, and steps 10 and 11 with `--quick` on both. The full GPU runs took 9 s, 18 s, 613 s and 2,169 s; the table keeps the first times. The full CPU runs of steps 10 and 11 followed on 29 December, again with the same scores and token counts, in 1,382 s and 8,851 s. The T4 ran everything again on 28 December, as described [below](#on-an-nvidia-t4).

Changed on 13 December 2026: step 09 now compares one model before and after instruction training, with ten instructions that code checks exactly, and steps 10 and 11 use slices of the benchmarks their papers report, fixed before the first run. A step-by-step reply cut off before its answer now counts as no answer. Until then this table showed, on the GPU and then the CPU: 09, Pythia against Qwen Instruct on three instructions, 0/3 → 3/3 and 1/3 → 3/3; 10, twelve hand-written problems, 2/12 → 11/12 both times; 11, four problems, 3/4 → 4/4 and 4/4 → 3/4. Each page says why it changed.

### On an NVIDIA T4

Run on 15 December 2026 in Google Colab, on an NVIDIA Tesla T4 (16 GB), with [colab.ipynb](colab.ipynb) and the versions pinned that day (PyTorch 2.15.0 built for CUDA 13.2, Transformers 5.23.0). Every demo ran at full length on the GPU, except step 01, which runs on the CPU. Each page shows the RESULT line and what changed.

| Step | Tesla T4 | Apple M5 Pro GPU, from the tables above |
|---|---|---|
| [00 AlexNet](papers/00-alexnet/) | 53.8% → 74.4% in 56 s | 52.2% → 74.4% in 40 s |
| [01 Backprop](papers/01-backprop/) | 50% → 100% in 4 s (CPU) | 50% → 100% in 1 s (CPU) |
| [02 Word2Vec](papers/02-word2vec/) | -0.016 → 0.253 in 28 s | -0.016 → 0.253 in 12 s |
| [03 Attention](papers/03-attention/) | 25.3% → 95.8% in 101 s | 26.0% → 94.2% in 63 s |
| [04 Transformer](papers/04-transformer/) | 1.61 → 1.72, training 9 s → 10 s | 1.61 → 1.72, training 28 s → 11 s |
| [05 ResNet](papers/05-resnet/) | 3.36 → 1.67 in 151 s | 3.36 → 1.67 in 152 s |
| [06 Pre-training](papers/06-pretraining/) | 61.6% → 91.4% in 79 s | 59.8% → 91.4% in 84 s |
| [07 Scaling](papers/07-scaling/) | 2.35 → 1.70 in 116 s | 2.35 → 1.70 in 115 s |
| [annotated_gpt.py](papers/annotated_gpt.py) | 4.195 → 1.799 in 61 s | 4.195 → 1.794 in 54 s |
| [08 GPT-3](papers/08-gpt3/) | 4/16 → 16/16 in 53 s | 3/16 → 16/16 in 12 s |
| [09 InstructGPT](papers/09-instructgpt/) | 4/10 → 8/10 in 91 s | 5/10 → 8/10 in 21 s |
| [10 Chain of Thought](papers/10-chain-of-thought/) | 12/100 → 73/100 in 1,456 s | 11/100 → 72/100 in 684 s |
| [11 DeepSeek-R1](papers/11-deepseek-r1/) | 4/30 → 15/30 in 6,120 s | 6/30 → 12/30 in 2,461 s |

Every demo except step 04 showed its idea on the T4. Steps 02, 05 and 07, and step 04's losses, matched the Mac to the printed digits; the rest moved a little, as runs on different hardware do. Step 04's speed did not carry over: the GRU trained as fast as the Transformer, so the speed that was the paper's argument did not show on this GPU. Its page has the details.

PyTorch reported that the T4 has no bfloat16 arithmetic in its hardware, so the Act 2 models, which load in bfloat16, ran on PyTorch's emulation of it. They scored within three items of the Mac, and as on the CPU, the changes come from rounding where two tokens are nearly tied, and in step 11 from R1's random numbers. Act 2 was slower: the step-by-step part of step 10 took 1,420 s against 668 s, and R1's part of step 11 took 5,015 s against 1,975 s. Whether the emulation causes that was not tested. Each time counts from the start of the run, so for steps 00, 08 and 09 it can include a download that the Mac's times leave out.

The notebook ran again in full on a T4 on 28 December 2026, with Transformers 5.25.0; the table keeps the 15 December run. Steps 08 to 11 gave the same answers, scores and token counts as on 15 December, in 42 s, 87 s, 1,503 s and 6,180 s. Steps 01, 02, 04 and 07 gave the same scores too, and step 04 again showed no speed gap, with 9 s for each model. The rest moved a little: step 00 gave 53.8% → 74.6%, step 03 25.7% → 97.3%, step 06 60.0% → 91.4% and `annotated_gpt.py` 4.195 → 1.807. Step 05 gave the same 3.36 → 1.67, with 1.87 instead of 1.88 for the 2-block model.

## Run it

You need Python 3.12 or 3.13; the commands below use 3.12. Act 1 runs from the repo alone, apart from CIFAR-10 for step 00 (about 170 MB). Act 2 downloads 12.7 GB of models on first use. From a clone of this repo:

```bash
python3.12 -m venv .venv
```

```bash
source .venv/bin/activate
```

On Windows, use `py -3.12 -m venv .venv` and `.venv\Scripts\activate` for those first two commands.

```bash
pip install -r requirements.txt -c constraints.txt
```

```bash
python papers/05-resnet/demo.py
```

Each demo picks a GPU when it finds one (Apple `mps` or NVIDIA `cuda`) and falls back to the CPU, except step 01, whose four XOR points always run on the CPU. Pass `--device cpu`, `mps` or `cuda` to choose. On a CPU, add `--quick` to an Act 1 demo for a shorter run. Steps 10 and 11 take `--quick` too, on any device, and then ask only their first 10 problems. The CPU times for Act 2 are in the [results](#act-2-small-open-models). Steps 01 to 07 work offline: steps 01 and 03 make their own data, and the others read Tiny Shakespeare, which is in the repo. Step 00 downloads CIFAR-10 on its first run.

Act 2 uses Pythia-1.4B (2.9 GB, step 08), Qwen2.5-1.5B (3.1 GB, step 09), Qwen2.5-1.5B-Instruct (3.1 GB, steps 09 to 11) and DeepSeek-R1-Distill-Qwen-1.5B (3.6 GB, step 11). Its measured peak memory is 3.9 to 5.9 GB, so a laptop with 16 GB of RAM should run it.

The results were measured on macOS, on an Apple M5 Pro, and once more on an NVIDIA T4 in Google Colab ([results](#on-an-nvidia-t4)). CI runs the tests on Linux, Windows and macOS, with Python 3.12. On 29 December 2026, Python 3.13 gave the same results on the Mac: the tests passed, and every Act 1 demo with `--quick` on the CPU and steps 08 to 11 on the GPU (10 and 11 with `--quick`) printed the same numbers as with 3.12. Nobody has run the full demos on Windows yet; if one fails there, please open an issue. Questions about a step go in [Discussions](https://github.com/mlvpatel/papers-that-built-ai/discussions), and [CONTRIBUTING.md](CONTRIBUTING.md) says how to help.

To run them on an NVIDIA GPU for free, open [colab.ipynb](colab.ipynb) in Colab: [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mlvpatel/papers-that-built-ai/blob/main/colab.ipynb). It runs every demo at full length on a T4, with the same pinned versions, and downloads all the output as one zip file. On 15 December 2026 the demos took 2 h 19 min there, 1 h 42 min of it for step 11.

To run the tests and the linter as CI does, install the tools CI uses and run them from the repo root. The tests run every demo in its shortest mode, which took about 30 seconds on the Apple M5 Pro the results were measured on. The Act 2 tests download only the models' tokenizer and config files, not the weights.

```bash
pip install -r ci-tools.txt
```

```bash
python -m pytest -q
```

```bash
ruff check . && ruff format --check .
```

A second set of checks trains every Act 1 demo except step 00 with `--quick` and fails if one no longer shows its idea, that is, if "after" stops beating "before" by about half the gap in the results above. They run on the CPU, apart from step 04's: of the hardware tried, only Apple's GPU makes its Transformer clearly faster, so that check runs only there. On GitHub's 4-core Linux CPU the Transformer trained in 23 s and the GRU in 21 s, and a full run on an NVIDIA T4 took 10 s against the GRU's 9 s. The checks took 6 minutes on the same Mac, and CI runs them on Linux when a change touches a demo, the data, these checks, the pinned versions or the CI workflow.

```bash
python -m pytest -q -m results
```

## The math behind each step

Each paper's core equation, in the paper's own notation where it has one, with the logic of why it works. Click a step to open it.

<details>
<summary><b>00 AlexNet</b>: one small filter, reused at every position</summary>

A convolutional layer computes each output from a small window of the input, with the same weights $`W`$ at every position $`(i, j)`$, then applies the ReLU $`f(x) = \max(0, x)`$ (section 3.1):

```math
y_{i,j,k} = \max\Big(0,\; b_k + \sum_{c}\sum_{u,v} W_{k,c,u,v}\; x_{i+u,\,j+v,\,c}\Big)
```

The logic is in the two assumptions the paper names on page 1: nearby pixels depend on each other most (so the window is small), and a pattern means the same thing wherever it appears (so the weights are shared). A 3 by 3 filter bank from $`C_{in}`$ to $`C_{out}`$ channels has $`9\,C_{in} C_{out}`$ weights whatever the image size, while a fully connected layer between two feature maps needs one weight per pair of positions. Fewer parameters is why it trains, and GPUs are why it trains fast: five to six days on two GTX 580s (page 7).

</details>

<details>
<summary><b>01 Backpropagation</b>: the chain rule, run backwards</summary>

Measure the error at the output, here the squared difference between the output $`y`$ and the target $`d`$, summed over output units $`j`$ and cases $`c`$:

```math
E = \tfrac{1}{2}\sum_{c}\sum_{j}\big(y_{j,c} - d_{j,c}\big)^2
```

For a unit with total input $`z_j`$ and activation $`f`$, its error signal $`\delta_j = \partial E / \partial z_j`$ comes from the output for the last layer, and from the layer above for every hidden layer:

```math
\delta_j^{\text{output}} = (y_j - d_j)\, f'(z_j) \qquad\qquad \delta_j^{\text{hidden}} = f'(z_j)\sum_k w_{jk}\,\delta_k
```

Every weight then moves downhill by a step $`\varepsilon`$:

```math
\Delta w_{ij} = -\varepsilon\,\frac{\partial E}{\partial w_{ij}} = -\varepsilon\,\delta_j\, y_i
```

The logic: each layer's $`\delta`$ is reused to compute the layer below, so one backward pass costs about as much as one forward pass, however deep the network. Hidden units now get a training signal of their own, which is what lets them invent features (abstract). Written here in modern notation.

</details>

<details>
<summary><b>02 Word2Vec</b>: predict the neighbours, and the vectors appear</summary>

Skip-gram maximises the average log probability of each word's neighbours within a window of size $`c`$, with a softmax over the whole vocabulary of $`W`$ words. The objective is written out in the authors' follow-up paper ([Mikolov et al. 2013b](https://arxiv.org/abs/1310.4546), Equations 1 and 2):

```math
\frac{1}{T}\sum_{t=1}^{T}\;\sum_{-c\le j\le c,\; j\ne 0}\log p(w_{t+j}\mid w_t), \qquad p(w_O\mid w_I) = \frac{\exp\big({v'_{w_O}}^{\top} v_{w_I}\big)}{\sum_{w=1}^{W}\exp\big({v'_{w}}^{\top} v_{w_I}\big)}
```

The denominator touches every word in the vocabulary. Negative sampling, which the demo uses, replaces it with $`k`$ random words drawn from a noise distribution $`P_n`$ (same paper, Equation 4):

```math
\log\sigma\big({v'_{w_O}}^{\top} v_{w_I}\big) + \sum_{i=1}^{k}\mathbb{E}_{w_i\sim P_n(w)}\Big[\log\sigma\big(-{v'_{w_i}}^{\top} v_{w_I}\big)\Big]
```

The logic: words used in the same contexts get pushed towards the same output vectors, so their input vectors end up close. Analogies then become vector arithmetic, answered by the nearest word by cosine distance (pages 2 and 5):

```math
\arg\max_{x}\;\cos\big(v_x,\; v_{\text{king}} - v_{\text{man}} + v_{\text{woman}}\big) = \text{queen}
```

</details>

<details>
<summary><b>03 Attention</b>: a separate context for every output word</summary>

The encoder keeps one annotation $`h_j`$ per input word. Before writing output word $`i`$, the decoder in state $`s_{i-1}`$ scores every annotation, turns the scores into weights and reads their weighted sum (Equations 5 and 6; the alignment model is in Appendix A.1.2):

```math
e_{ij} = v_a^{\top}\tanh\big(W_a s_{i-1} + U_a h_j\big), \qquad \alpha_{ij} = \frac{\exp(e_{ij})}{\sum_{k=1}^{T_x}\exp(e_{ik})}, \qquad c_i = \sum_{j=1}^{T_x}\alpha_{ij}\, h_j
```

The logic: the weights $`\alpha_{ij}`$ sum to 1, so $`c_i`$ is the expected annotation under a soft alignment, and because it is differentiable the alignment is learned with everything else (page 4). Fix $`c_i`$ to the encoder's final state and the model turns back into the plain encoder-decoder (page 14), which is exactly the demo's model without attention. The price is $`T_x \times T_y`$ scores per sentence pair (page 12).

</details>

<details>
<summary><b>04 Transformer</b>: scaled dot-product attention, in parallel</summary>

Pack the queries, keys and values into matrices and compute all positions at once (Equation 1, page 4):

```math
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\Big(\frac{QK^{\top}}{\sqrt{d_k}}\Big)V
```

Run $`h`$ of these side by side on learned projections and join them (page 5):

```math
\mathrm{MultiHead}(Q,K,V) = \mathrm{Concat}(\mathrm{head}_1,\ldots,\mathrm{head}_h)\,W^O, \qquad \mathrm{head}_i = \mathrm{Attention}\big(QW_i^Q,\; KW_i^K,\; VW_i^V\big)
```

Why divide by $`\sqrt{d_k}`$: if the components of $`q`$ and $`k`$ are independent with mean 0 and variance 1, their dot product has variance $`d_k`$, which pushes the softmax into regions with tiny gradients (footnote 4, page 4). In a language model, future positions are set to $`-\infty`$ before the softmax so a token cannot see what comes after it (page 5).

The paper's case against recurrence is Table 1 (page 6), for sequence length $`n`$ and width $`d`$:

| Layer | Work per layer | Sequential steps | Longest path between two positions |
|---|---|---|---|
| Self-attention | O(n² · d) | O(1) | O(1) |
| Recurrent | O(n · d²) | O(n) | O(n) |

</details>

<details>
<summary><b>05 ResNet</b>: learn the change, not the whole mapping</summary>

If a few layers should compute $`H(x)`$, let them learn the residual $`\mathcal{F}(x) = H(x) - x`$ instead and add the input back through a shortcut (Equation 1, page 3):

```math
y = \mathcal{F}\big(x, \lbrace W_i\rbrace\big) + x
```

The logic: a deeper network should never be worse than a shallower one, since the extra layers could copy their input, but plain networks fail to learn that copy (page 1). With a shortcut, copying only needs $`\mathcal{F} \to 0`$, and the shortcut adds no parameters (page 2). Differentiating the block shows why the signal survives depth:

```math
\frac{\partial L}{\partial x} = \frac{\partial L}{\partial y}\Big(1 + \frac{\partial \mathcal{F}}{\partial x}\Big)
```

The $`1`$ carries the gradient straight through every block, whatever the layers inside do.

</details>

<details>
<summary><b>06 GPT-1 and BERT</b>: pre-train on raw text, then fine-tune</summary>

GPT-1 first maximises the likelihood of each token given the $`k`$ before it, over an unlabeled corpus $`\mathcal{U}`$ (Equation 1, page 3):

```math
L_1(\mathcal{U}) = \sum_i \log P\big(u_i \mid u_{i-k},\ldots,u_{i-1};\,\Theta\big)
```

Then it fine-tunes on a labeled set $`\mathcal{C}`$, keeping language modelling as an auxiliary loss with weight $`\lambda`$ (Equations 4 and 5, page 3):

```math
L_2(\mathcal{C}) = \sum_{(x,y)}\log P\big(y \mid x^1,\ldots,x^m\big), \qquad L_3(\mathcal{C}) = L_2(\mathcal{C}) + \lambda\, L_1(\mathcal{C})
```

BERT changes only the pre-training task. It hides a random 15% of the tokens, the set $`M`$, and predicts them from both sides (page 4). The paper gives this loss in words; here it is in modern notation:

```math
\mathcal{L}_{\text{MLM}} = -\sum_{i\in M}\log P\big(x_i \mid x_{\setminus M}\big)
```

The logic: predicting text forces the model to learn grammar, facts and meaning, and none of it needs labels. The task then only has to adapt a model that already knows the language, which is why GPT-1 scored 74.7 with pre-training and 59.9 without (Table 5, page 8).

</details>

<details>
<summary><b>07 Scaling laws and Chinchilla</b>: power laws, and how to split a budget</summary>

Kaplan et al. fit test loss against $`N`$, the parameters without embeddings, as a power law (Equation 1.1, page 4), and count training compute as about $`6N`$ operations per token, $`2N`$ forward and $`4N`$ backward (page 7):

```math
L(N) = \Big(\frac{N_c}{N}\Big)^{\alpha_N}, \quad \alpha_N \approx 0.076 \qquad\qquad C \approx 6ND
```

Doubling $`N`$ multiplies the loss by $`2^{-\alpha_N} \approx 0.95`$ (page 5). Their best model size grew as $`N \propto C^{0.73}`$ (page 5), so most of a bigger budget went into parameters.

Chinchilla models the loss as a function of both parameters and training tokens $`D`$ (Equation 2, page 6):

```math
\hat{L}(N, D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}}
```

$`E`$ is the entropy of natural text, the second term is the cost of a finite model and the third the cost of finite training (page 6). Minimising $`\hat{L}`$ under $`6ND = C`$ gives (Equation 4, page 7):

```math
N_{opt} \propto C^{a}, \quad D_{opt} \propto C^{b}, \qquad a = \frac{\beta}{\alpha + \beta}, \quad b = \frac{\alpha}{\alpha + \beta}
```

The logic: $`a + b = 1`$, so when $`\alpha`$ and $`\beta`$ are close, model size and data each grow as about $`\sqrt{C}`$. Chinchilla's three methods put $`a`$ at 0.46 to 0.50, against Kaplan's 0.73 (Table 2, page 8).

</details>

<details>
<summary><b>08 GPT-3</b>: the task lives in the prompt</summary>

GPT-3 is a next-token predictor. In-context learning puts a task description and $`k`$ solved examples in front of a new input $`x`$ and reads off the most likely completion, with the weights $`\theta`$ frozen:

```math
\hat{y} = \arg\max_{y}\; P_{\theta}\big(y \mid \text{description},\; (x_1, y_1),\ldots,(x_k, y_k),\; x\big)
```

$`k = 0`$ is zero-shot, $`k = 1`$ one-shot, and few-shot uses as many as fit, typically 10 to 100 (pages 5 and 6).

The logic: no gradient step happens. The examples only change what the model conditions on, so one model serves every task. The effect grows with size: across 42 benchmarks, few-shot accuracy climbs faster with model size than zero-shot accuracy does (Figure 1.3, page 5).

</details>

<details>
<summary><b>09 InstructGPT</b>: a reward model from human rankings, then PPO</summary>

Labelers rank $`K`$ answers to a prompt $`x`$. The reward model $`r_{\theta}`$ learns to score the preferred answer $`y_w`$ above the other $`y_l`$ in every one of the $`\binom{K}{2}`$ pairs (Equation 1, page 8):

```math
\mathrm{loss}(\theta) = -\frac{1}{\binom{K}{2}}\;\mathbb{E}_{(x,\, y_w,\, y_l)\sim D}\Big[\log\sigma\big(r_{\theta}(x, y_w) - r_{\theta}(x, y_l)\big)\Big]
```

The policy is then trained with PPO to maximise reward, with a KL penalty that keeps it close to the supervised model and a term that keeps fitting the pre-training data (Equation 2, page 9):

```math
\mathrm{objective}(\phi) = \mathbb{E}_{(x,y)\sim D_{\pi_{\phi}^{\mathrm{RL}}}}\Big[r_{\theta}(x,y) - \beta\log\frac{\pi_{\phi}^{\mathrm{RL}}(y\mid x)}{\pi^{\mathrm{SFT}}(y\mid x)}\Big] + \gamma\;\mathbb{E}_{x\sim D_{\mathrm{pretrain}}}\Big[\log \pi_{\phi}^{\mathrm{RL}}(x)\Big]
```

The logic: the difference in rewards is the log odds that a labeler prefers one answer (page 8), so the reward model turns a set of rankings into a score for any answer. The $`\beta`$ term stops the policy from drifting into text that fools the reward model, and the $`\gamma`$ term fixes the drop on public benchmarks (page 9).

</details>

<details>
<summary><b>10 Chain of Thought</b>: generate the steps, then the answer</summary>

Each prompt example becomes a triple: question, chain of thought, answer (page 2). With exemplars $`E`$ and a new question $`q`$, the model writes a rationale $`r`$ before the answer $`a`$, so by the chain rule of probability:

```math
P(r, a \mid E, q) = P(r \mid E, q)\cdot P(a \mid E, q, r)
```

The logic: the answer is now conditioned on steps the model has already written, and each step is a small computation it can get right. The tokens themselves are not the reason. When the model writes a row of dots as long as the equation it needs, it does about as well as with no help (page 6). The gain appears only at around 100B parameters (page 4).

</details>

<details>
<summary><b>11 DeepSeek-R1</b>: GRPO with rewards a rule can check</summary>

For each question $`q`$, GRPO samples a group of $`G`$ answers from the current policy and scores each one against the others, so it needs no value model (Equations 1 and 3, page 3):

```math
\mathcal{J}_{GRPO}(\theta) = \mathbb{E}\Big[\frac{1}{G}\sum_{i=1}^{G}\Big(\min\Big(\frac{\pi_{\theta}(o_i\mid q)}{\pi_{\theta_{old}}(o_i\mid q)}A_i,\; \mathrm{clip}\Big(\frac{\pi_{\theta}(o_i\mid q)}{\pi_{\theta_{old}}(o_i\mid q)},\, 1-\varepsilon,\, 1+\varepsilon\Big)A_i\Big) - \beta\, \mathbb{D}_{KL}\big(\pi_{\theta}\,\Vert\,\pi_{ref}\big)\Big)\Big]
```

```math
A_i = \frac{r_i - \mathrm{mean}(r_1,\ldots,r_G)}{\mathrm{std}(r_1,\ldots,r_G)}
```

The reward for R1-Zero is a rule, not a model: a correct final answer plus the right format, with equal weight (Equation 4, page 4):

```math
\mathit{Reward}_{rule} = \mathit{Reward}_{acc} + \mathit{Reward}_{format}
```

The logic: an answer earns a positive advantage only by beating the other answers to the same question, and a correct answer can be checked by a rule or a compiler, so there is no reward model to fool. Nothing rewards how the model reasons, yet its answers grew longer through training and it learned to re-check its work (Figure 1b and Table 2, pages 4 and 5). AIME 2024 accuracy rose from 15.6% to 77.9% (page 4).

</details>

## The whole of Act 1 in one file

[`papers/annotated_gpt.py`](papers/annotated_gpt.py) is the small GPT that steps 03 to 07 build, with every line tagged by the paper it came from. One Transformer block, without its `__init__`:

```python
class Block(nn.Module):
    def attention(self, x):
        b, t, _ = x.shape
        qkv = self.qkv(x).view(b, t, 3, HEADS, WIDTH // HEADS)  # [04 Transformer] heads
        q, k, v = qkv.permute(2, 0, 3, 1, 4)  # [04 Transformer] one q, k, v per head
        scores = q @ k.transpose(-2, -1) / math.sqrt(WIDTH // HEADS)  # [04] Eq. 1
        scores = scores.masked_fill(~self.mask[:t, :t], -math.inf)  # [04] no future
        weights = scores.softmax(-1)  # [03 Attention] weights over positions sum to 1
        out = weights @ v  # [03 Attention] weighted sum of the values
        return self.proj(out.transpose(1, 2).reshape(b, t, WIDTH))  # [04] join heads

    def forward(self, x):
        x = x + self.attention(self.ln1(x))  # [05 ResNet] add; [GPT-2, all-45 #22]
        return x + self.ff2(F.gelu(self.ff1(self.ln2(x))))  # [05] [GPT-2 #22] [06 GELU]
```

It trains on Tiny Shakespeare in 54 seconds on an Apple M5 Pro GPU, then writes its own text. Over five seeds, `--seed 0` to `--seed 4`, run on 11 December 2026, its held-out loss after training was between 1.762 and 1.791; the results table shows the first run, 1.794, and runs on 16 and 28 December gave 1.802 and 1.807. On an NVIDIA T4 in Google Colab, on 15 December 2026, it gave `RESULT before=4.195 after=1.799 seconds=61 device=cuda steps=3954`, and on 28 December 1.807. With `--quick` on the Mac's CPU it went from 4.195 to 2.262, and the repo's tests count a `--quick` run as working if the held-out loss falls by at least 0.9.

## How the repo is built

Each step is one folder in `papers/` with a page (`README.md`) and a program (`demo.py`). Every demo is a single file you can read on its own, so small helpers such as the device choice, batching and model loading are copied into each one on purpose rather than shared. It ends by printing one line, `RESULT before=… after=…`, and the tests check that line on every pull request.

## Glossary

| Term | What it means here |
|---|---|
| Model | A program with a large set of adjustable numbers that turns an input, such as a photo or a sentence, into an output, such as a label or the next word. |
| Neural network | A model built from many simple units: each one multiplies its inputs by its weights, adds them up and passes the result on. Every model in this repo is one. |
| Layer | One stage of a network: a group of units that all read the same inputs. A hidden layer sits between the input and the output, so its values never appear in the data (step 01). |
| Parameters, or weights | The adjustable numbers inside a model. Training sets them. GPT-3 has 175 billion; the models in Act 1 are small enough to train on a laptop in minutes. |
| Training | Showing a model many examples and nudging its parameters after each batch, so its outputs move closer to the right ones. Step 01 shows how. |
| Loss | One number for how wrong a model is on average. Training pushes it down, so lower is better. |
| Accuracy | The share of answers that are right. Higher is better. |
| GPU | A chip built to do many small calculations at once, which is what training needs. PyTorch calls Apple's GPU `mps` and NVIDIA's `cuda`. |
| Token | The unit a language model reads and writes: a word, part of a word, or a single character. Steps 03 to 07 work with single characters. |
| Attention | A way for a model to look back over all of its input and weigh which parts matter for what it writes next, with the weights learned in training (steps 03 and 04). |
| Prompt | The text you give a language model to continue or answer. |
| Pre-training and fine-tuning | Pre-training teaches a model the language from a large amount of plain text. Fine-tuning then trains it a little more on one task (step 06). |
| Reinforcement learning | Training by reward instead of by worked answers: the model tries, gets a score, and shifts towards what scored well (steps 09 and 11). |
| Open model | A model whose weights anyone can download and run on their own machine, like the four in Act 2. |
| Greedy decoding and sampling | Two ways to pick each next token. Greedy decoding always takes the most likely one, so the same prompt gives the same reply every time. Sampling draws at random among the likely ones, so replies vary from run to run. Act 2 decodes greedily, except for the R1 model in step 11, which samples at the temperature DeepSeek recommends. |
| bfloat16 | A way to store each number in 16 bits instead of the usual 32. It keeps the same range of sizes with fewer digits of precision, and halves the memory a model needs. The Act 2 demos load their models this way. |
| safetensors | A file format for model weights that holds only the numbers. The older format, Python's pickle, can run code while it loads, so the Act 2 demos load only safetensors files. |

## Data and license

Tiny Shakespeare (`data/tinyshakespeare.txt`, 1.1 MB) is the sample of Shakespeare's plays from Andrej Karpathy's [char-rnn](https://github.com/karpathy/char-rnn) project, copied unchanged. The plays are in the public domain.

The test sets for steps 10 and 11 are copied unchanged into `data/`, and were fixed before either demo first ran on them. `gsm8k-test-1-100.jsonl` holds the first 100 problems of the [GSM8K](https://github.com/openai/grade-school-math) test set. `math500-level5-first30.jsonl` holds the first 30 problems of [MATH-500](https://github.com/openai/prm800k) at level 5, the hardest, whose answer is a whole number. Both sources are under the MIT License; [data/LICENSE-test-sets.txt](data/LICENSE-test-sets.txt) names the exact files and commits and carries their notices.

CIFAR-10, used in step 00, is not in the repo. Step 00 downloads it through torchvision from the [CIFAR-10 site](https://www.cs.toronto.edu/~kriz/cifar.html) into `data/`, which git ignores. The site gives no license; it asks anyone who uses the dataset to cite Alex Krizhevsky's 2009 tech report, *Learning Multiple Layers of Features from Tiny Images*.

The Act 2 models are not in the repo either: each demo downloads them from Hugging Face at a pinned commit. At those commits, the model cards list Pythia-1.4B, Qwen2.5-1.5B and Qwen2.5-1.5B-Instruct under the Apache 2.0 license and DeepSeek-R1-Distill-Qwen-1.5B under the MIT License. DeepSeek's card adds that the model is derived from Qwen2.5, which is under Apache 2.0.

Code under the [MIT License](LICENSE). The written pages under [CC BY 4.0](LICENSE-CONTENT).

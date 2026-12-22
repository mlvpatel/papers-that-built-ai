# 07 Scaling laws: how big, and for how long

Papers: [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361), Kaplan et al. (OpenAI, 2020). [Scaling laws PDF](https://arxiv.org/pdf/2001.08361). [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) (Chinchilla), Hoffmann et al. (DeepMind, 2022). [Chinchilla PDF](https://arxiv.org/pdf/2203.15556)

## What was broken

After step 06, a model can learn from any amount of raw text. That leaves practical questions: how big should the model be, how much text should it read, and how should a fixed budget be split between the two? Getting this wrong is expensive, because a large model can usually be trained only once (Chinchilla, page 1).

## The idea

Measure it. Kaplan et al. trained Transformers from a thousand to a billion parameters (Figure 2, page 4) and found that loss falls along a smooth power law as model size, data and compute grow. So the result of a big run can be predicted from small ones. Their advice for a fixed budget was to put most of it into model size.

Chinchilla revisited that advice with over 400 models (page 1). With compute held fixed, loss against model size has a clear valley (Figure 3, page 6): too small and the model runs out of capacity, too big and it sees too little data. Their conclusion was to grow model size and training data in equal proportion.

The demo counts compute as parameters times data seen. The papers multiply that by 6 for the forward and backward passes (Kaplan, pages 6 and 7), a constant that does not change which size wins. Every size gets the same budget:

```python
budget = size(vocab, BUDGET_WIDTH) * steps  # parameters x steps
budget_steps = max(1, round(budget / n))  # smaller models get more steps
```

## Run it

```bash
python papers/07-scaling/demo.py
```

Before you run it, guess which of the five widths ends up best when every size gets the same compute.

Run time on an Apple M5 Pro: 115 s for a full run on the GPU, 55 s with `--quick` on the CPU.

The demo trains five widths of the step 06 model on Tiny Shakespeare. First every size gets the same 1,000 steps (Kaplan). Then every size gets the same compute, equal to the 64-wide model's 1,000 steps, so the small models train longer and the big ones shorter (Chinchilla). Every run lowers its learning rate tenfold over its own steps, as Chinchilla's runs did (page 5), and every size is scored on the same validation batches. Lower validation loss is better.

Measured on an Apple M5 Pro (48 GB) GPU, 11 December 2026:

```text
width    params | same steps: steps   loss | same compute: steps   loss
   32    50,816 |              1000  2.346 |                3935  1.968
   64   199,936 |              1000  2.043 |                1000  2.043
   96   447,360 |              1000  1.918 |                 447  2.194
  128   793,088 |              1000  1.835 |                 252  2.292
  192 1,779,456 |              1000  1.702 |                 112  2.437
RESULT before=2.35 after=1.70 seconds=115 device=mps best_size_at_fixed_compute=50816
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="scaling-dark.png">
  <img alt="Validation loss against model size: falling with the same steps, rising with the same compute" src="scaling.png">
</picture>

A run leaves these plots alone. Add `--save-plots` to draw your own over `scaling.png` and `scaling-dark.png`, the copy shown in dark mode. If your numbers differ from the ones above, `git status` then shows the plots as changed.

With the same steps, every bigger model is better. With the same compute, the biggest model is the worst: it gets only 112 steps and ends at 2.437. The smallest, 32 wide, gets 3,935 steps and is the best at 1.968, ahead of the 64-wide model by 0.075, more than the 0.05 run-to-run noise Kaplan et al. report for their own models (Figure 22, page 26). So only the large side of Chinchilla's valley shows here. Its small side would need a model too small for this budget, and none of the five sizes is.

Tiny Shakespeare has about a million training characters, so at the same compute the 32-wide model reads them about 16 times over (3,935 batches of 4,096 characters), while the 192-wide model sees fewer than half of them once. Chinchilla read each of its text sources between 0.13 and 1.24 times, apart from Wikipedia at 3.4 (Table A1, page 22).

On a CPU, use `--quick` (250 steps per size). As in the full run, the smallest model comes out best:

```text
RESULT before=2.69 after=2.16 seconds=55 device=cpu best_size_at_fixed_compute=50816
```

On an NVIDIA Tesla T4 in Google Colab, 15 December 2026, a full run from [colab.ipynb](../../colab.ipynb) gave the same losses and the same best size as the Mac's GPU:

```text
RESULT before=2.35 after=1.70 seconds=116 device=cuda best_size_at_fixed_compute=50816
```

### Check your run

Runs so far: `RESULT before=2.35 after=1.70`, with the 32-wide model best at the same compute, on the M5 Pro's GPU and on an NVIDIA T4, and 2.69 → 2.16 with the same best size with `--quick` on the Mac's CPU. The repo's tests count a `--quick` run as working if, with the same steps, the largest model's loss is at least 0.25 below the smallest's. If yours lands far from these, [open an issue](https://github.com/mlvpatel/papers-that-built-ai/issues/new/choose) with your output.

### Re-measured on 11 December 2026

Until then every size trained at one fixed learning rate, 0.001, and each size was scored on validation batches drawn at random for it. Now every size is scored on the same batches, and every run decays its learning rate tenfold over its own steps, since Chinchilla matched its schedule to each run's length and found that one more than 25% too long clearly hurt (page 3; Figure A1, page 23). Both choices were fixed before the new run. Every loss rose, by 0.04 to 0.18, while the same change of validation batches moved step 04's losses only in the third decimal, so the decay is the likely cause, probably because these runs are short and a lower rate late in a run slows the learning still to be done. The best size at fixed compute moved from the 64-wide model to the 32-wide one. The page showed this run, from 16 November 2026, with the valley's bottom at 64 wide:

```text
width    params | same steps: steps   loss | same compute: steps   loss
   32    50,816 |              1000  2.205 |                3935  1.910
   64   199,936 |              1000  1.891 |                1000  1.891
   96   447,360 |              1000  1.798 |                 447  2.037
  128   793,088 |              1000  1.746 |                 252  2.117
  192 1,779,456 |              1000  1.665 |                 112  2.301
RESULT before=2.21 after=1.66 seconds=106 device=mps best_size_at_fixed_compute=199936
```

Its `--quick` CPU run gave `RESULT before=2.54 after=2.02 seconds=49 device=cpu best_size_at_fixed_compute=50816`.

## The paper's numbers

Kaplan et al. fit loss against model size N, counted without embeddings, as `L(N) = (N_c / N)^0.076` (Equation 1.1, page 4). Doubling the parameters multiplies the loss by about 0.95 (page 5), and some of the trends hold across more than seven orders of magnitude (page 1). For a growing budget they found the best model size grows as compute to the power 0.73 (page 5).

Chinchilla's fits put that exponent at 0.46 to 0.50, against Kaplan's 0.73 (Table 2, page 8), so model size and data should grow together. They tested it by spending Gopher's compute on a smaller model trained on more text (Table 1, page 3; page 9):

| Model | Parameters | Training tokens |
|---|---|---|
| Gopher | 280 billion | 300 billion |
| Chinchilla | 70 billion | 1.4 trillion |

With the same compute, Chinchilla reached 67.5% average accuracy on the MMLU benchmark, more than 7% better than Gopher (page 1).

## Questions

1. Which size is best with the same steps, and which with the same compute?
2. Why does only the large side of Chinchilla's valley show?
3. At the same compute, how often does the 32-wide model read the training text, and how does that compare with Chinchilla?

<details>
<summary>Answers</summary>

1. With the same steps, the largest, 192 wide, at 1.702. With the same compute, the smallest, 32 wide, at 1.968.
2. Its small side would need a model too small for this budget, and none of the five sizes is.
3. About 16 times. Chinchilla read each of its text sources 0.13 to 1.24 times, apart from Wikipedia at 3.4 (Table A1, page 22).

</details>

## What broke next

Act 1 ends here: the model from steps 03 to 07, with every line tagged by the paper it came from, is in [annotated_gpt.py](../annotated_gpt.py). Act 2 starts with what happened when OpenAI scaled this recipe up to GPT-3, at 175 billion parameters (Chinchilla, Table 1, page 3): [step 08](../08-gpt3/).

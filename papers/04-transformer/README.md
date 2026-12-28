# 04 Transformer: attention instead of recurrence

Paper: [Attention Is All You Need](https://arxiv.org/abs/1706.03762), Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser, Polosukhin (Google, 2017). [Transformer PDF](https://arxiv.org/pdf/1706.03762)

## What was broken

The best language and translation models of 2017 were recurrent networks, which read a sentence one position at a time and carry a hidden state forward. The paper names the cost: this "inherently sequential nature precludes parallelization within training examples" (page 2). A recurrent layer needs as many sequential steps as there are positions, so long texts train slowly however many GPUs you have.

## The idea

Drop recurrence and let every position look at every other position directly through attention. A self-attention layer connects all positions in a constant number of sequential steps, where a recurrent layer needs one step per position (Table 1, page 6). All positions are computed at once, which suits GPUs.

In the demo, the recurrent model reads one character after another, and the Transformer block attends to all earlier characters in one call (shown simplified; the demo reshapes the heads around it):

```python
out, _ = self.gru(self.tok(x))  # one character after another
```

```python
out = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # all positions at once
```

## Run it

```bash
python papers/04-transformer/demo.py
```

Before you run it, guess which model reaches the lower loss after 1,500 steps, and which trains faster.

Run time on an Apple M5 Pro: 40 s for a full run on the GPU, 12 s with `--quick` on the CPU.

Two character models of about the same size, trained on Tiny Shakespeare with the same text, seed and 1,500 steps (each model draws its own random batches from it): a GRU (a recurrent network) and a 2-block Transformer. Both are scored on the same validation batches. Lower validation loss is better.

Measured on an Apple M5 Pro (48 GB) GPU, 11 December 2026:

```text
  GRU         step    0  loss 4.188
  GRU         step  500  loss 1.622
  GRU         step 1000  loss 1.459
GRU         428,097 parameters, val loss 1.609, trained in 28 s
  Transformer step    0  loss 4.341
  Transformer step  500  loss 1.851
  Transformer step 1000  loss 1.685
Transformer 421,697 parameters, val loss 1.720, trained in 11 s
RESULT before=1.61 after=1.72 seconds=40 device=mps gru_seconds=28 transformer_seconds=11
```

The two results point in different directions, and both are real. Step for step, the GRU learns slightly better here: 1.61 against 1.72. Each Transformer step is 2.5 times faster, 11 seconds against 28 for the same 1,500 steps. That speed is the paper's argument. At its scale the Transformer won on quality too, but at this scale, with 64-character contexts and 0.4 million parameters, the recurrent model still holds its own per step.

On a CPU, use `--quick` (300 steps each). The same pattern, with a smaller speed gap:

```text
RESULT before=1.85 after=2.13 seconds=12 device=cpu gru_seconds=7 transformer_seconds=5
```

The speed gap depends on the hardware. On GitHub's 4-core Linux CPU, a quick run on 9 December 2026, before the re-measurement below, matched the Mac's losses but took 21 s for the GRU and 23 s for the Transformer.

An NVIDIA GPU showed no gap either. On a Tesla T4 in Google Colab, 15 December 2026, a full run from [colab.ipynb](../../colab.ipynb) matched the Mac's losses, but the GRU trained in 9 s and the Transformer in 10 s:

```text
RESULT before=1.61 after=1.72 seconds=21 device=cuda gru_seconds=9 transformer_seconds=10
```

The GRU here is PyTorch's `nn.GRU`, which on an NVIDIA GPU runs on NVIDIA's cuDNN library; whether that is why it keeps up was not tested. The 2.5-times gap above is what the Mac's GPU showed, not what every GPU shows.

### Check your run

Runs so far: losses of 1.61 for the GRU and 1.72 for the Transformer on the M5 Pro's GPU and on an NVIDIA T4, and 1.85 and 2.13 with `--quick` on the Mac's CPU. The training times are what change: the GRU took 28 s against the Transformer's 11 s on the Mac's GPU, and 7 s against 5 s on its CPU. The T4 took 9 s against 10 s on 15 December, and 9 s against 9 s on 28 December. If yours lands far from these, [open an issue](https://github.com/mlvpatel/papers-that-built-ai/issues/new/choose) with your output.

### Re-measured on 11 December 2026

The two models used to be scored on validation batches drawn at random for each of them, so they were not scored on the same text. Both now use the same batches. Training is unchanged; the validation losses moved in the third decimal, from 1.605 to 1.609 for the GRU and from 1.724 to 1.720 for the Transformer. The page showed, from 16 November 2026: `RESULT before=1.61 after=1.72 seconds=42 device=mps gru_seconds=29 transformer_seconds=12`, and `RESULT before=1.85 after=2.12 seconds=13 device=cpu gru_seconds=8 transformer_seconds=5` with `--quick`.

## The paper's numbers

Translation quality (BLEU, higher is better) and training compute on the WMT 2014 test sets (Table 2, page 8):

| Model | English-German | English-French | Training compute, English-German (FLOPs) |
|---|---|---|---|
| GNMT + RL, Google's recurrent system | 24.6 | 39.92 | 2.3 × 10^19 |
| ConvS2S ensemble | 26.36 | 41.29 | 7.7 × 10^19 |
| Transformer, base | 27.3 | 38.1 | 3.3 × 10^18 |
| Transformer, big | 28.4 | 41.8 | 2.3 × 10^19 |

On English-German, in the paper's words, even the base model "surpasses all previously published models and ensembles, at a fraction of the training cost" (page 8). It trained in 12 hours on eight GPUs (page 7).

## Questions

1. Which model learns more per step here?
2. What does the paper say recurrence costs?
3. On the T4, the GRU trained as fast as the Transformer. Is the reason known?

<details>
<summary>Answers</summary>

1. The GRU: 1.61 against 1.72.
2. Its "inherently sequential nature precludes parallelization within training examples" (page 2). A recurrent layer needs one sequential step per position, where self-attention connects all positions in a constant number of steps (Table 1, page 6).
3. No. The GRU is PyTorch's `nn.GRU`, which runs on NVIDIA's cuDNN library on that GPU, but whether that is why was not tested.

</details>

## What broke next

A Transformer gets better as you stack more blocks, up to a point. Past that point, a plain deep stack stops learning at all. [Step 05](../05-resnet/) shows the failure and the fix, which the Transformer itself borrowed from ResNet (page 3): every block adds to its input instead of replacing it.

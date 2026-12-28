# 05 ResNet: skip connections let a deep model learn

Paper: [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385), He, Zhang, Ren, Sun (Microsoft Research, 2015). [ResNet PDF](https://arxiv.org/pdf/1512.03385)

## What was broken

Step 04 built a Transformer. The obvious way to make it smarter is to stack more blocks, and past a certain depth that backfires: the deeper network trains worse, not better. He et al. hit the same wall with image networks in 2015. On CIFAR-10, a plain 56-layer network had higher training error than a 20-layer one (Figure 1, page 1). This is not overfitting, because the training error itself goes up. The paper calls it the degradation problem.

## The idea

Let each block learn a change to its input instead of a whole new output. The block returns `x + F(x)`, so a layer with nothing useful to add can pass `x` through almost untouched. In the demo it is one `x +` per sub-layer, and nothing else changes between the runs:

```python
def forward(self, x):
    if self.skip:  # ResNet: add to x instead of replacing it
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))
    x = self.attn(self.ln1(x))
    return self.mlp(self.ln2(x))
```

## Run it

```bash
python papers/05-resnet/demo.py
```

Before you run it, guess which ends with the lower loss: 2 blocks without skip connections, or 24 blocks without them.

Run time on an Apple M5 Pro: 152 s for a full run on the GPU, 117 s with `--quick` on the CPU.

The demo trains the same character-level Transformer on Tiny Shakespeare three times, from the same seed: 2 blocks without skip connections, 24 blocks without them, and 24 blocks with them. Lower validation loss is better; random guessing scores 4.17.

Measured on an Apple M5 Pro (48 GB) GPU, 11 December 2026, 1,000 steps per run:

```text
1,115,394 characters, 65 distinct; random guessing scores 4.17
shallow  2 blocks, skip=False  step    0  val loss 4.341
shallow  2 blocks, skip=False  step  250  val loss 2.593
shallow  2 blocks, skip=False  step  500  val loss 2.238
shallow  2 blocks, skip=False  step  750  val loss 2.020
shallow  2 blocks, skip=False  final      val loss 1.879
before  24 blocks, skip=False  step    0  val loss 4.310
before  24 blocks, skip=False  step  250  val loss 3.361
before  24 blocks, skip=False  step  500  val loss 3.365
before  24 blocks, skip=False  step  750  val loss 3.362
before  24 blocks, skip=False  final      val loss 3.363
after   24 blocks, skip=True   step    0  val loss 4.411
after   24 blocks, skip=True   step  250  val loss 2.100
after   24 blocks, skip=True   step  500  val loss 1.847
after   24 blocks, skip=True   step  750  val loss 1.739
after   24 blocks, skip=True   final      val loss 1.669
RESULT before=3.36 after=1.67 seconds=152 device=mps shallow=1.88
```

Without skip connections, the 24-block model is stuck at about 3.36 from step 250 on, while the 2-block model keeps improving. With them, the 24-block model beats the 2-block one: depth helps again once it can be trained.

The same holds for other seeds. Five full runs on the GPU with `--seed 0` to `--seed 4`, all chosen before the first one:

| Seed | 24 blocks, no skips | 24 blocks, skips | 2 blocks |
|---|---|---|---|
| 0 | 3.36 | 1.67 | 1.88 |
| 1 | 3.36 | 1.66 | 1.91 |
| 2 | 3.36 | 1.64 | 1.87 |
| 3 | 3.36 | 1.66 | 1.98 |
| 4 | 3.36 | 1.66 | 1.90 |

On a CPU, use `--quick` (250 steps per run). Same machine, CPU only:

```text
RESULT before=3.36 after=2.10 seconds=117 device=cpu shallow=2.58
```

On an NVIDIA Tesla T4 in Google Colab, 15 December 2026, a full run from [colab.ipynb](../../colab.ipynb) gave the same three losses as the Mac's GPU:

```text
RESULT before=3.36 after=1.67 seconds=151 device=cuda shallow=1.88
```

### Check your run

Runs up to 28 December 2026 on the M5 Pro's GPU: 3.36 every time for 24 blocks without skips, 1.64 to 1.67 with them, and 1.86 to 1.98 for 2 blocks. An NVIDIA T4 gave 3.36, 1.67 and 1.88 on 15 December, the same three losses as the Mac's first run, and 3.36, 1.67 and 1.87 on 28 December. With `--quick` on the Mac's CPU: 3.36, 2.10 and 2.58. The repo's tests count a `--quick` run as working if skip connections lower the 24-block loss by at least 0.6. If yours lands far from these, [open an issue](https://github.com/mlvpatel/papers-that-built-ai/issues/new/choose) with your output.

### Re-measured on 11 December 2026

The demo used to draw its validation batches from the same random numbers as its training batches, so each model was scored on different text, and each check during training shifted the batches that came after it. Validation now uses its own fixed batches. The page showed, from 16 November 2026: `RESULT before=3.36 after=1.67 seconds=151 device=mps shallow=1.87`, and `RESULT before=3.35 after=2.08 seconds=106 device=cpu shallow=2.58` with `--quick`.

## The paper's numbers

Top-1 error on ImageNet validation, in percent with 10-crop testing (Table 2, page 5). Each ResNet has the same layers and parameters as the plain network next to it, plus the skip connections:

| Depth | Plain | ResNet |
|---|---|---|
| 18 layers | 27.94 | 27.88 |
| 34 layers | 28.54 | 25.03 |

Going from 18 to 34 layers made the plain network worse and the residual network better. With skip connections the authors kept going: a 152-layer ResNet reached 21.43% top-1 error on the validation set (Table 3, page 6), and an ensemble of six residual networks of different depths, two of them 152 layers deep, won the ILSVRC 2015 classification task with 3.57% top-5 error on the test set (Table 5, pages 6 and 7).

## Questions

1. Is the 24-block model without skip connections overfitting?
2. What is the only difference between the "before" and "after" runs?
3. In the paper, what happened when the networks went from 18 to 34 layers?

<details>
<summary>Answers</summary>

1. No. An overfitting model does well on its training text and worse on new text. This one barely learns at all: its loss is stuck at about 3.36 from step 250 on.
2. One `x +` per sub-layer, so each block adds to its input instead of replacing it. The seed, data, depth and optimizer are the same.
3. The plain network got worse, from 27.94% to 28.54% top-1 error, and the ResNet got better, from 27.88% to 25.03% (Table 2, page 5).

</details>

## What broke next

The model can now be deep, but it only knows what it was trained on: about a megabyte of Shakespeare. To handle language in general, a model first has to learn from far more text, with no labels, and only then be taught a task. That is pre-training, in [step 06](../06-pretraining/) (GPT-1 and BERT).

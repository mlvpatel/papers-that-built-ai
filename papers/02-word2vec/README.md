# 02 Word2Vec: words as coordinates

Paper: [Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781), Mikolov, Chen, Corrado, Dean (Google, 2013). [Word2Vec PDF](https://arxiv.org/pdf/1301.3781)

## What was broken

Step 01's networks learn from numbers, but most language systems treated each word as an index in a vocabulary, with no notion that some words are similar (page 1). Neural language models could learn word vectors, but they were slow: none had been trained on more than a few hundred million words (pages 1 and 2).

## The idea

Train a very small model with one job: from each word, predict the words around it. This is the skip-gram model (Figure 1, page 5). Words that appear in similar places end up with similar vectors. With no hidden layer the models are cheap: the paper reports high-quality vectors from 1.6 billion words in less than a day (page 1), and skip-gram, the slower of its two models, took about two days on that data (Table 5, page 8).

The paper made the output layer cheap with a hierarchical softmax (page 3). The demo uses negative sampling instead, from the same authors' follow-up paper later in 2013 (reference 21, page 12). The demo scores the real neighbour high and five random words low.

```python
pos_loss = F.logsigmoid((u * vout[o]).sum(1))
neg_loss = F.logsigmoid(-(vout[neg] @ u.unsqueeze(2)).squeeze(2)).sum(1)
```

## Run it

```bash
python papers/02-word2vec/demo.py
```

Before you run it, guess the score of the untrained vectors, where 0 means related pairs sit no closer than random ones.

Run time on an Apple M5 Pro: 12 s for a full run on the GPU, 3 s with `--quick` on the CPU.

The demo trains 64-dimensional vectors on the dialogue of Tiny Shakespeare. The score is the average similarity of 16 related pairs (king/queen, day/night, father/son and others, fixed before the first run) minus the average similarity of 1,000 random pairs. Zero means the related pairs are no closer than chance.

Measured on an Apple M5 Pro (48 GB) GPU, 11 December 2026:

```text
194,014 words, 3,257 in the vocabulary, 447,242 training pairs, 16 related pairs scored
  step     0  loss 4.159
  step  1000  loss 2.409
  step  2000  loss 2.192
  step  3000  loss 2.119
  step  4000  loss 2.105
  step  4999  loss 2.069
  king  untrained: sire, brains, gage, trees, equal
        trained:   henry, warwick, northumberland, richard, seized
  love  untrained: vaughan, wrongs, freely, faint, amain
        trained:   pure, devotion, heart's, curses, hate
 night  untrained: to't, knight, loud, stamp, humility
        trained:   morning, morrow, midnight, eat, winter's
RESULT before=-0.016 after=0.253 seconds=12 device=mps
```

Untrained, the related pairs score no better than random ones. After 12 seconds of training they score 0.253 higher. *Night* now sits next to morning, morrow and midnight, and *king* next to Henry, Warwick, Northumberland and Richard, names that fill the history plays in this text. *Love* is noisier: 200,000 words is a very small corpus next to the paper's billions.

On a CPU, use `--quick` (1,000 steps). It reaches nearly the same score in 3 seconds, with different neighbours (*night*: repose, wander, midnight, morning, went):

```text
RESULT before=-0.016 after=0.255 seconds=3 device=cpu
```

On an NVIDIA Tesla T4 in Google Colab, 15 December 2026, a full run from [colab.ipynb](../../colab.ipynb) gave the same scores as the Mac's GPU:

```text
RESULT before=-0.016 after=0.253 seconds=28 device=cuda
```

### Check your run

Runs so far: -0.016 → 0.253 on the M5 Pro's GPU and on an NVIDIA T4, and -0.016 → 0.255 with `--quick` on the Mac's CPU. The nearest words can differ from the ones above even when the score is nearly the same. The repo's tests count a `--quick` run as working if the score rises by at least 0.13. If yours lands far from these, [open an issue](https://github.com/mlvpatel/papers-that-built-ai/issues/new/choose) with your output.

### Re-measured on 11 December 2026

The word list used to keep 226 tokens that were a lone `'`, a quote mark rather than a word; the demo now drops them, which is why it counts 226 fewer words. The page showed this result, from 16 November 2026: `RESULT before=-0.016 after=0.258 seconds=12 device=mps`, and `RESULT before=-0.016 after=0.259 seconds=3 device=cpu` with `--quick`.

## The paper's numbers

The paper tests vectors with analogy questions, such as finding the word that is to *small* as *biggest* is to *big* by vector arithmetic (page 5). Its test set has 8,869 semantic and 10,675 syntactic questions (page 6). The best-known example: vector("King") − vector("Man") + vector("Woman") is closest to vector("Queen") (page 2).

Accuracy with 640-dimensional vectors, all models trained on the same data (Table 3, page 7):

| Model | Semantic questions | Syntactic questions |
|---|---|---|
| Recurrent language model | 9% | 36% |
| Feedforward language model | 23% | 53% |
| CBOW (this paper) | 24% | 64% |
| Skip-gram (this paper) | 55% | 59% |

## Questions

1. What exactly does the score measure?
2. After training, why is *king* closest to Henry, Warwick and Richard rather than to *queen*?
3. How does negative sampling avoid scoring every word in the vocabulary?

<details>
<summary>Answers</summary>

1. The average similarity of 16 related pairs, such as king and queen, minus the average similarity of 1,000 random pairs.
2. Words used in similar places end up close, and in this text *king* sits among the names that fill the history plays.
3. For each pair it scores the real neighbour high and five random words low, instead of a softmax over all 3,257 words.

</details>

## What broke next

A word vector holds a word's meaning, but a model still has to read a whole sentence and keep it in mind. Translation models of the time squeezed each sentence into a single fixed-length vector before translating it, the bottleneck the [step 03](../03-attention/) paper set out to remove in 2014 with attention, which lets the model look back at every word.

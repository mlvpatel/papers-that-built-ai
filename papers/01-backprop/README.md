# 01 Backpropagation: how a network learns its hidden layers

Paper: [Learning representations by back-propagating errors](https://doi.org/10.1038/323533a0), Rumelhart, Hinton, Williams. Nature 323, 533–536 (October 1986). [Backpropagation PDF](https://www.cs.toronto.edu/~hinton/absps/naturebp.pdf), hosted on Geoffrey Hinton's site.

## What was broken

A network with only an input layer and an output layer draws a single straight line, or a flat plane, through its inputs. Many problems need a bent boundary, and that takes a hidden layer in between. The trouble was training it: nobody had a reliable way to tell a hidden unit how to change, because its correct value never appears in the data.

XOR is the smallest such problem. It outputs 1 when exactly one of two inputs is 1. Plot the four inputs on a square: the two 1s sit on one diagonal and the two 0s on the other, so no single straight line puts the 1s on one side and the 0s on the other. The best a straight line can do is three points out of four.

## The idea

Run the network forward, measure the error at the output, and send that error backwards through the network, layer by layer, to work out how much each weight contributed to it. Then nudge every weight to shrink the error. In the paper's words, the procedure "repeatedly adjusts the weights of the connections in the network so as to minimize a measure of the difference between the actual output vector of the net and the desired output vector", and as a result the hidden units "come to represent important features of the task domain" (abstract).

In PyTorch the whole backward pass is one line:

```python
loss.backward()  # backpropagation: the error flows back through every layer
```

The demo also writes that pass out by hand for model B, so you can see what the line does. Each layer gets an error signal, the δ of the [math section](../../README.md#the-math-behind-each-step), computed from the signal of the layer above, and a weight's gradient is the signal at its output times the value at its input:

```python
h = torch.tanh(first(x))  # the hidden layer's outputs
delta_out = (torch.sigmoid(last(h)) - y) / len(x)  # output signal
delta_hidden = (1 - h**2) * (delta_out @ last.weight)  # hidden signal
grads = [delta_hidden.T @ x, delta_hidden.sum(0), delta_out.T @ h, delta_out.sum(0)]
```

Before training, the demo checks these against PyTorch's autograd and stops if any differs by more than 1e-6. With a sigmoid output and a cross-entropy loss, as here, the output signal is just output minus target. The squared error in the math section adds a factor $`f'(z)`$ to it.

## Run it

```bash
python papers/01-backprop/demo.py
```

Before you run it, guess how many of the four XOR points model A can get right with no hidden layer.

Run time on an Apple M5 Pro: about 1 s on the CPU. `--quick` is the same run.

Model A has no hidden layer. Model B has a hidden layer of four units. Both start from the same seed and train for 2,000 steps on the four XOR points. The table shows each model's output for each input; above 0.5 counts as 1.

Measured on an Apple M5 Pro (48 GB), CPU, 11 December 2026. The first line is new; the table and the RESULT line are the same as in the first run, on 16 November 2026:

```text
Model B's gradients by hand match autograd's (largest gap 0)
input  target | A: no hidden layer | B: hidden layer
0 0      0    |        0.50        |      0.00
0 1      1    |        0.50        |      1.00
1 0      1    |        0.50        |      1.00
1 1      0    |        0.50        |      0.00
RESULT before=50 after=100 seconds=1 device=cpu
```

Model A gives up: with no line that works, its best answer under this loss is 0.50 for every input, which scores 2 of 4. Model B gets all four right. The run is short, so `--quick` is the same as the full run.

In Google Colab, 15 December 2026, where step 01 also runs on the CPU, [colab.ipynb](../../colab.ipynb) printed the same table. The one difference is the check of the hand-written gradients, whose largest gap against autograd was 2e-09 instead of 0:

```text
RESULT before=50 after=100 seconds=4 device=cpu
```

### Check your run

Runs so far: the same table and `RESULT before=50 after=100` on the Mac's CPU and in Colab. The hand-written gradients matched autograd's with a gap of 0 on the Mac and 2e-09 in Colab; the demo stops if the gap reaches 1e-6. The repo's tests count a run as working if model B scores at least 25 points higher than model A. If yours lands far from these, [open an issue](https://github.com/mlvpatel/papers-that-built-ai/issues/new/choose) with your output.

## The paper's numbers

The 1986 paper shows backpropagation on its own example tasks in its figures. The copy linked above is a scan with no text layer, so this page could not machine-check those figures and quotes only the abstract from the publisher's page. Its key claim is the one this demo shows: "The ability to create useful new features distinguishes back-propagation from earlier, simpler methods such as the perceptron-convergence procedure."

## Questions

1. Why does model A answer 0.50 for every input?
2. In the hand-written backward pass, what is `1 - h**2`?
3. Here the output signal is output minus target. What does the squared error in the math section add to it?

<details>
<summary>Answers</summary>

1. No straight line puts XOR's two 1s on one side and its two 0s on the other, so under this loss its best answer is 0.50 everywhere, which scores 2 of 4.
2. The derivative of tanh, written with the hidden layer's outputs: tanh'(z) = 1 - tanh(z)^2. It turns the signal from the layer above into the hidden layer's own error signal.
3. A factor f'(z), the derivative of the output unit's activation.

</details>

## What broke next

Backpropagation can train hidden layers, but a network that sees words as plain symbols has no idea that *king* and *queen* are related. [Step 02](../02-word2vec/) trains a vector for every word so that related words sit close together.

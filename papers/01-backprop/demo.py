"""Step 01: backpropagation trains a hidden layer, and a hidden layer solves XOR.

Paper: Rumelhart, Hinton, Williams, "Learning representations by
back-propagating errors" (Nature, 1986), https://doi.org/10.1038/323533a0

XOR outputs 1 when exactly one of its two inputs is 1. Model A has no hidden
layer: it can only draw one straight line through the four points, so it gets
at most three of them right. Model B adds a hidden layer of four units, trained
by backpropagation, and can bend the boundary. Same seed, data and steps.
Before training, model B's gradients are worked out by hand with the chain
rule and checked against PyTorch's autograd.

Run it from the repo root (it takes seconds on any machine):
    python papers/01-backprop/demo.py
    python papers/01-backprop/demo.py --quick    # same as the full run
    python papers/01-backprop/demo.py --smoke    # a few steps, used by the tests
"""

import argparse
import time

import torch
import torch.nn.functional as F
from torch import nn

HIDDEN, LR = 4, 0.05
STEPS = {"full": 2000, "quick": 2000, "smoke": 2}
X = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
Y = torch.tensor([[0.0], [1.0], [1.0], [0.0]])  # XOR

GPUS = [("mps", torch.backends.mps.is_available()), ("cuda", torch.cuda.is_available())]


def train(model, steps, device):
    x, y = X.to(device), Y.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    for _ in range(steps):
        loss = F.binary_cross_entropy_with_logits(model(x), y)
        opt.zero_grad()
        loss.backward()  # backpropagation: the error flows back through every layer
        opt.step()
    with torch.no_grad():
        return torch.sigmoid(model(x)).cpu()


def backprop_by_hand(model, x, y):
    """The chain rule written out for model B: the same gradients autograd finds."""
    first, _, last = model  # Linear, Tanh, Linear
    with torch.no_grad():
        h = torch.tanh(first(x))  # the hidden layer's outputs
        # output error signal: with a sigmoid and cross-entropy it is just output
        # minus target, divided by the 4 points because the loss is their mean
        delta_out = (torch.sigmoid(last(h)) - y) / len(x)
        # hidden error signal: f'(z) times the weighted signals from the layer
        # above, where tanh'(z) = 1 - tanh(z)^2
        delta_hidden = (1 - h**2) * (delta_out @ last.weight)
    # a weight's gradient is the signal at its output times the value at its input
    return [delta_hidden.T @ x, delta_hidden.sum(0), delta_out.T @ h, delta_out.sum(0)]


def chain_rule_gap(model, device):
    """Largest difference between the gradients by hand and autograd's."""
    x, y = X.to(device), Y.to(device)
    loss = F.binary_cross_entropy_with_logits(model(x), y)
    autograd = torch.autograd.grad(loss, list(model.parameters()))
    by_hand = backprop_by_hand(model, x, y)
    return max((a - b).abs().max().item() for a, b in zip(autograd, by_hand))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    speed = p.add_mutually_exclusive_group()
    speed.add_argument("--quick", action="store_true", help="same as the full run")
    speed.add_argument(
        "--smoke", action="store_true", help="2 steps per model, for the tests"
    )
    devices = [d for d, ok in GPUS if ok] + ["cpu"]  # the ones this machine has
    p.add_argument(
        "--device",
        default="cpu",
        choices=devices,
        help="where to run (default: cpu, since XOR needs no GPU)",
    )
    args = p.parse_args(argv)
    steps = STEPS["smoke" if args.smoke else "quick" if args.quick else "full"]
    t0 = time.time()

    torch.manual_seed(0)
    no_hidden = nn.Linear(2, 1).to(args.device)
    a = train(no_hidden, steps, args.device)
    torch.manual_seed(0)
    hidden = nn.Sequential(nn.Linear(2, HIDDEN), nn.Tanh(), nn.Linear(HIDDEN, 1))
    gap = chain_rule_gap(hidden.to(args.device), args.device)
    assert gap < 1e-6, f"the chain rule by hand is off by {gap}"
    print(f"Model B's gradients by hand match autograd's (largest gap {gap:.1g})")
    b = train(hidden, steps, args.device)

    print("input  target | A: no hidden layer | B: hidden layer")
    for (x1, x2), y, pa, pb in zip(
        X.tolist(), Y.flatten().tolist(), a.flatten(), b.flatten()
    ):
        print(
            f"{x1:.0f} {x2:.0f}      {y:.0f}    |        {pa:.2f}        |      {pb:.2f}"
        )
    before = 100 * ((a > 0.5).float() == Y).float().mean().item()
    after = 100 * ((b > 0.5).float() == Y).float().mean().item()
    print(
        f"RESULT before={before:.0f} after={after:.0f} "
        f"seconds={time.time() - t0:.0f} device={args.device}"
    )


if __name__ == "__main__":
    main()

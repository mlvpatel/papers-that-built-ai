"""Train the Act 1 demos with --quick and check they still show their ideas.

These take minutes, so they run only when asked for:
    python -m pytest -m results

Each check is a margin, not an exact number: a quick run repeats exactly on one
machine, but another CPU rounds a little differently. Every margin is about half
the gap the quick run showed on the Apple M5 Pro, so rounding passes and a demo
that stops showing its idea fails. Step 00 is left out because its first run
downloads CIFAR-10, which can take half an hour. Step 04 is checked only on
Apple's GPU: of the hardware tried, only there is its speed gap clear. The others run
on the CPU.
"""

import pytest
from demo_loader import GPUS, RESULT, ROOT, load

CHECKS = [
    # folder, the RESULT field that must be larger, the one it must beat, by at least
    ("01-backprop", "after", "before", 25),  # XOR points right, %
    ("02-word2vec", "after", "before", 0.13),  # pair score
    ("03-attention", "after", "before", 20),  # characters right at length 32, %
    ("05-resnet", "before", "after", 0.6),  # loss without skips, then with
    ("06-pretraining", "after", "before", 4),  # real line picked, %
    ("07-scaling", "before", "after", 0.25),  # loss, smallest model then largest
    ("annotated_gpt", "before", "after", 0.9),  # held-out loss, before training
]


def quick_run(where, device, capsys):
    """Train a demo with --quick and return its RESULT line and fields."""
    path = ROOT / "papers" / where / "demo.py"
    if where == "annotated_gpt":
        path = ROOT / "papers" / "annotated_gpt.py"
    load(path).main(["--quick", "--device", device])
    line = capsys.readouterr().out.strip().splitlines()[-1]
    assert RESULT.match(line), line
    return line, dict(pair.split("=") for pair in line.split()[1:])


@pytest.mark.results
@pytest.mark.parametrize(
    "where, larger, smaller, margin", CHECKS, ids=[check[0] for check in CHECKS]
)
def test_quick_run_still_shows_the_idea(where, larger, smaller, margin, capsys):
    line, fields = quick_run(where, "cpu", capsys)

    assert float(fields[larger]) - float(fields[smaller]) >= margin, line


@pytest.mark.results
def test_transformer_trains_faster_than_the_gru_on_apple_gpu(capsys):
    # Quick runs, Transformer against GRU: 2 s against 6 s on the M5 Pro's GPU,
    # 5 s against 7 s on its CPU, 23 s against 21 s on GitHub's 4-core Linux CPU.
    # A full run on an NVIDIA T4 took 10 s against 9 s.
    if not dict(GPUS)["mps"]:
        pytest.skip("the speed gap is clear only on Apple's GPU")

    line, fields = quick_run("04-transformer", "mps", capsys)

    assert float(fields["gru_seconds"]) - float(fields["transformer_seconds"]) >= 2, (
        line
    )

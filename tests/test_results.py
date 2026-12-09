"""Train each Act 1 demo with --quick on the CPU and check it still shows its idea.

These take minutes, so they run only when asked for:
    python -m pytest -m results

Each check is a margin, not an exact number: a quick run repeats exactly on one
machine, but another CPU rounds a little differently. Every margin is about half
the gap the quick run showed on the Apple M5 Pro, so rounding passes and a demo
that stops showing its idea fails. Step 00 is left out because its first run
downloads CIFAR-10, which can take half an hour.
"""

import pytest
from demo_loader import RESULT, ROOT, load

CHECKS = [
    # folder, the RESULT field that must be larger, the one it must beat, by at least
    ("01-backprop", "after", "before", 25),  # XOR points right, %
    ("02-word2vec", "after", "before", 0.13),  # pair score
    ("03-attention", "after", "before", 20),  # characters right at length 32, %
    ("04-transformer", "gru_seconds", "transformer_seconds", 2),  # training time
    ("05-resnet", "before", "after", 0.6),  # loss without skips, then with
    ("06-pretraining", "after", "before", 4),  # real line picked, %
    ("07-scaling", "before", "after", 0.25),  # loss, smallest model then largest
    ("annotated_gpt", "before", "after", 0.9),  # held-out loss, before training
]


def path_of(where):
    if where == "annotated_gpt":
        return ROOT / "papers" / "annotated_gpt.py"
    return ROOT / "papers" / where / "demo.py"


@pytest.mark.results
@pytest.mark.parametrize(
    "where, larger, smaller, margin", CHECKS, ids=[check[0] for check in CHECKS]
)
def test_quick_run_still_shows_the_idea(where, larger, smaller, margin, capsys):
    load(path_of(where)).main(["--quick", "--device", "cpu"])

    line = capsys.readouterr().out.strip().splitlines()[-1]
    assert RESULT.match(line), line
    fields = dict(pair.split("=") for pair in line.split()[1:])
    assert float(fields[larger]) - float(fields[smaller]) >= margin, line

"""Run every Act 2 demo end to end with a tiny random model in place of the real one.

Each demo keeps its real tokenizer and chat template (small downloads), but the
model is the same architecture with one tiny layer and random weights, so its
answers are nonsense. This checks the plumbing (prompts, generation, parsing,
the RESULT line), not the results.
"""

import re

import pytest
import torch
from demo_loader import RESULT, load
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

gpt3 = load("08-gpt3")
inst = load("09-instructgpt")
cot = load("10-chain-of-thought")
r1 = load("11-deepseek-r1")

TINY = {
    "hidden_size": 16,
    "intermediate_size": 32,
    "num_hidden_layers": 1,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
}


def tiny(name, revision, device):
    # every model a demo loads is pinned to a full commit, so results repeat
    assert re.fullmatch(r"[0-9a-f]{40}", revision), f"{name} is not pinned"
    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    config = AutoConfig.from_pretrained(name, revision=revision, **TINY)
    torch.manual_seed(0)
    return tok, AutoModelForCausalLM.from_config(config).to(device).eval()


# (demo, token limits cut to keep the test fast)
CASES = [
    (gpt3, {}),
    (inst, {"MAX_NEW": 8}),
    (cot, {"DIRECT_TOKENS": 8, "STEP_TOKENS": 8}),
    (r1, {"INSTRUCT_TOKENS": 8, "R1_TOKENS": 8}),
]


@pytest.mark.parametrize(
    "demo, limits", CASES, ids=[d.__name__.removeprefix("demo_") for d, _ in CASES]
)
def test_act2_demo_runs_end_to_end(demo, limits, monkeypatch, capsys):
    monkeypatch.setattr(demo, "load", tiny)
    for name, value in limits.items():
        monkeypatch.setattr(demo, name, value)

    demo.main(["--device", "cpu"])

    last_line = capsys.readouterr().out.strip().splitlines()[-1]
    assert RESULT.match(last_line), last_line


def test_step_09_says_which_reply_it_is_writing(monkeypatch, capsys):
    monkeypatch.setattr(inst, "load", tiny)
    monkeypatch.setattr(inst, "MAX_NEW", 2)

    inst.main(["--device", "cpu"])

    out, err = capsys.readouterr()
    assert re.findall(r"reply (\d+) of 10", err) == [str(i) for i in range(1, 11)] * 2
    assert "reply 1 of 10" not in out  # the output on the page stays as it was


@pytest.mark.parametrize("demo, limits", CASES[2:], ids=["10", "11"])
def test_quick_asks_the_first_ten_problems_twice(demo, limits, monkeypatch, capsys):
    monkeypatch.setattr(demo, "load", tiny)
    for name, value in limits.items():
        monkeypatch.setattr(demo, name, value)

    demo.main(["--quick", "--device", "cpu"])

    out = capsys.readouterr().out
    asked = re.findall(r"^  \S+ +(\d+)  want (\S+)", out, re.MULTILINE)
    first_ten = [(str(i), f"{key:g}") for i, (_, key) in enumerate(demo.PROBLEMS, 1)]
    assert asked == first_ten[:10] * 2
    assert RESULT.match(out.strip().splitlines()[-1])

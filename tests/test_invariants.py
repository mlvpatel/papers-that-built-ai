"""Rules every demo must keep, because each one copies its helpers on purpose.

A demo is one file you can read on its own, so the device choice and the model
loading are repeated in each. These tests catch a copy that drifts.
"""

import pytest
from demo_loader import GPUS, ROOT, load

DEMOS = sorted(ROOT.glob("papers/*/demo.py")) + [ROOT / "papers" / "annotated_gpt.py"]
ACT2 = ["08-gpt3", "09-instructgpt", "10-chain-of-thought", "11-deepseek-r1"]
PIN = "0123456789abcdef0123456789abcdef01234567"


class Hub:
    """Stands in for from_pretrained and records how a demo called it.

    to() and eval() copy a PyTorch model's methods; nothing here evaluates code.
    """

    def __init__(self):
        self.calls = []

    def from_pretrained(self, name, **kwargs):
        self.calls.append(kwargs)
        return self

    def to(self, device):
        return self

    def eval(self):
        return self


@pytest.mark.parametrize(
    "path", DEMOS, ids=lambda p: p.stem if p.parent.name == "papers" else p.parent.name
)
def test_every_demo_looks_for_the_same_gpus(path):
    assert load(path).GPUS == GPUS


@pytest.mark.parametrize("where", ACT2)
def test_act2_loads_safetensors_at_the_pinned_commit(where, monkeypatch):
    hub = Hub()
    # patched by name: transformers swaps its module object once a model is built
    monkeypatch.setattr("transformers.AutoTokenizer", hub)
    monkeypatch.setattr("transformers.AutoModelForCausalLM", hub)

    load(where).load("some/model", PIN, "cpu")

    tokenizer, model = hub.calls
    assert tokenizer["revision"] == model["revision"] == PIN
    assert model["use_safetensors"] is True  # never unpickle downloaded weights


@pytest.mark.parametrize("where", ACT2)
def test_act2_turns_a_failed_download_into_one_line(where, monkeypatch):
    class Offline:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            raise OSError("no network")

    monkeypatch.setattr("transformers.AutoTokenizer", Offline)

    with pytest.raises(SystemExit, match="Could not load some/model"):
        load(where).load("some/model", PIN, "cpu")

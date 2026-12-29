"""Rules every demo must keep, because each one copies its helpers on purpose.

A demo is one file you can read on its own, so the device choice and the model
loading are repeated in each. These tests catch a copy that drifts.
"""

import json
import re
import runpy

import pytest
import torch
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
    assert model["use_kernels"] is False  # never run compiled code from the Hub


@pytest.mark.parametrize("where", ACT2)
def test_act2_turns_a_failed_download_into_one_line(where, monkeypatch):
    class Offline:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            raise OSError("no network")

    monkeypatch.setattr("transformers.AutoTokenizer", Offline)

    with pytest.raises(SystemExit, match="Could not load some/model.*connection"):
        load(where).load("some/model", PIN, "cpu")


def run_as_script(where, monkeypatch, error):
    """Run an Act 2 demo as `python demo.py --device cpu`, failing at its first load."""

    class Failing:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            raise error

    monkeypatch.setattr("transformers.AutoTokenizer", Failing)
    path = ROOT / "papers" / where / "demo.py"
    monkeypatch.setattr("sys.argv", [str(path), "--device", "cpu"])
    runpy.run_path(str(path), run_name="__main__")


OUT_OF_MEMORY = {
    "cuda": torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB"),
    "mps": RuntimeError("MPS backend out of memory (MPS allocated: 9.05 GB)"),
}


@pytest.mark.parametrize("gpu", OUT_OF_MEMORY)
@pytest.mark.parametrize("where", ACT2)
def test_act2_turns_running_out_of_memory_into_one_line(where, gpu, monkeypatch):
    with pytest.raises(SystemExit, match="Ran out of memory.*--device cpu"):
        run_as_script(where, monkeypatch, OUT_OF_MEMORY[gpu])


@pytest.mark.parametrize("where", ACT2)
def test_act2_leaves_other_errors_as_they_are(where, monkeypatch):
    with pytest.raises(RuntimeError, match="expected a tensor"):
        run_as_script(where, monkeypatch, RuntimeError("expected a tensor"))


def test_colab_notebook_runs_every_demo_without_outputs():
    cells = json.loads((ROOT / "colab.ipynb").read_text(encoding="utf-8"))["cells"]
    code = [c for c in cells if c["cell_type"] == "code"]
    text = "".join("".join(c["source"]) for c in code)

    for path in DEMOS:  # a new or renamed demo must reach the notebook too
        assert f"python {path.relative_to(ROOT).as_posix()}" in text
    assert not any(c["outputs"] for c in code)  # a run's output stays out of the repo


@pytest.mark.parametrize(
    "page", sorted(ROOT.glob("papers/*/README.md")), ids=lambda p: p.parent.name
)
def test_every_step_page_lets_readers_check_themselves(page):
    # Drop the code blocks as GitHub reads them: one ends at a bare fence at least as
    # long as the fence that opened it, so output with ``` in it needs a longer one.
    text = page.read_text(encoding="utf-8")
    text = re.sub(r"(?ms)^ {0,3}(`{3,}).*?^ {0,3}\1`*[ \t]*$", "", text)
    assert "\nRESULT " not in text  # the demo's output stays inside its block
    assert "\nBefore you run it, guess " in text
    assert "\n### Check your run\n" in text
    assert "\n## Questions\n" in text and "<summary>Answers</summary>" in text

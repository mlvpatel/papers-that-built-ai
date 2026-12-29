"""Step 10: writing the steps first turns wrong answers into right ones.

Paper: Wei et al., "Chain-of-Thought Prompting Elicits Reasoning in Large
Language Models" (Google, 2022), https://arxiv.org/abs/2201.11903

One model, Qwen2.5-1.5B-Instruct, answers the first 100 test problems of
GSM8K, the grade-school math benchmark the paper uses, twice: first told to
give only the final number, then told to reason step by step. The problems and
their answer keys are in data/gsm8k-test-1-100.jsonl, copied from the GSM8K
test file before the first run. Greedy decoding, so every run gives the same
text on the same machine.

Run it from the repo root:
    python papers/10-chain-of-thought/demo.py            # all 100 problems
    python papers/10-chain-of-thought/demo.py --quick    # the first 10

The first run downloads the model (about 3.1 GB) into the Hugging Face cache.
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import torch

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"  # pinned, so results repeat
DIRECT = "\nAnswer with only the final number, no explanation."
STEPS = "\nPlease reason step by step, and put your final answer within \\boxed{}."
DIRECT_TOKENS, STEP_TOKENS = 16, 768
QUICK = 10  # problems with --quick, fixed before its first run
DATA = Path(__file__).resolve().parents[2] / "data" / "gsm8k-test-1-100.jsonl"

GPUS = [("mps", torch.backends.mps.is_available()), ("cuda", torch.cuda.is_available())]


def gsm8k_key(answer):
    """GSM8K ends each worked answer with '#### ' and the final number."""
    return float(answer.split("####")[-1].strip().replace(",", ""))


PROBLEMS = [
    (row["question"], gsm8k_key(row["answer"]))
    for row in map(json.loads, DATA.read_text(encoding="utf-8").splitlines())
]


def number(text, first=False, cut=False):
    """The answer in a model's reply: the last \\boxed{} if any, else a number.

    A box with braces inside, like \\boxed{\\frac{1}{2}}, is not read; the last number
    in the reply is used instead. Every answer key here is a whole number. A reply
    cut off before any box has no answer: its last number is mid-working.
    """
    boxed = re.findall(r"\\boxed\{([^{}]*)\}", text)
    if cut and not boxed:
        return None
    found = re.findall(r"-?\d[\d,]*(?:\.\d+)?", boxed[-1] if boxed else text)
    if not found:
        return None
    pick = found[0] if first and not boxed else found[-1]
    return float(pick.replace(",", ""))


def is_right(got, want):
    return got is not None and abs(got - want) < 1e-6


def load(name, revision, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    try:  # the first run downloads the model
        tok = AutoTokenizer.from_pretrained(name, revision=revision)
        model = AutoModelForCausalLM.from_pretrained(
            name,
            revision=revision,
            dtype=torch.bfloat16,
            use_safetensors=True,  # never unpickle downloaded weights
            use_kernels=False,  # never run compiled code downloaded from the Hub
        )
    except OSError as err:  # no network, the Hub is down, or the disk is full
        raise SystemExit(
            f"Could not load {name}. Check your connection and free disk space, "
            f"then run the demo again. ({err})"
        ) from err
    return tok, model.to(device).eval()


@torch.no_grad()
def ask(tok, model, question, max_new):
    chat = [{"role": "user", "content": question}]
    prompt = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    ids = tok(prompt, return_tensors="pt").to(model.device)
    out = model.generate(
        **ids, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id
    )
    new = out[0, ids.input_ids.shape[1] :]
    return tok.decode(new, skip_special_tokens=True), len(new)


def run(tok, model, problems, suffix, max_new, first, label):
    right, tokens, t0 = 0, 0, time.time()
    for i, (question, want) in enumerate(problems, 1):
        print(
            f"  {label}  problem {i} of {len(problems)}...", file=sys.stderr, flush=True
        )
        reply, n = ask(tok, model, question + suffix, max_new)
        # Direct replies are cut at 16 tokens on purpose, so only step-by-step
        # replies lose their answer when cut off.
        got = number(reply, first, cut=not first and n >= max_new)
        right += is_right(got, want)
        tokens += n
        mark = "right" if is_right(got, want) else "wrong"
        cut = ", cut off" if n >= max_new else ""
        print(f"  {label}  {i:3d}  want {want:g}  got {got}  {mark}  ({n} tokens{cut})")
    print(
        f"{label}: {right}/{len(problems)} right, {tokens:,} tokens, "
        f"{time.time() - t0:.0f} s",
        flush=True,
    )
    return right, tokens, reply


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    devices = [d for d, ok in GPUS if ok] + ["cpu"]  # the ones this machine has
    p.add_argument(
        "--device",
        default=devices[0],
        choices=devices,
        help="where to run (default: a GPU if found, else cpu)",
    )
    p.add_argument("--quick", action="store_true", help="only the first 10 problems")
    args = p.parse_args(argv)
    problems = PROBLEMS[:QUICK] if args.quick else PROBLEMS
    t0 = time.time()
    tok, model = load(MODEL, REVISION, args.device)
    print(f"{MODEL} on {args.device}; {len(problems)} GSM8K test problems")

    before, direct_tokens, _ = run(
        tok, model, problems, DIRECT, DIRECT_TOKENS, True, "direct"
    )
    after, step_tokens, last = run(
        tok, model, problems, STEPS, STEP_TOKENS, False, "steps "
    )
    print(f"--- step-by-step reply to problem {len(problems)} ---\n{last.strip()}\n---")
    print(
        f"RESULT before={before} after={after} seconds={time.time() - t0:.0f} "
        f"device={args.device} direct_tokens={direct_tokens} step_tokens={step_tokens}"
    )


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as err:  # torch.OutOfMemoryError is a RuntimeError too
        if "out of memory" not in str(err):
            raise
        raise SystemExit(
            "Ran out of memory: this demo needs up to 6 GB. Close other programs and "
            "run it again, or add --device cpu if it ran on a GPU."
        ) from err

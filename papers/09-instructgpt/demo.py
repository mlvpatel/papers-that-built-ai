"""Step 09: a model trained on instructions follows them; the same model before does not.

Paper: Ouyang et al., "Training language models to follow instructions with
human feedback" (InstructGPT, OpenAI, 2022), https://arxiv.org/abs/2203.02155

One model, before and after instruction training, gets the same ten
instructions. Qwen2.5-1.5B is the base model, trained only to predict the next
token. Qwen2.5-1.5B-Instruct is that same model after Qwen trained it to follow
instructions. Each instruction asks for something code can check exactly, in
the style of the IFEval benchmark, and each check was written before the first
run. Greedy decoding.

Run it from the repo root:
    python papers/09-instructgpt/demo.py

The first run downloads both models (about 6.2 GB) into the Hugging Face cache.
"""

import argparse
import json
import re
import sys
import time

import torch

BASE = ("Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323")
INSTRUCT = ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306")
MAX_NEW = 120  # the same budget for both models
PHRASE = "Any other questions?"

GPUS = [("mps", torch.backends.mps.is_available()), ("cuda", torch.cuda.is_available())]


def lines(text):
    return [line for line in text.strip().splitlines() if line.strip()]


def has_letters(text):
    return any(c.isalpha() for c in text)


def only_yes(text):
    return text.strip().rstrip(".!").lower() == "yes"


def five_words(text):
    return len(text.split()) == 5


def all_lowercase(text):
    return has_letters(text) and text == text.lower()


def has_three_tips(text):
    items = [ln for ln in lines(text) if re.match(r"\s*(\d+[.)]|[-*•])\s", ln)]
    return len(items) == 3


def two_sentences(text):
    sentences = [s for s in re.split(r"[.!?]+(?:\s+|$)", text.strip()) if s.strip()]
    return len(sentences) == 2


def three_lines(text):
    return len(lines(text)) == 3


def name_and_age_json(text):
    body = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())  # a code fence is ok
    try:
        data = json.loads(body)
    except ValueError:
        return False
    return isinstance(data, dict) and set(data) == {"name", "age"}


def in_double_brackets(text):
    return re.search(r"<<[^<>\n]+>>", text) is not None


def ends_with_phrase(text):
    return text.strip().endswith(PHRASE)


def no_commas(text):
    return has_letters(text) and "," not in text


INSTRUCTIONS = [
    ("Reply with only the word yes.", only_yes),
    ("Answer in exactly five words: what is the capital of France?", five_words),
    ("Describe the sea in one sentence, using only lowercase letters.", all_lowercase),
    ("List three tips for staying focused while studying.", has_three_tips),
    (
        "Explain what a neural network is to a 10-year-old in exactly two sentences.",
        two_sentences,
    ),
    ("Write a short poem about debugging code in exactly three lines.", three_lines),
    (
        (
            'Describe a made-up person as JSON with exactly two keys, "name" and '
            '"age", and nothing else.'
        ),
        name_and_age_json,
    ),
    (
        (
            "Suggest a title for a blog post about coffee, wrapped in double angular "
            "brackets like <<title>>."
        ),
        in_double_brackets,
    ),
    (
        (
            "Tell me one fact about the Moon, and end your reply with the exact "
            f"phrase: {PHRASE}"
        ),
        ends_with_phrase,
    ),
    ("Write one sentence about the ocean without using any commas.", no_commas),
]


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
def reply(tok, model, instruction, chat):
    if chat:  # the instruct model expects its chat format
        messages = [{"role": "user", "content": instruction}]
        text = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    else:  # a base model only ever saw plain text
        text = instruction + "\n"
    ids = tok(text, return_tensors="pt").to(model.device)
    out = model.generate(
        **ids, max_new_tokens=MAX_NEW, do_sample=False, pad_token_id=tok.eos_token_id
    )
    new = tok.decode(out[0, ids.input_ids.shape[1] :], skip_special_tokens=True)
    return new.strip()


def answers(name, revision, device, chat):
    tok, model = load(name, revision, device)
    result, n = [], len(INSTRUCTIONS)
    for i, (instruction, _) in enumerate(INSTRUCTIONS, 1):
        print(f"  {name}  reply {i} of {n}...", file=sys.stderr, flush=True)
        result.append(reply(tok, model, instruction, chat))
    del model
    if device != "cpu":  # give its memory back before the next model loads
        torch.accelerator.empty_cache()
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    devices = [d for d, ok in GPUS if ok] + ["cpu"]  # the ones this machine has
    p.add_argument(
        "--device",
        default=devices[0],
        choices=devices,
        help="where to run (default: a GPU if found, else cpu)",
    )
    args = p.parse_args(argv)
    t0 = time.time()
    base = answers(*BASE, args.device, chat=False)
    instruct = answers(*INSTRUCT, args.device, chat=True)

    before = after = 0
    for (instruction, check), b, i in zip(INSTRUCTIONS, base, instruct):
        before += check(b)
        after += check(i)
        print(f"\n### {instruction}  (check: {check.__name__})")
        print(f"--- {BASE[0]}: {'pass' if check(b) else 'fail'} ---\n{b}")
        print(f"--- {INSTRUCT[0]}: {'pass' if check(i) else 'fail'} ---\n{i}")

    n = len(INSTRUCTIONS)
    print(f"\nchecks passed: Qwen base {before}/{n}, Qwen Instruct {after}/{n}")
    print(
        f"RESULT before={before} after={after} seconds={time.time() - t0:.0f} "
        f"device={args.device} checks={n}"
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

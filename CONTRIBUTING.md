# Contributing

Thank you for reading the pages or running the demos. Three kinds of help are most useful.

## Run a demo on your hardware

The results so far come from an Apple M5 Pro, its CPU, and an NVIDIA T4 in Google Colab. Nobody has run the full demos on Windows yet. If you run one, post its last line, the one that starts with `RESULT`, in [Discussions](https://github.com/mlvpatel/papers-that-built-ai/discussions) with your system and versions. If a demo crashes, or its result lands far from the ones under "Check your run" on its page, open an issue with the "A demo failed or gave different numbers" form instead.

## Ask a question, or fix a page

Questions about a step or a paper go in [Discussions](https://github.com/mlvpatel/papers-that-built-ai/discussions). A typo, a broken link or an unclear sentence can go straight to a pull request.

## Change a demo

Please start a discussion first. These rules keep the numbers on the pages trustworthy:

- Every number from a paper is cited with its table, figure or page.
- A change that can move a demo's result comes with a new run of that demo. Its page shows the new output and the date, and keeps the old numbers with the reason they changed.
- Seeds, test items and prompts are never changed after seeing a result.
- Each demo stays one file you can read on its own, so small helpers are copied into each demo rather than shared.
- New papers and new steps are out of scope for now. [docs/all-45-papers.md](docs/all-45-papers.md) lists the papers this repo leaves out.

Before opening a pull request, run the tests and the linter as CI does:

```bash
pip install -r ci-tools.txt
```

```bash
python -m pytest -q
```

```bash
ruff check . && ruff format --check .
```

## Security

Please report security problems privately, as [SECURITY.md](SECURITY.md) explains, not in an issue or a discussion.

## License

Code you contribute is under the [MIT License](LICENSE) and text under [CC BY 4.0](LICENSE-CONTENT), like the rest of the repo.

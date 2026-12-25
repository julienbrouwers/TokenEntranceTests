# EXP-006 minimal reproduction

By [Julien Brouwers](https://julienbrouwers.fr/en/), AI & Product Consultant. Full article: [A Token Is Not a Word](https://julienbrouwers.hashnode.dev/a-token-is-not-a-word-testing-local-llm-tokenizers-and-ollama-usage-counters).

Reproduction kit for **A Token Is Not a Word: Local LLM Tokenizers and Ollama Usage
Counters**. It keeps three evidence paths separate:

1. Exact counts from three pinned Hugging Face tokenizers on 18 frozen synthetic strings.
2. Ollama usage counters from three frozen prompts sent to three local model tags.
3. Optional exploratory Gemini calls. Gemini is outside the local experiment protocol.

## Reproduce from a clone

The commands below use PowerShell on Windows. The Python scripts also support macOS and
Linux; adapt virtual-environment activation for the shell in use.

```powershell
git clone https://github.com/julienbrouwers/TokenEntranceTests.git
Set-Location TokenEntranceTests
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Tested baseline: Python 3.14.0 and Ollama 0.40.18. Other versions may work, but the
generated files record the versions actually used.

## Network and offline limits

- Cloning the repository and installing Python packages normally require network access.
- The first tokenizer run may download the pinned tokenizer files from Hugging Face.
  Hugging Face Hub caches these files; later runs can reuse that cache, provided it has
  not been cleared and the required revisions are still present.
- Ollama generation calls only `http://127.0.0.1:11434`. Downloading missing models with
  `ollama pull` requires network access.
- A **local-only run** means no Gemini call; it does not mean the complete setup is
  guaranteed to work offline. A **fully offline run** additionally requires the source,
  Python packages, tokenizer cache and Ollama model files to have been obtained already.
- Gemini always calls Google's hosted API and is not part of either local mode.

## Prepare the Ollama models

Check installed tags:

```powershell
ollama list
```

Inspect each required model:

```powershell
ollama show qwen2.5:3b
ollama show qwen3.5:4b
ollama show mistral:7b
```

If needed, download the tags (this requires network access):

```powershell
ollama pull qwen2.5:3b
ollama pull qwen3.5:4b
ollama pull mistral:7b
```

The tags can be updated by their publisher. Each Ollama run records the digest reported
for every installed tag; use that digest, rather than the tag alone, when comparing runs.

## Run the local measurements

### 1. Exact tokenizer counts

```powershell
python scripts\measure_official_tokenizers.py
```

This requests the three pinned Hugging Face revisions with `add_special_tokens=False`,
`use_fast=True`, `trust_remote_code=False` and no Hugging Face authentication. A
successful run writes 54 per-string measurements and a summary under
`results\run-<timestamp>-tokenizers\`. The recorded reference totals are 151, 141 and
182 for Qwen 2.5 3B, Qwen 3.5 4B and Mistral 7B v0.3.

### 2. Ollama generation usage

The **historical** mode is the default and preserves the parameter shape of the article's
three historical model runs:

```powershell
python scripts\run_local_generation.py --mode historical
```

All three calls per model use `stream=false`, `temperature=0` and `seed=42`. The `think`
parameter is omitted for Qwen 2.5 and Mistral, allowing each model/runtime default to
apply; it is explicitly `false` for Qwen 3.5.

For comparison, **normalized** mode explicitly sets `think=false` for all three models:

```powershell
python scripts\run_local_generation.py --mode normalized
```

This is a different request configuration, not an equivalent replay of the historical
protocol. Ollama documents `think` as controlling thinking output. It can affect
generation and `eval_count`; the API documentation does not guarantee that
`prompt_eval_count` is unchanged. Equal counters alone do not prove that two calls used
the same protocol. The [Ollama `/api/generate` documentation](https://docs.ollama.com/api/generate)
describes the `think` parameter and returned usage counters. Results are written to a new
`results\run-<timestamp>-local-generation\local_generation.json` and include the actual
mode and per-call parameters, run timestamps, Ollama version, model digests, OS and
Python versions. Missing model tags, digests or server metadata stop the run explicitly.

The historical raw runs did not record per-model Ollama digests. The historical mode
reconstructs their documented request parameters, but cannot retrospectively prove that
the exact same model blobs were used.

### 3. Optional Gemini supplement

Gemini is optional and is not required for local measurements or tests. Install its
additional dependency only if you intend to run it:

```powershell
python -m pip install -r requirements-gemini.txt
$env:GEMINI_API_KEY = "<your-key>"
python scripts\run_gemini_exploratory.py
```

This performs three generations and one `count_tokens` call against Gemini 3.1
Flash-Lite. It needs internet access and a valid API key, and may consume paid quota. The
key is not written to the result JSON.

### 4. Run tests

```powershell
python -m unittest discover -s tests -v
```

Tests need no Gemini key and make no provider calls. Static fixture and request-mode tests
run even when `results/` does not exist. Checks that need generated tokenizer, Ollama or
Gemini result files are skipped until those results are available. With a historical
Ollama run, the tests compare input counters with the recorded reference values. They
check the type of generated-output counters and report reference differences; they do not
treat variable `eval_count` values as fixed expected results.

## Results and reproducibility limits

Each run gets a new UTC-timestamped directory; existing results are never overwritten.
Generated `results/` files are ignored by Git.

- Tokenizer runs contain one JSON file per pinned tokenizer and a run summary.
- Ollama runs contain one JSON file with all nine calls and their runtime/model metadata.
- Gemini runs contain the three API calls and the separate `count_tokens` response.

The tokenizer counts are deterministic for the frozen text, tokenizer revisions and
options. Ollama input counters are comparable only when the prompt, request mode, model
digest and runtime are comparable. Generated `eval_count` values can vary with model
output. Tags, Ollama versions, templates and host environments may change; this kit does
not claim bit-for-bit reproducibility across different model blobs or environments.

## Files

- `inputs/test_cases.json`: the 18 frozen synthetic strings; do not treat them as a
  representative natural-language benchmark.
- `prompts/`: the three frozen generation prompts.
- `scripts/measure_official_tokenizers.py`: pinned Hugging Face tokenizer counts.
- `scripts/run_local_generation.py`: historical and normalized local Ollama modes.
- `scripts/run_gemini_exploratory.py`: optional hosted Gemini measurements.
- `expected/key_results.json`: original numeric reference values; unchanged by reruns.
- `tests/test_reproduction.py`: fixture, request-configuration and available-result checks.
- `requirements-gemini.txt`: optional Gemini SDK dependency.
- `results/`: generated run outputs, ignored by Git.

## Licence

No licence file is included. The repository owner must choose a licence before granting
open-source reuse or redistribution rights.

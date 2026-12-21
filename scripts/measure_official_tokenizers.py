import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import tokenizers
import transformers
from huggingface_hub.errors import HfHubHTTPError
from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = ROOT / "inputs" / "test_cases.json"
OUTPUT_DIR = ROOT / "results"
EXPECTED_CASE_COUNT = 18
MODEL_SOURCES = (
    {
        "ollama_model": "qwen2.5:3b",
        "repo_id": "Qwen/Qwen2.5-3B-Instruct",
        "revision": "aa8e72537993ba99e69dfaafa59ed015b17504d1",
        "output_name": "qwen2.5-3b",
    },
    {
        "ollama_model": "qwen3.5:4b",
        "repo_id": "Qwen/Qwen3.5-4B",
        "revision": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
        "output_name": "qwen3.5-4b",
    },
    {
        "ollama_model": "mistral:7b",
        "repo_id": "mistralai/Mistral-7B-Instruct-v0.3",
        "revision": "c170c708c41dac9275d15a8fff4eca08d52bab71",
        "output_name": "mistral-7b-v0.3",
    },
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_cases() -> list[dict[str, Any]]:
    data = json.loads(INPUT_FILE.read_text(encoding="utf-8"))
    cases = data.get("cases")
    if not isinstance(cases, list) or len(cases) != EXPECTED_CASE_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_CASE_COUNT} corpus cases; found "
            f"{len(cases) if isinstance(cases, list) else 'invalid data'}."
        )
    if any(not isinstance(case.get("text"), str) for case in cases):
        raise ValueError("Every corpus case must contain a text string.")
    if len({case.get("id") for case in cases}) != EXPECTED_CASE_COUNT:
        raise ValueError("Corpus case IDs must be unique.")
    return cases


def write_json_once(path: Path, data: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.write("\n")


def measure_model(
    source: dict[str, str], cases: list[dict[str, Any]]
) -> dict[str, Any]:
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            source["repo_id"],
            revision=source["revision"],
            token=False,
            trust_remote_code=False,
            use_fast=True,
        )
    except (HfHubHTTPError, ImportError, OSError, RuntimeError, ValueError) as error:
        return {
            "status": "unavailable",
            "source": source,
            "error_type": type(error).__name__,
            "error": str(error)[:1000],
        }

    if not tokenizer.is_fast:
        return {
            "status": "unavailable",
            "source": source,
            "error_type": "FastTokenizerUnavailable",
            "error": "The pinned repository did not load a fast tokenizer.",
        }

    measurements = []
    for case in cases:
        token_ids = tokenizer.encode(case["text"], add_special_tokens=False)
        token_pieces = tokenizer.convert_ids_to_tokens(token_ids)
        if not isinstance(token_pieces, list) or len(token_pieces) != len(token_ids):
            raise ValueError(
                f"Tokenizer returned inconsistent pieces for case {case['id']}."
            )
        measurements.append(
            {
                "case_id": case["id"],
                "category": case["category"],
                "text": case["text"],
                "add_special_tokens": False,
                "token_count": len(token_ids),
                "token_ids": token_ids,
                "token_pieces": token_pieces,
            }
        )

    return {
        "status": "ok",
        "source": source,
        "tokenizer_class": type(tokenizer).__name__,
        "is_fast": tokenizer.is_fast,
        "vocab_size": tokenizer.vocab_size,
        "tokenizer_length": len(tokenizer),
        "bos_token_id": tokenizer.bos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "measurements": measurements,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Count the frozen corpus with pinned official tokenizers."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate the input and print the plan without loading tokenizers.",
    )
    args = parser.parse_args()

    cases = load_cases()
    if args.dry_run:
        print(
            json.dumps(
                {
                    "corpus_cases": len(cases),
                    "tokenizer_sources": [
                        {
                            "ollama_model": source["ollama_model"],
                            "repo_id": source["repo_id"],
                            "revision": source["revision"],
                        }
                        for source in MODEL_SOURCES
                    ],
                    "planned_measurements": len(cases) * len(MODEL_SOURCES),
                    "add_special_tokens": False,
                    "hugging_face_auth": False,
                    "remote_code": False,
                    "model_weights": False,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    run_id = datetime.now(timezone.utc).strftime("run-%Y%m%dT%H%M%SZ-tokenizers")
    run_dir = OUTPUT_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    results = []
    for source in MODEL_SOURCES:
        result = measure_model(source, cases)
        results.append(result)
        write_json_once(
            run_dir / f"token_counts_{source['output_name']}.json",
            {
                "captured_at": datetime.now(timezone.utc).isoformat(),
                "input_file": "inputs/test_cases.json",
                "input_sha256": sha256_file(INPUT_FILE),
                "transformers_version": transformers.__version__,
                "tokenizers_version": tokenizers.__version__,
                **result,
            },
        )

    successful = sum(result["status"] == "ok" for result in results)
    write_json_once(
        run_dir / "run_summary.json",
        {
            "run_id": run_id,
            "captured_at": datetime.now(timezone.utc).isoformat(),
            "corpus_cases": len(cases),
            "model_sources": len(MODEL_SOURCES),
            "successful_tokenizers": successful,
            "status": "valid" if successful == len(MODEL_SOURCES) else "partial",
        },
    )
    print(json.dumps({"run_id": run_id, "successful_tokenizers": successful}))
    return 0 if successful == len(MODEL_SOURCES) else 1


if __name__ == "__main__":
    raise SystemExit(main())

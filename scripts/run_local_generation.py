import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests


ROOT = Path(__file__).resolve().parents[1]
OLLAMA_URL = "http://127.0.0.1:11434"
MODELS = ("qwen2.5:3b", "qwen3.5:4b", "mistral:7b")
THINK_MODEL = "qwen3.5:4b"
PROMPT_FILES = (
    ROOT / "prompts" / "generation-short.md",
    ROOT / "prompts" / "generation-detailed.md",
    ROOT / "prompts" / "generation-structured.md",
)
GENERATION_OPTIONS = {"temperature": 0, "seed": 42}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_json(url: str) -> Any:
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
    except requests.RequestException as error:
        raise RuntimeError(f"Could not read Ollama metadata from {url}: {error}") from error
    try:
        payload = response.json()
    except ValueError as error:
        raise RuntimeError(f"Ollama returned invalid JSON from {url}.") from error
    if not isinstance(payload, dict):
        raise RuntimeError(f"Ollama returned an unexpected response from {url}.")
    return payload


def model_digests() -> dict[str, dict[str, Any]]:
    payload = get_json(f"{OLLAMA_URL}/api/tags")
    models = payload.get("models")
    if not isinstance(models, list):
        raise RuntimeError("Ollama /api/tags did not return a models list.")

    found = {}
    for item in models:
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        if name in MODELS:
            found[name] = {
                "digest": item.get("digest"),
                "size": item.get("size"),
                "details": item.get("details"),
            }

    missing = [
        name for name in MODELS
        if name not in found or not isinstance(found[name]["digest"], str)
    ]
    if missing:
        raise RuntimeError(
            "Missing installed Ollama model tags or digests: " + ", ".join(missing)
        )
    return found


def build_request(model: str, prompt: str, mode: str) -> dict[str, Any]:
    request: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": GENERATION_OPTIONS,
    }
    if mode == "normalized" or model == THINK_MODEL:
        request["think"] = False
    return request


def request_parameters(request: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in request.items() if key != "prompt"}


def run_prompt(model: str, prompt_file: Path, mode: str) -> dict[str, Any]:
    prompt = prompt_file.read_text(encoding="utf-8").strip()
    request = build_request(model, prompt, mode)
    started = time.perf_counter()
    try:
        response = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json=request,
            timeout=300,
        )
    except requests.RequestException as error:
        return {
            "model": model,
            "prompt_file": prompt_file.name,
            "prompt_sha256": sha256_file(prompt_file),
            "request_parameters": request_parameters(request),
            "status": "error",
            "error_type": type(error).__name__,
            "error": str(error)[:1000],
            "client_elapsed_s": round(time.perf_counter() - started, 6),
        }

    elapsed = round(time.perf_counter() - started, 6)
    try:
        payload = response.json()
    except ValueError as error:
        return {
            "model": model,
            "prompt_file": prompt_file.name,
            "prompt_sha256": sha256_file(prompt_file),
            "request_parameters": request_parameters(request),
            "status": "invalid_response",
            "http_status": response.status_code,
            "error_type": type(error).__name__,
            "error": str(error)[:1000],
            "client_elapsed_s": elapsed,
        }

    valid_counts = (
        response.status_code == 200
        and isinstance(payload, dict)
        and isinstance(payload.get("prompt_eval_count"), int)
        and isinstance(payload.get("eval_count"), int)
    )
    return {
        "model": model,
        "prompt_file": prompt_file.name,
        "prompt_sha256": sha256_file(prompt_file),
        "request_parameters": request_parameters(request),
        "status": "ok" if valid_counts else "invalid_response",
        "http_status": response.status_code,
        "client_elapsed_s": elapsed,
        "result": payload,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the three frozen prompts against the three local Ollama models."
    )
    parser.add_argument(
        "--mode",
        choices=("historical", "normalized"),
        default="historical",
        help=(
            "historical matches the recorded per-model think settings; normalized "
            "sets think=false for all models."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate prompts and print the request plan without calling Ollama.",
    )
    args = parser.parse_args()

    if args.dry_run:
        missing = [path.name for path in PROMPT_FILES if not path.exists()]
        if missing:
            raise SystemExit(f"Missing prompt files: {missing}")
        planned_requests = []
        for model in MODELS:
            request = build_request(model, "", args.mode)
            planned_requests.append(
                {
                    "model": model,
                    "request_parameters": request_parameters(request),
                }
            )
        print(
            json.dumps(
                {
                    "mode": args.mode,
                    "endpoint": f"{OLLAMA_URL}/api/generate",
                    "prompts": [path.name for path in PROMPT_FILES],
                    "requests": planned_requests,
                    "network_scope": "localhost only",
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    started_at = datetime.now(timezone.utc)
    run_id = "run-" + started_at.strftime("%Y%m%dT%H%M%SZ")
    try:
        ollama_version = get_json(f"{OLLAMA_URL}/api/version").get("version")
        if not isinstance(ollama_version, str) or not ollama_version:
            raise RuntimeError("Ollama /api/version did not return a version.")
        digests = model_digests()
    except RuntimeError as error:
        parser.exit(2, f"{parser.prog}: Ollama preflight failed: {error}\n")

    run_dir = ROOT / "results" / f"{run_id}-local-generation"
    run_dir.mkdir(parents=True, exist_ok=False)

    calls = []
    for model in MODELS:
        for prompt_file in PROMPT_FILES:
            calls.append(run_prompt(model, prompt_file, args.mode))

    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")

    output = {
        "run_id": run_id,
        "mode": args.mode,
        "started_at": started_at.isoformat(timespec="seconds"),
        "captured_at": timestamp,
        "endpoint": f"{OLLAMA_URL}/api/generate",
        "ollama_version": ollama_version,
        "runtime": {
            "os": {
                "system": platform.system(),
                "release": platform.release(),
                "version": platform.version(),
                "platform": platform.platform(),
            },
            "python": {
                "version": platform.python_version(),
                "full_version": sys.version,
            },
        },
        "models": list(MODELS),
        "model_digests": digests,
        "settings": {
            "mode": args.mode,
            "stream": False,
            "options": GENERATION_OPTIONS,
            "think": (
                {model: False for model in MODELS}
                if args.mode == "normalized"
                else {
                    model: (False if model == THINK_MODEL else "omitted")
                    for model in MODELS
                }
            ),
        },
        "prompts": [
            {
                "file": path.name,
                "sha256": sha256_file(path),
            }
            for path in PROMPT_FILES
        ],
        "calls": calls,
    }

    (run_dir / "local_generation.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    successful = sum(call["status"] == "ok" for call in calls)
    print(
        json.dumps(
            {
                "run_id": run_id,
                "output": str(run_dir / "local_generation.json"),
                "successful_calls": successful,
                "total_calls": len(calls),
            },
            ensure_ascii=False,
        )
    )
    return 0 if successful == len(calls) else 1


if __name__ == "__main__":
    raise SystemExit(main())

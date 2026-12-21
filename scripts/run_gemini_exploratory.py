import argparse
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = "models/gemini-3.1-flash-lite"
COMBINED_TEXT = "bonjour\nhttps://www.example.com/test?value=123"
PROMPT_FILES = (
    ROOT / "prompts" / "generation-short.md",
    ROOT / "prompts" / "generation-detailed.md",
    ROOT / "prompts" / "generation-structured.md",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_key(env_file: Path | None) -> str:
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if key:
        return key
    if env_file and env_file.exists():
        for raw_line in env_file.read_text(encoding="utf-8-sig").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            name, value = line.split("=", 1)
            if name.strip() in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
                value = value.strip().strip('"').strip("'")
                if value:
                    return value
    raise SystemExit(
        "Missing Gemini API key. Set GEMINI_API_KEY or GOOGLE_API_KEY, "
        "or pass --env-file pointing to a .env file."
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the three frozen prompts plus count_tokens with Gemini 3.1 Flash-Lite."
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help="Optional .env file containing GEMINI_API_KEY or GOOGLE_API_KEY.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the Gemini call plan without calling the API.",
    )
    args = parser.parse_args()

    if args.dry_run:
        print(
            json.dumps(
                {
                    "model": MODEL,
                    "prompts": [path.name for path in PROMPT_FILES],
                    "count_tokens_text": COMBINED_TEXT,
                    "calls": 4,
                    "network_scope": "Google Gemini API",
                    "warning": "Live calls require a valid API key and may consume paid quota.",
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    api_key = load_key(args.env_file)
    try:
        from google import genai
    except ImportError as error:
        raise SystemExit(
            "Gemini support is optional. Install it with "
            "`python -m pip install -r requirements-gemini.txt`."
        ) from error

    client = genai.Client(api_key=api_key)

    run_id = "run-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = ROOT / "results" / f"{run_id}-gemini-exploratory"
    run_dir.mkdir(parents=True, exist_ok=False)

    calls = []
    for prompt_file in PROMPT_FILES:
        prompt = prompt_file.read_text(encoding="utf-8").strip()
        started = time.perf_counter()
        try:
            response = client.models.generate_content(model=MODEL, contents=prompt)
            usage = (
                response.usage_metadata.model_dump()
                if getattr(response, "usage_metadata", None)
                else None
            )
            calls.append(
                {
                    "provider": "gemini",
                    "model": MODEL,
                    "prompt_file": prompt_file.name,
                    "prompt_sha256": sha256_file(prompt_file),
                    "status": "ok",
                    "response": getattr(response, "text", None),
                    "usage": usage,
                    "elapsed_s": round(time.perf_counter() - started, 3),
                }
            )
        except Exception as error:
            calls.append(
                {
                    "provider": "gemini",
                    "model": MODEL,
                    "prompt_file": prompt_file.name,
                    "prompt_sha256": sha256_file(prompt_file),
                    "status": "error",
                    "error_type": type(error).__name__,
                    "error": str(error).splitlines()[0][:300],
                    "elapsed_s": round(time.perf_counter() - started, 3),
                }
            )

    started = time.perf_counter()
    try:
        count = client.models.count_tokens(model=MODEL, contents=COMBINED_TEXT)
        count_call = {
            "provider": "gemini",
            "model": MODEL,
            "operation": "count_tokens",
            "text": COMBINED_TEXT,
            "status": "ok",
            "total_tokens": getattr(count, "total_tokens", None),
            "elapsed_s": round(time.perf_counter() - started, 3),
        }
    except Exception as error:
        count_call = {
            "provider": "gemini",
            "model": MODEL,
            "operation": "count_tokens",
            "text": COMBINED_TEXT,
            "status": "error",
            "error_type": type(error).__name__,
            "error": str(error).splitlines()[0][:300],
            "elapsed_s": round(time.perf_counter() - started, 3),
        }

    output = {
        "run_id": run_id,
        "captured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": MODEL,
        "calls": calls,
        "count_tokens": count_call,
        "api_key_written_to_output": False,
    }
    (run_dir / "api_calls.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    successful = sum(call["status"] == "ok" for call in calls) + (
        1 if count_call["status"] == "ok" else 0
    )
    print(
        json.dumps(
            {
                "run_id": run_id,
                "output": str(run_dir / "api_calls.json"),
                "successful_calls": successful,
                "total_calls": len(calls) + 1,
            },
            ensure_ascii=False,
        )
    )
    return 0 if successful == len(calls) + 1 else 1


if __name__ == "__main__":
    raise SystemExit(main())

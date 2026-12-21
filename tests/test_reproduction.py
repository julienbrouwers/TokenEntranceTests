import json
import subprocess
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
EXPECTED_PATH = ROOT / "expected" / "key_results.json"
PROMPT_NAMES = (
    "generation-short.md",
    "generation-detailed.md",
    "generation-structured.md",
)
TOKENIZER_FILES = {
    "Qwen 2.5 3B": "token_counts_qwen2.5-3b.json",
    "Qwen 3.5 4B": "token_counts_qwen3.5-4b.json",
    "Mistral 7B v0.3": "token_counts_mistral-7b-v0.3.json",
}


def latest_dir(pattern: str) -> Path | None:
    matches = sorted(RESULTS.glob(pattern))
    return matches[-1] if matches else None


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


class ReproductionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.expected = load_json(EXPECTED_PATH)
        cls.cases = load_json(ROOT / "inputs" / "test_cases.json")["cases"]
        cls.tokenizer_dir = latest_dir("*-tokenizers")
        cls.local_dir = latest_dir("*-local-generation")
        cls.gemini_dir = latest_dir("*-gemini-exploratory")
        cls.tokenizer_data = (
            {
                model: load_json(cls.tokenizer_dir / filename)
                for model, filename in TOKENIZER_FILES.items()
            }
            if cls.tokenizer_dir is not None
            else None
        )
        cls.local_data = (
            load_json(cls.local_dir / "local_generation.json")
            if cls.local_dir is not None
            else None
        )
        cls.gemini_data = (
            load_json(cls.gemini_dir / "api_calls.json")
            if cls.gemini_dir is not None
            else None
        )

    def require_run(self, data: dict | None, run_name: str) -> dict:
        if data is None:
            raise unittest.SkipTest(
                f"No {run_name} results found; run its measurement script first."
            )
        return data

    def test_static_fixtures_and_reference_dimensions(self):
        self.assertEqual(len(self.cases), 18)
        self.assertEqual(len({case["id"] for case in self.cases}), 18)
        self.assertTrue(all(isinstance(case["text"], str) for case in self.cases))

        model_names = self.expected["ollama"]["models"]
        self.assertEqual(set(self.expected["ollama"]["recorded_usage"]), set(model_names))
        for model in model_names:
            self.assertEqual(
                set(self.expected["ollama"]["recorded_usage"][model]),
                set(PROMPT_NAMES),
            )
        self.assertEqual(set(self.expected["tokenizers"]["totals"]), set(TOKENIZER_FILES))
        for prompt_name in PROMPT_NAMES:
            self.assertTrue((ROOT / "prompts" / prompt_name).is_file())

    def test_local_generation_request_modes(self):
        script = ROOT / "scripts" / "run_local_generation.py"
        plans = {}
        for mode in ("historical", "normalized"):
            completed = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--mode",
                    mode,
                    "--dry-run",
                ],
                check=True,
                capture_output=True,
                text=True,
                cwd=ROOT,
            )
            plan = json.loads(completed.stdout)
            self.assertEqual(plan["mode"], mode)
            plans[mode] = {
                item["model"]: item["request_parameters"]
                for item in plan["requests"]
            }

        historical = plans["historical"]
        self.assertNotIn("think", historical["qwen2.5:3b"])
        self.assertIs(historical["qwen3.5:4b"]["think"], False)
        self.assertNotIn("think", historical["mistral:7b"])
        for parameters in plans["normalized"].values():
            self.assertIs(parameters["think"], False)

    def test_tokenizer_counts_match_recorded_totals(self):
        tokenizer_data = self.require_run(self.tokenizer_data, "tokenizer")
        expected_totals = self.expected["tokenizers"]["totals"]
        for model, data in tokenizer_data.items():
            with self.subTest(model=model):
                self.assertEqual(data["status"], "ok")
                self.assertEqual(len(data["measurements"]), 18)
                for measurement in data["measurements"]:
                    self.assertEqual(measurement["token_count"], len(measurement["token_ids"]))
                    self.assertEqual(measurement["token_count"], len(measurement["token_pieces"]))
                total = sum(item["token_count"] for item in data["measurements"])
                self.assertEqual(total, expected_totals[model])

    def test_tokenizer_structure_and_examples(self):
        tokenizer_data = self.require_run(self.tokenizer_data, "tokenizer")
        expected = self.expected["tokenizers"]
        by_model = {}
        for model, data in tokenizer_data.items():
            by_model[model] = {item["case_id"]: item for item in data["measurements"]}

        differing = 0
        for case_id in by_model["Qwen 2.5 3B"]:
            counts = {by_model[model][case_id]["token_count"] for model in by_model}
            if len(counts) > 1:
                differing += 1
        self.assertEqual(differing, expected["differing_cases"])

        whitespace_chunks = sum(
            len(item["text"].split())
            for item in tokenizer_data["Qwen 2.5 3B"]["measurements"]
        )
        self.assertEqual(whitespace_chunks, expected["whitespace_chunks"])

        for model in by_model:
            self.assertEqual(
                by_model[model]["url-01"]["token_count"],
                expected["url_counts"][model],
            )
            self.assertEqual(
                by_model[model]["apostrophe-01"]["token_pieces"],
                expected["apostrophe_pieces"][model],
            )

    def test_local_generation_calls_and_input_counts(self):
        local_data = self.require_run(self.local_data, "local Ollama")
        expected = self.expected["ollama"]
        self.assertEqual(local_data["models"], expected["models"])
        self.assertEqual(len(local_data["calls"]), 9)
        mode = local_data.get("mode")
        seen = set()
        for call in local_data["calls"]:
            with self.subTest(model=call.get("model"), prompt=call.get("prompt_file")):
                self.assertEqual(call["status"], "ok")
                self.assertIn(call["model"], expected["models"])
                self.assertIn(call["prompt_file"], PROMPT_NAMES)
                seen.add((call["model"], call["prompt_file"]))
                prompt_path = ROOT / "prompts" / call["prompt_file"]
                self.assertTrue(prompt_path.exists())
                result = call["result"]
                self.assertIsInstance(result.get("prompt_eval_count"), int)
                self.assertIsInstance(result.get("eval_count"), int)
                if mode == "historical":
                    recorded_input, _ = expected["recorded_usage"][call["model"]][call["prompt_file"]]
                    self.assertEqual(result["prompt_eval_count"], recorded_input)
        self.assertEqual(len(seen), 9)

    def test_local_generation_records_environment_and_request_parameters(self):
        local_data = self.require_run(self.local_data, "local Ollama")
        if "mode" not in local_data:
            self.skipTest("Legacy result predates run-mode metadata.")

        self.assertIn(local_data["mode"], ("historical", "normalized"))
        self.assertTrue(local_data["started_at"])
        self.assertTrue(local_data["captured_at"])
        self.assertTrue(local_data["ollama_version"])
        self.assertTrue(local_data["runtime"]["os"]["platform"])
        self.assertTrue(local_data["runtime"]["python"]["version"])
        self.assertEqual(set(local_data["model_digests"]), set(local_data["models"]))
        for model_data in local_data["model_digests"].values():
            self.assertTrue(model_data["digest"])

        for call in local_data["calls"]:
            parameters = call["request_parameters"]
            self.assertEqual(parameters["stream"], False)
            self.assertEqual(parameters["options"], {"temperature": 0, "seed": 42})
            if local_data["mode"] == "historical":
                if call["model"] == "qwen3.5:4b":
                    self.assertIs(parameters["think"], False)
                else:
                    self.assertNotIn("think", parameters)
            else:
                self.assertIs(parameters["think"], False)

    def test_local_generation_records_output_differences(self):
        local_data = self.require_run(self.local_data, "local Ollama")
        expected = self.expected["ollama"]
        differences = []
        for call in local_data["calls"]:
            model = call["model"]
            prompt = call["prompt_file"]
            _, recorded_output = expected["recorded_usage"][model][prompt]
            result = call["result"]
            if result["eval_count"] != recorded_output:
                differences.append(
                    {
                        "model": model,
                        "prompt": prompt,
                        "recorded_output": recorded_output,
                        "observed_output": result["eval_count"],
                    }
                )
        print(
            "\nOllama output differences vs article (informational):",
            json.dumps(differences, ensure_ascii=False),
        )

    def test_gemini_count_tokens_and_input_usage(self):
        if self.gemini_data is None:
            self.skipTest("Gemini is optional; no Gemini results are present.")
        expected = self.expected["gemini"]
        self.assertEqual(self.gemini_data["model"], expected["model"])
        count_call = self.gemini_data["count_tokens"]
        self.assertEqual(count_call["status"], "ok")
        self.assertEqual(count_call["total_tokens"], expected["count_tokens"])

        calls = self.gemini_data["calls"]
        self.assertEqual(len(calls), 3)
        for call in calls:
            with self.subTest(prompt=call.get("prompt_file")):
                self.assertEqual(call["status"], "ok")
                self.assertEqual(call["model"], expected["model"])
                self.assertIn(call["prompt_file"], PROMPT_NAMES)
                usage = call["usage"]
                recorded_input, _, _ = expected["recorded_usage"][call["prompt_file"]]
                self.assertEqual(usage["prompt_token_count"], recorded_input)
                self.assertGreater(usage["candidates_token_count"], 0)

    def test_gemini_records_output_differences(self):
        if self.gemini_data is None:
            self.skipTest("Gemini is optional; no Gemini results are present.")
        expected = self.expected["gemini"]
        differences = []
        input_total = 0
        output_total = 0
        for call in self.gemini_data["calls"]:
            prompt = call["prompt_file"]
            _, recorded_output, _ = expected["recorded_usage"][prompt]
            usage = call["usage"]
            input_total += usage["prompt_token_count"]
            output_total += usage["candidates_token_count"]
            if usage["candidates_token_count"] != recorded_output:
                differences.append(
                    {
                        "prompt": prompt,
                        "recorded_output": recorded_output,
                        "observed_output": usage["candidates_token_count"],
                    }
                )
        print(
            "\nGemini output differences vs article:",
            json.dumps(
                {
                    "input_total": input_total,
                    "output_total": output_total,
                    "differences": differences,
                },
                ensure_ascii=False,
            ),
        )

    def test_no_api_key_written_to_results(self):
        if self.local_dir is not None:
            local_text = (self.local_dir / "local_generation.json").read_text(encoding="utf-8")
            self.assertNotIn("GEMINI_API_KEY", local_text)
        if self.gemini_data is not None:
            gemini_text = (self.gemini_dir / "api_calls.json").read_text(encoding="utf-8")
            self.assertNotIn("GEMINI_API_KEY", gemini_text)
            self.assertNotIn("GOOGLE_API_KEY", gemini_text)
            self.assertNotIn("AIza", gemini_text)
            self.assertFalse(self.gemini_data.get("api_key_written_to_output", True))
        if self.local_dir is None and self.gemini_data is None:
            self.skipTest("No generated result files are present.")


if __name__ == "__main__":
    unittest.main(verbosity=2)

import importlib
import os
from pathlib import Path
import subprocess
import sys
import unittest

cost = importlib.import_module("23_cost_benchmark")


class CostTests(unittest.TestCase):
    def setUp(self):
        self.pricing = {"maximum_input_tokens": 272000,
                        "models": {"model": {"input": 2, "cached_input": 1, "cache_write": 2.5, "output": 5}}}

    def test_write_tokens_replace_normal_input_and_reasoning_is_not_added_twice(self):
        usage = {"prompt_tokens": 100, "completion_tokens": 20,
                 "prompt_tokens_details": {"cached_tokens": 40, "cache_write_tokens": 20},
                 "completion_tokens_details": {"reasoning_tokens": 15}}
        self.assertAlmostEqual(cost.estimate_cost(self.pricing, "model", usage), 0.00027)
        self.assertIsNone(cost.estimate_cost(self.pricing, "model", None))
        usage["prompt_tokens_details"]["cache_write_tokens"] = 80
        with self.assertRaisesRegex(ValueError, "partition"):
            cost.estimate_cost(self.pricing, "model", usage)

    def test_short_context_threshold_and_unknown_model(self):
        usage = {"prompt_tokens": 272000, "completion_tokens": 0}
        self.assertEqual(cost.estimate_cost(self.pricing, "model", usage), 0.544)
        usage["prompt_tokens"] += 1
        with self.assertRaisesRegex(ValueError, "threshold"):
            cost.estimate_cost(self.pricing, "model", usage)
        with self.assertRaisesRegex(ValueError, "No verified rates"):
            cost.estimate_cost(self.pricing, "unknown", usage)


class BenchmarkLauncherTests(unittest.TestCase):
    def launch(self, *args):
        root = Path(__file__).resolve().parents[4]
        env = dict(os.environ, PYTHON=sys.executable)
        env.pop("OPENAI_API_KEY", None)
        return subprocess.run(
            ["bash", str(root / "scripts/run_benchmark_r19.sh"), *args],
            cwd=root, env=env, text=True, capture_output=True, check=False,
        )

    def test_no_arguments_show_help_without_starting_paid_work(self):
        result = self.launch()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--verify", result.stdout)
        self.assertIn("--grade", result.stdout)

    def test_invalid_modes_and_extra_arguments_are_rejected(self):
        for args in (("--unknown",), ("--run", "unexpected")):
            with self.subTest(args=args):
                result = self.launch(*args)
                self.assertEqual(result.returncode, 2)
                self.assertIn("Usage:", result.stderr)

    def test_paid_modes_require_credentials_before_starting(self):
        for mode in ("--run", "--grade"):
            with self.subTest(mode=mode):
                result = self.launch(mode)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("OPENAI_API_KEY is not set", result.stderr)


if __name__ == "__main__":
    unittest.main()

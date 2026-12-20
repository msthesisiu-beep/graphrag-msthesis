"""Offline regression tests for hosted-model recovery."""
import unittest
import tempfile
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
from openai import APIConnectionError, AuthenticationError, RateLimitError

import common


class OpenAIRetryTests(unittest.TestCase):
    def setUp(self):
        self.cfg = {"ollama": {"timeout_s": 900}, "seed": 42,
                    "openai": {"max_retries": 3}}
        self.request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
        self.success = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5))
        self.client = Mock()
        self.client_patch = patch.object(common, "_OPENAI", self.client)
        self.client_patch.start()
        self.addCleanup(self.client_patch.stop)
        for name, value in (("ntok", 10), ("time.sleep", None), ("random.uniform", 0)):
            p = patch(f"common.{name}", return_value=value)
            p.start()
            self.addCleanup(p.stop)

    def call(self):
        return common._llm_openai(
            self.cfg, "kg_extractor", "gpt-6-luna",
            [{"role": "user", "content": "Return JSON."}], {"type": "object"}, None, 50)

    def test_connection_failure_recovers(self):
        self.client.chat.completions.create.side_effect = [
            APIConnectionError(request=self.request), self.success]
        with self.assertLogs("common", level="WARNING"):
            result = self.call()
        self.assertEqual(result["json"], {"ok": True})
        common.time.sleep.assert_called_once_with(2.0)

    def test_outage_exhaustion_preserves_cause(self):
        error = APIConnectionError(request=self.request)
        error.__cause__ = httpx.ConnectError("network unreachable")
        self.client.chat.completions.create.side_effect = error
        with self.assertLogs("common", level="WARNING"):
            with self.assertRaisesRegex(RuntimeError, "3 attempts.*ConnectError: network unreachable"):
                self.call()
        self.assertEqual(self.client.chat.completions.create.call_count, 3)
        self.assertEqual([c.args[0] for c in common.time.sleep.call_args_list], [2.0, 4.0])

    def test_authentication_error_is_not_retried(self):
        response = httpx.Response(401, request=self.request)
        self.client.chat.completions.create.side_effect = AuthenticationError(
            "invalid key", response=response, body=None)
        with self.assertRaisesRegex(RuntimeError, "1 attempts"):
            self.call()
        common.time.sleep.assert_not_called()

    def test_rate_limit_respects_retry_after(self):
        response = httpx.Response(429, headers={"retry-after": "12"}, request=self.request)
        self.client.chat.completions.create.side_effect = [
            RateLimitError("rate limited", response=response, body=None), self.success]
        with self.assertLogs("common", level="WARNING"):
            self.call()
        common.time.sleep.assert_called_once_with(12.0)

    def test_retry_time_and_unknown_failed_usage_are_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.cfg["paths"] = {"work_dir": tmp}
            self.cfg["openai"]["usage_ledger"] = True
            self.client.chat.completions.create.side_effect = [
                APIConnectionError(request=self.request), self.success]
            with patch("common.time.perf_counter", side_effect=[0, 1, 3, 5, 6, 7]):
                with self.assertLogs("common", level="WARNING"):
                    result = self.call()
            self.assertEqual(result["wall_s"], 7)
            self.assertEqual(result["request_wall_s"], 1)
            self.assertEqual(result["retry_wall_s"], 6)
            self.assertEqual(result["attempts"], 2)
            rows = common.read_jsonl(common.work(self.cfg, "usage", "api_calls.jsonl"))
            self.assertEqual([r["status"] for r in rows], ["error", "ok"])
            self.assertIsNone(rows[0]["usage"])
            self.assertIsNone(rows[0]["cost_usd"])
            self.assertEqual(rows[1]["usage"]["prompt_tokens"], 10)
            self.assertEqual(rows[0]["call_id"], rows[1]["call_id"])


if __name__ == "__main__":
    unittest.main()

"""Offline checks for the adapted benchmark's split, controls, grades and cost study."""
import contextlib
import importlib
import io
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import networkx as nx
import numpy as np
import pandas as pd

import benchmark_protocol as protocol
import common

prepare = importlib.import_module("18_prepare_benchmark")
run = importlib.import_module("19_run_benchmark")
evaluate = importlib.import_module("20_evaluate_benchmark")
report = importlib.import_module("22_stats_benchmark")


class CharacterTokenizer:
    def encode(self, text, add_special_tokens=False):
        return list(text)

    def decode(self, tokens):
        return "".join(tokens)


class FakeRetriever:
    def __init__(self, cfg):
        self.by_id = {f"p{i}": {"text": "AMF sends messages to SMF. " * 20, "header": f"TS 38.104 p{i}"}
                      for i in range(2)}

    def search_bge(self, text, count):
        return [("p0", 1.0), ("p1", 0.9)]

    def rerank(self, text, pool):
        return [(pid, 1.0) for pid, _ in pool]

    def ptext(self, pid):
        return self.by_id[pid]["text"]

    def embed(self, texts, query=False):
        return np.array([[1.0, 0.0] for _ in texts])


def fake_llm(cfg, role, messages, **kwargs):
    if role == "generator":
        content = {"answer": "AMF sends messages to SMF.", "justification": "As stated.",
                   "citations": ["P1"] if "Evidence:" in messages[-1]["content"] else []}
    else:
        data = json.loads(messages[-1]["content"])
        content = {"facts": [{"fact_id": f["fact_id"], "covered": True, "material_error": False}
                             for f in data["required_facts"]],
                   "fully_correct": True, "abstained": False, "factual_claims": 1,
                   "supported_claims": int(bool(data["retrieved_evidence"])), "grounding_explanation": "Checked"}
    return {"content": json.dumps(content), "json": content, "wall_s": 0.1, "in_tokens": 10,
            "in_tokens_ollama": 10, "out_tokens": 5, "truncated_risk": False,
            "model": cfg["models"][role], "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            "cost_usd": None, "attempts": 1, "call_id": role, "finish_reason": "stop"}


class BenchmarkProtocolTests(unittest.TestCase):
    def test_graph_cache_reuses_embeddings_and_preserves_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = {"paths": {"work_dir": tmp}, "kg": {"cache_embeddings": True},
                   "models": {"generator_hf_tokenizer": "cache-test"},
                   "encoders": {"embedder": "fixture", "device": "cpu"}}
            common.work(cfg, "kg", "graph.pkl").write_bytes(b"fixture")
            graph = nx.MultiDiGraph()
            graph.add_edge("AMF", "SMF", s_name="AMF", o_name="SMF", relation="sends", verified=True,
                           passage_id="p0", triple_id="g1", spec="38.104", version="V19", clause="1")
            retriever = FakeRetriever(cfg)
            variant = {"hops": 1, "triples": 2}
            with patch.object(common, "_tokenizer", return_value=CharacterTokenizer()):
                baseline = run.runner.Builder(cfg, retriever, graph)
                expected = baseline.select({"AMF"}, np.array([1.0, 0.0]), variant, 1000)
                with patch.object(retriever, "embed", wraps=retriever.embed) as embed:
                    cached = run.BenchmarkBuilder(cfg, retriever, graph)
                    cached.prepare_embeddings()
                    for _ in range(2):
                        self.assertEqual(cached.select({"AMF"}, np.array([1.0, 0.0]), variant, 1000), expected)
                    self.assertGreater(cached.selection_reuse_seconds, 0)
                    self.assertEqual(embed.call_count, 1)
                    resumed = run.BenchmarkBuilder(cfg, retriever, graph)
                    resumed.prepare_embeddings()
                    self.assertFalse(resumed.cache_info["built_this_invocation"])
                    self.assertEqual(embed.call_count, 1)
                    self.assertEqual(resumed.select({"AMF"}, np.array([1.0, 0.0]), variant, 1000), expected)
                with common.work(cfg, "cache", "graph_embeddings.npy").open("ab") as handle:
                    handle.write(b"corrupt")
                with self.assertRaisesRegex(RuntimeError, "cache changed"):
                    run.BenchmarkBuilder(cfg, retriever, graph).prepare_embeddings()

    def test_grading_executor_is_parallel_and_bounded(self):
        gate = threading.Barrier(4)
        lock = threading.Lock()
        active = peak = 0

        def work(item):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            gate.wait(timeout=5)
            with lock:
                active -= 1
            return item * 2

        self.assertEqual(sorted(protocol.bounded_results(work, range(8), 4)),
                         [(i, i * 2) for i in range(8)])
        self.assertEqual(peak, 4)

    def test_prefetch_overlaps_only_one_following_question(self):
        second_ready = threading.Event()
        prepared = []

        def prepare(item):
            prepared.append(item)
            if item == 2:
                second_ready.set()
            return item * 10

        stream = run.prefetch_one(prepare, [1, 2, 3])
        try:
            self.assertEqual(next(stream), (1, 10))
            self.assertTrue(second_ready.wait(timeout=5))
            self.assertEqual(prepared, [1, 2])
            self.assertEqual(list(stream), [(2, 20), (3, 30)])
        finally:
            stream.close()

    def test_split_fraction_and_prior_exposure(self):
        questions = [{"item_id": f"q{i:02}", "specification_number": "38.104", "question_type": "fact"}
                     for i in range(20)]
        dev, test = prepare.split_questions(questions, 0.2, 42)
        self.assertEqual((len(dev), len(test)), (4, 16))
        exposed = set(test[:3])
        new_dev, new_test = prepare.split_questions(questions, 0.2, 42, exposed)
        self.assertEqual((len(new_dev), len(new_test)), (4, 16))
        self.assertTrue(exposed <= set(new_dev))
        self.assertFalse(set(new_dev) & set(new_test))

    def test_version_migration_preserves_split_and_rejects_test_exposure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            source.mkdir()
            benchmark = root / "benchmark.json"
            benchmark.write_text("{}")
            approved = [{"item_id": f"q{i}"} for i in range(4)]
            common.write_jsonl(source / "questions_all.jsonl", [{"question_id": f"q{i}"} for i in range(4)])
            for name in ("passages.jsonl", "corpus_manifest.json"):
                (source / name).write_text("{}")
            for name in ("benchmark", "index", "kg", "split"):
                (source / name).mkdir()
            common.write_json(source / "split" / "FROZEN.json", {
                "benchmark_sha256": common.sha256_file(benchmark), "known_exposed_ids": ["q0"],
                "dev_ids": ["q0"], "test_ids": ["q1", "q2", "q3"],
            })
            cfg = {"paths": {"work_dir": str(root / "target"), "benchmark_json": str(benchmark)},
                   "benchmark": {"protocol": protocol.VERSION}}
            prepare.reuse_prepared(cfg, source, {}, approved, preserve_split=True)
            new = common.read_json(root / "target" / "split" / "FROZEN.json")
            self.assertEqual(new["dev_ids"], ["q0"])
            self.assertEqual(new["test_ids"], ["q1", "q2", "q3"])
            self.assertTrue((root / "target" / "kg").is_symlink())
            cfg["paths"]["work_dir"] = str(root / "unsafe-target")
            (source / "runs" / "test").mkdir(parents=True)
            common.write_jsonl(source / "runs" / "test" / "log.jsonl", [{"question_id": "q1"}])
            with self.assertRaisesRegex(SystemExit, "known test exposure"):
                prepare.reuse_prepared(cfg, source, {}, approved, preserve_split=True)
            self.assertFalse((root / "unsafe-target").exists())

    def test_cached_and_reasoning_cost_not_double_counted(self):
        cfg = {"pricing": {"source": "test fixture", "effective_date": "test",
                          "models": {"model": {"input": 2, "cached_input": 1, "output": 5}}}}
        usage = {"prompt_tokens": 100, "completion_tokens": 20,
                 "prompt_tokens_details": {"cached_tokens": 40},
                 "completion_tokens_details": {"reasoning_tokens": 15}}
        self.assertAlmostEqual(common.usage_cost(cfg, "model", usage), 0.00026)
        self.assertIsNone(common.usage_cost({}, "model", usage))
        self.assertIsNone(common.usage_cost(cfg, "model", None))

    def test_invalid_grades_are_not_zero_scores(self):
        q = {"required_facts": [{"fact_id": "f1"}, {"fact_id": "f2"}]}
        grade = {"facts": [{"fact_id": "f1", "covered": True, "material_error": False}],
                 "fully_correct": True, "abstained": False, "factual_claims": 1,
                 "supported_claims": 1, "grounding_explanation": ""}
        with self.assertRaisesRegex(ValueError, "every required fact"):
            evaluate.validate_grade(q, grade)
        grade["facts"].append({"fact_id": "f2", "covered": False, "material_error": False})
        with self.assertRaisesRegex(ValueError, "contradicts"):
            evaluate.validate_grade(q, grade)
        grade["fully_correct"] = False
        grade["facts"][0]["covered"] = "false"
        with self.assertRaisesRegex(ValueError, "booleans"):
            evaluate.validate_grade(q, grade)

    def test_nonpositive_incremental_resources_have_no_ratio(self):
        for delta in (None, 0, -1, float("nan")):
            self.assertIsNone(report.incremental_efficiency(5, delta, 1000))
        self.assertEqual(report.incremental_efficiency(5, 100, 1000), 50)

    def test_truncated_answer_is_error_with_usage_preserved(self):
        cfg = {"models": {"generator": "openai:test"}, "ollama": {"gen_max_tokens": 512}}
        reply = fake_llm(cfg, "generator", [{"content": ""}])
        reply.update(content='{"answer": "partial"', finish_reason="length")
        with patch.object(run, "llm", return_value=reply):
            result = run.generate(cfg, {"question": "Q"}, None, 42)
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["usage"]["prompt_tokens"], 10)

    def test_budget_and_passage_order_are_enforced(self):
        cfg = {"run": {"budget_tolerance": 0.05}}
        c = {"config": "C", "mode": "matched"}
        for tokens, pids in ((101, ["p0"]), (90, ["p0"]), (100, ["p1", "p0"])):
            with self.assertRaises(RuntimeError):
                run.validate_context(cfg, c, {"evidence_tokens": tokens, "passage_ids": pids}, ["p0", "p1"], 100)
        run.validate_context(cfg, c, {"evidence_tokens": 97, "passage_ids": ["p0"]}, ["p0", "p1"], 100)

    def test_joint_packing_fills_long_unsplittable_passage(self):
        cfg = {"models": {"generator_hf_tokenizer": "joint-test"}, "run": {"budget_tolerance": 0.05}}
        retriever = FakeRetriever(cfg)
        retriever.by_id["p0"]["text"] = "x" * 1000
        with patch.object(common, "_tokenizer", return_value=CharacterTokenizer()):
            builder = run.BenchmarkBuilder(cfg, retriever, None)
            items = builder.joint_fill([("p::p0", 1.0)], [], 10, 100)
            rendered = builder.render(items)
        self.assertEqual(rendered["evidence_tokens"], 100)
        self.assertEqual(rendered["passage_ids"], ["p0"])

    def test_graph_selection_rejects_nonfinite_embeddings(self):
        retriever = FakeRetriever({})
        graph = nx.MultiDiGraph()
        graph.add_edge("AMF", "SMF", s_name="AMF", o_name="SMF", relation="sends", verified=True,
                       passage_id="p0", triple_id="g1", spec="38.104", version="V19", clause="1")
        builder = run.BenchmarkBuilder({}, retriever, graph)
        with patch.object(retriever, "embed", return_value=np.array([[np.nan, 0.0]])):
            with self.assertRaisesRegex(RuntimeError, "Non-finite embeddings"):
                builder.select({"AMF"}, np.array([1.0, 0.0]), {"hops": 1, "triples": 1}, 100)

    def test_offline_end_to_end_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            root = Path(tmp)
            cfg = {
                "paths": {"work_dir": str(root), "benchmark_json": str(root / "input.json")},
                "seed": 42, "models": {"generator": "openai:gen", "verifier": "openai:verify",
                "evaluator": "openai:eval", "kg_extractor": "openai:kg", "generator_hf_tokenizer": "test"},
                "ollama": {"gen_max_tokens": 512},
                "encoders": {"embedder": "fixture", "device": "cpu"},
                "retrieval": {"candidates": 2, "rerank_keep": 2, "rerank_threshold": None},
                "kg": {"cache_embeddings": True, "default_variant": {"triples": 1, "hops": 1, "share": 0.2},
                       "grid": {"triples": [1, 2], "hops": [1], "share": [0.2]}},
                "run": {"repeats": 1, "generator_workers": 2, "evaluator_workers": 2,
                        "prefetch_questions": True, "budget_tolerance": 0.05},
            }
            (root / "input.json").write_text("{}")
            questions = [{"question_id": qid, "question": "What does AMF send?", "category": "fact",
                          "specification_number": "38.104", "reference_passage_ids": ["p0"],
                          "reference_answer": "AMF sends messages to SMF.",
                          "required_facts": [{"fact_id": "f1", "text": "AMF sends messages"}],
                          "rubric": {"acceptable_equivalents": [], "material_errors": []}}
                         for qid in ("d1", "d2", "t1", "t2")]
            common.write_jsonl(root / "questions_all.jsonl", questions)
            (root / "split").mkdir()
            for name, ids in (("dev", ["d1", "d2"]), ("test", ["t1", "t2"])):
                (root / "split" / f"{name}_ids.txt").write_text("\n".join(ids) + "\n")
            common.write_json(root / "split" / "FROZEN.json", {
                "protocol": protocol.VERSION, "benchmark_sha256": common.sha256_file(root / "input.json"),
                "dev_ids": ["d1", "d2"], "test_ids": ["t1", "t2"],
                "known_exposed_ids": ["d1"], "asset_sha256": {}, "limitations": ["test fixture"],
            })
            common.write_json(common.work(cfg, "runs", "dev", "rerank_threshold.json"), {"threshold": 0.0})
            common.work(cfg, "kg", "graph.pkl").write_bytes(b"fixture")
            graph = nx.MultiDiGraph()
            graph.add_edge("AMF", "SMF", s_name="AMF", o_name="SMF", relation="sends", verified=True,
                           passage_id="p0", triple_id="g1", spec="38.104", version="V19", clause="1")
            for module in (run, evaluate, report):
                stack.enter_context(patch.object(module, "load_config", return_value=cfg))
            stack.enter_context(patch.object(run, "Retriever", FakeRetriever))
            stack.enter_context(patch.object(run, "load_graph", return_value=graph))
            stack.enter_context(patch.object(common, "_tokenizer", return_value=CharacterTokenizer()))
            gen = stack.enter_context(patch.object(run, "llm", side_effect=fake_llm))
            judge = stack.enter_context(patch.object(evaluate, "llm", side_effect=fake_llm))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(contextlib.redirect_stderr(io.StringIO()))

            def invoke(module, *args):
                with patch("sys.argv", ["test", *args]):
                    module.main()

            invoke(run, "--plan", "pilot", "--limit", "1")
            first_grade = True
            failure_lock = threading.Lock()

            def invalid_grade_once(*args, **kwargs):
                nonlocal first_grade
                result = fake_llm(*args, **kwargs)
                with failure_lock:
                    if first_grade:
                        first_grade = False
                        result["content"] = '{"facts": []}'
                return result

            judge.side_effect = invalid_grade_once
            with self.assertRaisesRegex(RuntimeError, "invalid/failed grades"):
                invoke(evaluate, "--split", "dev", "--plan", "pilot")
            self.assertFalse((root / "runs" / "dev" / "summary_pilot.csv").exists())
            failed_grades = common.read_jsonl(root / "runs" / "dev" / "freeform_fact_scores.jsonl")
            self.assertTrue(any(r["status"] == "error" and "fact_coverage" not in r for r in failed_grades))
            before_retry = judge.call_count
            invoke(evaluate, "--split", "dev", "--plan", "pilot")
            self.assertEqual(judge.call_count, before_retry + 1)
            judge.side_effect = fake_llm
            invoke(run, "--plan", "dev-grid")
            invoke(evaluate, "--split", "dev", "--plan", "dev-grid")
            invoke(report, "--split", "dev", "--dev-select")
            first_answer = True

            def invalid_answer_once(*args, **kwargs):
                nonlocal first_answer
                result = fake_llm(*args, **kwargs)
                with failure_lock:
                    if first_answer:
                        first_answer = False
                        result["content"] = '{"answer":'
                return result

            gen.side_effect = invalid_answer_once
            with self.assertRaisesRegex(RuntimeError, "Generation failed"):
                invoke(run, "--plan", "test-main")
            partial = common.read_jsonl(root / "runs" / "test" / "log.jsonl")
            self.assertEqual(len({r["question_id"] for r in partial}), 1)
            self.assertEqual(sum(r["status"] == "error" for r in partial), 1)
            gen.side_effect = fake_llm
            invoke(run, "--plan", "test-main")
            invoke(evaluate, "--split", "test")
            invoke(report, "--split", "test")
            counts = gen.call_count, judge.call_count
            invoke(run, "--plan", "test-main")
            invoke(evaluate, "--split", "test")
            self.assertEqual(counts, (gen.call_count, judge.call_count))
            rows, manifest = protocol.complete_rows(cfg, "test", "test-main")
            self.assertEqual(len(rows), len(manifest["conditions"]) * 2)
            self.assertIn("D", {r["config"] for r in rows})
            self.assertIn("overhead", {r["mode"] for r in rows})
            self.assertTrue(all(r["t_kg"] > 0 for r in rows if r["config"] == "C"))
            summary = pd.read_csv(root / "runs" / "test" / "stats_summary.csv")
            self.assertTrue(summary["generation_cost_usd"].isna().all())
            metrics = pd.read_csv(root / "runs" / "test" / "metrics_test-main.csv")
            with self.assertRaisesRegex(RuntimeError, "incomplete"):
                report.validate_metrics(metrics.iloc[:-1], manifest, rows[0]["protocol_id"])
            (root / "runs" / "test" / "log.jsonl").write_text("")
            with self.assertRaisesRegex(RuntimeError, "incomplete"):
                protocol.complete_rows(cfg, "test", "test-main")
            cfg["run"]["generator_workers"] = 3
            with self.assertRaisesRegex(RuntimeError, "Protocol changed"):
                protocol.verify_protocol(cfg)


if __name__ == "__main__":
    unittest.main()

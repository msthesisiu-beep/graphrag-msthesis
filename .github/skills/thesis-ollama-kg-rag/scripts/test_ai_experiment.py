import copy
import importlib
import json
import tempfile
import unittest
from unittest.mock import patch

from common import work, write_json, write_jsonl

experiment = importlib.import_module("17_run_ai_experiment")


class AIExperimentTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.cfg = {"seed": 42, "paths": {"work_dir": self.temporary.name},
                    "corpus": {"release": 17, "specs": ["23.501"]}}

    def question(self, qid, dataset="teleqna"):
        return {"question_id": qid, "dataset": dataset, "question": f"Which message for {qid}?",
                "options": ["Request", "Accept", "Reject", "Release"], "answer": 1,
                "citations": [{"spec": "23.501", "passage_id": "p1"}]}

    def test_duplicates_across_sources_and_option_orders_stay_in_one_partition(self):
        first = self.question("q1")
        first["question"] = "Which message? [3GPP Release 17]"
        second = self.question("s1", "synthetic")
        second.update(question="Which message?", options=["Reject", "Request", "Accept", "Release"], answer=2)
        questions, dropped = experiment.deduplicate([second, first])
        self.assertEqual([q["question_id"] for q in questions], ["q1"])
        self.assertEqual(dropped, [{"question_id": "s1", "duplicate_of": "q1"}])
        second["answer"] = 1
        with self.assertRaisesRegex(ValueError, "Conflicting duplicate"):
            experiment.deduplicate([first, second])

    def test_split_is_order_independent_disjoint_and_covers_all_candidates(self):
        questions = [self.question(f"q{i}", "teleqna" if i < 10 else "synthetic") for i in range(20)]
        dev, test = experiment.split_questions(questions, 0.2, 42)
        self.assertEqual((dev, test), experiment.split_questions(list(reversed(questions)), 0.2, 42))
        self.assertEqual(len(dev), 4)
        self.assertFalse(set(dev) & set(test))
        self.assertEqual(set(dev) | set(test), {q["question_id"] for q in questions})
        with self.assertRaises(ValueError):
            experiment.split_questions(questions, 1, 42)

    def test_incomplete_condition_or_repeat_cannot_be_reported_as_complete(self):
        self.cfg.update(kg={"default_variant": {"triples": 10, "hops": 1, "share": 0.2}}, run={"repeats": 2})
        plan = {"0": True, "A": True, "D": True, "controls": True, "modes": ["matched", "overhead"]}
        write_json(work(self.cfg, "runs", "test", "plan_test-main.json"),
                   {"plan": plan, "variants": ["t10-h1-g20"]})
        work(self.cfg, "split", "test_ids.txt").write_text("q1\n")
        keys = experiment.runner.condition_keys(plan, ["t10-h1-g20"], "t10-h1-g20")
        rows = [{"question_id": "q1", "cond": key, "run": repeat, "status": "ok"}
                for key in keys for repeat in range(2)]
        write_jsonl(work(self.cfg, "runs", "test", "log.jsonl"), rows[:-1])
        with self.assertRaisesRegex(RuntimeError, "1/22"):
            experiment.require_complete_runs(self.cfg, "test", "test-main")
        write_jsonl(work(self.cfg, "runs", "test", "log.jsonl"), rows)
        experiment.require_complete_runs(self.cfg, "test", "test-main")

    def test_experimentally_exposed_questions_are_never_in_test(self):
        questions = [self.question(f"q{i}") for i in range(10)]
        exposed = {"q0", "q1", "q2", "q3"}
        dev, test = experiment.split_questions(questions, 0.2, 42, exposed)
        self.assertTrue(exposed <= set(dev))
        self.assertFalse(exposed & set(test))
        self.assertEqual(set(dev) | set(test), {q["question_id"] for q in questions})

    def test_partial_review_export_retains_pending_candidates_and_human_fields(self):
        import csv

        questions = [self.question("q1"), self.question("q2")]
        prepared = {q["question_id"]: q | {"review_row": {
            "question_id": q["question_id"], "manual_supported": "",
            "manual_confidence": "", "reviewer_notes": "",
        }} for q in questions}
        latest = {("q1", model): {
            "model": model, "status": "ok",
            "judgment": {"answerability": "yes", "selected_answer": 1,
                         "passage_support": "direct", "quality": "high"},
        } for model in experiment.review.JUDGE_MODELS}
        experiment.export_ensemble(self.cfg, questions, prepared, latest)
        report = json.loads(work(self.cfg, "ensemble", "report.json").read_text())
        self.assertEqual(report["complete"], 1)
        self.assertEqual(report["incomplete"], 1)
        self.assertFalse(report["agreement_gate_passed"])
        with work(self.cfg, "ensemble", "questions_review.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[1]["ensemble_recommendation"], "incomplete")
        self.assertTrue(all(row["manual_supported"] == "" for row in rows))

    def test_missing_ragas_scores_prevent_a_completed_report(self):
        import pandas as pd

        pd.DataFrame([{"question_id": "q1", "cond": "C:test:matched", "config": "C", "run": 0,
                       "answer_relevancy": 0.8, "faithfulness_full": float("nan"),
                       "context_precision": 0.7, "context_recall": 0.9}]).to_csv(
                           work(self.cfg, "runs", "test", "per_question_metrics.csv"), index=False)
        pd.DataFrame([{"question_id": "q1", "dataset": "teleqna", "ensemble_recommendation": "incomplete"}]).to_csv(
            work(self.cfg, "ensemble", "questions_review.csv"), index=False)
        with self.assertRaisesRegex(RuntimeError, "RAGAS evaluation incomplete"):
            experiment.final_report(self.cfg, [self.question("q1")])

    def test_exploratory_statistics_average_repeats_without_pseudoreplication(self):
        import pandas as pd

        self.cfg.update(kg={"default_variant": {"triples": 10, "hops": 1, "share": 0.2}}, run={"repeats": 3})
        graph = "C:t10-h1-g20:matched"
        baselines = ["A:-:matched", "B:-:-", "D:t10-h1-g20:matched",
                     "RAND:t10-h1-g20:matched", "UNF:t10-h1-g20:matched"]
        rows = [{"question_id": qid, "cond": cond, "run": repeat,
                 "correct": 1 if cond == graph or repeat == 0 else 0}
                for qid in ("q1", "q2") for cond in [graph] + baselines for repeat in range(3)]
        pd.DataFrame(rows).to_csv(work(self.cfg, "runs", "test", "per_question_metrics.csv"), index=False)
        experiment.exploratory_statistics(self.cfg)
        report = json.loads(work(self.cfg, "runs", "test", "statistical_tests.json").read_text())
        comparison = next(test for test in report["tests"] if test["second"] == "B:-:-")
        self.assertTrue(report["exploratory"])
        self.assertEqual(comparison["n"], 2)
        self.assertAlmostEqual(comparison["delta_percentage_points"], 100 * 2 / 3)
        self.assertIn("p_holm", comparison)

    def test_candidate_with_unvalidated_or_fabricated_evidence_is_rejected(self):
        question = self.question("q1") | {"release_tag": 17}
        passage = {"id": "p1", "spec": "23.501", "release": 17, "text": "The UE shall send a Request message."}
        write_jsonl(work(self.cfg, "passages.jsonl"), [passage])
        for invalid in (
            {"source_validated": False, "quote": passage["text"]},
            {"source_validated": True, "quote": "Invented unsupported source quotation."},
        ):
            q = question | {"citations": [question["citations"][0] | invalid]}
            write_jsonl(work(self.cfg, "benchmark", "validated_answers.jsonl"), [q])
            write_jsonl(work(self.cfg, "synthetic", "questions.jsonl"), [self.question("s1", "synthetic") | {"release_tag": 17}])
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "Invalid source evidence"):
                experiment.candidate_inputs(self.cfg)

    def test_prepare_preserves_inputs_and_rejects_tampered_split_on_resume(self):
        cfg = self.cfg | {
            "benchmark": {"target_questions": 2, "dev_fraction": 0.5},
            "models": dict(generator="gen:1", verifier="verify:1", evaluator="eval:1",
                           kg_extractor="kg:1", ragas_embeddings="embed:1"),
            "run": {"repeats": 1}, "ollama": {"host": "http://localhost:11434"},
        }
        inputs = ["passages.jsonl", "index/bge.faiss", "index/e5.faiss", "index/bm25.pkl",
                  "index/index_stats.json", "benchmark/validated_answers.jsonl", "synthetic/questions.jsonl",
                  "synthetic/questions_review_enriched.csv"]
        for name in inputs:
            work(cfg, name).write_text("unchanged")
        questions = [self.question("q1"), self.question("q2")]
        model_names = list(cfg["models"].values()) + experiment.review.JUDGE_MODELS
        payload = json.dumps({"models": [{"name": name, "digest": name} for name in model_names]}).encode()
        from io import BytesIO
        with patch.object(experiment, "candidate_inputs", return_value=(questions, {}, [])), \
                patch.object(experiment, "urlopen", side_effect=lambda *a, **k: BytesIO(payload)):
            prepared, _, _ = experiment.prepare(copy.deepcopy(cfg))
            self.assertFalse(work(prepared, "split", "FROZEN.json").exists())
            self.assertFalse(work(prepared, "benchmark", "manual_review_scores.json").exists())
            split = work(prepared, "split", "test_ids.txt")
            split.write_text("changed\n")
            with self.assertRaisesRegex(RuntimeError, "changed"):
                experiment.prepare(copy.deepcopy(cfg))
            self.assertEqual(split.read_text(), "changed\n")
        self.assertTrue(all(work(cfg, name).read_text() == "unchanged" for name in inputs))


if __name__ == "__main__":
    unittest.main()

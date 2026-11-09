import importlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from common import write_jsonl, work

review = importlib.import_module("16_ensemble_review_synthetic")


class SyntheticEnsembleReviewTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.cfg = {"seed": 42, "ollama": {"num_ctx": 8192, "keep_alive": "5m"},
                    "paths": {"work_dir": self.temporary.name}}
        self.candidate = {
            "question_id": "synthetic q1",
            "question": "Which message is sent?",
            "options": ["Request", "Accept", "Reject", "Release"],
            "answer": 1,
            "passage_id": "passage-1",
            "citations": [{"passage_id": "passage-1", "source_validated": True,
                           "spec": "23.501", "version": "V17", "clause": "5.1"}],
        }
        write_jsonl(work(self.cfg, "synthetic", "questions.jsonl"), [self.candidate])
        write_jsonl(work(self.cfg, "passages.jsonl"), [
            {"id": "passage-1", "header": "TS 23.501 clause 5.1",
             "text": "The UE shall send a Registration Request."},
        ])
        self.review_path = work(self.cfg, "synthetic", "questions_review_enriched.csv")
        self.review_path.write_text(
            "question_id,question,option_1,option_2,option_3,option_4,answer,manual_supported,manual_confidence,reviewer_notes\n"
            "synthetic q1,Which message is sent?,Request,Accept,Reject,Release,1,,,\n"
        )

    def test_load_review_questions_uses_validated_source_passage(self):
        questions, fields = review.load_review_questions(self.cfg)

        self.assertEqual(len(questions), 1)
        self.assertEqual(questions[0]["source"], "23.501 V17 clause 5.1")
        self.assertIn("Registration Request", questions[0]["passage"])
        self.assertIn("manual_supported", fields)

    def test_review_copy_preserves_human_fields_and_marks_triage_only(self):
        judgments = [
            {"model": model, "status": "ok", "judgment": {
                "answerability": "yes", "passage_support": "direct", "quality": "high",
                "selected_answer": 1, "confidence": 0.9, "reasoning": "Directly stated.",
            }}
            for model in review.JUDGE_MODELS
        ]
        result = review.make_review_row({
            "question_id": "synthetic q1", "manual_supported": "",
            "manual_confidence": "", "reviewer_notes": "",
        }, 1, judgments)

        self.assertEqual(result["ensemble_recommendation"], "no_issue_detected_human_review_still_required")
        self.assertEqual(result["ensemble_answer_key_match"], "yes")
        self.assertEqual(result["manual_supported"], "")
        self.assertEqual(result["manual_confidence"], "")
        self.assertEqual(result["reviewer_notes"], "")

    def test_disagreement_is_flagged_for_human_review(self):
        judgments = [
            {"model": review.JUDGE_MODELS[0], "status": "ok", "judgment": {
                "answerability": "yes", "passage_support": "direct", "quality": "high",
                "selected_answer": 1, "confidence": 0.9, "reasoning": "Supported.",
            }},
            {"model": review.JUDGE_MODELS[1], "status": "ok", "judgment": {
                "answerability": "no", "passage_support": "missing", "quality": "low",
                "selected_answer": 0, "confidence": 0.8, "reasoning": "Not supported.",
            }},
            {"model": review.JUDGE_MODELS[2], "status": "ok", "judgment": {
                "answerability": "yes", "passage_support": "direct", "quality": "high",
                "selected_answer": 1, "confidence": 0.8, "reasoning": "Supported.",
            }},
        ]

        result = review.make_review_row({"question_id": "synthetic q1"}, 1, judgments)

        self.assertEqual(result["ensemble_recommendation"], "flag_for_human_review")
        self.assertEqual(result["ensemble_answer_key_match"], "yes")

    def test_judge_rejects_mismatched_option_and_fabricated_evidence(self):
        question = {"options": ["Request", "Accept", "Reject", "Release"],
                    "passage": "The UE shall send a Registration Request."}
        valid = {"answerability": "yes", "passage_support": "direct", "quality": "high",
                 "selected_answer": 1, "selected_answer_text": "Request",
                 "supported_options": [1],
                 "quote": question["passage"], "confidence": 0.9, "reasoning": "Directly stated."}
        review.validate_judgment(valid, question)
        for update, message in [
            ({"selected_answer": 2, "supported_options": [2]}, "option number"),
            ({"quote": "The UE shall accept."}, "not in"),
            ({"quote": ""}, "requires"),
            ({"passage_support": "implicit"}, "requires"),
        ]:
            with self.subTest(update=update), self.assertRaisesRegex(ValueError, message):
                review.validate_judgment(valid | update, question)

    def test_multiple_supported_options_cannot_be_approved_as_unambiguous(self):
        question = {"options": ["Registration Request", "Service Request", "Reject", "Release"],
                    "passage": "The UE may send a Registration Request or a Service Request message."}
        ambiguous = {
            "answerability": "partial", "passage_support": "direct", "quality": "low",
            "selected_answer": 0, "selected_answer_text": "", "supported_options": [1, 2],
            "quote": question["passage"], "confidence": 0.9, "reasoning": "Both messages are permitted.",
        }
        review.validate_judgment(ambiguous, question)
        for update in [
            {"answerability": "yes", "selected_answer": 1, "selected_answer_text": question["options"][0]},
            {"quality": "high"},
            {"supported_options": [1, 1]},
            {"supported_options": [True]},
            {"quote": "", "passage_support": "missing"},
        ]:
            with self.subTest(update=update), self.assertRaises(ValueError):
                review.validate_judgment(ambiguous | update, question)

    def test_five_option_question_can_select_option_five_without_mutating_schema(self):
        question = {
            "question_id": "five", "input_sha256": "hash", "source": "Control",
            "question": "Which message?", "options": ["Accept", "Reject", "Release", "Other", "Request"],
            "passage": "The UE shall send a Request message.",
        }
        vote = {"answerability": "yes", "passage_support": "direct", "quality": "high",
                "selected_answer": 5, "selected_answer_text": "Request", "supported_options": [5],
                "quote": question["passage"], "confidence": 0.9, "reasoning": "Directly stated."}
        client = Mock()
        client.chat.return_value = SimpleNamespace(message=SimpleNamespace(content=json.dumps(vote)))
        result = review.score_judge(self.cfg, client, question, review.JUDGE_MODELS[0])
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["judgment"]["selected_answer"], 5)
        call = client.chat.call_args.kwargs
        self.assertIn("ALL 5 options", call["messages"][0]["content"])
        self.assertEqual(call["format"]["properties"]["selected_answer"]["maximum"], 5)
        self.assertEqual(review.JUDGE_SCHEMA["properties"]["selected_answer"]["maximum"], 4)
        with self.assertRaisesRegex(ValueError, "Invalid selected_answer"):
            review.validate_judgment(vote | {"selected_answer": 6}, question)

    def test_truncation_is_an_error_not_a_successful_vote(self):
        client = Mock()
        client.chat.return_value = SimpleNamespace(done_reason="length", message=SimpleNamespace(content="{}"))
        question = {"question_id": "q1", "input_sha256": "hash", "source": "TS 23.501",
                    "question": "Which message?", "options": ["Request", "Accept", "Reject", "Release"],
                    "passage": "The UE shall send a Registration Request."}
        result = review.score_judge(self.cfg, client, question, review.JUDGE_MODELS[0])
        self.assertEqual(result["status"], "error")
        self.assertIn("truncated", result["error"])
        self.assertNotIn("judgment", result)

    def test_invalid_evidence_gets_one_auditable_correction_without_answer_key(self):
        question = {"question_id": "q1", "input_sha256": "hash", "source": "TS 23.501",
                    "question": "Which message?", "options": ["Request", "Accept", "Reject", "Release"],
                    "passage": "The UE shall send a Registration Request.", "answer": 1}
        valid = {"answerability": "yes", "passage_support": "direct", "quality": "high",
                 "selected_answer": 1, "selected_answer_text": "Request",
                 "supported_options": [1],
                 "quote": question["passage"], "confidence": 0.9, "reasoning": "Directly stated."}
        client = Mock()
        client.chat.side_effect = [
            SimpleNamespace(message=SimpleNamespace(content=json.dumps(valid | {"quote": "Invented evidence sentence."}))),
            SimpleNamespace(message=SimpleNamespace(content=json.dumps(valid))),
        ]
        result = review.score_judge(self.cfg, client, question, review.JUDGE_MODELS[0])
        self.assertEqual(result["status"], "ok")
        self.assertEqual(len(result["attempts"]), 2)
        self.assertIn("validation_error", result["attempts"][0])
        self.assertEqual(client.chat.call_count, 2)
        correction = client.chat.call_args.kwargs["messages"][-1]["content"]
        self.assertIn("Validation failed", correction)
        self.assertNotIn("answer key: 1", correction)

    def test_kappa_reports_degenerate_agreement_as_undefined(self):
        unanimous = [[{"model": model, "status": "ok", "judgment": {"answerability": "yes"}}
                      for model in review.JUDGE_MODELS]]
        self.assertIsNone(review.fleiss_kappa(unanimous))
        unanimous.append([{"model": model, "status": "ok", "judgment": {"answerability": "no"}}
                          for model in review.JUDGE_MODELS])
        self.assertEqual(review.fleiss_kappa(unanimous), 1.0)


if __name__ == "__main__":
    unittest.main()

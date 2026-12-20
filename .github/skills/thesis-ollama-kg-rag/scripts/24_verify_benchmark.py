"""Verify the saved final benchmark without model loading or API requests."""
from __future__ import annotations

import importlib
import json

import pandas as pd

from benchmark_protocol import complete_rows, verify_protocol
from common import load_config, read_json, read_jsonl, work

evaluate = importlib.import_module("20_evaluate_benchmark")
stats = importlib.import_module("22_stats_benchmark")


def main() -> None:
    cfg = load_config()
    protocol_path = work(cfg, "runs", "protocol.json")
    if not protocol_path.is_file():
        raise RuntimeError("No frozen protocol exists; verification cannot prepare a new experiment")
    protocol_id = verify_protocol(cfg)
    frozen = read_json(work(cfg, "split", "FROZEN.json"))
    source = read_json(cfg["paths"]["benchmark_json"])
    approved = [item["item_id"] for item in source["items"]
                if item.get("verdict") == "Approved" and item.get("release") == "Release 19"]
    ids = frozen["dev_ids"] + frozen["test_ids"]
    questions = read_jsonl(work(cfg, "questions_all.jsonl"))
    question_ids = [q["question_id"] for q in questions]
    if (len(approved) != len(set(approved)) or len(ids) != len(set(ids))
            or len(question_ids) != len(set(question_ids))
            or set(approved) != set(ids) or set(question_ids) != set(ids)):
        raise RuntimeError("Approved source items, prepared questions, and frozen split do not match")
    plans = {}
    for split, plan in (("dev", "pilot"), ("dev", "dev-grid"), ("test", "test-main")):
        answers, manifest = complete_rows(cfg, split, plan)
        metrics = pd.read_csv(work(cfg, "runs", split, f"metrics_{plan}.csv"))
        stats.validate_metrics(metrics, manifest, protocol_id)
        hashes = {(r["question_id"], r["cond"], r["run"]): evaluate.answer_hash(r) for r in answers}
        grades = {(r["question_id"], r["cond"], r["run"], r["answer_sha256"])
                  for r in read_jsonl(work(cfg, "runs", split, "freeform_fact_scores.jsonl"))
                  if r["status"] == "ok" and r["protocol_id"] == protocol_id}
        for row in metrics.itertuples():
            key = (row.question_id, row.cond, row.run)
            if row.answer_sha256 != hashes[key] or (*key, hashes[key]) not in grades:
                raise RuntimeError(f"Missing or stale grade/metric for {plan}: {key}")
        evaluation = read_json(work(cfg, "runs", split, f"evaluation_{plan}.json"))
        if evaluation["protocol_id"] != protocol_id or evaluation["status"] != "complete":
            raise RuntimeError(f"Incomplete evaluation report: {plan}")
        plans[plan] = {"questions": len(manifest["question_ids"]), "answers_and_grades": len(answers)}
    status = read_json(work(cfg, "runs", "test", "report_status.json"))
    if status["protocol_id"] != protocol_id or status["status"] != "complete adapted-benchmark report":
        raise RuntimeError("Final statistical report is incomplete or uses a different protocol")
    for name in ("summary_test-main.csv", "stats_summary.csv", "stats_contrasts.csv"):
        if pd.read_csv(work(cfg, "runs", "test", name)).empty:
            raise RuntimeError(f"Empty final report: {name}")
    print(json.dumps({
        "status": "verified", "protocol_id": protocol_id,
        "approved_questions": len(approved), "dev": len(frozen["dev_ids"]),
        "test": len(frozen["test_ids"]), "plans": plans,
        "cost_note": "Use --report for separate cache-aware estimates; unknown usage is not zero.",
    }, indent=2))


if __name__ == "__main__":
    main()

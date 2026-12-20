"""Price saved API usage, including cache writes, without modifying the frozen experiment."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import importlib
import json
import math
from collections import defaultdict
from pathlib import Path

import yaml

from common import load_config, read_json, work, write_json

answer_hash = importlib.import_module("20_evaluate_benchmark").answer_hash


def estimate_cost(pricing: dict, model: str, usage: dict | None) -> float | None:
    if usage is None:
        return None
    rates = pricing["models"].get(model)
    if rates is None:
        raise ValueError(f"No verified rates for {model}")
    for key in ("input", "cached_input", "cache_write", "output"):
        if not isinstance(rates.get(key), (int, float)) or not math.isfinite(rates[key]) or rates[key] < 0:
            raise ValueError(f"Invalid {key} rate for {model}")
    details = usage.get("prompt_tokens_details") or {}
    prompt, output = usage["prompt_tokens"], usage["completion_tokens"]
    cached = details.get("cached_tokens") or 0
    written = details.get("cache_write_tokens") or 0
    if any(type(n) is not int or n < 0 for n in (prompt, output, cached, written)) or cached + written > prompt:
        raise ValueError("Invalid input/cache-write/cache-read token partition")
    if prompt > pricing["maximum_input_tokens"]:
        raise ValueError("Request exceeds the verified short-context pricing threshold")
    if details.get("audio_tokens", 0):
        raise ValueError("This report supports text-only requests")
    uncached = prompt - cached - written
    return (uncached * rates["input"] + cached * rates["cached_input"]
            + written * rates["cache_write"] + output * rates["output"]) / 1_000_000


def snapshot_rows(path: Path, incomplete: list[str]) -> list[dict]:
    if not path.exists():
        return []
    data = path.read_bytes()
    lines = data.splitlines(keepends=True)
    if lines and not lines[-1].endswith(b"\n"):
        incomplete.append(str(path))
        lines = lines[:-1]
    return [json.loads(line) for line in lines if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pricing", type=Path, default=Path("pricing_benchmark_openai.yaml"))
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--plan", choices=["pilot", "dev-grid", "test-main"], default="pilot")
    args = ap.parse_args()
    if (args.plan == "test-main") != (args.split == "test"):
        ap.error("Plan does not match split")
    cfg = load_config()
    pricing = yaml.safe_load(args.pricing.read_text())
    incomplete = []
    ledger = snapshot_rows(work(cfg, "usage", "api_calls.jsonl"), incomplete)
    roles = defaultdict(lambda: {"attempts": 0, "priced_attempts": 0, "known_cost_usd": 0.0})
    for row in ledger:
        cost = estimate_cost(pricing, row["model"], row.get("usage"))
        role = roles[row["role"]]
        role["attempts"] += 1
        if cost is not None:
            role["priced_attempts"] += 1
            role["known_cost_usd"] += cost
    plan = read_json(work(cfg, "runs", args.split, f"plan_{args.plan}.json"))
    expected = {(qid, cond, run) for qid in plan["question_ids"]
                for cond in plan["conditions"] for run in range(plan["repeats"])}
    answers = {}
    for row in snapshot_rows(work(cfg, "runs", args.split, "log.jsonl"), incomplete):
        key = (row["question_id"], row["cond"], row["run"])
        if row["status"] == "ok" and key in expected:
            if row["protocol_id"] != plan["protocol_id"]:
                raise RuntimeError("Mixed protocols in cost report")
            answers[key] = row
    grades = {}
    for row in snapshot_rows(work(cfg, "runs", args.split, "freeform_fact_scores.jsonl"), incomplete):
        if row["status"] == "ok" and row.get("protocol_id") == plan["protocol_id"]:
            grades[(row["question_id"], row["cond"], row["run"])] = row
    groups = defaultdict(list)
    costs = {}
    for key, row in answers.items():
        cost = estimate_cost(pricing, row["model"], row.get("usage"))
        grade = grades.get(key)
        if grade and grade.get("answer_sha256") != answer_hash(row):
            raise RuntimeError("Grading cache does not match the saved answer; refresh evaluation before pricing")
        evaluation = estimate_cost(pricing, grade["judge_model"], grade.get("judge_usage")) if grade else None
        groups[row["cond"]].append((cost, evaluation))
        costs[key] = cost
    conditions = []
    for cond, values in sorted(groups.items()):
        generation = [v[0] for v in values]
        evaluation = [v[1] for v in values]
        gen_total = sum(generation) if all(v is not None for v in generation) else None
        eval_total = sum(evaluation) if all(v is not None for v in evaluation) else None
        conditions.append({
            "cond": cond, "answers": len(values),
            "generation_cost_usd": gen_total, "evaluation_cost_usd": eval_total,
            "mean_generation_usd": gen_total / len(values) if gen_total is not None else None,
            "generation_usd_per_1000_questions": gen_total * 1000 / len(values) if gen_total is not None else None,
        })
    contrasts = []
    for cond in sorted(c for c in groups if c.startswith("C:")):
        deltas = []
        for (qid, candidate, run), cost in costs.items():
            baseline = costs.get((qid, "B:-:-", run))
            if candidate == cond and cost is not None and baseline is not None:
                deltas.append(cost - baseline)
        contrasts.append({"contrast": f"{cond} - B:-:-", "paired_answers": len(deltas),
                          "mean_extra_generation_usd": sum(deltas) / len(deltas) if deltas else None})
    report = {
        "as_of": dt.datetime.now().isoformat(timespec="seconds"),
        "work_dir": cfg["paths"]["work_dir"], "pricing": pricing,
        "scope": "Current work directory only; historical KG and previous experiment runs excluded",
        "billing_status": "List-price estimate, not an invoice; assumes Standard service and default 30m cache writes",
        "exclusions": ["Unlogged/unknown-usage calls", "Account discounts, tax and regional/private-processing premiums"],
        "current_run_roles": dict(roles),
        "current_run_known_cost_usd": sum(r["known_cost_usd"] for r in roles.values()),
        "unknown_usage_attempts": sum(r["attempts"] - r["priced_attempts"] for r in roles.values()),
        "snapshot_incomplete_lines_skipped": incomplete,
        "plan": args.plan, "planned_answers": len(expected), "completed_answers": len(answers),
        "conditions": conditions, "paired_inference_costs": contrasts,
        "method": "Input split into uncached/read/write tokens; completion tokens already include reasoning",
    }
    out = work(cfg, "runs", args.split, f"cost_{args.plan}.json")
    write_json(out, report)
    if conditions:
        with out.with_suffix(".csv").open("w") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(conditions[0]))
            writer.writeheader()
            writer.writerows(conditions)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

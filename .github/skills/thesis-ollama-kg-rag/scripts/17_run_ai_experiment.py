"""Run an isolated, exploratory experiment with AI triage, never human approval.

All automatically verified candidates are retained irrespective of judge agreement.
This intentionally does not create human gate scores or a thesis FROZEN.json.
"""
from __future__ import annotations

import argparse
import copy
import csv
import datetime as dt
import fcntl
import hashlib
import importlib
import io
import json
import math
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import urlopen

import yaml

from common import (append_jsonl, load_config, norm_ws, ollama_client, quote_in_text,
                    read_jsonl, sha256_file, stable_int, work, write_json)

review = importlib.import_module("16_ensemble_review_synthetic")
runner = importlib.import_module("07_run_configs")
SCRIPTS = Path(__file__).resolve().parent
PROTOCOL = "ai-triaged-exploratory-v1"
DISCLAIMER = (
    "Exploratory results on automatically verified candidates, with AI triage only. "
    "No human-review gate has passed. Ensemble disagreement and errors are retained; "
    "agreement is not evidence of correctness. Not a validated final thesis benchmark."
)


def write_once(path: Path, text: str) -> None:
    if path.exists():
        if path.read_text() != text:
            raise RuntimeError(f"Immutable experiment input changed: {path}")
    else:
        path.write_text(text)


def question_key(question: dict) -> str:
    text = re.sub(r"\[3GPP Release\s+\d+\]", "", question["question"], flags=re.I)
    return re.sub(r"\W+", " ", text.casefold()).strip()


def deduplicate(questions: list[dict]) -> tuple[list[dict], list[dict]]:
    kept, seen, dropped = [], {}, []
    for question in sorted(questions, key=lambda q: (q["dataset"] != "teleqna", q["question_id"])):
        key = question_key(question)
        if not key:
            raise ValueError(f"Empty question: {question['question_id']}")
        if key in seen:
            prior = seen[key]
            old_answer = norm_ws(prior["options"][prior["answer"] - 1])
            new_answer = norm_ws(question["options"][question["answer"] - 1])
            if old_answer != new_answer:
                raise ValueError(f"Conflicting duplicate answer keys: {prior['question_id']}, {question['question_id']}")
            dropped.append({"question_id": question["question_id"], "duplicate_of": prior["question_id"]})
        else:
            seen[key] = question
            kept.append(question)
    return kept, dropped


def split_questions(questions: list[dict], fraction: float, seed: int,
                    exposed: set[str] | None = None) -> tuple[list[str], list[str]]:
    if not 0 < fraction < 1:
        raise ValueError("Development fraction must be between zero and one")
    groups = defaultdict(list)
    for question in questions:
        specs = tuple(sorted({c["spec"] for c in question["citations"]}))
        groups[(question["dataset"], specs)].append(question["question_id"])
    dev, test = [], []
    exposed = exposed or set()
    for key in sorted(groups):
        ids = sorted(groups[key], key=lambda qid: (stable_int(seed, qid), qid))
        prior = [qid for qid in ids if qid in exposed]
        other = [qid for qid in ids if qid not in exposed]
        count = min(len(ids) - 1, max(1, round(len(ids) * fraction))) if len(ids) > 1 else 0
        count = max(count, len(prior))
        dev.extend(prior + other[:count - len(prior)])
        test.extend(other[count - len(prior):])
    if not dev or not test:
        raise ValueError("Both development and test sets must be nonempty")
    return sorted(dev), sorted(test)


def candidate_inputs(cfg: dict) -> tuple[list[dict], dict[str, dict], list[dict]]:
    passages = {p["id"]: p for p in read_jsonl(work(cfg, "passages.jsonl"))}
    teleqna = read_jsonl(work(cfg, "benchmark", "validated_answers.jsonl"))
    synthetic = read_jsonl(work(cfg, "synthetic", "questions.jsonl"))
    if not teleqna or not synthetic:
        raise ValueError("Both verified TeleQnA and synthetic inputs are required")
    questions = [q | {"dataset": "teleqna"} for q in teleqna] + synthetic
    seen = set()
    for q in questions:
        qid = q["question_id"]
        if qid in seen:
            raise ValueError(f"Duplicate question ID: {qid}")
        seen.add(qid)
        if (
            q.get("release_tag") != cfg["corpus"]["release"]
            or len(q.get("options", [])) not in (4, 5)
            or type(q.get("answer")) is not int or q["answer"] not in range(1, len(q["options"]) + 1)
        ):
            raise ValueError(f"Invalid candidate or release: {qid}")
        citations = q.get("citations", [])
        if not citations:
            raise ValueError(f"Missing evidence: {qid}")
        for citation in citations:
            p = passages.get(citation["passage_id"])
            if (
                not p or citation.get("source_validated") is not True
                or p.get("release") != cfg["corpus"]["release"]
                or p.get("spec") not in cfg["corpus"]["specs"]
                or not quote_in_text(citation.get("quote", ""), p["text"])
            ):
                raise ValueError(f"Invalid source evidence: {qid}")
    retained, duplicates = deduplicate(questions)
    synthetic_inputs, _ = review.load_review_questions(cfg)
    prepared = {q["question_id"]: q for q in synthetic_inputs}
    for q in teleqna:
        ids = sorted({c["passage_id"] for c in q["citations"]})
        source = "; ".join(
            f"{passages[pid]['spec']} {passages[pid]['version']} clause {passages[pid]['clause']}" for pid in ids
        )
        passage = "\n\n".join(f"[{passages[pid]['header']}]\n{passages[pid]['text']}" for pid in ids)
        row = {key: q[key] for key in ("question_id", "question", "answer")}
        row.update({f"option_{i}": option for i, option in enumerate(q["options"], 1)})
        row.update(manual_supported="", manual_confidence="", reviewer_notes="")
        prepared[q["question_id"]] = q | {
            "source": source, "passage": passage, "review_row": row,
            "input_sha256": hashlib.sha256(json.dumps(
                [q["question"], q["options"], q["answer"], source, passage], ensure_ascii=False
            ).encode()).hexdigest(),
        }
    return retained, prepared, duplicates


def prepare(cfg: dict) -> tuple[dict, list[dict], dict[str, dict]]:
    questions, prepared, duplicates = candidate_inputs(cfg)
    minimum = cfg["benchmark"]["target_questions"]
    if len(questions) < minimum:
        raise ValueError(f"Need {minimum} deduplicated candidates; only {len(questions)} available")
    roles = [cfg["models"][key] for key in ("generator", "verifier", "evaluator", "kg_extractor")]
    if len(set(roles)) != 4:
        raise ValueError("The four experimental model roles must remain distinct")
    inputs = ["passages.jsonl", "index/bge.faiss", "index/e5.faiss", "index/bm25.pkl",
              "index/index_stats.json", "benchmark/validated_answers.jsonl", "synthetic/questions.jsonl",
              "synthetic/questions_review_enriched.csv"]
    exposed = set(list(prepared)[:5])
    for split in ("dev", "test"):
        name = f"pilot20/runs/{split}/log.jsonl"
        path = Path(cfg["paths"]["work_dir"]) / name
        if path.exists():
            inputs.append(name)
            exposed.update(row["question_id"] for row in read_jsonl(path))
    for duplicate in duplicates:
        if duplicate["question_id"] in exposed:
            exposed.add(duplicate["duplicate_of"])
    dev, test = split_questions(questions, cfg["benchmark"]["dev_fraction"], cfg["seed"], exposed)
    with urlopen(cfg["ollama"]["host"] + "/api/tags", timeout=10) as response:
        models = {m["name"]: m["digest"] for m in json.load(response)["models"]}
    required = set(roles + review.JUDGE_MODELS + [cfg["models"]["ragas_embeddings"]])
    resolved = {}
    for name in sorted(required):
        tag = name if ":" in name else name + ":latest"
        if tag not in models:
            raise RuntimeError(f"Required model missing: {name}")
        resolved[name] = models[tag]
    source_cfg = {k: v for k, v in cfg.items() if not k.startswith("_")}
    manifest = {
        "protocol": PROTOCOL, "disclaimer": DISCLAIMER,
        "candidate_policy": "All automatically verified candidates; no selection on judge outcomes",
        "deduplication": "Normalized question text, ignoring Release annotation; conflicts are fatal",
        "near_duplicate_detection": "Not performed; semantic overlap remains a limitation",
        "split_policy": "Seeded, dataset/specification-stratified question split; corpus shared",
        "dev_fraction": cfg["benchmark"]["dev_fraction"],
        "exposure_policy": "Prior pilot-run IDs and the five rubric-development questions are development-only",
        "previously_exposed_ids": sorted(exposed),
        "human_review_gate_passed": False, "thesis_validation_claim_allowed": False,
        "minimum_questions": minimum, "config": source_cfg, "models": resolved,
        "source_files": {name: sha256_file(work(cfg, name)) for name in inputs},
        "scripts": {p.name: sha256_file(p) for p in sorted(SCRIPTS.glob("*.py"))},
        "questions": len(questions), "dataset_counts": dict(Counter(q["dataset"] for q in questions)),
        "duplicates": duplicates, "dev_ids": dev, "test_ids": test,
    }
    fingerprint = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    directory = work(cfg, "ai_experiments", fingerprint[:16])
    manifest_path = directory / "experiment_manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise RuntimeError("Experiment manifest changed; refusing to reuse results")
    directory.mkdir(parents=True, exist_ok=True)
    write_json(manifest_path, manifest)
    experiment = copy.deepcopy(source_cfg)
    experiment["paths"]["work_dir"] = str(directory.resolve())
    for name in inputs[:5]:
        source, destination = work(cfg, name), work(experiment, name)
        if destination.is_symlink():
            if destination.resolve() != source.resolve():
                raise RuntimeError(f"Unexpected linked input: {destination}")
        elif destination.exists():
            raise RuntimeError(f"Refusing to overwrite experiment input: {destination}")
        else:
            destination.symlink_to(source.resolve())
    config_path = directory / "experiment_config.yaml"
    if not config_path.exists():
        config_path.write_text(yaml.safe_dump(experiment, sort_keys=False))
    else:
        saved = yaml.safe_load(config_path.read_text())
        if saved["run"]["repeats"] not in (1, 3):
            raise RuntimeError("Experiment repeat count must be 1 or 3")
        if saved["run"]["repeats"] != experiment["run"]["repeats"]:
            determinism_path = work(saved, "runs", "determinism.json")
            if not determinism_path.exists():
                raise RuntimeError("Changed repeat count has no determinism measurement")
            result = json.loads(determinism_path.read_text())
            if saved["run"]["repeats"] != (1 if result["deterministic"] else 3):
                raise RuntimeError("Repeat count does not match measured determinism")
        expected = copy.deepcopy(experiment)
        # Repetition count is the only permitted, measured adaptation.
        expected["run"]["repeats"] = saved["run"]["repeats"]
        if saved != expected:
            raise RuntimeError("Experiment config changed outside the determinism adaptation")
        experiment = saved
    write_once(work(experiment, "questions_all.jsonl"),
               "".join(json.dumps(q, ensure_ascii=False) + "\n" for q in questions))
    write_once(work(experiment, "split", "dev_ids.txt"), "\n".join(dev) + "\n")
    write_once(work(experiment, "split", "test_ids.txt"), "\n".join(test) + "\n")
    handle = io.StringIO(newline="")
    fields = ["question_id", "dataset", "reference_passage_ids", "question_type", "hop_type",
              "retriever_found", "decision", "split"]
    writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for q in questions:
        writer.writerow({
            "question_id": q["question_id"], "dataset": q["dataset"],
            "reference_passage_ids": ";".join(sorted({c["passage_id"] for c in q["citations"]})),
            "question_type": "unclassified", "hop_type": "unclassified", "retriever_found": "",
            "decision": "exploratory_candidate", "split": "development" if q["question_id"] in dev else "test",
        })
    write_once(work(experiment, "benchmark", "question_log.csv"), handle.getvalue())
    frozen_files = ["questions_all.jsonl", "benchmark/question_log.csv", "split/dev_ids.txt", "split/test_ids.txt"]
    split_manifest = {
        "exploratory": True, "human_review_gate_passed": False,
        "sha256": {name: sha256_file(work(experiment, name)) for name in frozen_files},
    }
    split_path = work(experiment, "split", "EXPLORATORY_SPLIT.json")
    if split_path.exists() and json.loads(split_path.read_text()) != split_manifest:
        raise RuntimeError("Exploratory split changed")
    write_json(split_path, split_manifest)
    if not (directory / "status.json").exists():
        write_json(directory / "status.json", {"stage": "prepared", "completed": False, "disclaimer": DISCLAIMER})
    print(f"Prepared {len(questions)} candidates: {len(dev)} dev, {len(test)} test in {directory}", flush=True)
    return experiment | {"_config_path": str(config_path.resolve())}, questions, prepared


def ensemble_review(cfg: dict, questions: list[dict], prepared: dict[str, dict]) -> None:
    path = work(cfg, "ensemble", "raw.jsonl")
    latest = {(r["question_id"], r["model"]): r for r in read_jsonl(path)}
    client = ollama_client(cfg)
    export_ensemble(cfg, questions, prepared, latest)
    for model in review.JUDGE_MODELS:
        for position, question in enumerate(questions, 1):
            q = prepared[question["question_id"]]
            previous = latest.get((q["question_id"], model), {})
            if previous.get("status") == "ok" and previous.get("input_sha256") == q["input_sha256"]:
                continue
            result = review.score_judge(cfg, client, q, model)
            append_jsonl(path, [result])
            latest[q["question_id"], model] = result
            if result["status"] != "ok":
                print(f"AI review error {q['question_id']} [{model}]: {result['error']}", flush=True)
            if position % 10 == 0 or position == len(questions):
                print(f"AI review [{model}]: {position}/{len(questions)}", flush=True)
                export_ensemble(cfg, questions, prepared, latest)
    export_ensemble(cfg, questions, prepared, latest)


def export_ensemble(cfg: dict, questions: list[dict], prepared: dict[str, dict],
                    latest: dict[tuple[str, str], dict]) -> None:
    rows, grouped = [], []
    for question in questions:
        q = prepared[question["question_id"]]
        judgments = [
            latest.get((q["question_id"], model), {
                "question_id": q["question_id"], "model": model, "status": "missing",
            }) for model in review.JUDGE_MODELS
        ]
        grouped.append(judgments)
        rows.append(review.make_review_row(q["review_row"] | {"dataset": question["dataset"]}, q["answer"], judgments))
    with work(cfg, "ensemble", "questions_review.csv").open("w", newline="") as handle:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    kappa = review.fleiss_kappa(grouped)
    complete = sum(row["ensemble_status"] == "complete" for row in rows)
    write_json(work(cfg, "ensemble", "report.json"), {
        "questions": len(rows), "complete": complete, "incomplete": len(rows) - complete,
        "judge_records": len(latest),
        "failed_judge_records": sum(r["status"] == "error" for r in latest.values()),
        "recommendations": dict(Counter(row["ensemble_recommendation"] for row in rows)),
        "fleiss_kappa": kappa, "agreement_threshold": 0.60,
        "agreement_gate_passed": complete == len(rows) and kappa is not None and kappa >= 0.60,
        "human_review_gate_passed": False, "disclaimer": DISCLAIMER,
        "downstream_policy": "All candidates retained for exploratory diagnostics, including failed triage",
    })


def verify_manifest(cfg: dict) -> None:
    manifest = json.loads(work(cfg, "experiment_manifest.json").read_text())
    root = Path(manifest["config"]["paths"]["work_dir"])
    for name, checksum in manifest["source_files"].items():
        if sha256_file(root / name) != checksum:
            raise RuntimeError(f"Source input changed since experiment preparation: {name}")
    for name, checksum in manifest["scripts"].items():
        if sha256_file(SCRIPTS / name) != checksum:
            raise RuntimeError(f"Experiment code changed since preparation: {name}")
    with urlopen(cfg["ollama"]["host"] + "/api/tags", timeout=10) as response:
        available = {m["name"]: m["digest"] for m in json.load(response)["models"]}
    for name, checksum in manifest["models"].items():
        tag = name if ":" in name else name + ":latest"
        if available.get(tag) != checksum:
            raise RuntimeError(f"Model digest changed since preparation: {name}")


def require_complete_runs(cfg: dict, split: str, plan_name: str) -> None:
    plan = json.loads(work(cfg, "runs", split, f"plan_{plan_name}.json").read_text())
    expected_conditions = runner.condition_keys(plan["plan"], plan["variants"], runner.vname(cfg["kg"]["default_variant"]))
    ids = work(cfg, "split", f"{split}_ids.txt").read_text().splitlines()
    successful = {
        (r["question_id"], r["cond"], r["run"]) for r in read_jsonl(work(cfg, "runs", split, "log.jsonl"))
        if r["status"] == "ok"
    }
    expected = {(qid, cond, repeat) for qid in ids for cond in expected_conditions for repeat in range(cfg["run"]["repeats"])}
    missing = expected - successful
    if missing:
        raise RuntimeError(f"{split}: {len(missing)}/{len(expected)} run records failed or missing; resume before evaluation")


def exploratory_statistics(cfg: dict) -> None:
    import numpy as np
    import pandas as pd

    stats = importlib.import_module("09_stats")
    df = pd.read_csv(work(cfg, "runs", "test", "per_question_metrics.csv"))
    outcomes = df.groupby(["question_id", "cond"]).correct.mean().unstack()
    variant = runner.vname(cfg["kg"]["default_variant"])
    graph = f"C:{variant}:matched"
    comparisons = [(graph, cond) for cond in (
        "A:-:matched", "B:-:-", f"D:{variant}:matched",
        f"RAND:{variant}:matched", f"UNF:{variant}:matched",
    )]
    comparisons += [(cond, "B:-:-") for cond in outcomes if cond.startswith("C:") and cond.endswith(":matched") and cond != graph]
    tests = []
    for first, second in comparisons:
        paired = outcomes[[first, second]].dropna()
        if len(paired) != len(outcomes):
            raise RuntimeError(f"Incomplete paired accuracy comparison: {first}, {second}")
        x, y = paired[first].to_numpy(), paired[second].to_numpy()
        if cfg["run"]["repeats"] == 1:
            result = stats.exact_mcnemar(x, y, seed=cfg["seed"])
        else:
            result = stats.paired_wilcoxon(x, y, seed=cfg["seed"])
        delta, low, high = stats.paired_bootstrap_ci(np.asarray(x), np.asarray(y), seed=cfg["seed"])
        tests.append({"first": first, "second": second, **result,
                      "delta_percentage_points": delta * 100, "ci_percentage_points": [low * 100, high * 100]})
    adjusted = stats.holm_bonferroni([test["p_raw"] for test in tests])
    for test, p in zip(tests, adjusted):
        test["p_holm"] = p
        test["significant_0.05"] = p < 0.05
    write_json(work(cfg, "runs", "test", "statistical_tests.json"), {
        "exploratory": True, "disclaimer": DISCLAIMER,
        "repeat_policy": "Per-question mean across all repetitions; repetitions are not independent samples",
        "multiplicity_policy": "Holm across all planned accuracy contrasts",
        "tests": tests,
    })
    pd.DataFrame(tests).to_csv(work(cfg, "runs", "test", "statistical_tests.csv"), index=False)


def final_report(cfg: dict, questions: list[dict]) -> None:
    import pandas as pd

    df = pd.read_csv(work(cfg, "runs", "test", "per_question_metrics.csv"))
    triage = pd.read_csv(work(cfg, "ensemble", "questions_review.csv"))
    df = df.merge(triage[["question_id", "dataset", "ensemble_recommendation"]], on="question_id", validate="many_to_one")
    needed = ["answer_relevancy", "faithfulness_full", "context_precision", "context_recall"]
    targets = df[df["run"] == 0]
    quality_errors = {}
    for field in needed:
        target = targets if field == "answer_relevancy" else targets[targets.config != "0"]
        missing = target[field].isna() | ~target[field].map(math.isfinite)
        if missing.any():
            quality_errors[field] = int(missing.sum())
    if quality_errors:
        raise RuntimeError(f"RAGAS evaluation incomplete: {quality_errors}; not a completed experiment")
    grounded = df[df.n_triples > 0]
    if grounded.empty or not grounded.provenance_ok.eq(1).all():
        raise RuntimeError("No used graph evidence or graph provenance validation failed")
    runs = [r for r in read_jsonl(work(cfg, "runs", "test", "log.jsonl")) if r["status"] == "ok"]
    expected_pairs = {(r["question_id"], tid) for r in runs for tid in r["triple_ids"]}
    judged_pairs = {(r["question_id"], r["triple_id"])
                    for r in read_jsonl(work(cfg, "runs", "test", "triple_judgements.jsonl"))}
    if expected_pairs - judged_pairs:
        raise RuntimeError(f"{len(expected_pairs - judged_pairs)} triple-relevance judgments are missing")
    if df.truncated_risk.fillna(False).any() or not df.valid.fillna(False).all():
        raise RuntimeError("Truncated or invalid answers remain; inspect test output")
    matched = df[(df["mode"] == "matched") & df.config.isin(["A", "C", "D", "RAND", "UNF"])]
    budget_errors = ((matched.evidence_tokens - matched.T_q).abs() > cfg["run"]["budget_tolerance"] * matched.T_q).sum()
    if budget_errors:
        raise RuntimeError(f"{budget_errors} matched-condition rows exceed the evidence-budget tolerance")
    means = ["correct", "recall_at_k", "mrr", "citation_validity", "evidence_tokens", "t_total",
             "answer_relevancy", "faithfulness_full", "context_precision", "context_recall"]
    out = work(cfg, "reports", "test", "condition_summary.csv")
    summary = df.groupby("cond")[means].mean()
    summary.to_csv(out)
    for group in ("dataset", "ensemble_recommendation"):
        df.groupby([group, "cond"])[means].mean().to_csv(work(cfg, "reports", "test", f"by_{group}.csv"))
    ensemble = json.loads(work(cfg, "ensemble", "report.json").read_text())
    manifest = json.loads(work(cfg, "experiment_manifest.json").read_text())
    report = {
        "completed": True, "exploratory": True, "disclaimer": DISCLAIMER,
        "questions": len(questions), "dataset_counts": manifest["dataset_counts"],
        "test_questions": int(df.question_id.nunique()), "test_records": len(df),
        "ensemble": ensemble, "human_review_gate_passed": False,
        "thesis_validation_claim_allowed": False, "budget_violations": int(budget_errors),
        "stratum_caution": "Judge-agreement subgroups are post-hoc diagnostics, not confirmatory findings.",
    }
    controls_path = work(cfg, "validation_controls.json")
    if controls_path.exists():
        controls = json.loads(controls_path.read_text())
        report["validation_controls"] = [{
            "question_id": q["question_id"],
            "passed_votes": sum(v["status"] == "ok" and
                                v["judgment"]["answerability"] == q["expected_answerability"] and
                                v["judgment"]["selected_answer"] == q["expected_answer"] for v in q["votes"]),
            "total_votes": len(q["votes"]),
        } for q in controls]
    write_json(work(cfg, "reports", "test", "EXPLORATORY_REPORT.json"), report)
    text = ["# AI-triaged exploratory experiment", "", DISCLAIMER, "",
            f"Candidates: {len(questions)}; held-out questions: {report['test_questions']}.",
            f"Ensemble agreement gate passed: {ensemble['agreement_gate_passed']}; human gate passed: False.",
            "", "All candidates were retained independently of ensemble recommendations.",
            "Question/hop classifications are unassessed. Semantic near-duplicates were not ruled out.",
            "The shared corpus and overlapping generator/judge model roles limit generalisation.",
            "Statistical tests are exploratory, corrected across contrasts, and average repetitions per question.", "",
            summary.to_csv()]
    work(cfg, "reports", "test", "EXPLORATORY_REPORT.md").write_text("\n".join(text))


def execute(cfg: dict, questions: list[dict], prepared: dict[str, dict]) -> None:
    environment = os.environ | {"THESIS_CONFIG": cfg["_config_path"]}
    status_path = work(cfg, "status.json")

    def stage(name: str, action) -> None:
        print(f"Starting exploratory stage: {name}", flush=True)
        write_json(status_path, {"stage": name, "completed": False, "disclaimer": DISCLAIMER,
                                 "started_at": dt.datetime.now(dt.timezone.utc).isoformat()})
        try:
            verify_manifest(cfg)
            action()
        except (Exception, SystemExit) as error:
            write_json(status_path, {"stage": name, "completed": False, "error": str(error), "disclaimer": DISCLAIMER})
            raise

    def command(script: str, *args: str) -> None:
        subprocess.run([sys.executable, "-u", str(SCRIPTS / script), *args], env=environment, check=True)

    stage("ensemble", lambda: ensemble_review(cfg, questions, prepared))
    for phase in ("extract", "verify", "build"):
        stage(f"kg-{phase}", lambda phase=phase: command("06_build_kg.py", phase))
    graph = json.loads(work(cfg, "kg", "kg_stats.json").read_text())
    if graph["edges"] == 0:
        raise RuntimeError("Empty verified graph; refusing a graph-RAG comparison")
    stage("calibration", lambda: command("07_run_configs.py", "--calibrate-threshold"))
    if not work(cfg, "runs", "determinism.json").exists():
        stage("determinism", lambda: command("07_run_configs.py", "--determinism-check", "30"))
    deterministic = json.loads(work(cfg, "runs", "determinism.json").read_text())
    cfg["run"]["repeats"] = 1 if deterministic["deterministic"] else 3
    Path(cfg["_config_path"]).write_text(yaml.safe_dump({k: v for k, v in cfg.items() if not k.startswith("_")}, sort_keys=False))
    for split, plan in (("dev", "dev-grid"), ("test", "test-main")):
        stage(plan, lambda plan=plan: command("07_run_configs.py", "--plan", plan))
        stage(f"verify-{plan}", lambda split=split, plan=plan: require_complete_runs(cfg, split, plan))
        flags = [] if split == "dev" else ["--ragas", "--judge-triples"]
        stage(f"evaluate-{split}", lambda split=split, flags=flags: command("08_evaluate.py", "--split", split, *flags))
        if split == "dev":
            stage("select-variants", lambda: command("09_stats.py", "--split", "dev", "--dev-select"))
    stage("statistics", lambda: exploratory_statistics(cfg))
    stage("final-validation-and-report", lambda: final_report(cfg, questions))
    write_json(status_path, {"stage": "complete", "completed": True, "disclaimer": DISCLAIMER})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    cfg, questions, prepared = prepare(load_config())
    if args.prepare_only:
        return
    with work(cfg, "runner.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("This exploratory experiment is already running")
        execute(cfg, questions, prepared)


if __name__ == "__main__":
    main()

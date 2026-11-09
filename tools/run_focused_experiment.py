#!/usr/bin/env python3
"""Focused exploratory run on the questions where two ensemble judges match the answer key.

Selection: from a finished AI-triage ensemble (17_run_ai_experiment.py), keep questions where
Qwen and Llama both selected the answer-key option (records must match the question input hash),
then draw a seeded sample stratified by dataset. The KG is scoped to those questions only.
Reuses 17_run_ai_experiment's split, run-completeness, statistics and report logic unchanged.

Lives in tools/ because the source experiment hashes every script in the skill folder.

  python tools/run_focused_experiment.py --prepare-only
  python tools/run_focused_experiment.py            # resumable; rerun to continue

KG extractions are reused only from experiments whose manifest records the same
06_build_kg.py/prompts.py/common.py/retrieval.py hashes, extractor digest and kg config.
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
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / ".github/skills/thesis-ollama-kg-rag/scripts"
sys.path.insert(0, str(SCRIPTS))

from common import append_jsonl, load_config, read_jsonl, sha256_file, work, write_json  # noqa: E402

exp = importlib.import_module("17_run_ai_experiment")

SELECTION_JUDGES = ("qwen2.5:7b-instruct", "llama3.1:8b")
KG_CODE = ("06_build_kg.py", "prompts.py", "common.py", "retrieval.py")
RAGAS_WORKERS = 4
# Values for "two-judge" must stay byte-identical: they feed the existing run's manifest fingerprint.
SELECTIONS = {
    "two-judge": {
        "protocol": "focused-two-judge-key-agreement-v1",
        "matches": 2,
        "rule": "Qwen and Llama both selected the answer-key option (input hash matched)",
        "disclaimer": " Questions were selected because two AI judges (Qwen, Llama) matched the answer key;"
                      " this subset is not representative of the candidate pool and the three-judge agreement gate failed.",
    },
    "hard": {
        "protocol": "focused-hard-one-judge-key-agreement-v1",
        "matches": 1,
        "rule": "Exactly one of Qwen and Llama selected the answer-key option (input hash matched); "
                "disjoint from the two-judge set by construction",
        "disclaimer": " Harder subset: exactly one of two AI judges (Qwen, Llama) matched the answer key, so items"
                      " may be ambiguous or defective; not representative of the candidate pool and the"
                      " three-judge agreement gate failed.",
    },
}
SELECTION = "two-judge"
PROTOCOL = SELECTIONS[SELECTION]["protocol"]
DISCLAIMER = exp.DISCLAIMER + SELECTIONS[SELECTION]["disclaimer"]


def use_selection(name: str) -> None:
    global SELECTION, PROTOCOL, DISCLAIMER
    SELECTION, PROTOCOL = name, SELECTIONS[name]["protocol"]
    DISCLAIMER = exp.DISCLAIMER + SELECTIONS[name]["disclaimer"]


def write_once(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exp.write_once(path, text)


def select(base: dict, source: Path, size: int, seed: int) -> tuple[list[dict], dict]:
    questions, prepared, _ = exp.candidate_inputs(base)
    latest = {}
    for record in read_jsonl(source / "ensemble" / "raw.jsonl"):
        latest[record["question_id"], record["model"]] = record

    def answer(qid: str, model: str):
        record = latest.get((qid, model), {})
        if record.get("status") == "ok" and record.get("input_sha256") == prepared[qid]["input_sha256"]:
            return record["judgment"]["selected_answer"]
        return None

    needed = SELECTIONS[SELECTION]["matches"]
    eligible = [q for q in questions
                if sum(answer(q["question_id"], m) == q["answer"] for m in SELECTION_JUDGES) == needed]
    if len(eligible) < size:
        raise ValueError(f"Only {len(eligible)} eligible questions; {size} requested")
    by_dataset: dict[str, list[dict]] = {}
    for q in sorted(eligible, key=lambda q: q["question_id"]):
        by_dataset.setdefault(q["dataset"], []).append(q)
    # Largest-remainder proportional allocation keeps the dataset mix of the eligible pool.
    quotas = {d: size * len(v) / len(eligible) for d, v in by_dataset.items()}
    counts = {d: int(x) for d, x in quotas.items()}
    for d in sorted(quotas, key=lambda d: (counts[d] - quotas[d], d))[: size - sum(counts.values())]:
        counts[d] += 1
    rng = random.Random(f"{seed}|{PROTOCOL}")
    chosen = []
    for d in sorted(by_dataset):
        chosen += rng.sample(by_dataset[d], counts[d])
    info = {"eligible": len(eligible), "eligible_by_dataset": {d: len(v) for d, v in by_dataset.items()},
            "selected_by_dataset": counts}
    return sorted(chosen, key=lambda q: q["question_id"]), info


def reusable_extractions(base: dict, models: dict, kg_cfg: dict) -> tuple[dict[str, dict], list[str]]:
    reused, sources = {}, []
    root = Path(base["paths"]["work_dir"])
    manifests = sorted(root.glob("ai_experiments/*/experiment_manifest.json"))
    manifests += sorted(root.glob("focused_experiments/*/experiment_manifest.json"))
    for manifest_path in manifests:
        manifest = json.loads(manifest_path.read_text())
        raw = (manifest_path.parent / "kg" / "extract_raw.jsonl").resolve()
        # Focused manifests keep their config in experiment_config.yaml rather than the manifest.
        config = manifest.get("config") or yaml.safe_load((manifest_path.parent / "experiment_config.yaml").read_text())
        same_code = all(manifest["scripts"].get(n) == sha256_file(SCRIPTS / n) for n in KG_CODE)
        extractor = config["models"]["kg_extractor"]
        if not (raw.exists() and same_code and config["kg"] == kg_cfg
                and manifest["models"].get(extractor) == models.get(extractor)):
            continue
        sources.append(str(raw.relative_to(ROOT)))
        for record in read_jsonl(raw):
            # Only original extractions: a reused copy points back to its source file.
            if record["status"] == "ok" and "reused_from" not in record:
                reused.setdefault(record["passage_id"], record | {"reused_from": str(raw.relative_to(ROOT))})
    return reused, sources


DESIGN_FILES = ("runs/dev/rerank_threshold.json", "runs/determinism.json", "runs/dev/selected_variants.json")


def prepare(size: int, dev_fraction: float, source_name: str, design_from: str | None = None) -> dict:
    base = load_config()
    source = Path(base["paths"]["work_dir"]) / "ai_experiments" / source_name
    source_manifest = json.loads((source / "experiment_manifest.json").read_text())
    source_cfg = yaml.safe_load((source / "experiment_config.yaml").read_text())
    ensemble_report = json.loads((source / "ensemble" / "report.json").read_text())
    chosen, info = select(base, source, size, source_cfg["seed"])
    exposed = set(source_manifest["previously_exposed_ids"]) & {q["question_id"] for q in chosen}
    design_dir = Path(base["paths"]["work_dir"]) / "focused_experiments" / design_from if design_from else None
    if design_dir:
        # Design (variants, threshold, repeats) was fixed on another run's dev split: everything here is test.
        dev, test = [], sorted(q["question_id"] for q in chosen)
    else:
        dev, test = exp.split_questions(chosen, dev_fraction, source_cfg["seed"], exposed)

    manifest = {
        "protocol": PROTOCOL, "disclaimer": DISCLAIMER, "source_experiment": source_name,
        "source_ensemble_raw_sha256": sha256_file(source / "ensemble" / "raw.jsonl"),
        "selection": {"rule": SELECTIONS[SELECTION]["rule"],
                      "judges": list(SELECTION_JUDGES), "size": size,
                      "sampling": "seeded, proportional to dataset", **info},
        "source_ensemble_gate": {k: ensemble_report[k] for k in ("complete", "fleiss_kappa", "agreement_gate_passed")},
        "dev_fraction": dev_fraction, "previously_exposed_ids": sorted(exposed),
        "dev_ids": dev, "test_ids": test, "models": source_manifest["models"],
        "scripts": {p.name: sha256_file(p) for p in sorted(SCRIPTS.glob("*.py"))},
        "source_files": source_manifest["source_files"],
        "questions": len(chosen), "dataset_counts": dict(Counter(q["dataset"] for q in chosen)),
        "human_review_gate_passed": False, "thesis_validation_claim_allowed": False,
    }
    if design_dir:  # only added when used, so existing manifests keep their fingerprint
        manifest["design_source"] = {"experiment": design_from,
                                     "files": {n: sha256_file(design_dir / n) for n in DESIGN_FILES}}
    fingerprint = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:16]
    directory = Path(base["paths"]["work_dir"]) / "focused_experiments" / fingerprint
    manifest_path = directory / "experiment_manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise RuntimeError("Focused manifest changed; refusing to reuse results")
    directory.mkdir(parents=True, exist_ok=True)
    write_json(manifest_path, manifest)

    for name in ("passages.jsonl", "index/bge.faiss", "index/e5.faiss", "index/bm25.pkl", "index/index_stats.json"):
        target, link = (Path(base["paths"]["work_dir"]) / name).resolve(), directory / name
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.is_symlink():
            link.symlink_to(target)
        elif link.resolve() != target:
            raise RuntimeError(f"Unexpected linked input: {link}")

    config_path = directory / "experiment_config.yaml"
    if not config_path.exists():
        cfg = copy.deepcopy(source_cfg)
        cfg["paths"]["work_dir"] = str(directory.resolve())
        cfg["benchmark"]["dev_fraction"] = dev_fraction
        cfg["run"]["repeats"] = 1
        config_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    cfg = yaml.safe_load(config_path.read_text())

    write_once(directory / "questions_all.jsonl", "".join(json.dumps(q, ensure_ascii=False) + "\n" for q in chosen))
    write_once(directory / "split" / "dev_ids.txt", "\n".join(dev) + "\n")
    write_once(directory / "split" / "test_ids.txt", "\n".join(test) + "\n")
    if design_dir:
        for name in DESIGN_FILES:
            write_once(directory / name, (design_dir / name).read_text())
    chosen_ids, dev_ids = {q["question_id"] for q in chosen}, set(dev)
    with (source / "benchmark" / "question_log.csv").open(newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if r["question_id"] in chosen_ids]
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(row | {"split": "development" if row["question_id"] in dev_ids else "test"})
    write_once(directory / "benchmark" / "question_log.csv", buffer.getvalue())
    (directory / "ensemble").mkdir(exist_ok=True)
    with (source / "ensemble" / "questions_review.csv").open(newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if r["question_id"] in chosen_ids]
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    write_once(directory / "ensemble" / "questions_review.csv", buffer.getvalue())
    write_once(directory / "ensemble" / "report.json",
               json.dumps(ensemble_report | {"scope": f"Full source pool of {source_name}"}, indent=2))

    extract_raw = directory / "kg" / "extract_raw.jsonl"
    if not extract_raw.exists():
        from retrieval import Retriever
        R = Retriever(cfg)
        scope = set(importlib.import_module("06_build_kg").scope_passages(cfg, R))
        R.release_models()
        reused, sources = reusable_extractions(base, manifest["models"], cfg["kg"])
        seeded = [reused[pid] for pid in sorted(scope & set(reused))]
        extract_raw.parent.mkdir(exist_ok=True)
        extract_raw.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in seeded))
        write_json(directory / "kg" / "reuse.json", {"sources": sources, "scope": len(scope),
                                                     "reused": len(seeded), "to_extract": len(scope) - len(seeded)})
    if not (directory / "status.json").exists():
        write_json(directory / "status.json", {"stage": "prepared", "completed": False, "disclaimer": DISCLAIMER})
    reuse = json.loads((directory / "kg" / "reuse.json").read_text())
    print(f"Prepared {len(chosen)} questions ({len(dev)} dev / {len(test)} test) in {directory}; "
          f"KG scope {reuse['scope']}, reused {reuse['reused']}, to extract {reuse['to_extract']}", flush=True)
    return cfg | {"_config_path": str(config_path.resolve())}


def verify_integrity(cfg: dict) -> None:
    manifest = json.loads(work(cfg, "experiment_manifest.json").read_text())
    for name, checksum in manifest["scripts"].items():
        if sha256_file(SCRIPTS / name) != checksum:
            raise RuntimeError(f"Experiment code changed since preparation: {name}")
    root = Path(load_config()["paths"]["work_dir"])
    for name, checksum in manifest["source_files"].items():
        if sha256_file(root / name) != checksum:
            raise RuntimeError(f"Source input changed since preparation: {name}")
    with exp.urlopen(cfg["ollama"]["host"] + "/api/tags", timeout=10) as response:
        available = {m["name"]: m["digest"] for m in json.load(response)["models"]}
    for name, checksum in manifest["models"].items():
        if available.get(name if ":" in name else name + ":latest") != checksum:
            raise RuntimeError(f"Model digest changed since preparation: {name}")


def three_judge_subset(cfg: dict) -> list[str]:
    """Selected questions where the third judge (Mistral) also chose the answer-key option."""
    manifest = json.loads(work(cfg, "experiment_manifest.json").read_text())
    raw = Path(load_config()["paths"]["work_dir"]) / "ai_experiments" / manifest["source_experiment"] / "ensemble" / "raw.jsonl"
    if sha256_file(raw) != manifest["source_ensemble_raw_sha256"]:
        raise RuntimeError("Source ensemble records changed since preparation")
    third = next(m for m in exp.review.JUDGE_MODELS if m not in SELECTION_JUDGES)
    latest = {r["question_id"]: r for r in read_jsonl(raw) if r["model"] == third}
    _, prepared, _ = exp.candidate_inputs(load_config())
    subset = []
    for q in read_jsonl(work(cfg, "questions_all.jsonl")):
        record = latest.get(q["question_id"], {})
        # Same input-hash rule as selection, so stale judgments never count.
        if (record.get("status") == "ok" and record.get("input_sha256") == prepared[q["question_id"]]["input_sha256"]
                and record["judgment"]["selected_answer"] == q["answer"]):
            subset.append(q["question_id"])
    return sorted(subset)


def contrast_tests(cfg: dict, outcomes) -> list[dict]:
    """Planned accuracy contrasts, mirroring 17_run_ai_experiment.exploratory_statistics."""
    import numpy as np

    stats = importlib.import_module("09_stats")
    variant = exp.runner.vname(cfg["kg"]["default_variant"])
    graph = f"C:{variant}:matched"
    comparisons = [(graph, cond) for cond in (
        "A:-:matched", "B:-:-", f"D:{variant}:matched", f"RAND:{variant}:matched", f"UNF:{variant}:matched")]
    comparisons += [(c, "B:-:-") for c in outcomes if c.startswith("C:") and c.endswith(":matched") and c != graph]
    tests = []
    for first, second in comparisons:
        x, y = outcomes[first].to_numpy(), outcomes[second].to_numpy()
        test = (stats.exact_mcnemar(x, y, seed=cfg["seed"]) if cfg["run"]["repeats"] == 1
                else stats.paired_wilcoxon(x, y, seed=cfg["seed"]))
        delta, low, high = stats.paired_bootstrap_ci(np.asarray(x), np.asarray(y), seed=cfg["seed"])
        tests.append({"first": first, "second": second, **test,
                      "delta_percentage_points": delta * 100, "ci_percentage_points": [low * 100, high * 100]})
    for test, p in zip(tests, stats.holm_bonferroni([t["p_raw"] for t in tests])):
        test["p_holm"], test["significant_0.05"] = p, p < 0.05
    return tests


def sensitivity_report(cfg: dict) -> None:
    import pandas as pd

    subset = set(three_judge_subset(cfg))
    df = pd.read_csv(work(cfg, "runs", "test", "per_question_metrics.csv"))
    outcomes = df.groupby(["question_id", "cond"]).correct.mean().unstack()
    if outcomes.isna().any().any():
        raise RuntimeError("Incomplete paired outcomes; cannot run sensitivity analysis")
    groups = {"all_selected": outcomes, "three_judge_agreed": outcomes[outcomes.index.isin(subset)]}
    accuracy = pd.DataFrame({name: o.mean() for name, o in groups.items()})
    accuracy.loc["n_questions"] = [len(o) for o in groups.values()]
    out_dir = work(cfg, "reports", "test")
    accuracy.to_csv(out_dir / "sensitivity_accuracy.csv")
    tests = contrast_tests(cfg, groups["three_judge_agreed"])
    pd.DataFrame(tests).to_csv(out_dir / "sensitivity_three_judge_tests.csv", index=False)
    main = {(t["first"], t["second"]): t for t in
            json.loads(work(cfg, "runs", "test", "statistical_tests.json").read_text())["tests"]}
    direction = [{"first": t["first"], "second": t["second"],
                  "delta_all_pp": main[t["first"], t["second"]]["delta_percentage_points"],
                  "delta_three_judge_pp": t["delta_percentage_points"],
                  "same_direction": (main[t["first"], t["second"]]["delta_percentage_points"] > 0)
                  == (t["delta_percentage_points"] > 0)} for t in tests]
    write_json(out_dir / "sensitivity_three_judge.json", {
        "exploratory": True, "disclaimer": DISCLAIMER,
        "definition": "Test questions where the third judge also selected the answer-key option "
                      "(all three judges agree with the key)",
        "test_questions": {name: len(o) for name, o in groups.items()},
        "caution": "Small post-hoc subgroup; low power. Interpret direction consistency, not significance.",
        "contrasts": tests, "direction_vs_all_selected": direction,
    })
    consistent = sum(d["same_direction"] for d in direction)
    with (out_dir / "EXPLORATORY_REPORT.md").open("a") as handle:
        handle.write("\n\n## Sensitivity: three-judge-agreed test subset\n\n"
                     f"Test questions: {len(groups['all_selected'])} selected; "
                     f"{len(groups['three_judge_agreed'])} where all three judges matched the key.\n"
                     f"Contrast direction consistent with the full set: {consistent}/{len(direction)}.\n\n"
                     + accuracy.to_csv())
    print(f"Sensitivity: {len(groups['three_judge_agreed'])} three-judge test questions; "
          f"{consistent}/{len(direction)} contrasts keep their direction", flush=True)


def ensure_neo4j(env_file: Path, container: str = "thesis-neo4j", timeout_s: int = 600) -> None:
    """Start Docker Desktop and the Neo4j container if needed (Docker may be quit to free RAM)."""
    import time
    from urllib.error import URLError
    from urllib.request import urlopen as open_url

    def docker_up() -> bool:
        return subprocess.run(["docker", "info"], capture_output=True).returncode == 0

    deadline = time.time() + timeout_s
    if not docker_up():
        subprocess.run(["docker", "desktop", "start"], capture_output=True)
        while not docker_up():
            if time.time() > deadline:
                raise RuntimeError("Docker did not start; start Docker Desktop and rerun")
            time.sleep(5)
    subprocess.run(["docker", "start", container], check=True, capture_output=True)
    while True:
        try:
            with open_url("http://localhost:7474", timeout=5):
                return
        except (URLError, OSError):
            if time.time() > deadline:
                raise RuntimeError(f"Neo4j container {container} not reachable")
            time.sleep(5)


def verify_fallback(cfg: dict) -> None:
    """Resolve triples that 06_build_kg.py verify cannot, without changing that script.

    At temperature 0 the verifier deterministically omits some indices in a batch, so plain
    reruns never succeed. Re-ask the failing batch once, keep the indices it returns, and ask
    the omitted triples one at a time (same model, prompt, schema and token cap). Triples still
    unanswered are recorded as not entailed, which can only shrink the graph.
    """
    import time

    from common import llm, warmup
    from prompts import TRIPLE_VERIFY_SCHEMA, triple_verify_messages
    from retrieval import Retriever

    kg = importlib.import_module("06_build_kg")
    R = Retriever(cfg)
    vout = work(cfg, "kg", "verify_raw.jsonl")
    verdicts = {}
    for record in read_jsonl(vout):
        if record["status"] == "ok":
            verdicts.update(record["results"])
    missing: dict[str, list[dict]] = {}
    for t in kg.normalise(cfg, R):
        if t["type_ok"] and t["triple_id"] not in verdicts:
            missing.setdefault(t["passage_id"], []).append(t)
    total = sum(map(len, missing.values()))
    print(f"Verifier fallback: {total} triples in {len(missing)} passages", flush=True)
    if not total:
        return
    R.release_models()
    warmup(cfg, "verifier")

    def ask(passage: dict, batch: list[dict]) -> tuple[dict[int, bool], dict]:
        r = llm(cfg, "verifier", triple_verify_messages(passage, batch), schema=TRIPLE_VERIFY_SCHEMA, max_tokens=400)
        res = {x["index"]: bool(x["entailed"]) for x in (r["json"] or {}).get("results", [])
               if isinstance(x.get("index"), int) and 0 <= x["index"] < len(batch)}
        return res, r

    counts = Counter()
    for pid, triples in missing.items():
        passage = R.by_id[pid]
        for start in range(0, len(triples), 10):
            batch = triples[start:start + 10]
            t0 = time.perf_counter()
            res, r = ask(passage, batch)
            results = {batch[i]["triple_id"]: v for i, v in res.items()}
            methods = {tid: "batch" for tid in results}
            tokens = [r["in_tokens"], r["out_tokens"]]
            for i, t in enumerate(batch):
                if t["triple_id"] in results:
                    continue
                single, r1 = ask(passage, [t])
                tokens = [tokens[0] + r1["in_tokens"], tokens[1] + r1["out_tokens"]]
                if 0 in single:
                    results[t["triple_id"]], methods[t["triple_id"]] = single[0], "single"
                else:
                    results[t["triple_id"]], methods[t["triple_id"]] = False, "unresolved_as_false"
            counts.update(methods.values())
            append_jsonl(vout, [{"passage_id": pid, "status": "ok", "results": results, "fallback": methods,
                                 "seconds": round(time.perf_counter() - t0, 3),
                                 "in_tokens": tokens[0], "out_tokens": tokens[1]}])
    summary = {"triples": total, "passages": len(missing), "resolution": dict(counts),
               "rule": "Re-ask batch once; omitted indices asked singly; still unanswered => not entailed"}
    write_json(work(cfg, "kg", "verify_fallback.json"), summary)
    print(f"Verifier fallback done: {summary['resolution']}", flush=True)


OLLAMA_PLIST = Path("~/Library/LaunchAgents/sh.brew.ollama.plist").expanduser()


def ensure_ollama_parallel(cfg: dict, slots: int) -> None:
    """Set OLLAMA_NUM_PARALLEL in the brew launchd service and restart Ollama if it changed."""
    import plistlib
    import time

    plist = plistlib.loads(OLLAMA_PLIST.read_bytes())
    env = plist.setdefault("EnvironmentVariables", {})
    if env.get("OLLAMA_NUM_PARALLEL") != str(slots):
        env["OLLAMA_NUM_PARALLEL"] = str(slots)
        OLLAMA_PLIST.write_bytes(plistlib.dumps(plist))
        label = f"gui/{os.getuid()}/{plist['Label']}"
        subprocess.run(["launchctl", "bootout", label], capture_output=True)
        subprocess.run(["launchctl", "bootstrap", f"gui/{os.getuid()}", str(OLLAMA_PLIST)], check=True)
    deadline = time.time() + 120
    while True:
        try:
            with exp.urlopen(cfg["ollama"]["host"] + "/api/tags", timeout=5):
                break
        except OSError:
            if time.time() > deadline:
                raise RuntimeError("Ollama did not come back after enabling parallel requests")
            time.sleep(2)
    write_json(work(cfg, "runs", "test", "ragas_parallel.json"), {
        "ragas_max_workers": slots, "ollama_num_parallel": slots,
        "note": "Only RAGAS concurrency changed; prompts, models, metrics, seed and temperature unchanged.",
    })


def ragas_conditions(cfg: dict) -> list[str]:
    """Conditions that answer the research question: no retrieval, dense, hybrid, graph (default and
    best dev variant) and joint, all at matched budget. Accuracy statistics still use all conditions."""
    default = exp.runner.vname(cfg["kg"]["default_variant"])
    best = json.loads(work(cfg, "runs", "dev", "selected_variants.json").read_text())["selected_top3"][0]
    return sorted({"0:-:-", "A:-:matched", "B:-:-", f"C:{default}:matched", f"C:{best}:matched",
                   f"D:{default}:matched"})


def final_report(cfg: dict, questions: list[dict]) -> None:
    """17_run_ai_experiment.final_report, with RAGAS completeness checked on the scored conditions only."""
    import pandas as pd

    scored = ragas_conditions(cfg)
    df = pd.read_csv(work(cfg, "runs", "test", "per_question_metrics.csv"))
    triage = pd.read_csv(work(cfg, "ensemble", "questions_review.csv"))
    df = df.merge(triage[["question_id", "dataset", "ensemble_recommendation"]], on="question_id", validate="many_to_one")
    targets = df[(df["run"] == 0) & df["cond"].isin(scored)]
    if set(targets["cond"]) != set(scored):
        raise RuntimeError(f"RAGAS conditions missing from test runs: {sorted(set(scored) - set(targets['cond']))}")
    quality_errors = {}
    for field in ("answer_relevancy", "faithfulness_full", "context_precision", "context_recall"):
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
    # A parsed, justified response that selects no valid option is an abstention: scored incorrect and
    # disclosed. Parse failures (raw output kept), errors and truncation still block the report.
    abstentions = {(r["question_id"], r["cond"], int(r["run"])) for r in runs
                   if not r["valid"] and not r.get("raw") and r.get("justification")}
    invalid = df[~df.valid.fillna(False).astype(bool)]
    blocking = [k for k in zip(invalid.question_id, invalid.cond, invalid.run.astype(int)) if k not in abstentions]
    if df.truncated_risk.fillna(False).any() or blocking:
        raise RuntimeError("Truncated or invalid answers remain; inspect test output")
    if (df.loc[invalid.index, "correct"] != 0).any():
        raise RuntimeError("Abstentions must be scored incorrect")
    matched = df[(df["mode"] == "matched") & df.config.isin(["A", "C", "D", "RAND", "UNF"])]
    # The invariant is a cap at T_q; whole-passage/triple packing can under-fill, which is disclosed, not blocking.
    tolerance = cfg["run"]["budget_tolerance"]
    budget_errors = (matched.evidence_tokens > (1 + tolerance) * matched.T_q).sum()
    if budget_errors:
        raise RuntimeError(f"{budget_errors} matched-condition rows exceed the evidence-budget cap")
    fill = matched.assign(ratio=matched.evidence_tokens / matched.T_q,
                          under=matched.evidence_tokens < (1 - tolerance) * matched.T_q)
    underfill = {cond: {"rows": int(g.under.sum()), "questions": int(g[g.under].question_id.nunique()),
                        "fill_ratio_median": round(float(g.ratio.median()), 4),
                        "fill_ratio_min": round(float(g.ratio.min()), 4)}
                 for cond, g in fill.groupby("cond")}
    means = ["correct", "recall_at_k", "mrr", "citation_validity", "evidence_tokens", "t_total",
             "answer_relevancy", "faithfulness_full", "context_precision", "context_recall"]
    out_dir = work(cfg, "reports", "test")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = df.groupby("cond")[means].mean()
    summary.to_csv(out_dir / "condition_summary.csv")
    for group in ("dataset", "ensemble_recommendation"):
        df.groupby([group, "cond"])[means].mean().to_csv(out_dir / f"by_{group}.csv")
    ensemble = json.loads(work(cfg, "ensemble", "report.json").read_text())
    manifest = json.loads(work(cfg, "experiment_manifest.json").read_text())
    report = {
        "completed": True, "exploratory": True, "disclaimer": DISCLAIMER,
        "questions": len(questions), "dataset_counts": manifest["dataset_counts"],
        "test_questions": int(df.question_id.nunique()), "test_records": len(df),
        "ensemble": ensemble, "human_review_gate_passed": False,
        "thesis_validation_claim_allowed": False, "budget_violations": int(budget_errors),
        "budget_policy": f"Cap only: evidence_tokens <= (1 + {tolerance}) * T_q; under-fill below "
                         f"(1 - {tolerance}) * T_q is allowed and disclosed",
        "budget_underfill": underfill,
        "abstentions": {"policy": "Parsed answer with no valid option; scored incorrect, kept in all tests",
                        "records": len(invalid), "questions": sorted(invalid.question_id.unique())},
        "ragas_conditions": scored,
        "ragas_scope_note": "RAGAS scored on the research-question conditions (run 0); accuracy tests use all.",
        "design_source": manifest.get("design_source"),
        "stratum_caution": "Judge-agreement subgroups are post-hoc diagnostics, not confirmatory findings.",
    }
    write_json(out_dir / "EXPLORATORY_REPORT.json", report)
    text = ["# AI-triaged exploratory experiment (focused)", "", DISCLAIMER, "",
            f"Questions: {len(questions)}; held-out test questions: {report['test_questions']}.",
            f"Ensemble agreement gate passed: {ensemble['agreement_gate_passed']}; human gate passed: False.",
            f"RAGAS conditions: {', '.join(scored)} (accuracy statistics cover all conditions).",
            f"Abstentions (no option selected) scored incorrect: {len(invalid)} records across "
            f"{invalid.question_id.nunique()} questions.",
            f"Evidence budget enforced as a cap at T_q (+{tolerance:.0%}); over-budget rows: {budget_errors}. "
            f"Under-filled matched rows (< {1 - tolerance:.0%} of T_q): "
            f"{sum(v['rows'] for v in underfill.values())}; per-condition fill ratios in EXPLORATORY_REPORT.json.",
            "Question/hop classifications are unassessed. Semantic near-duplicates were not ruled out.",
            "The shared corpus and overlapping generator/judge model roles limit generalisation.",
            "Statistical tests are exploratory, corrected across contrasts, and average repetitions per question.", "",
            summary.to_csv()]
    (out_dir / "EXPLORATORY_REPORT.md").write_text("\n".join(text))


def execute(cfg: dict, neo4j_env: Path | None) -> None:
    environment = os.environ | {"THESIS_CONFIG": cfg["_config_path"]}
    status_path = work(cfg, "status.json")
    questions = list(read_jsonl(work(cfg, "questions_all.jsonl")))

    def stage(name: str, action) -> None:
        print(f"Starting focused stage: {name}", flush=True)
        write_json(status_path, {"stage": name, "completed": False, "disclaimer": DISCLAIMER,
                                 "started_at": dt.datetime.now(dt.timezone.utc).isoformat()})
        try:
            verify_integrity(cfg)
            action()
        except (Exception, SystemExit) as error:
            write_json(status_path, {"stage": name, "completed": False, "error": str(error), "disclaimer": DISCLAIMER})
            raise

    def command(script: str, *args: str) -> None:
        subprocess.run([sys.executable, "-u", str(SCRIPTS / script), *args], env=environment, check=True)

    stage("kg-extract", lambda: command("06_build_kg.py", "extract"))

    def kg_verify() -> None:
        # Deterministic verifier omissions make plain reruns futile; resolve them first.
        if any(r["status"] != "ok" for r in read_jsonl(work(cfg, "kg", "verify_raw.jsonl"))):
            verify_fallback(cfg)
        try:
            command("06_build_kg.py", "verify")
        except subprocess.CalledProcessError:
            verify_fallback(cfg)
            command("06_build_kg.py", "verify")

    stage("kg-verify", kg_verify)
    stage("kg-build", lambda: command("06_build_kg.py", "build"))
    graph = json.loads(work(cfg, "kg", "kg_stats.json").read_text())
    if graph["edges"] == 0:
        raise RuntimeError("Empty verified graph; refusing a graph-RAG comparison")
    if neo4j_env:
        def neo4j_export() -> None:
            ensure_neo4j(neo4j_env)
            subprocess.run([sys.executable, "-u", str(ROOT / "tools" / "export_kg_neo4j.py"), "--kg-dir",
                            str(work(cfg, "kg")), "--env-file", str(neo4j_env), "--wipe"], check=True)
        stage("neo4j-export", neo4j_export)
    design_reused = "design_source" in json.loads(work(cfg, "experiment_manifest.json").read_text())
    if not design_reused:
        stage("calibration", lambda: command("07_run_configs.py", "--calibrate-threshold"))
    if not work(cfg, "runs", "determinism.json").exists():
        stage("determinism", lambda: command("07_run_configs.py", "--determinism-check", "30"))
    deterministic = json.loads(work(cfg, "runs", "determinism.json").read_text())["deterministic"]
    cfg["run"]["repeats"] = 1 if deterministic else 3
    Path(cfg["_config_path"]).write_text(
        yaml.safe_dump({k: v for k, v in cfg.items() if not k.startswith("_")}, sort_keys=False))
    plans = [("test", "test-main")] if design_reused else [("dev", "dev-grid"), ("test", "test-main")]
    for split, plan in plans:
        stage(plan, lambda plan=plan: command("07_run_configs.py", "--plan", plan))
        stage(f"verify-{plan}", lambda split=split, plan=plan: exp.require_complete_runs(cfg, split, plan))
        flags = [] if split == "dev" else ["--ragas", "--judge-triples"]
        if split == "dev":
            stage("evaluate-dev", lambda: command("08_evaluate.py", "--split", "dev"))
            stage("select-variants", lambda: command("09_stats.py", "--split", "dev", "--dev-select"))
        else:
            def evaluate_test() -> None:
                ensure_ollama_parallel(cfg, RAGAS_WORKERS)
                subprocess.run([sys.executable, "-u", str(ROOT / "tools" / "evaluate_parallel.py"), "--split", "test",
                                *flags], check=True, env=environment | {
                                    "RAGAS_WORKERS": str(RAGAS_WORKERS),
                                    "RAGAS_CONDITIONS": ",".join(ragas_conditions(cfg))})
            stage("evaluate-test", evaluate_test)
    stage("statistics", lambda: exp.exploratory_statistics(cfg))
    stage("final-validation-and-report", lambda: final_report(cfg, questions))
    if SELECTION == "two-judge":  # three-judge agreement is impossible when only one judge matched
        stage("sensitivity-three-judge", lambda: sensitivity_report(cfg))
    write_json(status_path, {"stage": "complete", "completed": True, "disclaimer": DISCLAIMER})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default="d17db0fc5228e904", help="Source ai_experiments hash")
    parser.add_argument("--size", type=int, default=100)
    parser.add_argument("--dev-fraction", type=float, default=0.30)
    parser.add_argument("--neo4j-env", type=Path, default=Path("~/.config/thesis/neo4j.env").expanduser(),
                        help="NEO4J_* env file; pass '' to skip the Neo4j export")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--selection", choices=sorted(SELECTIONS), default="two-judge")
    parser.add_argument("--reuse-design-from", help="Focused experiment whose dev-selected design (variants, "
                        "rerank threshold, repeats) is reused; all questions here become test questions")
    args = parser.parse_args()
    use_selection(args.selection)
    cfg = prepare(args.size, args.dev_fraction, args.source, args.reuse_design_from)
    if args.prepare_only:
        return
    with work(cfg, "runner.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("This focused experiment is already running")
        execute(cfg, args.neo4j_env if str(args.neo4j_env) not in ("", ".") else None)


if __name__ == "__main__":
    main()

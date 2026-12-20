"""Immutable protocol and completeness checks shared by the Release 19 stages."""
from __future__ import annotations

import hashlib
import json
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Callable, Iterable, Iterator, TypeVar

from common import load_split, read_json, read_jsonl, sha256_file, work, write_json

VERSION = "human-r19-v3"
T = TypeVar("T")
U = TypeVar("U")


def bounded_results(function: Callable[[T], U], items: Iterable[T], workers: int) -> Iterator[tuple[T, U]]:
    if workers < 1:
        raise ValueError("Worker count must be positive")
    source = iter(items)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {}
        for _ in range(workers):
            item = next(source, None)
            if item is None:
                break
            pending[pool.submit(function, item)] = item
        while pending:
            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                item = pending.pop(future)
                yield item, future.result()
                following = next(source, None)
                if following is not None:
                    pending[pool.submit(function, following)] = following


def freeze_json(path: Path, value: dict) -> None:
    if path.exists():
        if read_json(path) != value:
            raise RuntimeError(f"Protocol changed: {path}. Use a new work directory.")
    else:
        write_json(path, value)


def verify_protocol(cfg: dict) -> str:
    frozen = read_json(work(cfg, "split", "FROZEN.json"))
    if frozen.get("protocol") != VERSION:
        raise RuntimeError(f"Prepare a separate {VERSION} work directory; legacy logs cannot be mixed")
    if sha256_file(cfg["paths"]["benchmark_json"]) != frozen["benchmark_sha256"]:
        raise RuntimeError("Benchmark changed after freezing")
    dev, test = load_split(cfg, "dev"), load_split(cfg, "test")
    if dev != frozen["dev_ids"] or test != frozen["test_ids"] or set(dev) & set(test):
        raise RuntimeError("Split no longer matches its frozen manifest")
    if set(test) & set(frozen["known_exposed_ids"]):
        raise RuntimeError("Known previously answered questions leaked into test")
    for name, expected in frozen["asset_sha256"].items():
        if sha256_file(work(cfg, name)) != expected:
            raise RuntimeError(f"Reused asset changed: {name}")
    config = {k: v for k, v in cfg.items() if not k.startswith("_") and k != "pricing"}
    scripts = Path(__file__).parent
    names = ["common.py", "retrieval.py", "prompts.py", "07_run_configs.py",
             "18_prepare_benchmark.py", "19_run_benchmark.py", "20_evaluate_benchmark.py",
             "22_stats_benchmark.py", "benchmark_protocol.py"]
    manifest = {"version": VERSION, "config": config,
                "split_sha256": sha256_file(work(cfg, "split", "FROZEN.json")),
                "code_sha256": {n: sha256_file(scripts / n) for n in names}}
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    freeze_json(work(cfg, "runs", "protocol.json"), manifest | {"protocol_id": digest})
    return digest


def plan_path(cfg: dict, split: str, plan: str) -> Path:
    return work(cfg, "runs", split, f"plan_{plan}.json")


def complete_rows(cfg: dict, split: str, plan: str) -> tuple[list[dict], dict]:
    manifest = read_json(plan_path(cfg, split, plan))
    expected = {(qid, cond, run) for qid in manifest["question_ids"]
                for cond in manifest["conditions"] for run in range(manifest["repeats"])}
    latest = {}
    for row in read_jsonl(work(cfg, "runs", split, "log.jsonl")):
        if row.get("protocol_id") != manifest["protocol_id"]:
            raise RuntimeError("Mixed protocols in answer log")
        key = (row["question_id"], row["cond"], row["run"])
        if row["status"] == "ok" and key in expected:
            latest[key] = row
    missing = expected - latest.keys()
    if missing:
        raise RuntimeError(f"{plan} incomplete: {len(missing)} missing/failed answers; resume generation")
    return [latest[k] for k in sorted(expected)], manifest

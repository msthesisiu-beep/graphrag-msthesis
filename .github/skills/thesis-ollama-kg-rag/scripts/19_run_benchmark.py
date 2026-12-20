"""Controlled free-form benchmark experiment; legacy runs are never resumed."""
from __future__ import annotations

import argparse
import datetime as dt
import importlib
import json
import logging
import hashlib
import resource
import sys
import time
from pathlib import Path
from contextlib import closing
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, Iterable, Iterator, TypeVar

import numpy as np
from tqdm import tqdm

from benchmark_protocol import complete_rows, freeze_json, plan_path, verify_protocol
from common import (append_jsonl, llm, load_config, load_split, read_json, read_jsonl,
                    sha256_file, stable_int, tokenizer, work, write_json)
from retrieval import Retriever, load_graph, neighbourhood_edges

runner = importlib.import_module("07_run_configs")

FREEFORM_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "justification": {"type": "string"},
        "citations": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["answer", "justification", "citations"],
}
FREEFORM_SYSTEM = (
    "You are a 3GPP telecommunications standards expert. Answer using ONLY the numbered "
    "evidence. Passages are labelled P1, P2, ... and graph statements G1, G2, ... . "
    "Preserve thresholds, units, exceptions and shall/may distinctions. "
    "If evidence is insufficient, state that clearly. Return JSON with answer, "
    "justification, and citations (evidence labels)."
)


def freeform_messages(q: dict, evidence_block: str | None) -> list[dict]:
    if evidence_block is None:
        system = ("You are a 3GPP telecommunications standards expert. Answer from general "
                  "knowledge. Return JSON with answer, justification, and an empty citations list.")
        body = f"Question: {q['question']}"
    else:
        system = FREEFORM_SYSTEM
        body = f"Evidence:\n{evidence_block}\n\nQuestion: {q['question']}"
    return [{"role": "system", "content": system}, {"role": "user", "content": body}]


def generate(cfg: dict, q: dict, rendered: dict | None, seed: int) -> dict:
    r = llm(cfg, "generator", freeform_messages(q, None if rendered is None else rendered["block"]),
            schema=FREEFORM_SCHEMA, seed=seed, max_tokens=cfg["ollama"]["gen_max_tokens"])
    metrics = {k: r.get(k) for k in ("usage", "cost_usd", "call_id", "attempts",
                                   "request_wall_s", "retry_wall_s", "model", "finish_reason")}
    metrics.update(t_generate=r["wall_s"], in_tokens=r["in_tokens"],
                   in_tokens_ollama=r["in_tokens_ollama"], out_tokens=r["out_tokens"],
                   truncated_risk=r["truncated_risk"])
    try:
        answer = json.loads(r["content"])
    except json.JSONDecodeError:
        answer = None
    valid = (isinstance(answer, dict) and isinstance(answer.get("answer"), str)
             and bool(answer["answer"].strip()) and isinstance(answer.get("justification"), str)
             and isinstance(answer.get("citations"), list)
             and all(isinstance(c, str) for c in answer["citations"])
             and r.get("finish_reason") not in ("length", "content_filter"))
    if not valid:
        return metrics | {"status": "error", "error": "Invalid or truncated generator JSON"}
    return metrics | {k: answer[k] for k in ("answer", "justification", "citations")} | {"status": "ok"}


def matched_items(cfg: dict, builder, passage_ids: list[str], graph_items: list[tuple],
                  budget: int) -> list[tuple]:
    """Keep B's passage prefix/order, filling the actual rendered budget around the graph."""
    items = []
    tok = tokenizer(cfg)
    for item in builder.full(passage_ids):
        if builder.render(items + [item] + graph_items)["evidence_tokens"] <= budget:
            items.append(item)
            continue
        tokens = tok.encode(item[2], add_special_tokens=False)
        lo, hi = 0, len(tokens)
        best = ""
        while lo <= hi:
            mid = (lo + hi) // 2
            text = tok.decode(tokens[:mid])
            candidate = items + ([("p", item[1], text)] if text else []) + graph_items
            if builder.render(candidate)["evidence_tokens"] <= budget:
                best, lo = text, mid + 1
            else:
                hi = mid - 1
        if best:
            items.append(("p", item[1], best))
        break
    return items + graph_items


def validate_context(cfg: dict, c: dict, rendered: dict | None, b_ids: list[str], tq: int) -> None:
    if rendered is None:
        return
    if c["mode"] == "matched" and (rendered["evidence_tokens"] > tq
            or tq - rendered["evidence_tokens"] > cfg["run"]["budget_tolerance"] * tq):
        raise RuntimeError(f"{c['config']} violates matched-token tolerance")
    if c["config"] in ("C", "RAND", "UNF"):
        pids = rendered["passage_ids"]
        if pids != b_ids[:len(pids)]:
            raise RuntimeError("Post-rerank graph augmentation changed B passage order")
        if c["mode"] == "overhead" and pids != b_ids:
            raise RuntimeError("Overhead mode must retain all B passages")


def fit_joint(cfg: dict, builder, items: list[tuple], budget: int) -> list[tuple]:
    """Refill the last joint-ranked passage prefix without moving any ranked item."""
    positions = [i for i, item in enumerate(items) if item[0] == "p"]
    if not positions:
        return items
    pos = positions[-1]
    pid = items[pos][1]
    tok = tokenizer(cfg)
    tokens = tok.encode(builder.R.by_id[pid]["text"], add_special_tokens=False)
    lo, hi, best = 0, len(tokens), None
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = items[:pos] + [("p", pid, tok.decode(tokens[:mid]))] + items[pos + 1:]
        if builder.render(candidate)["evidence_tokens"] <= budget:
            best, lo = candidate, mid + 1
        else:
            hi = mid - 1
    if best is None:
        raise RuntimeError("Joint evidence cannot fit the matched budget")
    return best


class BenchmarkBuilder(runner.Builder):
    def __init__(self, cfg, R, G):
        super().__init__(cfg, R, G)
        self.embeddings = None
        self.embedding_index = {}
        self.candidate_cache = {}
        self.selection_reuse_seconds = 0.0
        self.cache_info = {}

    def prepare_embeddings(self) -> None:
        if not self.cfg["kg"].get("cache_embeddings", False):
            return
        start = time.perf_counter()
        ids = [d["triple_id"] for d in self.all_edges]
        if not ids or len(ids) != len(set(ids)):
            raise RuntimeError("Graph embedding cache requires nonempty, unique triple IDs")
        self.embedding_index = {tid: i for i, tid in enumerate(ids)}
        expected = {
            "graph_sha256": sha256_file(work(self.cfg, "kg", "graph.pkl")),
            "encoder": self.cfg["encoders"]["embedder"], "device": self.cfg["encoders"]["device"],
            "implementation_sha256": sha256_file(Path(__file__)),
            "retrieval_sha256": sha256_file(Path(__file__).with_name("retrieval.py")),
            "ids_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
            "normalization": "unit", "dtype": "float32",
        }
        matrix_path = work(self.cfg, "cache", "graph_embeddings.npy")
        manifest_path = matrix_path.with_suffix(".json")
        if manifest_path.exists():
            manifest = read_json(manifest_path)
            if manifest["inputs"] != expected or sha256_file(matrix_path) != manifest["matrix_sha256"]:
                raise RuntimeError("Graph embedding cache changed; use a new work directory")
            embeddings = np.load(matrix_path, mmap_mode="r", allow_pickle=False)
            if list(embeddings.shape) != manifest["shape"]:
                raise RuntimeError("Graph embedding cache shape mismatch")
            self.cache_info = manifest | {"built_this_invocation": False}
        else:
            print(f"Building local graph embedding cache for {len(ids):,} triples (no API calls)")
            batches = []
            for offset in tqdm(range(0, len(ids), 1024), desc="caching graph embeddings"):
                texts = [f"{d['s_name']} {d['relation'].replace('_', ' ')} {d['o_name']}"
                         for d in self.all_edges[offset:offset + 1024]]
                batches.append(self.R.embed(texts))
            embeddings = np.concatenate(batches).astype(np.float32, copy=False)
            self.validate_embeddings(embeddings, len(ids))
            temp = matrix_path.with_name("graph_embeddings.tmp.npy")
            np.save(temp, embeddings, allow_pickle=False)
            temp.replace(matrix_path)
            manifest = {"inputs": expected, "matrix_sha256": sha256_file(matrix_path),
                        "shape": list(embeddings.shape), "bytes": embeddings.nbytes,
                        "build_seconds": time.perf_counter() - start}
            write_json(manifest_path, manifest)
            self.cache_info = manifest | {"built_this_invocation": True}
        self.validate_embeddings(embeddings, len(ids))
        self.embeddings = embeddings
        self.cache_info["load_or_build_seconds"] = time.perf_counter() - start

    @staticmethod
    def validate_embeddings(embeddings, count: int) -> None:
        if (embeddings.ndim != 2 or embeddings.shape[0] != count or embeddings.shape[1] == 0
                or embeddings.dtype != np.float32 or not np.isfinite(embeddings).all()
                or not np.allclose(np.linalg.norm(embeddings, axis=1), 1.0, atol=1e-3)):
            raise RuntimeError("Invalid graph embedding matrix")

    def begin_question(self) -> None:
        self.candidate_cache.clear()

    def select(self, *args, **kwargs):
        self.selection_reuse_seconds = 0.0
        return super().select(*args, **kwargs)

    def graph_candidates(self, seeds: set, qemb: np.ndarray, v: dict, selective: bool) -> list[tuple]:
        if self.embeddings is None:
            return super().graph_candidates(seeds, qemb, v, selective)
        key = (frozenset(seeds), v["hops"], selective, qemb.tobytes())
        if key in self.candidate_cache:
            candidates, seconds = self.candidate_cache[key]
            # Attribute shared ranking work to every variant, not only the first one.
            self.selection_reuse_seconds = seconds
            return candidates
        start = time.perf_counter()
        candidates = neighbourhood_edges(self.G, seeds, v["hops"], self.valid)
        if selective and candidates:
            if not np.isfinite(qemb).all():
                raise RuntimeError("Non-finite embeddings in graph selection")
            indices = [self.embedding_index[d["triple_id"]] for _, d in candidates]
            similarities = np.einsum("ij,j->i", self.embeddings[indices], qemb, optimize=False)
            candidates = [candidates[i] for i in sorted(
                range(len(candidates)), key=lambda i: (-similarities[i], candidates[i][0]))]
        self.candidate_cache[key] = candidates, time.perf_counter() - start
        return candidates

    def joint_fill(self, scored: list[tuple], triples: list[dict], cap: int, budget: int) -> list[tuple]:
        items, graph_used = [], 0
        for iid, _ in scored:
            kind, ref = iid.split("::", 1)
            if kind == "g":
                triple = triples[int(ref)]
                cost = self.g_cost(triple)
                if graph_used + cost <= cap and self.render(items + [("g", triple)])["evidence_tokens"] <= budget:
                    items.append(("g", triple))
                    graph_used += cost
                continue
            candidate = items + [("p", ref, self.R.by_id[ref]["text"])]
            if self.render(candidate)["evidence_tokens"] <= budget:
                items = candidate
                continue
            if budget - self.render(items)["evidence_tokens"] <= self.cfg["run"]["budget_tolerance"] * budget:
                break
            items = fit_joint(self.cfg, self, candidate, budget)
            break
        return items


T = TypeVar("T")
U = TypeVar("U")


def prefetch_one(function: Callable[[T], U], items: Iterable[T]) -> Iterator[tuple[T, U]]:
    source = iter(items)
    item = next(source, None)
    if item is None:
        return
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(function, item)
        while item is not None:
            result = future.result()
            following = next(source, None)
            if following is not None:
                future = pool.submit(function, following)
            yield item, result
            item = following


def prepare_question(cfg, builder, R, q, threshold, variants, plan, repeats, done, split, protocol_id):
    builder.begin_question()
    qid = q["question_id"]
    cands, _, b_ids, t_ret, t_rr = runner.b_selection(cfg, R, q["question"], threshold)
    tq = builder.render(builder.full(b_ids))["evidence_tokens"]
    t0 = time.perf_counter()
    qemb = R.embed([q["question"]], query=True)[0]
    t_embed = time.perf_counter() - t0
    conditions = runner.build_conditions(cfg, builder, q, cands, b_ids, tq, variants, plan, qemb)
    jobs = []
    rng = np.random.default_rng(stable_int(cfg["seed"], qid, "order"))
    for ci in rng.permutation(len(conditions)):
        c = conditions[ci]
        cond = f"{c['config']}:{c['variant']}:{c['mode']}"
        if all((qid, cond, run) in done for run in range(repeats)):
            continue
        t0 = time.perf_counter()
        if c["config"] in ("A", "C", "RAND", "UNF") and c["mode"] == "matched":
            graph_items = [item for item in c["items"] if item[0] == "g"]
            pids = [pid for pid, _ in cands] if c["config"] == "A" else b_ids
            c["items"] = matched_items(cfg, builder, pids, graph_items, tq)
        rendered = None if c["items"] is None else builder.render(c["items"])
        t_pack = time.perf_counter() - t0
        validate_context(cfg, c, rendered, b_ids, tq)
        joint = c["extra"].get("t_joint_rerank", 0.0)
        stages = {
            "t_retrieve": 0.0 if c["config"] == "0" else t_ret,
            "t_rerank": 0.0 if c["config"] in ("0", "A") else t_rr,
            "t_kg": c["t_kg"] - joint + (t_embed if c["config"] in ("C", "D", "UNF") else 0.0),
            "t_joint_rerank": joint, "t_pack": t_pack,
        }
        for run in range(repeats):
            if (qid, cond, run) in done:
                continue
            row = {
                "protocol_id": protocol_id, "question_id": qid, "split": split,
                "cond": cond, "config": c["config"], "variant": c["variant"], "mode": c["mode"],
                "run": run, "seed": cfg["seed"] + run, "T_q": tq, "B_passage_ids": b_ids,
                "reranker_saw_graph": c["config"] == "D", **stages,
            }
            row.update({k: v for k, v in (rendered or {
                "labels": {}, "contexts_full": [], "contexts_passages": [], "evidence_tokens": 0,
                "graph_tokens": 0, "passage_ids": [], "triple_ids": [], "triple_passage_ids": [],
            }).items() if k != "block"})
            jobs.append((row, rendered, cfg["seed"] + run))
    return jobs


def execution_plan(cfg: dict, plan: str, default_only: bool) -> tuple[list[str], dict]:
    default = runner.vname(cfg["kg"]["default_variant"])
    if plan == "dev-grid":
        grid = cfg["kg"]["grid"]
        variants = [runner.vname({"triples": t, "hops": h, "share": s})
                    for t in grid["triples"] for h in grid["hops"] for s in grid["share"]]
        return variants, {"0": False, "A": False, "D": False, "controls": False, "modes": ["matched"]}
    variants = [default]
    if plan == "test-main" and not default_only:
        selected = read_json(work(cfg, "runs", "dev", "selected_variants.json"))
        variants = sorted(set(variants + selected["variants"]))
    return variants, {"0": True, "A": True, "D": True, "controls": True, "modes": ["matched", "overhead"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", choices=["pilot", "dev-grid", "test-main"], default="pilot")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--default-only", action="store_true", help="Explicit exploratory test without grid selection")
    ap.add_argument("--calibrate-threshold", action="store_true")
    ap.add_argument("--prepare-graph-cache", action="store_true", help="Build the local embedding cache without API calls")
    args = ap.parse_args()
    if args.limit is not None and args.limit < 1:
        ap.error("--limit must be positive")
    cfg = load_config()
    protocol_id = verify_protocol(cfg)
    if len(set(cfg["models"][r] for r in ("generator", "verifier", "evaluator", "kg_extractor"))) != 4:
        raise RuntimeError("The four model roles must be distinct")
    qs = {q["question_id"]: q for q in read_jsonl(work(cfg, "questions_all.jsonl"))}
    if args.prepare_graph_cache:
        builder = BenchmarkBuilder(cfg, Retriever(cfg), load_graph(cfg))
        builder.prepare_embeddings()
        print(json.dumps(builder.cache_info, indent=2))
        return
    threshold_path = work(cfg, "runs", "dev", "rerank_threshold.json")
    if args.calibrate_threshold:
        if threshold_path.exists():
            print("Development threshold already frozen")
            return
        runner.calibrate(cfg, Retriever(cfg), qs)
        if read_json(threshold_path)["threshold"] is None:
            raise RuntimeError("Calibration found no development reference passages")
        return
    if not threshold_path.exists() or read_json(threshold_path)["threshold"] is None:
        raise RuntimeError("Calibrate the development reranker threshold first")
    threshold = read_json(threshold_path)["threshold"]
    variants, plan = execution_plan(cfg, args.plan, args.default_only)
    split = "test" if args.plan == "test-main" else "dev"
    ids = load_split(cfg, split)
    limit = args.limit if args.limit is not None else (5 if args.plan == "pilot" else None)
    ids = ids[:limit]
    repeats = cfg["run"]["repeats"]
    workers = cfg["run"].get("generator_workers", 1)
    if repeats < 1 or workers < 1:
        raise ValueError("repeats and generator_workers must be positive")
    if workers > 1 and not cfg["models"]["generator"].startswith("openai:"):
        raise ValueError("Parallel generation is only supported for hosted models")
    expected = runner.condition_keys(plan, variants, runner.vname(cfg["kg"]["default_variant"]))
    freeze_json(plan_path(cfg, split, args.plan), {
        "protocol_id": protocol_id, "question_ids": ids, "conditions": sorted(expected),
        "variants": variants, "repeats": repeats, "threshold": threshold,
        "exploratory_default_only": args.default_only,
    })
    log = work(cfg, "runs", split, "log.jsonl")
    previous = read_jsonl(log)
    if any(r.get("protocol_id") != protocol_id for r in previous):
        raise RuntimeError("Cannot mix protocols in an existing answer log")
    done = {(r["question_id"], r["cond"], r["run"]) for r in previous if r["status"] == "ok"}
    pending = [qid for qid in ids if any((qid, cond, run) not in done
                                        for cond in expected for run in range(repeats))]
    if not pending:
        complete_rows(cfg, split, args.plan)
        print("All planned answers already complete")
        return
    R = Retriever(cfg)
    t0 = time.perf_counter()
    G = load_graph(cfg)
    builder = BenchmarkBuilder(cfg, R, G)
    graph_load_seconds = time.perf_counter() - t0
    builder.prepare_embeddings()
    write_json(work(cfg, "runs", split, f"startup_{args.plan}.json"), {
        "graph_load_seconds": graph_load_seconds,
        "graph_embedding_cache": builder.cache_info,
        "graph_file_bytes": work(cfg, "kg", "graph.pkl").stat().st_size,
        "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024),
        "memory_scope": "startup whole-process high-water RSS; execution high-water recorded separately",
        "workers": workers, "offline_kg_cost_usd": None,
    })
    def prepare(qid):
        return prepare_question(cfg, builder, R, qs[qid], threshold, variants, plan,
                                repeats, done, split, protocol_id)

    prepared = (prefetch_one(prepare, pending) if cfg["run"].get("prefetch_questions", False)
                else ((qid, prepare(qid)) for qid in pending))
    execution_start = time.perf_counter()
    completed = False
    try:
        with closing(prepared), ThreadPoolExecutor(max_workers=workers) as pool:
            for qid, jobs in tqdm(prepared, total=len(pending), desc=f"{args.plan}/{split}"):
                futures = {pool.submit(generate, cfg, qs[qid], rendered, seed): row
                           for row, rendered, seed in jobs}
                failed = False
                for future in as_completed(futures):
                    row = futures[future]
                    try:
                        result = future.result()
                    except RuntimeError as exc:
                        result = {"status": "error", "error": str(exc), "t_generate": None}
                    row.update(result)
                    if row["status"] != "ok":
                        failed = True
                        logging.error("%s %s: %s", qid, row["cond"], row["error"])
                    row["t_total"] = (sum(row[k] for k in ("t_retrieve", "t_rerank", "t_kg", "t_joint_rerank", "t_pack"))
                                      + row["t_generate"]) if row["t_generate"] is not None else None
                    row["timestamp"] = dt.datetime.now().isoformat(timespec="seconds")
                    append_jsonl(log, [row])
                if failed:
                    raise RuntimeError(f"Generation failed for {qid}; successful rows saved. Resume after resolving the error.")
        completed = True
    finally:
        append_jsonl(work(cfg, "runs", split, "execution.jsonl"), [{
            "plan": args.plan, "status": "ok" if completed else "error",
            "wall_seconds_excluding_startup": time.perf_counter() - execution_start,
            "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024),
            "memory_scope": "whole-process high-water RSS, not isolated graph or GPU memory",
        }])
    complete_rows(cfg, split, args.plan)
    print("All planned answers complete; ready for grading")


if __name__ == "__main__":
    main()

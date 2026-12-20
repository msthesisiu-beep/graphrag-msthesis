"""Prepare the human-approved Release 19 benchmark for the local RAG pipeline."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import re
from collections import defaultdict
from pathlib import Path

from common import (load_config, ntok, norm_ws, read_json, read_jsonl,
                    sha256_file, work, write_json, write_jsonl)

prepare = importlib.import_module("01_prepare_data")


def stable_path_name(path: Path) -> str:
    return path.name


def evidence_text(ev: dict) -> str:
    return ev.get("source_text") or ev.get("heading_evidence_text") or ""


def find_evidence_passages(passage_list: list[dict], evidence: dict) -> list[str]:
    needle = norm_ws(evidence_text(evidence))
    if not needle:
        return []
    hits = []
    for passage in passage_list:
        if passage["spec"] != evidence["specification_number"]:
            continue
        if needle in norm_ws(passage["text"]):
            hits.append(passage["id"])
    return hits


def spec_files(root: Path, release: int, spec: str) -> list[Path]:
    directory = root / f"Rel-{release}" / "38_series"
    if not directory.is_dir():
        raise SystemExit(f"Missing TSpec Release 19 directory: {directory}")
    stem = spec.replace(".", "")
    if spec == "38.523-1":
        files = sorted(directory.glob("38523-1-j00*.md"))
    else:
        files = sorted(directory.glob(f"{stem}-j00*.md"))
    if not files:
        raise SystemExit(f"Missing corpus files for spec {spec}")
    return files


def chunk_spec(cfg: dict, spec: str, files: list[Path]) -> list[dict]:
    rows = []
    chunk_index = 0
    for file in files:
        raw = file.read_bytes()
        if raw.startswith(b"version https://git-lfs.github.com/spec/v1"):
            raise SystemExit(f"Git LFS placeholder: {file}")
        text = raw.decode("utf-8", errors="replace")
        try:
            from bs4 import BeautifulSoup
        except ImportError as exc:
            raise SystemExit("BeautifulSoup is required to parse the Release 19 HTML corpus") from exc
        soup = BeautifulSoup(text, "html.parser")
        for tag in soup(["script", "style"]):
            tag.decompose()
        body_text = re.sub(r"\s+", " ", soup.get_text(" ", strip=True)).strip()
        chunks = prepare.hard_split(cfg, body_text, cfg["corpus"]["max_tokens"])
        for chunk in chunks:
            chunk_index += 1
            pid = f"{spec.replace('.', '')}-V19.0.0-{file.stem}-p{chunk_index}"
            rows.append({
                "id": pid,
                "spec": spec,
                "version": "V19.0.0",
                "release": 19,
                "clause": file.stem,
                "clauses": [file.stem],
                "title": file.stem,
                "header": f"TS {spec} V19.0.0 ({file.name})",
                "source": str(file),
                "source_filename": file.name,
                "text": chunk,
                "n_tokens": ntok(cfg, chunk),
            })
    return rows


def split_questions(questions: list[dict], dev_fraction: float, seed: int,
                    exposed: set[str] | None = None) -> tuple[list[str], list[str]]:
    if not 0 < dev_fraction < 1:
        raise ValueError("dev_fraction must be between zero and one")
    exposed = exposed or set()
    groups = defaultdict(list)
    for q in questions:
        groups[(q["specification_number"], q["question_type"])].append(q["item_id"])
    dev, test = [], []
    for key in sorted(groups):
        ids = sorted(groups[key])
        n_dev = max(1, round(len(ids) * dev_fraction)) if len(ids) > 1 else 0
        ordered = sorted(ids, key=lambda qid: int(hashlib.sha1(f"{seed}|{qid}".encode()).hexdigest()[:8], 16))
        seen = [qid for qid in ordered if qid in exposed]
        unseen = [qid for qid in ordered if qid not in exposed]
        take = max(0, n_dev - len(seen))
        dev.extend(seen + unseen[:take])
        test.extend(unseen[take:])
    if not dev or not test:
        raise SystemExit("Benchmark split would be empty")
    return sorted(dev), sorted(test)


def reuse_prepared(cfg: dict, source: Path, data: dict, approved: list[dict],
                  preserve_split: bool = False) -> None:
    """Create a new split without rebuilding or modifying the archived assets."""
    target = work(cfg).resolve()
    source = source.resolve()
    if target == source or target.exists():
        raise SystemExit("Reuse requires a new, nonexistent work directory")
    benchmark = Path(cfg["paths"]["benchmark_json"])
    old = read_json(source / "split" / "FROZEN.json")
    if old["benchmark_sha256"] != sha256_file(benchmark):
        raise SystemExit("Source benchmark differs from the prepared assets")
    questions = read_jsonl(source / "questions_all.jsonl")
    if {q["question_id"] for q in questions} != {q["item_id"] for q in approved}:
        raise SystemExit("Prepared questions do not match all approved benchmark items")
    exposed = set(old.get("known_exposed_ids", []))
    exposure_files = {}
    for directory in [source, *(Path(p).resolve() for p in cfg["benchmark"].get("prior_work_dirs", []))]:
        for path in sorted(directory.glob("runs/*/log.jsonl")):
            exposed.update(r["question_id"] for r in read_jsonl(path))
            exposure_files[str(path)] = sha256_file(path)
    if preserve_split:
        dev, test = old["dev_ids"], old["test_ids"]
        if set(dev) & set(test) or set(test) & exposed:
            raise SystemExit("Cannot preserve a split with known test exposure or overlap")
        if set(dev) | set(test) != {q["item_id"] for q in approved}:
            raise SystemExit("Previous split does not cover the approved benchmark")
    else:
        dev, test = split_questions(approved, cfg["benchmark"]["dev_fraction"], cfg["seed"], exposed)
    assets = ["passages.jsonl", "questions_all.jsonl", "corpus_manifest.json", "benchmark", "index", "kg"]
    hashes = {}
    for name in assets:
        path = source / name
        if not path.exists():
            raise SystemExit(f"Missing reusable asset: {path}")
        for file in (sorted(path.rglob("*")) if path.is_dir() else [path]):
            if file.is_file():
                hashes[str(file.relative_to(source))] = sha256_file(file)
    target.mkdir(parents=True)
    for name in assets:
        (target / name).symlink_to(source / name, target_is_directory=(source / name).is_dir())
    (target / "split").mkdir()
    for split, ids in (("dev", dev), ("test", test)):
        (target / "split" / f"{split}_ids.txt").write_text("\n".join(ids) + "\n")
    write_json(target / "split" / "FROZEN.json", {
        "protocol": cfg["benchmark"].get("protocol", "human-r19-v2"),
        "benchmark_sha256": sha256_file(benchmark),
        "revision": data.get("revision"), "dev_ids": dev, "test_ids": test,
        "known_exposed_ids": sorted(exposed), "exposure_logs": exposure_files,
        "source_work_dir": str(source), "asset_sha256": hashes,
        "parent_split_sha256": sha256_file(source / "split" / "FROZEN.json"),
        "preserved_split": preserve_split,
        "human_gate": "Approved items in source benchmark; no new manual audit claimed",
        "status": "adapted exploratory protocol; not original Release 17 TeleQnA",
        "limitations": [
            "Prior exposure recorded from available run logs, not a guarantee of unseen questions",
            "Reused coarse corpus includes curated benchmark evidence passages",
            "Historical KG billing and memory usage are unavailable, not zero",
            "Clause-aware rechunking and independent manual graph audit remain outstanding",
        ],
    })
    print(json.dumps({"work_dir": str(target), "dev": len(dev), "test": len(test),
                      "known_exposed": len(exposed), "assets": "reused without copying"}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--reuse-work-dir", type=Path)
    parser.add_argument("--preserve-split", action="store_true",
                        help="Keep an existing split only when its test questions have no logged exposure")
    args = parser.parse_args()

    cfg = load_config()
    benchmark_path = Path(cfg["paths"].get("benchmark_json", "Benchmark_dataset.json"))
    data = json.loads(benchmark_path.read_text())
    approved = [item for item in data["items"]
                if item.get("verdict") == "Approved"
                and item.get("release") == "Release 19"]
    if args.limit:
        approved = approved[:args.limit]
    if args.reuse_work_dir:
        return reuse_prepared(cfg, args.reuse_work_dir, data, approved, args.preserve_split)
    if args.preserve_split:
        parser.error("--preserve-split requires --reuse-work-dir")
    if work(cfg, "split", "FROZEN.json").exists():
        raise SystemExit("Frozen split exists; use a new work_dir instead of overwriting it")

    root = Path(cfg["paths"]["tspec_dir"])
    passages = []
    manifest_files = []
    for spec in cfg["corpus"]["specs"]:
        files = spec_files(root, 19, spec)
        passages.extend(chunk_spec(cfg, spec, files))
        for file in files:
            manifest_files.append({
                "spec": spec,
                "file": str(file),
                "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
            })

    by_evidence = {}
    questions = []
    for item in approved:
        gold_ids = set()
        evidence_rows = []
        for ev in item["evidence"]:
            ev_id = ev["evidence_id"]
            hits = find_evidence_passages(passages, ev)
            if not hits:
                # Preserve curated evidence even if markdown chunking or file text changed.
                pid = f"{ev['specification_number'].replace('.', '')}-EV-{ev_id}"
                passage = {
                    "id": pid,
                    "spec": ev["specification_number"],
                    "version": f"V{ev['specification_version']}",
                    "release": 19,
                    "clause": ev.get("clause", ""),
                    "clauses": [ev.get("clause", "")] if ev.get("clause") else [],
                    "title": ev.get("section_name", ""),
                    "header": f"TS {ev['specification_number']} V{ev['specification_version']} clause {ev.get('clause', '')}",
                    "source": ev.get("canonical_source_path", ""),
                    "source_filename": ev.get("source_filename", ""),
                    "text": evidence_text(ev),
                    "n_tokens": ntok(cfg, evidence_text(ev)),
                    "evidence_id": ev_id,
                }
                passages.append(passage)
                hits = [pid]
            gold_ids.update(hits)
            evidence_rows.append({
                "evidence_id": ev_id,
                "passage_ids": hits,
                "clause": ev.get("clause"),
                "source_text": evidence_text(ev),
                "source_sha256": ev.get("source_sha256"),
                "canonical_pdf_sha256": ev.get("canonical_pdf_sha256"),
            })
            by_evidence[ev_id] = evidence_rows[-1]

        questions.append({
            "question_id": item["item_id"],
            "category": item["question_type"],
            "question_type": item["question_type"],
            "dataset": "human_benchmark_r19",
            "specification_number": item["specification_number"],
            "release_tag": 19,
            "question": item["question"],
            "reference_answer": item["reference_answer"],
            "required_facts": item["required_answer_facts"],
            "rubric": item["rubric"],
            "retrieval_relevance": item["retrieval_relevance"],
            "evidence": evidence_rows,
            "reference_passage_ids": sorted(gold_ids),
            "answer": None,
            "options": [],
        })

    dev_ids, test_ids = split_questions(approved, cfg["benchmark"]["dev_fraction"], cfg["seed"])

    w = work(cfg)
    w.mkdir(parents=True, exist_ok=True)
    write_jsonl(w / "passages.jsonl", passages)
    write_jsonl(w / "questions_all.jsonl", questions)
    w.joinpath("benchmark").mkdir(parents=True, exist_ok=True)
    w.joinpath("benchmark", "question_log.csv").write_text(
        "question_id,spec,question_type,reference_passage_ids\n"
        + "".join(
            f"{q['question_id']},{q['specification_number']},{q['question_type']},"
            f"{';'.join(q['reference_passage_ids'])}\n"
            for q in questions
        )
    )
    w.joinpath("split").mkdir(parents=True, exist_ok=True)
    w.joinpath("split", "dev_ids.txt").write_text("\n".join(dev_ids) + "\n")
    w.joinpath("split", "test_ids.txt").write_text("\n".join(test_ids) + "\n")
    split_doc = {
        "benchmark": str(benchmark_path),
        "benchmark_sha256": hashlib.sha256(benchmark_path.read_bytes()).hexdigest(),
        "revision": data.get("revision"),
        "filter": data.get("filter"),
        "approved_items": len(approved),
        "dev_ids": dev_ids,
        "test_ids": test_ids,
        "human_gate": "Approved items in source benchmark",
        "gate_passed": True,
        "skip_gate": False,
    }
    write_json(w / "split" / "FROZEN.json", split_doc)
    write_json(w / "corpus_manifest.json", {
        "release": 19,
        "specs": cfg["corpus"]["specs"],
        "passages": len(passages),
        "questions": len(questions),
        "files": manifest_files,
    })
    print(json.dumps({
        "approved": len(approved),
        "passages": len(passages),
        "dev": len(dev_ids),
        "test": len(test_ids),
        "work_dir": str(w),
    }, indent=2))


if __name__ == "__main__":
    main()

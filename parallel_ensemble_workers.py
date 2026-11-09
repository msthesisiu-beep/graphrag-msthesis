#!/usr/bin/env python3
"""Parallel ensemble judge workers: Qwen, Llama, Gemma2 scoring in parallel."""
import sys
sys.path.insert(0, '.github/skills/thesis-ollama-kg-rag/scripts')

import hashlib
import json
import time
from pathlib import Path
from multiprocessing import Pool, cpu_count
import importlib

from common import load_config, ollama_client, read_jsonl, append_jsonl, work

review = importlib.import_module("16_ensemble_review_synthetic")

cfg = load_config()
work_dir = Path('work_tspec17/ai_experiments/d17db0fc5228e904')
raw_path = work_dir / "ensemble" / "raw.jsonl"

# Load all questions and passages once
questions_all = list(read_jsonl(work_dir / "questions_all.jsonl"))
passages = {p["id"]: p for p in read_jsonl(Path('work_tspec17') / "passages.jsonl")}

def score_single_question(args):
    """Score one question for one judge model."""
    model, question, work_dir_str = args
    
    work_dir = Path(work_dir_str)
    raw_path = work_dir / "ensemble" / "raw.jsonl"
    
    # Load existing records (this process's view)
    existing = {}
    try:
        for r in read_jsonl(raw_path):
            existing[(r["question_id"], r["model"])] = r
    except:
        pass
    
    # Skip if already scored
    if (question["question_id"], model) in existing:
        return None
    
    # Reconstruct prepared question format
    cites = question.get("citations", [{}])
    passage_id = cites[0].get("passage_id", "")
    passage = passages.get(passage_id, {})
    
    source_dataset = question.get("dataset", "teleqna")
    
    # Compute input_sha256 (required by score_judge)
    options = question["options"]
    answer = question["answer"]
    source = f"{cites[0].get('spec', '3GPP')} {cites[0].get('version', '')} clause {cites[0].get('clause', '')}"
    passage_text = passage.get("text", "")
    
    input_sha256 = hashlib.sha256(json.dumps(
        [question["question"], options, answer, source, passage_text],
        ensure_ascii=False,
    ).encode()).hexdigest()
    
    # Format passage as string (not dict) for validate_judgment to work correctly
    passage_str = f"[{passage.get('header', passage_id)}]\n{passage_text}"
    
    prepared_q = {
        "question_id": question["question_id"],
        "source": source_dataset,
        "question": question["question"],
        "options": options,
        "answer": answer,
        "passage": passage_str,
        "input_sha256": input_sha256,
    }
    
    # Score with this model
    try:
        client = ollama_client(cfg)
        result = review.score_judge(cfg, client, prepared_q, model)
        return result
    except Exception as e:
        return {
            "question_id": question["question_id"],
            "model": model,
            "status": "error",
            "error": str(e)
        }

def parallel_score():
    """Score all questions for all 3 judges in parallel."""
    judges = ["qwen2.5:7b-instruct", "llama3.1:8b", "gemma2:9b"]  # Replaced mistral-nemo with gemma2
    
    # Build task list: (judge, question) pairs
    tasks = []
    for judge in judges:
        for question in questions_all:
            tasks.append((judge, question, str(work_dir)))
    
    print(f"Starting parallel scoring: {len(tasks)} tasks ({len(questions_all)} questions × {len(judges)} judges)")
    print(f"Using {cpu_count()} processes")
    
    # Score in parallel
    with Pool(processes=min(3, cpu_count())) as pool:
        results = []
        for idx, result in enumerate(pool.imap_unordered(score_single_question, tasks), 1):
            if result:
                results.append(result)
                
                # Append to file (thread-safe with append mode)
                try:
                    append_jsonl(raw_path, [result])
                except:
                    pass
                
                if idx % 50 == 0:
                    pct = 100 * idx / len(tasks)
                    ok_count = sum(1 for r in results if r.get("status") == "ok")
                    err_count = sum(1 for r in results if r.get("status") != "ok")
                    print(f"Progress: {idx}/{len(tasks)} ({pct:.0f}%) | OK: {ok_count} | Errors: {err_count}", flush=True)
    
    print(f"Parallel scoring complete: {len(results)} new results")

if __name__ == "__main__":
    parallel_score()

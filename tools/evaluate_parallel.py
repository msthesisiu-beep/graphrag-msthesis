#!/usr/bin/env python3
"""Run 08_evaluate.py unchanged, but let RAGAS send several judge requests at once.

08_evaluate.py fixes RunConfig(max_workers=1). This wrapper overrides only max_workers
(prompts, models, metrics, seed and temperature are untouched), so the hashed skill
script stays byte-identical. Pair it with OLLAMA_NUM_PARALLEL >= RAGAS_WORKERS.

  RAGAS_WORKERS=4 python tools/evaluate_parallel.py --split test --ragas --judge-triples
"""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / ".github/skills/thesis-ollama-kg-rag/scripts"))

import langchain_ollama  # noqa: E402
import ragas  # noqa: E402

WORKERS = int(os.environ.get("RAGAS_WORKERS", "4"))
_RunConfig = ragas.RunConfig


def run_config(*args, **kwargs):
    kwargs["max_workers"] = WORKERS
    return _RunConfig(*args, **kwargs)


class JsonChatOllama(langchain_ollama.ChatOllama):
    """gemma2 otherwise wraps answers in markdown fences and echoes the schema, which RAGAS cannot parse."""

    def __init__(self, **kwargs):
        kwargs.setdefault("format", "json")
        super().__init__(**kwargs)


ragas.RunConfig = run_config  # 08_evaluate imports RunConfig from ragas at call time
langchain_ollama.ChatOllama = JsonChatOllama  # likewise imported inside ragas_scores()


def restrict_ragas(evaluate_module) -> None:
    """Score RAGAS only for RAGAS_CONDITIONS (comma-separated cond keys); other rows stay empty."""
    wanted = {c for c in os.environ.get("RAGAS_CONDITIONS", "").split(",") if c}
    if not wanted:
        return
    original = evaluate_module.ragas_scores

    def ragas_scores(cfg, rows, qs, cache_path):
        return original(cfg, [r for r in rows if r["cond"] in wanted], qs, cache_path)

    evaluate_module.ragas_scores = ragas_scores
    print(f"RAGAS restricted to {sorted(wanted)}", flush=True)


if __name__ == "__main__":
    evaluate = importlib.import_module("08_evaluate")
    restrict_ragas(evaluate)
    sys.argv = ["08_evaluate.py", *sys.argv[1:]]
    print(f"RAGAS max_workers={WORKERS}", flush=True)
    evaluate.main()

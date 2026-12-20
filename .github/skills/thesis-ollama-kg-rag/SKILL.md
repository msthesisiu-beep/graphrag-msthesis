---
name: thesis-ollama-kg-rag
description: Execute, verify and report the final human-validated-source Release 19 RAG versus KG-RAG benchmark, preserving its frozen protocol and archived experiments.
---

# Final benchmark workflow

The active experiment is `human-r19-v3`, using `Benchmark_dataset.json` and
`thesis_config_benchmark_r19_v3.yaml`. Read the root [README](../../../README.md)
for the final methods, dataset, results and limitations.

The Git snapshot contains code, benchmark data, compact reports and thesis
documents, not the full corpus/index/KG assets or raw logs. A fresh clone supports
`--test`; verification, report regeneration and resumption require the matching
full frozen local experiment described in the README.

## Invariants

- Preserve the original source and exact frozen 95-development / 371-test split.
- Do not modify hashed scripts, assets or configuration for the completed run.
  This includes worker count, models and reasoning settings.
- Default matched C versus B is the primary comparison. Selected C and overhead
  variants remain separate planned comparisons.
- C preserves B's passage order; only D jointly reranks passages and graph.
- Matched evidence must not exceed B's budget and must be within 5% below it.
- Failed grades are not zero scores. All planned successful answers and grades
  must exist before publishing final statistics.
- Do not start simultaneous writers against the same work directory.
- Never rebuild corpus/index/KG assets inside the frozen completed directory.

## Entry point

From the repository root in the existing Python environment:

```bash
bash scripts/run_benchmark_r19.sh --verify
bash scripts/run_benchmark_r19.sh --report
bash scripts/run_benchmark_r19.sh --test
```

These are offline. No arguments show help. `PYTHON` can override `python3`.
Explicit `--run` resumes all stages; `--grade` retries test grading only.
Those modes require user-provided API credentials and can incur charges.
The launcher initializes the tokenizer on the main thread before parallel grading.

## Layout and provenance

Frozen implementation remains in this skill's `scripts/` directory. Retain
`01_prepare_data.py` and `07_run_configs.py`: they are imported dependencies.
`02_build_indexes.py` and `06_build_kg.py` are retained supporting builders.
The default asset configuration links to the root v3 configuration.

`work_benchmark_r19_v3/` contains materialized copies of all final assets and no
longer relies on earlier work directories. Original provenance paths remain in
immutable manifests. The relocation map, original documentation, legacy code,
datasets and results live in `backup/legacy-2026-12-20/`.

## Reporting

Quality reports and paired statistics are under `work_benchmark_r19_v3/runs/test/`.
Use the separate `23_cost_benchmark.py` outputs (`cost_*.json/csv`) for monetary
estimates. Frozen monetary columns remain blank; do not alter original pricing
to force them to populate. Cache writes replace ordinary input charges for their
token partition; reasoning is already included in completion tokens.
Unknown usage and historical construction costs remain unknown, not zero.

This is a Release 19 free-form adaptation, not the original Release 17 TeleQnA
protocol. Human-approved questions do not imply manual validation of model
answers or grades. Report single-repeat, cached/concurrent timing, proxy-tokenizer,
coarse-corpus and outstanding manual-audit limitations. Do not select a new
primary hypothesis based on observed test results.

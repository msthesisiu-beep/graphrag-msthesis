# AI-Triaged Exploratory Experiment — Tracking Log

Last updated: 2026-11-18

> **Scope:** These are exploratory results from an AI-only review. They are **not** human-validated
> thesis results. No human-review gate has passed, and AI votes are never written into
> `manual_supported`, `manual_confidence` or `reviewer_notes`.

## 1. Current status

| Item | Value |
|---|---|
| Active run | `work_tspec17/ai_experiments/d17db0fc5228e904/` |
| Started | 2026-11-18 |
| Current stage | `ensemble` (see active run's `status.json`) |
| Judge records saved | 350 latest records; 63 failed (Qwen quote/evidence/schema validation); all 577 questions remain incomplete |
| Estimated time | ~3.5–4 h for the ensemble stage; KG, dev-grid, 452-question test and RAGAS stages take many more hours |
| Completed? | **No** |

### How to check progress
```bash
cat work_tspec17/ai_experiments/d17db0fc5228e904/status.json
cat work_tspec17/ai_experiments/d17db0fc5228e904/ensemble/report.json   # refreshed every 10 questions
```

### How to resume after interruption or failure
Rerun the same command from the repository root. Successful per-item work (judge votes, KG
extraction/verification, run records, RAGAS scores) is skipped. Failed or invalid items are retried.
```bash
/opt/miniconda3/envs/hybrid_graphs_py311/bin/python -u .github/skills/thesis-ollama-kg-rag/scripts/17_run_ai_experiment.py
```
The runner refuses to resume if any input file, script or model digest has changed since preparation
(`experiment_manifest.json`). A code change requires a newly prepared workspace with a new hash.
Do not run another local Ollama pipeline at the same time.

## 2. Dataset prepared

| Item | Count |
|---|---:|
| TeleQnA (automatically verified, 4 or 5 options) | 350 |
| Synthetic (automatically verified, 4 options) | 227 |
| Duplicates removed (normalized text) | 1 |
| **Unique candidates** | **577** |
| Development / test split | 125 / 452 |

- The split is seeded and stratified by dataset and specification. It is immutable and hashed in
  `split/EXPLORATORY_SPLIT.json`. No thesis `FROZEN.json` or human gate scores are created.
- Questions used in earlier pilot runs (71) and the five rubric-development questions are forced into
  **dev** to avoid test leakage. This is why dev is 125 rather than ~115.
- All candidates stay in the experiment regardless of ensemble outcome. Agreement subgroups are
  diagnostic only.
- Semantic near-duplicates were **not** checked.

## 3. Pipeline stages, in order (`17_run_ai_experiment.py`)

1. `ensemble`: Qwen, Llama, then Mistral review every question blind, without the answer key. Runs model by model.
2. `kg-extract` → `kg-verify` → `kg-build`: mistral-nemo extracts triples, Llama verifies them. An empty graph aborts the run.
3. `calibration`: reranker threshold set from dev only.
4. `determinism`: 30 dev questions. If nondeterministic, repeats are set to 3.
5. `dev-grid` → completeness check → `evaluate-dev` → `select-variants`.
6. `test-main` → completeness check → `evaluate-test` with RAGAS (gemma2:9b) and triple relevance.
7. `statistics`: exploratory McNemar or Wilcoxon on per-question means, Holm-corrected.
8. `final-validation-and-report`: fails if runs, RAGAS scores or triple judgements are missing, provenance fails, answers are invalid or truncated, or a token budget is exceeded.

Final outputs: `reports/test/EXPLORATORY_REPORT.{md,json}`, `condition_summary.csv`,
`by_dataset.csv`, `by_ensemble_recommendation.csv`, `runs/test/statistical_tests.{json,csv}`.

## 4. What happened (chronological)

1. **Pipeline audit.** The default work directory `work_tspec17` had 733 TeleQnA questions processed:
   351 included and 382 excluded. It had no human review scores, no frozen split, an empty KG and no
   test runs. The human-gated runner `scripts/run_full_pipeline.sh` references `04_manual_review.py`
   and `05_split.py`, which do not exist. The earlier 759-record result is from **`pilot20/`**
   (69 questions × 11 conditions), not a full thesis run.
2. **Models.** Pulled `gemma2:9b` and `nomic-embed-text` for RAGAS.
3. **First synthetic ensemble (v1).** All 227 synthetic questions, 681 votes. Fleiss' κ = −0.34, gate
   failed. 206 were flagged and 21 showed no issue. Saved as `synthetic/questions_review_ensemble.csv`.
4. **Disagreement diagnosis.** Qwen labelled 185/227 as "partial", while Llama labelled all as
   yes/direct/high. Causes found: no shared rubric, option-number versus option-text mismatches, and
   no evidence requirement.
5. **v2 reviewer (`16_ensemble_review_synthetic.py`).**
   - Explicit label definitions.
   - Exact selected-option text and a verbatim quote, checked against the passage.
   - Assessment of all options, plus `supported_options`; more than one supported option must be marked partial/low.
   - One logged correction attempt; truncated responses count as errors.
   - Versioned output by protocol hash.
6. **Measured v2 effect (5 questions, same complete items).**
   - Answerability agreement: 0.67 → 0.67.
   - Answer agreement: 0.50 → 0.50.
   - **No measurable agreement improvement.**
   - Controls: unsupported-evidence questions were correctly rejected. The ambiguous case was flagged by all three judges only after correction.
7. **Five-option bug fixed.** 232 TeleQnA questions have five options, but the reviewer had assumed four.
   The prompt and schema are now built per question. The partial 227-question synthetic run was stopped
   and superseded.
8. **Live five-option controls** (saved in `validation_controls.json`):
   - **Unique answer:** Qwen and Llama correctly chose option 5; Mistral chose 4.
   - **Ambiguous question:** Qwen and Llama correctly flagged it after correction; Mistral wrongly answered "yes" with option 1.
   - These Mistral errors are retained and reported. The review method is **not** validated.
9. **User decision.** A separately labelled AI-only experiment was chosen instead of pausing for human review.
10. **Launched** the 577-question run on 2026-11-14 at 19:03 IST. 39 of 39 regression tests passed.
    Indexes (9,695 passages), the MPS retriever and the reranker were verified.

## 5. Files

| File | Purpose |
|---|---|
| `.github/skills/thesis-ollama-kg-rag/scripts/16_ensemble_review_synthetic.py` | v2 blind judge, validation, correction and agreement report |
| `.github/skills/thesis-ollama-kg-rag/scripts/17_run_ai_experiment.py` | Isolated exploratory runner from preparation to report |
| `.github/skills/thesis-ollama-kg-rag/scripts/test_ensemble_review_synthetic.py`, `test_ai_experiment.py` | Regression tests |
| `.github/skills/thesis-ollama-kg-rag/SKILL.md` | Documents both workflows |
| `work_tspec17/synthetic/questions_review_enriched.csv` | **Original human sheet, unchanged** (SHA256 `a9c83a0e…d3a3`) |
| `work_tspec17/synthetic/questions_review_ensemble.csv` | v1 AI review (κ = −0.34), historical |
| `work_tspec17/synthetic/ensemble-review-v2/*/` | v2 small-sample runs and controls, historical |
| `work_tspec17/ai_experiments/5f9c531a01d24ae3/` | Superseded preparation (before model batching), unused |

Pre-existing uncommitted edits that are not part of this work and must not be reverted:
`04_ensemble_validation.py`, `test_generate_questions.py`, `README.md`.
Nothing has been committed.

## 6. Interim ensemble findings (21:45 IST, partial; Mistral 197/577)

- All three judges valid on 143/577 questions: κ(answerability) = 0.25 (gate 0.60 not met).
  133 flagged, 10 no-issue; majority answer = key on 32, differs on 103, split on 8.
- **TeleQnA: judges mostly abstain** (selected 0): Qwen 227/293, Llama 194/324, Mistral 123/175.
  They rarely contradict the key: when they answer, they match it Qwen 91%, Llama 78%, Mistral 60%.
  Cited TeleQnA evidence often does not support a unique answer, or the judges are strict. Neither is verified.
- **Synthetic:** mostly answerable. Llama 80% and Qwen 69% blind key-match (88% and 94% when answering).
- Mistral is the weakest judge: 60% key-match when answering, 23% invalid.

## 7. Known limitations and open items

- Judge models overlap with the generator (Qwen) and the prior verifier (Llama), so votes are not independent.
- About 19% of Qwen votes are invalid so far, mostly missing or non-verbatim quotes. These are retried on rerun.
- `README.md` claims κ = 0.78 and validated results from the pilot. Those are not supported by the
  current actual-workspace evidence and should be reconciled before thesis submission.
- A human-validated benchmark still needs real reviews and the missing gate/split scripts.

## 8. Next check
The prior run `029fbc09ec18ba02` is preserved but cannot be resumed with the currently installed
`gemma2:9b` and `nomic-embed-text` digests. The runner created the active run above with a new
manifest. Check its `status.json`; rerun the resume command above if interrupted. When it shows
`"stage": "complete", "completed": true`, read its `reports/test/EXPLORATORY_REPORT.md`.

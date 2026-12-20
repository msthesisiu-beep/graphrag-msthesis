# Final Release 19 Benchmark: RAG vs. KG-Augmented RAG

This workspace contains the completed, human-validated-source benchmark experiment
comparing standard RAG and post-rerank knowledge-graph augmentation on 3GPP
Release 19 specifications 38.104, 38.523-1 and 38.799.

**Status:** 466 approved questions, with a frozen **95 development / 371 test**
split. All **4,823 test answers and grades** are complete across 13 conditions.
This is an adapted free-form benchmark, not the original Release 17 TeleQnA
multiple-choice protocol. Human approval of the source questions is not a claim
that generated answers or automated grades were manually validated.

## Research contributions

The benchmark dataset is an original research contribution of the thesis author,
alongside the controlled pipeline and its empirical evaluation.
[Benchmark_dataset.json](Benchmark_dataset.json) contains **466 human-approved
Release 19 questions**, with reference answers, required-answer facts, grading
rubrics and source-evidence links. The prepared representation and frozen
**95-development / 371-test** partition make this contribution reusable and
auditable. The source remains byte-for-byte unchanged.

The other contributions are the controlled comparison of post-rerank graph
augmentation against a reranked baseline, matched/overhead evidence policies,
graph-selection controls, and transparent quality, latency and cost reporting.
The dataset contribution is distinct from the experimental finding: matched
post-rerank KG did not demonstrate an improvement over B.

## Git publication scope

This repository publishes the final code, approved benchmark, prepared questions,
split/protocol manifests, compact development/test reports (including
question-level metrics), and the updated
[Word thesis](Sudalai_Rajabhupati_Kuthalingam_92200279_Master_Thesis.docx) and
[PDF thesis](Sudalai_Rajabhupati_Kuthalingam_92200279_Master_Thesis.pdf).

Raw answer/grade logs, API usage ledgers, corpus passages, indexes, KG binaries,
embedding caches, credentials and local backups are **not included** in this Git
snapshot. They remain in the original local workspace. A fresh clone can inspect
the published results and run the offline regression tests, but **cannot run
`--verify`, `--report` or resume the completed experiment from these compact files
alone**. Those modes require the matching full frozen assets and logs; do not
rebuild replacements inside the completed experiment directory. References to
excluded assets and backups below describe the full local workspace.

## Final workspace

| Path | Purpose |
| --- | --- |
| [Benchmark_dataset.json](Benchmark_dataset.json) | Original human-validated source, retained byte-for-byte |
| [thesis_config_benchmark_r19_v3.yaml](thesis_config_benchmark_r19_v3.yaml) | Frozen experiment settings |
| [scripts/run_benchmark_r19.sh](scripts/run_benchmark_r19.sh) | Single supported entry point |
| [.github/skills/thesis-ollama-kg-rag/scripts](.github/skills/thesis-ollama-kg-rag/scripts) | Frozen implementation, supporting builders, offline tests, verification and cost reporting |
| [work_benchmark_r19_v3](work_benchmark_r19_v3) | Final prepared dataset, corpus, indexes, KG, caches, usage and results |
| [pricing_benchmark_openai.yaml](pricing_benchmark_openai.yaml) | Separate cache-aware pricing assumptions |
| [backup/legacy-2026-12-20](backup/legacy-2026-12-20) | Archived older pipelines, datasets, results, documentation and relocation manifest |

The original script names and location are intentional: the experiment hashes its
implementation. `01_prepare_data.py` and `07_run_configs.py` remain because the
final pipeline imports them; `02_build_indexes.py` and `06_build_kg.py` are retained
supporting builders, not alternative active experiments. Do not rebuild assets in
the completed work directory.

The final directory now contains real copies of the six formerly linked asset
paths (questions, passages, corpus manifest, benchmark, indexes and KG).
It does **not** depend on archived work directories. Frozen provenance retains
original historical paths; the backup manifest records their relocation.

## Commands

Run from the repository root in the existing Python environment. For a fresh
environment, install the dependencies in
[requirements.txt](.github/skills/thesis-ollama-kg-rag/scripts/requirements.txt)
before running the tests. Verification/reporting examples below require the
**full local frozen experiment**, not only the compact Git snapshot.

```bash
conda activate hybrid_graphs_py311

# Offline: verify frozen inputs/code and complete saved answers, grades and reports.
bash scripts/run_benchmark_r19.sh --verify

# Offline: refresh statistics and cache-aware cost reports from saved outputs.
bash scripts/run_benchmark_r19.sh --report

# Offline regression tests; no hosted API requests.
bash scripts/run_benchmark_r19.sh --test
```

Alternatively, set `PYTHON=/path/to/python` for the launcher. Its default is
`python3`; the previous machine-specific interpreter path is no longer hardcoded.
Dependencies are listed in
[requirements.txt](.github/skills/thesis-ollama-kg-rag/scripts/requirements.txt).
The completed report/verification workflow does not require access to the external
TSpec source directory. Fresh corpus preparation does require the source files
configured in `paths.tspec_dir`.

Paid/resumable modes require `OPENAI_API_KEY` to be exported in your terminal:

```bash
# Resume the entire frozen workflow, skipping valid cached answers and grades.
bash scripts/run_benchmark_r19.sh --run

# Retry only missing/failed test grades, then refresh reports.
bash scripts/run_benchmark_r19.sh --grade
```

**Running with no arguments now shows help, not a paid run.** Only run one writer
per work directory. Grading failures stop the launcher before publishing a new
summary; rerun `--grade` to retry unresolved test grades.

The paid workflow is: development threshold calibration -> five-question pilot ->
18-variant development grid -> development selection -> test generation ->
test grading -> statistics -> separate cost reports.
Tokenizer initialization remains on the main thread before parallel grading.

### Pipeline stages and completion

| Stage | Purpose | Completed output |
| --- | --- | --- |
| Source preparation | Preserve approved questions, facts, rubrics and evidence links | 466 prepared records |
| Split freeze | Preserve development/test IDs and prior-exposure metadata | 95 development / 371 test |
| Threshold calibration | Fifth percentile of development reference-passage reranker scores | Threshold 0.9954439402 from 103 scores |
| Pilot | Check generation and grading across the initial condition set | 5 questions, 55 answers and grades |
| Development grid | Compare 18 matched C settings plus B | 95 questions, 1,805 answers and grades |
| Development selection | Highest mean fact coverage; ties: tokens, latency, name | `t5-h2-g20` |
| Final evaluation | Evaluate the frozen 13-condition test plan | 371 questions, 4,823 answers and grades |
| Reporting | Paired statistics and separately priced usage | Published quality, latency and cost tables |

The completed local corpus has **9,416 passages** and the reused graph has
**13,868 nodes / 27,006 edges**. These are asset counts, not evidence of independent
manual graph validation. Corpus/index/KG construction is a separate preparation
stage; the final launcher intentionally does not rebuild those assets.

## Dataset and reproducibility

### Author-contributed benchmark

The approved export has revision **378** and contains the following fields.
The dataset itself is preserved rather than rewritten to fit the reported scores.

| Field group | Source fields | Purpose |
| --- | --- | --- |
| Identity and scope | `item_id`, `specification_number`, `release`, `version` | Trace a question to its standards context |
| Question and reference | `question_type`, `question`, `reference_answer` | Define the free-form QA task |
| Scoring criteria | `required_answer_facts`, `rubric` | Specify the facts expected in a correct answer |
| Supporting evidence | `retrieval_relevance`, `evidence`, `table_context` | Preserve evidence links and relevant table context |
| Review provenance | `revision_flags`, `initial_review_status`, `verdict`, `review` | Retain source-review decisions; all exported verdicts are `Approved` |

| Release 19 specification | Approved questions | Development | Test |
| --- | ---: | ---: | ---: |
| 38.104 | 87 | 20 | 67 |
| 38.523-1 | 338 | 67 | 271 |
| 38.799 | 41 | 8 | 33 |
| **Total** | **466** | **95** | **371** |

The preparation stage maps these records to `question_id`, `required_facts` and
`reference_passage_ids` in the JSONL representation. The split is fixed, not
recreated each time a report is run. The 31 previously exposed IDs recorded in
available logs are in development; this does not guarantee that all test items
were unseen during model training or other unlogged activity.

Dataset reuse should credit the thesis author's benchmark contribution and retain
source attribution. This benchmark is an adaptation, not the original TeleQnA
dataset. Underlying standards and third-party source material retain their own
rights; contribution credit does not grant additional redistribution rights.

### Provenance artefacts

- [questions_all.jsonl](work_benchmark_r19_v3/questions_all.jsonl): the 466 prepared
  approved questions, including reference answers, fact rubrics and evidence IDs.
- [split/FROZEN.json](work_benchmark_r19_v3/split/FROZEN.json): source/asset hashes,
  exact development/test IDs, recorded prior exposure and limitations.
- [split/dev_ids.txt](work_benchmark_r19_v3/split/dev_ids.txt) and
  [split/test_ids.txt](work_benchmark_r19_v3/split/test_ids.txt): exact partition.
- [runs/protocol.json](work_benchmark_r19_v3/runs/protocol.json): frozen config,
  split and implementation hashes.
- [corpus_manifest.json](work_benchmark_r19_v3/corpus_manifest.json),
  [passages.jsonl](work_benchmark_r19_v3/passages.jsonl) and
  [kg](work_benchmark_r19_v3/kg): source and graph provenance.

Do not edit the source dataset, frozen scripts, configuration, split or raw logs
to improve these results. A changed scientific protocol needs a new, separately
labelled experiment. Reusing these now-exposed test questions does not create a
new unseen held-out test.

## Methods and final results

### Controlled comparison

- **0:** closed-book reference with no evidence.
- **A:** BGE dense retrieval without reranking. Matched mode fills B's token
  allowance; the overhead-labelled mode uses full top-five dense passages.
- **B:** retrieve 30 dense candidates, cross-encoder rerank, retain up to five
  above the frozen threshold, with a top-one fallback. No graph.
- **C:** select graph evidence after B's passage ranking. Retained passage IDs
  keep B's order; matched packing may shorten the passage prefix.
- **D:** seed graph retrieval from the full candidate set, then rerank passages
  and graph items jointly. This compares integration policies, not placement alone.
- **RAND / UNF:** random-triple and unfiltered local-expansion controls. Both
  retain provenance and budget constraints.

The graph grid crosses triple caps **5/10/20**, hop limits **1/2** and graph shares
**10%/20%/30%**. Matched evidence must use **95%-100%** of B's rendered evidence
tokens without exceeding B. Overhead C retains B's full passages and adds graph
evidence. Counts use the frozen Qwen proxy tokenizer, not native API billing tokens.

The frozen configuration uses `BAAI/bge-base-en-v1.5`,
`BAAI/bge-reranker-base`, MPS encoders, recorded generator identifier
`openai:gpt-6.3-astra` and evaluator identifier `openai:gpt-6.2-sol`.
Generation and grading each use four workers, with one generation per
question/condition. Model identifiers are recorded configuration values, not a
guarantee of immutable provider snapshots or future availability.

### Quality outcomes

**Fact coverage** is the mean question-level fraction of required facts marked
covered by the evaluator. **Fully correct** requires all required facts covered
and no material error. These are automated rubric judgments, not multiple-choice
accuracy or manual answer grading. All rows below contain **371 test questions**.

| Method | Evidence mode | Fact coverage | Fully correct |
| --- | --- | ---: | ---: |
| 0: Direct | No evidence | 37.08% | 25.34% |
| A: Dense retrieval | Matched | 69.74% | 66.85% |
| A: Dense retrieval | Overhead | 76.19% | 72.24% |
| B: Dense retrieval + reranking | Baseline | 69.29% | 64.69% |
| C: Default post-rerank KG | Matched | 68.96% | 64.15% |
| C: Default post-rerank KG | Overhead | 71.71% | 67.92% |
| C: Dev-selected post-rerank KG | Matched | 69.06% | 64.42% |
| C: Dev-selected post-rerank KG | Overhead | 69.52% | 64.96% |
| D: Joint passage/graph reranking | Matched | 71.13% | 66.31% |
| RAND: Random triples | Matched | 67.31% | 63.34% |
| RAND: Random triples | Overhead | 70.01% | 65.23% |
| UNF: Unfiltered expansion | Matched | 67.04% | 62.26% |
| UNF: Unfiltered expansion | Overhead | 69.03% | 64.15% |

Default C is `t10-h1-g20`; development-selected C is `t5-h2-g20`.
C preserves B's passage order. Matched mode trims passage content to accommodate
graph evidence within B's token budget; overhead mode retains B's full passages.
D jointly reranks passages and graph evidence.

The frozen answer path uses BGE dense candidates for B, not hybrid BM25/dense
retrieval. BM25 and E5 indexes are retained supporting assets; their presence
does not make this baseline hybrid.

**Verdict:** matched-budget post-rerank KG did not demonstrate an improvement over B.
The default overhead variant gained 2.42 percentage points of fact coverage, but
the comparison did not survive Holm correction (adjusted Wilcoxon p = 0.132).
The primary contrast remains **default matched C versus B**, not whichever
variant performs best on test.

For the primary contrast, the mean fact-coverage difference is **-0.33 percentage
points**, with an unadjusted paired 95% bootstrap interval **[-2.86, 2.20]**;
Wilcoxon p = **0.833**, Holm-adjusted p = **1.000**. The analysis uses 10,000
paired bootstrap resamples and Holm adjustment across eight contrasts for each
outcome. Fully-correct comparisons use exact McNemar tests. A non-significant
result is not proof of equivalence.

Full-top-five A has the highest observed quality, but uses a different evidence
budget. This descriptive ranking does not replace the fixed C-versus-B hypothesis
or establish a universal ranking of retrieval architectures.

Final outputs:

- [summary_test-main.csv](work_benchmark_r19_v3/runs/test/summary_test-main.csv):
  all-condition quality and median/p95 latency.
- [metrics_test-main.csv](work_benchmark_r19_v3/runs/test/metrics_test-main.csv):
  question-level metrics.
- [stats_contrasts.csv](work_benchmark_r19_v3/runs/test/stats_contrasts.csv):
  paired bootstrap intervals, Wilcoxon/Holm and exact McNemar/Holm.
- [report_status.json](work_benchmark_r19_v3/runs/test/report_status.json):
  completion, primary contrast and limitations.
- [cost_test-main.csv](work_benchmark_r19_v3/runs/test/cost_test-main.csv) and
  [cost_test-main.json](work_benchmark_r19_v3/runs/test/cost_test-main.json):
  separate cache-aware inference/evaluation estimates (created by `--report`).

## Cost and methodological limits

### Observed costs

| Cost scope | Generation | Evaluation | Combined |
| --- | ---: | ---: | ---: |
| Test-plan condition totals | $107.60 | $42.10 | **$149.70** |
| All logged v3 pilot/development/test known usage | $133.90 | $58.18 | **$192.08** |

The scopes overlap: **do not add these two rows**. Ten evaluator attempts have
unknown usage and are excluded from the known-usage estimate, not treated as free.

| Condition | Generation USD per 1,000 questions | Median / p95 stage-sum latency |
| --- | ---: | ---: |
| B: Reranked baseline | $17.06 | 4.45 / 7.12 s |
| C: Default matched | $22.51 | 4.51 / 7.14 s |
| C: Default overhead | $25.44 | 4.60 / 6.84 s |
| C: Selected matched | $22.96 | 4.54 / 6.74 s |
| C: Selected overhead | $24.72 | 4.52 / 6.77 s |
| D: Joint reranked | $16.59 | 5.27 / 7.78 s |

The 1,000-question costs are scaled from observed usage, not new experiments.
Default matched C adds approximately **$5.45 per 1,000 questions** without a
demonstrated quality gain; default overhead C adds **$8.38**, with a descriptive
gain that does not survive Holm correction.

Use the separate `cost_*.json/csv` reports, not the frozen pipeline's original
blank monetary columns. Costs account for uncached input, cache reads, cache
writes and output; reasoning tokens are already included in output tokens.
The report's role totals cover all logged v3 pilot, development and test usage,
while its condition table covers the selected plan only.

Pricing is a list-price estimate under the saved Standard-service and 30-minute
cache-write assumptions, not an invoice. Unknown-usage attempts are excluded and
counted explicitly, never assumed free. Historical KG construction, earlier
experiments, local compute and account-specific billing adjustments are excluded.
Unequal cache exposure prevents treating observed API costs as a cache-neutral
comparison of retrieval architectures.

### Methodological limitations

- Custom LLM fact/atomic-claim grading, not RAGAS or manual answer grading.
- One generation per question/condition, not proof of determinism.
- Coarse corpus chunks include curated benchmark evidence passages.
- Proxy-tokenizer budgets and token-prefix trimming, not the hosted model's
  native tokenizer and sentence-boundary trimming.
- Cached graph embeddings and concurrent execution: attributed stage-sum latency
  is not isolated, uncached serial latency.
- Independent manual graph audit, clause-level corpus validation and semantic
  leakage checks remain outstanding.
- The thesis must disclose the Release 19/free-form adaptation, top-one development
  selection and other deviations from its original methodology.

Older exploratory results and claims are archived, not mixed into this report.
The [main thesis](Sudalai_Rajabhupati_Kuthalingam_92200279_Master_Thesis.docx)
has been updated with the verified Release 19 methods, results and cost estimates.
Its original is preserved under
[backup/thesis-before-results](backup/thesis-before-results).
Final author review, submission-date updates and independent scientific audits
remain necessary.

## Citation and reuse

Please cite the thesis when reusing the pipeline, benchmark questions, rubrics or
results, and explicitly acknowledge the benchmark dataset contribution.
The [contribution and citation guide](CONTRIBUTING.md) provides a BibTeX entry.
Keep the source approval status distinct from validation of generated answers and
preserve the frozen IDs when comparing against the published results.

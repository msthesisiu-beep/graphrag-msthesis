# Knowledge-Graph-Augmented RAG vs. Standard RAG on 3GPP Technical Specifications

Master's thesis experiment: does adding knowledge-graph (KG) triples to retrieval-augmented
generation (RAG) improve multiple-choice question answering on 3GPP Release 17 specifications
when the evidence token budget is held constant?

The full pipeline runs locally: Ollama LLMs and sentence-transformer encoders on Apple Silicon (MPS).

> **Status:** Both final experiments are complete. They are **exploratory**: the
> questions were selected by AI triage, the three-judge agreement gate failed (Fleiss' κ = 0.28,
> threshold 0.60), and no human review gate has passed. The results are not a validated benchmark.

---

## Summary of findings

**Graph augmentation gave no measurable accuracy benefit at a matched token budget.** Across two
independent question sets (69 + 60 held-out questions):

- No graph-augmented variant differs significantly from dense or hybrid retrieval. All Holm-corrected
  p-values are ≥ 0.36; for the hard set they are all 1.0.
- The hybrid reranked baseline (B) matches or beats the graph on both sets.
- **Graph triples performed no better than random triples (RAND)** at the same budget, so the
  structure of the graph is not what drives any differences.
- Only 11–15% of the graph triples supplied to the generator were judged helpful. At a fixed budget,
  these triples take space from passage text that would otherwise be used.
- Retrieval in general helps, especially on harder questions (+9 to +13 points over no retrieval),
  but adding the graph contributes nothing beyond it.

**Research hypothesis (graph-augmented RAG improves accuracy over standard RAG): not supported.**

---

## Key contributions

1. **Budget-matched evaluation protocol for KG-RAG.** Every retrieval condition is capped at the evidence token
   budget T_q of the hybrid baseline, with a separate "overhead" mode for comparison. This separates the effect of the
   graph's structure from the effect of simply giving the generator more context, a confound in many reported KG-RAG gains.
2. **Structural controls.** Random verified triples (RAND) and an unfiltered graph neighbourhood (UNF), both at the same
   budget, test whether *relevant graph structure* matters. In this study, the real graph was indistinguishable from random triples.
3. **Provenance-tracked 3GPP Release 17 knowledge graph.** The pipeline extracts triples with one model
   (mistral-nemo:12b), verifies them independently against the source passage with another (llama3.1:8b), and
   resolves aliases with typed nodes and relations. Every edge keeps `(passage_id, spec, version, clause)`.
   The main-set graph has 5,088 nodes and 6,646 verified edges (from 20,123 extracted triples). It is exported to Neo4j for inspection.
4. **Four-role model separation and retriever-independent benchmark construction.** Generator, verifier,
   evaluator and extractor are different models. Answerability is verified with BM25 + E5 pooling, never the
   experimental retriever, which avoids retrieval-biased question selection.
5. **Transparent reporting of a failed quality gate.** The three-judge triage reached κ = 0.28, below the 0.60 threshold.
   Instead of hiding this, the study reports it and analyses two explicitly defined subsets (easier and harder questions),
   adds a three-judge sensitivity analysis, and states abstention and under-fill policies.
6. **A reproducible negative result with diagnosis.** Across both subsets, KG augmentation gave no measurable gain
   (all Holm-corrected p ≥ 0.36). Triple-relevance judgments (11–15% helpful) and worked examples point to the
   cause: extraction and seeding quality, plus triples taking budget from passage text.
7. **Fully local, resumable, hash-audited pipeline.** It runs on a 24 GB Apple Silicon laptop with open models. Every stage
   is resumable, and configs, scripts, model digests and inputs are SHA-256 recorded in each experiment manifest.

---

## Research questions

| RQ | Question | Answered? | Answer from this study |
|---|---|---|---|
| RQ1 | Does post-rerank KG augmentation (C) improve accuracy over hybrid reranked retrieval (B)? | ✅ Yes (exploratory evidence) | No. Easy set: +1.4 pts; hard set: −3.9 pts; neither significant. Dense (A) vs C is also not significant. |
| RQ2 | Does it improve retrieval effectiveness, groundedness or faithfulness? | ✅ Yes (exploratory evidence) | No. B has higher context precision (0.91 vs 0.81 main; 0.84 vs 0.76 hard) and recall than C; faithfulness is similar (0.68–0.70 main). |
| RQ3 | What does KG augmentation cost? | ✅ Yes | Offline: about 12 h of extraction (44,449 s) for the main graph, plus verification. Online: C adds +1.3 to +2.1 s per question over B, with the same or fewer evidence tokens. |
| RQ4 | Where is the quality–cost trade-off? | ✅ Yes | B dominates C: equal or better accuracy, lower latency, and no offline graph construction. |

All four questions are answered with **exploratory** evidence. The answers would become confirmatory only with a
human-validated benchmark that passes the agreement gate; see [Limitations](#limitations).

---

## Final results

### Experiment design
| | Main set (`a2edc15d3d34fc5e`) | Hard set (`8bd23a1bbdc902ca`) |
|---|---|---|
| Selection rule | Qwen **and** Llama both selected the answer key | **Exactly one** of Qwen/Llama selected the answer key |
| Eligible / sampled | 167 / 100 (32 TeleQnA, 68 synthetic) | 133 / 60 (28 TeleQnA, 32 synthetic) |
| Split | 31 dev / **69 test** | **60 test** (reuses the main set's dev-selected design) |
| Repeats | 3 per question-condition pair (determinism check failed, so 3 repeats; answers were identical across repeats in the main set) | 3 |
| KG (verified) | 5,088 nodes, 6,646 edges, from 20,123 extracted triples over 1,808 passages | 3,672 nodes, 4,375 edges, from 13,296 triples over 1,196 passages |
| Test records | 3,519 | 3,060 |

The dev grid search over 18 graph variants found no variant that beat B (dev accuracy of B: 96.8%). The default
variant `t10-h1-g20` (10 triples, 1 hop, 20% graph budget share) and the next three variants were carried forward to test.

### Accuracy (matched token budget)
| Condition | Description | Main set (n=69) | Hard set (n=60) |
|---|---|---|---|
| 0 | No retrieval (closed book) | 79.7% | 65.0% |
| A | Dense retrieval (BGE) | 81.2% | 75.0% |
| **B** | **Hybrid (BM25 + BGE) + cross-encoder reranker** | **84.1%** | **78.3%** |
| **C** `t10-h1-g20` | **B + post-rerank KG triples (default)** | **85.5%** | **74.4%** |
| C `t10-h1-g10` | KG variant | 84.1% | 75.0% |
| C `t10-h2-g10` | KG variant, 2 hops | 84.1% | 73.3% |
| C `t20-h1-g10` | KG variant, 20 triples | 84.1% | 75.0% |
| D | Joint passage + triple reranking | 79.7% | 78.3% |
| RAND | Random verified triples (control) | 87.0% | 73.3% |
| UNF | Unfiltered graph neighbourhood (control) | 81.2% | 72.2% |

In each paired comparison, the accuracy difference comes from only a few questions answered
differently: on the main set, C vs B differ on 3 questions (2 favour C, 1 favours B).

### Planned statistical contrasts (Wilcoxon signed-rank on per-question mean accuracy, Holm-corrected)
| Contrast | Main: Δ pts [95% CI] | Main p (Holm) | Hard: Δ pts [95% CI] | Hard p (Holm) |
|---|---|---|---|---|
| C vs A (dense) | +4.3 [−1.4, +10.1] | 1.00 | −0.6 [−10.6, +9.4] | 1.00 |
| C vs B (hybrid) | +1.4 [−2.9, +7.2] | 1.00 | −3.9 [−10.6, +2.2] | 1.00 |
| C vs D (joint) | +5.8 [+1.4, +11.6] | 0.36 | −3.9 [−12.2, +3.3] | 1.00 |
| C vs RAND | −1.4 [−4.3, 0.0] | 1.00 | +1.1 [−3.9, +6.1] | 1.00 |
| C vs UNF | +4.3 [0.0, +10.1] | 0.58 | +2.2 [−1.7, +7.8] | 1.00 |
| C `t10-h1-g10` vs B | 0.0 | 1.00 | −3.3 | 1.00 |
| C `t10-h2-g10` vs B | 0.0 | 1.00 | −5.0 | 1.00 |
| C `t20-h1-g10` vs B | 0.0 | 1.00 | −3.3 | 1.00 |

Sensitivity check, main set: restricted to the 30 test questions where all three judges agreed,
only 4 of the 8 contrasts keep their direction.

### Retrieval and RAGAS quality (run 0; evaluator: gemma2:9b)
| Condition | Recall@k (main / hard) | Faithfulness | Answer relevancy | Context precision | Context recall |
|---|---|---|---|---|---|
| 0 | – | – | 0.79 / 0.80 | – | – |
| A | 0.49 / 0.55 | 0.69 / 0.61 | 0.74 / 0.69 | 0.75 / 0.66 | 0.76 / 0.76 |
| **B** | 0.70 / 0.70 | 0.70 / 0.65 | 0.73 / 0.66 | **0.91 / 0.84** | **0.90 / 0.83** |
| C `t10-h1-g20` | 0.70 / 0.70 | 0.68 / 0.63 | 0.70 / 0.68 | 0.81 / 0.76 | 0.84 / 0.78 |
| C `t10-h1-g10` | 0.70 / 0.70 | 0.69 / 0.64 | 0.76 / 0.71 | 0.87 / 0.81 | 0.85 / 0.81 |
| D | 0.70 / 0.70 | 0.74 / 0.67 | 0.69 / 0.70 | 0.88 / 0.79 | 0.86 / 0.82 |

Values are shown as main / hard. C uses B's passages, so recall@k is identical.

### Graph diagnostics and cost
| | Main set | Hard set |
|---|---|---|
| Graph triples judged helpful (llama3.1:8b) | 106 / 948 (11.2%) | 101 / 669 (15.1%) |
| Mean evidence tokens, B vs C | 1,163 vs 1,117 | 978 vs 937 |
| Mean latency per question: 0 / A / B / C / D | 1.9 / 3.3 / 4.1 / 6.2 / 8.6 s | 1.8 / 3.0 / 3.9 / 5.2 / 7.4 s |
| Over-budget rows (cap at T_q + 5%) | 0 | 0 |
| Abstentions (no option chosen; scored incorrect) | 69 records / 2 questions | 51 records / 3 questions |

### Sample results across settings
Four test questions (run 0) show the typical behaviour of each setting. ✓ = correct option, ✗ = wrong (chosen option in brackets).
The "helpful" labels are the llama3.1:8b triple-relevance judgments.

#### Example 1: graph helps over B, but not because of the graph (main set, `question 6197`, TeleQnA)
*"What is the definition of a RedCap UE?"* Correct: **(1)** reduced capability, max 20 MHz FR1 / 100 MHz FR2.

| 0 | A | B | **C** | D | RAND | UNF |
|---|---|---|---|---|---|---|
| ✓ | ✓ | ✗ (4) | **✓** | ✗ (4) | ✓ | ✗ (4) |

- C received a single triple, `redcap ue —IS_A→ UE` (TS 38.300 §16.13.1), judged helpful.
- B answered that "the evidence does not provide specific details about the bandwidth". C, but also RAND, A and the
  closed-book run, chose correctly. So the gain over B is not due to the relevant triple; it comes from how the
  passages were packed and from the model's prior knowledge.

![Neo4j: provenance of the RedCap triple](docs/images/neo4j_provenance_redcap.png)
*Neo4j Browser: the triple used for Example 1, with its `MENTIONED_IN` provenance link to the source passage `38300-V17.6.0-16.13.1-p0`.*

#### Example 2: retrieval and reranking needed; the graph adds relevant facts, but B is already right (main set, `synthetic f0eca1219096445eb71a`)
*"Which signalling is used to release the user plane between the UE and TNGF for a PDU Session associated with trusted non-3GPP access?"* Correct: **(2) IKEv2**.

| 0 | A | B | **C** | D | RAND | UNF |
|---|---|---|---|---|---|---|
| ✗ (3 NAS) | ✗ (3 NAS) | ✓ | **✓** | ✓ | ✓ | ✓ |

- Closed-book and dense retrieval both chose NAS. The reranked passages (B) include TS 23.502 §4.12a.4.1
  (UE context release in the TNGF), from which the generator inferred the IKEv2 answer.
- C received 7 triples, 4 judged helpful, for example `trusted non-3GPP access network —CONNECTS_TO→ TNGF` and
  `Service Request procedure via trusted non-3GPP access —USES_INTERFACE→ TNGF`. They are correct but redundant with B's passages.

![Neo4j: triples supplied for Example 2](docs/images/neo4j_sample_tngf_triples.png)
*Neo4j Browser: the 7 triples retrieved for Example 2 (main-set graph).*

#### Example 3: graph hurts by taking budget from passages (hard set, `synthetic de8c7ac890db5d14ce8b`)
*"What should the AMF do if a DEREGISTRATION REQUEST message fails the integrity check?"* Correct: **(4)** proceed
with the deregistration without additional security procedures.

| 0 | A | B | **C** | D | RAND | UNF |
|---|---|---|---|---|---|---|
| ✗ (1) | ✓ | ✓ | **✗ (1)** | ✗ (1) | ✗ (1) | ✓ |

- C received 10 triples around the hub node **AMF**; only 2 were judged helpful (`AMF —PERFORMS→ Deregistration procedure`,
  `AMF —PERFORMS→ integrity checking of NAS signalling messages`). The rest are generic, such as `AMF —SENDS→ SERVICE REJECT message`.
- The triples use part of the matched budget (T_q = 2,613 tokens), so less of B's passage text fits. C then relied on
  a different clause, cited as [P2], and chose distractor (1), the same answer as closed-book.

![Neo4j: hub-centred triples for Example 3](docs/images/neo4j_sample_dereg_triples.png)
*Neo4j Browser: the 10 triples for Example 3 (hard-set graph). Seeding on a high-degree hub (AMF) pulls in mostly generic `SENDS` edges.*

#### Example 4: retrieval misleads every setting (main set, `question 9457`, TeleQnA)
*"What is the purpose of Disaster Roaming with Minimization of Service Interruption?"* Answer key: **(3)** to *minimize* service interruption.

| 0 | A | B | **C** | D | RAND | UNF |
|---|---|---|---|---|---|---|
| ✓ | ✗ (2) | ✗ (2) | **✗ (2)** | ✗ (2) | ✗ (2) | ✗ (2) |

- Every retrieval setting chose (2), *prevent* service interruption, citing the single retrieved passage (TS 38.300
  §16.10.6.6). This happened even though both triples (`5GS —PROVIDES_SERVICE→ Disaster Roaming service`, `Disaster Roaming service —PROVIDES_SERVICE→ UE`)
  were judged helpful.
- This looks like an ambiguous TeleQnA item, where the retrieved wording supports another option. It illustrates
  the benchmark-quality limits that the failed agreement gate (κ = 0.28) signals.

### Knowledge graph in Neo4j
Both verified graphs are loaded into Neo4j 5.26 (Docker container `thesis-neo4j`): 11,764 nodes and 33,063
relationships in total, tagged by `experiment`. Each node has 12 entity types, plus `Passage` nodes for provenance.
Each relationship has 25 relation types, plus `MENTIONED_IN` provenance links that carry `triple_id`.

![Neo4j: SMF neighbourhood in the main-set graph](docs/images/neo4j_kg_overview_smf.png)
*Neo4j Browser: part of the neighbourhood of the network function **SMF** (45 of 316 outgoing edges, main-set graph). Colours show entity types.*

Queries used for the screenshots:
```cypher
// Overview: SMF neighbourhood
MATCH p=(a:Entity {experiment:'a2edc15d3d34fc5e', id:'SMF'})-[r]->(b:Entity)
WHERE type(r) <> 'MENTIONED_IN' RETURN p LIMIT 45
// Provenance of one triple
MATCH (s:Entity {experiment:'a2edc15d3d34fc5e'})-[r]->(o:Entity) WHERE r.triple_id = '24fd89ac8c9e'
MATCH (s)-[m:MENTIONED_IN {triple_id:'24fd89ac8c9e'}]->(p:Passage) RETURN s, r, o, m, p
// Triples supplied for one question (IDs from runs/test/log.jsonl -> triple_ids)
MATCH (s:Entity {experiment:'8bd23a1bbdc902ca'})-[r]->(o:Entity) WHERE r.triple_id IN [...] RETURN s, r, o
```
To export a graph yourself:
`python tools/export_kg_neo4j.py --kg-dir work_tspec17/focused_experiments/<hash>/kg --env-file ~/.config/thesis/neo4j.env --wipe`.

### Reporting policies applied
- **Abstentions:** a parsed response with a justification but no valid option is scored
  **incorrect** and kept in every test. The count is disclosed. Parse failures, errors and truncation would still block the report.
- **Evidence budget:** matched conditions are capped at the T_q of configuration B (+5% tolerance). Under-fill
  is allowed and disclosed per condition, because whole passages and triples cannot always fill the
  budget exactly. On the main set, 471 matched rows used <95% of T_q, mostly graph and control
  conditions (median fill 0.96 for C vs 0.985 for A). This may slightly disadvantage the graph conditions.
- **Repeats** are averaged per question; repetitions are not treated as independent samples.

### Result artifacts
| Artifact | Main set | Hard set |
|---|---|---|
| Report | [EXPLORATORY_REPORT.md](work_tspec17/focused_experiments/a2edc15d3d34fc5e/reports/test/EXPLORATORY_REPORT.md) | [EXPLORATORY_REPORT.md](work_tspec17/focused_experiments/8bd23a1bbdc902ca/reports/test/EXPLORATORY_REPORT.md) |
| Condition summary | [condition_summary.csv](work_tspec17/focused_experiments/a2edc15d3d34fc5e/reports/test/condition_summary.csv) | [condition_summary.csv](work_tspec17/focused_experiments/8bd23a1bbdc902ca/reports/test/condition_summary.csv) |
| Statistical tests | [statistical_tests.csv](work_tspec17/focused_experiments/a2edc15d3d34fc5e/runs/test/statistical_tests.csv) | [statistical_tests.csv](work_tspec17/focused_experiments/8bd23a1bbdc902ca/runs/test/statistical_tests.csv) |
| Per-question metrics | `runs/test/per_question_metrics.csv` | `runs/test/per_question_metrics.csv` |
| Raw runs | `runs/test/log.jsonl` | `runs/test/log.jsonl` |

> Earlier versions of this README reported "Graph-RAG 79.7% vs Dense 71.7% (+8.0 points), hypothesis validated"
> and an ensemble κ of 0.78. Those figures came from the earlier pilot (`work_tspec17/pilot20`) and are
> superseded by the final experiments above. The ensemble agreement on the full candidate pool was κ = 0.28.

---

## Methodology

### Model roles (four distinct models)
| Role | Model | Purpose |
|---|---|---|
| Generator | `qwen2.5:7b-instruct` | Selects an option, writes a justification and cites evidence |
| Verifier | `llama3.1:8b` | Checks question answerability, KG triple fidelity and triple relevance |
| Evaluator | `gemma2:9b` | RAGAS judge |
| KG extractor | `mistral-nemo:12b` | Extracts (subject, relation, object) triples from normative text |
| RAGAS embeddings | `nomic-embed-text` | Embeddings for answer relevancy |

Encoders (sentence-transformers on MPS): `BAAI/bge-base-en-v1.5` (experimental retriever),
`intfloat/e5-base-v2` (independent candidate pooling), `BAAI/bge-reranker-base` (cross-encoder reranker).

### Corpus and questions
- 3GPP Release 17 specifications TS 23.501, 23.502, 24.501, 38.300 and 38.331, from TSpec-LLM.
- Questions: TeleQnA items explicitly tagged Release 17, plus synthetic questions generated from
  specification clauses. Each was verified answerable against passages pooled with BM25 + E5, never the experimental BGE retriever.

### Invariants
1. **Retriever-independent pooling:** answerability uses BM25 + E5 only.
2. **Token-budget matching:** in matched mode, A, C, D, RAND and UNF are capped at T_q, the token count of B's passages.
   Overhead mode adds the graph on top of B's passages for comparison.
3. **Provenance:** each graph edge keeps its `(passage_id, spec, version, clause)`; unverified triples are removed.
4. **No self-evaluation:** generator, verifier, evaluator and extractor are different models.

### Benchmark triage (and its limits)
All 577 candidates (TeleQnA + synthetic) were reviewed blind by three judges (`qwen2.5:7b-instruct`,
`llama3.1:8b`, `mistral:latest`). 338 got complete judgments, with **Fleiss' κ = 0.28**, below the 0.60 gate.
Because the gate failed, the experiments use explicitly selected, non-representative subsets:
- **Main set:** two judges (Qwen and Llama) agree with the answer key. These questions are easier; closed-book accuracy is about 80%.
- **Hard set:** exactly one of the two judges agrees with the answer key. These questions are harder but may include ambiguous or defective items.

The judge models overlap with the generator and verifier, so judge agreement is not independent evidence of correctness.

---

## Environment setup

### Reference hardware and software
| Component | Version used |
|---|---|
| Machine | Apple M4 Pro, 24 GB unified memory |
| OS | macOS 27.2.1 |
| Python | 3.11.13 (conda env `hybrid_graphs_py311`) |
| Ollama | **0.9.0 (Homebrew service)**. All final runs used this version. |
| Disk | ~30 GB free recommended (models ~22 GB, work dir ~250 MB, plus encoders and data) |

24 GB of memory is enough, but tight. During RAGAS scoring, swap usage was close to full. Close VMs and
other heavy apps during long runs.

### 1. Python environment
```bash
conda create -n hybrid_graphs_py311 python=3.11 -y
conda activate hybrid_graphs_py311
pip install -r .github/skills/thesis-ollama-kg-rag/scripts/requirements.txt
```
Key pins: `ragas>=0.2.10,<0.3`, `rank-bm25==0.2.2`, `numpy<3`, `torch>=2.3` (with MPS), `faiss-cpu`, `langchain-ollama`.

### 2. Ollama (Homebrew service)
```bash
brew install ollama
brew services start ollama          # creates ~/Library/LaunchAgents/sh.brew.ollama.plist
```
Add these environment variables to the `EnvironmentVariables` dict in
`~/Library/LaunchAgents/sh.brew.ollama.plist`, then restart the service:
```xml
<key>OLLAMA_NUM_PARALLEL</key><string>4</string>   <!-- needed for parallel RAGAS scoring -->
<key>OLLAMA_FLASH_ATTENTION</key><string>1</string>
<key>OLLAMA_KV_CACHE_TYPE</key><string>q8_0</string>
```
```bash
launchctl bootout gui/$(id -u)/sh.brew.ollama
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/sh.brew.ollama.plist
curl -s localhost:11434/api/version        # expect {"version":"0.9.0"}
```
Do **not** run Ollama.app at the same time. If port 11434 is free, for example during a service restart,
it starts its own server with a different version and without `OLLAMA_NUM_PARALLEL`.

### 3. Models
```bash
ollama pull qwen2.5:7b-instruct
ollama pull llama3.1:8b
ollama pull gemma2:9b
ollama pull mistral-nemo:12b
ollama pull nomic-embed-text
ollama pull mistral:latest                 # third triage judge (ensemble only)
```
Model digests are recorded in each experiment's `experiment_manifest.json` and in `env.json`, written by `00_check_env.py`.

### 4. Data
Place the inputs in the project root, or edit `paths` in the config:
- `teleqna-*.zip`: TeleQnA dataset
- `TSpec-LLM/3GPP-clean/`: cleaned 3GPP Markdown specifications (or `tspec-*.zip` with `paths.tspec_source: zip`)

### 5. Configuration
Scripts read `$THESIS_CONFIG`, then `./thesis_config.yaml`, then fall back to
`.github/skills/thesis-ollama-kg-rag/assets/config.yaml`. Copy the template to `thesis_config.yaml` to customise it.
Every run records the config SHA-256. The final experiments write their own `experiment_config.yaml` inside each experiment folder.

### 6. Neo4j (optional; for graph inspection and screenshots)
```bash
pip install "neo4j>=5.28"                   # Python driver used by tools/export_kg_neo4j.py
docker volume create thesis-neo4j-data
docker run -d --name thesis-neo4j \
  -p 127.0.0.1:7474:7474 -p 127.0.0.1:7687:7687 \
  -v thesis-neo4j-data:/data \
  -e NEO4J_AUTH=neo4j/<your-password> \
  -e NEO4J_server_memory_heap_max__size=1G -e NEO4J_server_memory_pagecache_size=512M \
  neo4j:5-community
```
Create `~/.config/thesis/neo4j.env` with `chmod 600`, containing `NEO4J_URI=bolt://localhost:7687`, `NEO4J_USER=neo4j`,
`NEO4J_PASSWORD=<your-password>` and `NEO4J_DATABASE=neo4j`. The runner then starts the container and exports
each experiment graph automatically. Pass `--neo4j-env ''` to skip this. Browse the graph at http://localhost:7474.

### 7. Verify
```bash
python .github/skills/thesis-ollama-kg-rag/scripts/00_check_env.py --pull
```

### Long-run tips
- Full runs take many hours; KG extraction and RAGAS scoring are the longest stages.
- Use `caffeinate -i -s …` and **keep the lid open with the charger connected**. `caffeinate` cannot prevent sleep when the lid is closed, and `-s` only applies on AC power.
- All stages are resumable: rerun the same command and completed items are skipped.

---

## Reproducing the results

### Shared preparation
```bash
S=.github/skills/thesis-ollama-kg-rag/scripts
python $S/01_prepare_data.py               # passages + questions
python $S/02_build_indexes.py              # BM25, BGE, E5 indexes
python $S/03_verify_answerability.py       # BM25+E5 pooling + llama3.1 verification
python $S/17_run_ai_experiment.py          # AI-triaged pool + 3-judge ensemble (source d17db0fc5228e904; only its ensemble stage is needed)
```

### Final experiments
```bash
# Main set: two-judge key agreement, 100 questions (31 dev / 69 test)
python tools/run_focused_experiment.py

# Hard set: one-judge key agreement, 60 test questions, reusing the main set's dev-selected design
python tools/run_focused_experiment.py --selection hard --size 60 --reuse-design-from a2edc15d3d34fc5e
```
The runner covers KG extraction, verification and build, optional Neo4j export, threshold calibration,
the determinism check, the dev grid and variant selection, test runs, triple judging, parallel RAGAS
(`tools/evaluate_parallel.py`, 4 workers), statistics, the final report and the sensitivity analysis.
Progress is recorded in `work_tspec17/focused_experiments/<hash>/status.json`.
Pass `--neo4j-env ''` to skip the Neo4j export.

### Generic pipeline (stage by stage)
See [SKILL.md](.github/skills/thesis-ollama-kg-rag/SKILL.md) for each gate:
`06_build_kg.py` → `07_run_configs.py` → `08_evaluate.py` → `09_stats.py` → `10_tables.py`.

---

## Project structure
```
.github/skills/thesis-ollama-kg-rag/
├── SKILL.md                         # Stage-by-stage workflow
├── assets/config.yaml               # Configuration template
└── scripts/                         # 00–17 pipeline scripts, common.py, prompts.py, retrieval.py, tests
tools/
├── run_focused_experiment.py        # Final-experiment runner (main + hard sets)
├── evaluate_parallel.py             # RAGAS with parallel workers (wraps 08_evaluate.py)
└── export_kg_neo4j.py               # Optional Neo4j export of the verified KG
docs/images/                         # Neo4j Browser screenshots used in this README
work_tspec17/
├── passages.jsonl, questions_all.jsonl, index/, benchmark/, synthetic/
├── ai_experiments/<hash>/           # AI-triage ensemble experiments (source pool)
├── focused_experiments/
│   ├── a2edc15d3d34fc5e/            # Main set: kg/, runs/{dev,test}/, reports/test/
│   └── 8bd23a1bbdc902ca/            # Hard set: kg/, runs/test/, reports/test/
└── pilot20/                         # Earlier pilot (superseded)
```

---

## Limitations
- **Exploratory, not confirmatory:** the questions were selected by AI triage, the ensemble gate failed (κ = 0.28), and there was no human review.
- **Small samples:** with 69 + 60 questions, real effects of about 3–5 points could go undetected.
- **Selection effects:** the main set is easy (79.7% closed-book), which limits the room for any retrieval gain. The hard set may contain defective items.
- **Shared models:** the triage judges overlap with the generator and verifier, and one corpus is used throughout.
- **Budget under-fill:** graph conditions fill slightly less of T_q on average.
- **Single generator:** only `qwen2.5:7b-instruct` was tested; larger generators may use triples differently.

## Future work
- Improve triple quality (only 11–15% helpful): better extraction, entity linking and query-to-node seeding.
- Build a larger, human-validated benchmark that emphasises multi-hop questions.
- Use packing that fills the budget exactly, so matched comparisons have no under-fill.
- Test other generators and other 3GPP releases.

---

## Thesis document
- `Sudalai_Rajabhupati_Kuthalingam_92200279_Master_Thesis.pdf` / `.docx`: thesis manuscript.
- `Master_Thesis_With_Experimental_Details.docx`: extended experimental details.

Make sure the manuscript's results chapter matches the final results above, not the superseded pilot figures.

## Citation
```bibtex
@mastersthesis{kuthalingam2026graphrag,
  title  = {Knowledge Graph-Augmented Retrieval-Augmented Generation for 3GPP Technical Specifications},
  author = {Kuthalingam, Sudalai Rajabhupati},
  school = {IU International University of Applied Sciences},
  year   = {2026}
}
```

Code repository: https://github.com/msthesisiu-beep/graphrag-msthesis

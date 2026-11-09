# AI-triaged exploratory experiment (focused)

Exploratory results on automatically verified candidates, with AI triage only. No human-review gate has passed. Ensemble disagreement and errors are retained; agreement is not evidence of correctness. Not a validated final thesis benchmark. Harder subset: exactly one of two AI judges (Qwen, Llama) matched the answer key, so items may be ambiguous or defective; not representative of the candidate pool and the three-judge agreement gate failed.

Questions: 60; held-out test questions: 60.
Ensemble agreement gate passed: False; human gate passed: False.
RAGAS conditions: 0:-:-, A:-:matched, B:-:-, C:t10-h1-g10:matched, C:t10-h1-g20:matched, D:t10-h1-g20:matched (accuracy statistics cover all conditions).
Abstentions (no option selected) scored incorrect: 51 records across 3 questions.
Evidence budget enforced as a cap at T_q (+5%); over-budget rows: 0. Under-filled matched rows (< 95% of T_q): 477; per-condition fill ratios in EXPLORATORY_REPORT.json.
Question/hop classifications are unassessed. Semantic near-duplicates were not ruled out.
The shared corpus and overlapping generator/judge model roles limit generalisation.
Statistical tests are exploratory, corrected across contrasts, and average repetitions per question.

cond,correct,recall_at_k,mrr,citation_validity,evidence_tokens,t_total,answer_relevancy,faithfulness_full,context_precision,context_recall
0:-:-,0.65,,,,0.0,1.8260341680055716,0.7974018945354289,,,
A:-:matched,0.75,0.55,0.4888888888888889,1.0,962.15,3.043800254975698,0.6902321752946763,0.6058333333333333,0.6603935184769053,0.7583333333333333
A:-:overhead,0.8,0.6833333333333333,0.5361111111111111,1.0,2190.4166666666665,4.386050188342375,,,,
B:-:-,0.7833333333333333,0.7,0.6722222222222223,1.0,978.0666666666667,3.9277123343205957,0.6615252741980143,0.6527777777777778,0.8349768517922745,0.8333333333333334
C:t10-h1-g10:matched,0.75,0.7,0.6722222222222223,1.0,943.3,4.992829465333489,0.7122862827217966,0.6436111111111111,0.8046795161985687,0.8083333333333333
C:t10-h1-g10:overhead,0.75,0.7,0.6722222222222223,1.0,1052.5666666666666,5.04598113726582,,,,
C:t10-h1-g20:matched,0.7444444444444445,0.7,0.6722222222222223,1.0,936.8,5.215042697478202,0.6816236363056093,0.6283730158730159,0.7641778507985201,0.775
C:t10-h1-g20:overhead,0.7666666666666667,0.7,0.6722222222222223,1.0,1143.6666666666667,5.380026265090338,,,,
C:t10-h2-g10:matched,0.7333333333333333,0.7,0.6722222222222223,1.0,942.6166666666667,6.408703072986585,,,,
C:t10-h2-g10:overhead,0.75,0.7,0.6722222222222223,1.0,1051.9,6.336934224402649,,,,
C:t20-h1-g10:matched,0.75,0.7,0.6722222222222223,1.0,943.3,4.997084812939283,,,,
C:t20-h1-g10:overhead,0.75,0.7,0.6722222222222223,1.0,1052.5666666666666,5.056521908128343,,,,
D:t10-h1-g20:matched,0.7833333333333333,0.7,0.6722222222222223,1.0,962.5333333333333,7.393805844711218,0.7033654448775518,0.6661111111111111,0.7886554232260174,0.8166666666666667
RAND:t10-h1-g20:matched,0.7333333333333333,0.7,0.6722222222222223,1.0,929.05,3.992319146344703,,,,
RAND:t10-h1-g20:overhead,0.8333333333333334,0.7,0.6722222222222223,1.0,1135.9166666666667,3.9999058797106652,,,,
UNF:t10-h1-g20:matched,0.7222222222222222,0.7,0.6722222222222223,0.9913294797687862,936.65,4.008322358828446,,,,
UNF:t10-h1-g20:overhead,0.8,0.7,0.6722222222222223,0.9910179640718563,1143.5,4.031749586845884,,,,

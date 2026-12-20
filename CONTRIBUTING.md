# Contributing to GraphRAG-MsThesis

This repository documents my Master's thesis research on Knowledge Graph-Augmented RAG for 3GPP technical specifications.

## Research Contribution

The author-contributed benchmark dataset is a research contribution in its own
right: 466 human-approved Release 19 questions with reference answers,
required-fact rubrics and evidence links, plus a preserved 95/371
development/test split. Reuse should credit both the dataset and the thesis
methodology; approval of source questions is not manual validation of generated
answers or automated grades.

The final adapted Release 19 benchmark does not establish a statistically
significant quality advantage for post-rerank KG augmentation over the reranked
baseline. See the [README](README.md) for the completed results and limitations.

## Working with the Final Benchmark

- The Git snapshot includes code, the benchmark, compact reports and thesis
  documents. Full raw logs, corpus/index/KG assets and caches remain local.
- A fresh clone can run `--test`; `--verify`, `--report` and run resumption
  additionally require the matching full frozen assets and logs.
- Use `bash scripts/run_benchmark_r19.sh --verify` to check the frozen experiment.
- Run `bash scripts/run_benchmark_r19.sh --test` for offline regression checks.
- Use `--report` for offline statistics and cache-aware cost reporting.
- Preserve the human-validated source, frozen split, implementation hashes and
  raw answers/grades. Scientific changes require a separate experiment.
- Keep legacy material in `backup/`; do not mix its results with v3.
- Never commit credentials or claim unknown API usage is free.

## Citation

If you use this work in your research, please cite:

```
@mastersthesis{kuthalingam2026graphrag,
  title={Knowledge Graph-Augmented Retrieval-Augmented Generation for 3GPP Technical Specifications},
  author={Kuthalingam, Sudalai Rajabhupati},
  school={IU International University of Applied Sciences},
  year={2026}
}
```

## Questions & Discussion

For inquiries about methodology, implementation, or collaboration, please open an issue or contact me directly.

## License

This repository is provided as-is for academic and research purposes.

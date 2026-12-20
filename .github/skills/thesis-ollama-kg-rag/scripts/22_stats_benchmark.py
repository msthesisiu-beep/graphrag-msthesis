"""Complete, paired question-level quality/cost reports and development selection."""
from __future__ import annotations

import argparse
import importlib

import numpy as np
import pandas as pd
from scipy import stats

from benchmark_protocol import complete_rows, freeze_json, verify_protocol
from common import load_config, read_json, read_jsonl, usage_cost, work, write_json

runner = importlib.import_module("07_run_configs")
evaluator = importlib.import_module("20_evaluate_benchmark")
BOOT = 10000


def holm(p: list[float]) -> list[float]:
    order = np.argsort(p)
    adj = [0.0] * len(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def boot_ci(d: np.ndarray, seed: int) -> tuple[float, float]:
    if not len(d):
        raise ValueError("Cannot bootstrap an empty paired sample")
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), (BOOT, len(d)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def mcnemar_exact(x: np.ndarray, y: np.ndarray) -> tuple[int, int, float]:
    b = int(((x == 1) & (y == 0)).sum())
    c = int(((x == 0) & (y == 1)).sum())
    return b, c, (1.0 if b + c == 0 else float(stats.binomtest(b, b + c, 0.5).pvalue))


def incremental_efficiency(gain: float, extra: float | None, scale: float) -> float | None:
    return gain * scale / extra if extra is not None and np.isfinite(extra) and extra > 0 else None


def paired_delta(q: pd.DataFrame, a: str, b: str, metric: str) -> np.ndarray | None:
    wide = q.pivot(index="question_id", columns="cond", values=metric)
    if a not in wide or b not in wide or wide[[a, b]].isna().any().any():
        return None
    return (wide[a] - wide[b]).to_numpy()


def validate_metrics(df: pd.DataFrame, manifest: dict, protocol_id: str) -> None:
    expected = {(qid, cond, run) for qid in manifest["question_ids"]
                for cond in manifest["conditions"] for run in range(manifest["repeats"])}
    actual = list(zip(df["question_id"], df["cond"], df["run"]))
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise RuntimeError("Metrics are incomplete, duplicated, or contain unplanned records")
    if set(df["protocol_id"]) != {protocol_id} or set(df["status"]) != {"ok"}:
        raise RuntimeError("Metrics contain failed grades or mixed protocols")
    if df[["fact_coverage", "fully_correct", "t_total"]].isna().any().any():
        raise RuntimeError("Required outcome/timing data are missing")


def quality_cost_contrast(q: pd.DataFrame, a: str, b: str, seed: int, repeats: int) -> dict:
    d = paired_delta(q, a, b, "fact_coverage")
    if d is None:
        raise RuntimeError(f"Incomplete paired comparison: {a} - {b}")
    lo, hi = boot_ci(d, seed)
    rec = {"contrast": f"{a} - {b}", "n": len(d), "mean_diff_fact_coverage": float(d.mean()),
           "ci95_low": lo, "ci95_high": hi,
           "wilcoxon_p": float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0}
    for metric in ("total_tokens", "t_total", "generation_cost_usd"):
        delta = paired_delta(q, a, b, metric)
        rec[f"delta_{metric}"] = float(delta.mean()) if delta is not None else None
        if delta is not None:
            low, high = boot_ci(delta, seed)
            rec[f"delta_{metric}_ci95_low"], rec[f"delta_{metric}_ci95_high"] = low, high
    rec["gain_pp_per_extra_1000_tokens"] = incremental_efficiency(
        100 * d.mean(), rec["delta_total_tokens"], 1000)
    rec["gain_pp_per_extra_100ms"] = incremental_efficiency(
        100 * d.mean(), rec["delta_t_total"], 0.1)
    rec["extra_usd_per_1000_questions"] = (
        rec["delta_generation_cost_usd"] * 1000 if rec["delta_generation_cost_usd"] is not None else None)
    rec["mcnemar_p"] = None
    if repeats == 1:
        ok = q.pivot(index="question_id", columns="cond", values="fully_correct")
        n10, n01, p = mcnemar_exact(ok[a].to_numpy(), ok[b].to_numpy())
        rec.update(fully_correct_only_first=n10, fully_correct_only_second=n01, mcnemar_p=p)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="test")
    ap.add_argument("--dev-select", action="store_true")
    args = ap.parse_args()
    if args.dev_select and args.split != "dev":
        ap.error("Variant selection is development-only")
    cfg = load_config()
    protocol_id = verify_protocol(cfg)
    plan = "dev-grid" if args.split == "dev" else "test-main"
    answers, manifest = complete_rows(cfg, args.split, plan)
    df = pd.read_csv(work(cfg, "runs", args.split, f"metrics_{plan}.csv"))
    validate_metrics(df, manifest, protocol_id)
    hashes = {(r["question_id"], r["cond"], r["run"]): evaluator.answer_hash(r) for r in answers}
    if any(row.answer_sha256 != hashes[(row.question_id, row.cond, row.run)] for row in df.itertuples()):
        raise RuntimeError("Answers changed since grading; rerun evaluation")
    evaluation = read_json(work(cfg, "runs", args.split, f"evaluation_{plan}.json"))
    if evaluation["pricing"] != cfg.get("pricing"):
        raise RuntimeError("Pricing changed; rerun evaluation to reprice cached usage without API calls")
    numeric = ["fact_coverage", "fully_correct", "recall_at_k", "mrr", "faithfulness", "total_tokens",
               "t_total", "generation_cost_usd", "evaluation_cost_usd"]
    df["fully_correct"] = df["fully_correct"].astype(float)
    # Preserve unknowns instead of averaging only the known subset of cost/usage.
    q = df.groupby(["question_id", "cond"])[numeric].agg(lambda x: x.mean() if x.notna().all() else np.nan).reset_index()
    if args.dev_select:
        if set(manifest["question_ids"]) != set(read_json(work(cfg, "split", "FROZEN.json"))["dev_ids"]):
            raise RuntimeError("Selection requires the complete frozen development split")
        c = df[(df["config"] == "C") & (df["mode"] == "matched")]
        candidates = c.groupby("variant").agg(quality=("fact_coverage", "mean"),
                                               tokens=("total_tokens", "mean"), latency=("t_total", "mean"))
        selected = candidates.reset_index().sort_values(["quality", "tokens", "latency", "variant"],
                                                        ascending=[False, True, True, True]).iloc[0]["variant"]
        freeze_json(work(cfg, "runs", "dev", "selected_variants.json"), {
            "protocol_id": protocol_id, "variants": [selected],
            "rule": "Highest mean dev fact coverage; ties: tokens, latency, lexical variant",
        })
        print(f"Development-selected variant: {selected}")
        return
    default = runner.vname(cfg["kg"]["default_variant"])
    base = f"C:{default}:matched"
    contrasts = [(base, "B:-:-"), (base, f"D:{default}:matched"),
                 (base, f"RAND:{default}:matched"), (base, f"UNF:{default}:matched"),
                 ("B:-:-", "A:-:matched")]
    for variant in manifest["variants"]:
        for mode in ("matched", "overhead"):
            pair = (f"C:{variant}:{mode}", "B:-:-")
            if pair not in contrasts:
                contrasts.append(pair)
    rows = [quality_cost_contrast(q, a, b, cfg["seed"] + i, manifest["repeats"])
            for i, (a, b) in enumerate(contrasts)]
    result = pd.DataFrame(rows)
    result["wilcoxon_p_holm"] = holm(result["wilcoxon_p"].tolist())
    if manifest["repeats"] == 1:
        result["mcnemar_p_holm"] = holm(result["mcnemar_p"].tolist())
    summary = q.groupby("cond")[numeric].agg(lambda x: x.mean() if x.notna().all() else np.nan)
    summary["questions"] = q.groupby("cond")["question_id"].nunique()
    summary["usd_per_1000_questions"] = summary["generation_cost_usd"] * 1000
    for metric in ("t_total", "t_retrieve", "t_rerank", "t_kg", "t_joint_rerank", "t_pack", "t_generate"):
        summary[f"{metric}_median"] = df.groupby("cond")[metric].median()
        summary[f"{metric}_p95"] = df.groupby("cond")[metric].quantile(0.95)
    for cost in ("t_total", "generation_cost_usd"):
        eligible = summary[summary[cost].notna()]
        summary[f"pareto_{cost}"] = [
            None if pd.isna(row[cost]) else not any(
                (other["fact_coverage"] >= row["fact_coverage"] and other[cost] <= row[cost])
                and (other["fact_coverage"] > row["fact_coverage"] or other[cost] < row[cost])
                for _, other in eligible.iterrows())
            for _, row in summary.iterrows()
        ]
    out = work(cfg, "runs", args.split)
    result.to_csv(out / "stats_contrasts.csv", index=False)
    summary.to_csv(out / "stats_summary.csv")
    ledger = read_jsonl(work(cfg, "usage", "api_calls.jsonl"))
    known_costs = [usage_cost(cfg, row["model"], row.get("usage")) for row in ledger]
    write_json(out / "cost_accounting.json", {
        "pricing": cfg.get("pricing"), "logged_attempts": len(ledger),
        "known_attempt_cost_usd": sum(c for c in known_costs if c is not None),
        "unknown_cost_attempts": sum(c is None for c in known_costs),
        "total_cost_usd": sum(known_costs) if known_costs and all(c is not None for c in known_costs) else None,
        "historical_offline_kg_cost_usd": None,
        "graph_embedding_cache": (read_json(work(cfg, "cache", "graph_embeddings.json"))
                                  if work(cfg, "cache", "graph_embeddings.json").exists() else None),
        "scope": "Ledger includes development, generation, evaluation and retries; table costs are inference-only.",
        "billing_warning": "Provider-reported successful usage is an estimate, not an invoice; disconnected calls may be billed.",
    })
    write_json(out / "report_status.json", {
        "protocol_id": protocol_id, "status": "complete adapted-benchmark report",
        "primary_contrast": f"{base} - B:-:-", "repeats": manifest["repeats"],
        "limitations": read_json(work(cfg, "split", "FROZEN.json"))["limitations"],
        "ratios": "Quality percentage points per additional resource; undefined for zero/negative denominators",
        "timing": "Measured stage-sum latency under configured concurrent load; not isolated serial latency",
        "graph_timing": "Cached embeddings; per-question ranking work attributed to each variant even when reused",
        "pricing_complete": bool(known_costs) and all(c is not None for c in known_costs),
    })
    print(summary.round(4).to_string())
    print(result.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

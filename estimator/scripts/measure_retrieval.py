"""Measure retrieval quality and latency across configurations (Session 10, step 4).

Runs every golden-set query through ``retrieve()`` under each configuration and
reports, per configuration:

* precision@k (chunk level): fraction of the top-k chunks whose budget is relevant.
  Divided by k even when fewer chunks come back (a short answer is not rewarded).
* budget recall@k: fraction of the query's relevant budgets present in the top-k.
  Complements precision: four chunks of the same budget score 4/5 precision but
  can still miss the other relevant budgets.
* median latency of ``retrieve()``, measured warm.

Configurations (the exercise's A/B/C/D, plus two narrower-recall variants because
the corpus is so small that a recall of 50 is almost the whole corpus):

    A   vector, no rerank          B   hybrid, no rerank
    C   vector, rerank (recall 50) D   hybrid, rerank (recall 50)
    C20 vector, rerank (recall 20) D20 hybrid, rerank (recall 20)

Latency methodology: the query embedding is computed ONCE per query and reused,
because it costs the same in every configuration and would only add OpenAI
network noise. Before timing, every (query, config) pair runs once untimed: that
loads the cross-encoder (~15 s) and opens the DB connections. Then each pair
runs ``--runs`` times and the median is kept (robust to a stray GC pause or
scheduler hiccup, unlike the mean).

Run inside the container (needs Postgres, the embedder key and the model cache):

    docker compose exec -e PYTHONPATH=/app estimator \
        python scripts/measure_retrieval.py --json evals/retrieval_results.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

import structlog

from app.config import get_settings
from app.dependencies import get_embedder
from app.generation.rag.retrieval.pipeline import retrieve

DEFAULT_GOLDEN = Path(__file__).resolve().parent.parent / "evals" / "retrieval_golden_set.json"


@dataclass(frozen=True)
class Config:
    name: str
    search_mode: str
    rerank: bool
    recall_top_k: int


CONFIGS = [
    Config("A", "vector", False, 50),
    Config("B", "hybrid", False, 50),
    Config("C", "vector", True, 50),
    Config("D", "hybrid", True, 50),
    Config("C20", "vector", True, 20),
    Config("D20", "hybrid", True, 20),
]


async def run_once(config: Config, query: str, embedding: list[float], args) -> tuple:
    started = time.perf_counter()
    result = await retrieve(
        query_embedding=embedding,
        query_text=query,
        search_mode=config.search_mode,
        rerank=config.rerank,
        recall_top_k=config.recall_top_k,
        rrf_k=args.rrf_k,
        top_k=args.top_k,
        distance_threshold=args.distance_threshold,
    )
    elapsed_ms = (time.perf_counter() - started) * 1000
    if config.rerank and any(chunk.rerank_score is None for chunk in result.chunks):
        # The pipeline falls back to recall order when the model fails; that
        # run would silently measure config A/B under the name C/D.
        raise RuntimeError(f"{config.name}: reranker fell back to recall order; aborting.")
    return result, elapsed_ms


def score(result, relevant: set[str], top_k: int) -> dict:
    budgets = [chunk.budget_id for chunk in result.chunks[:top_k]]
    hits = sum(1 for budget in budgets if budget in relevant)
    return {
        "budgets": budgets,
        "precision": hits / top_k,
        "budget_recall": len(relevant & set(budgets)) / len(relevant),
        "low_confidence": result.low_confidence,
    }


async def main(args) -> dict:
    golden = json.loads(Path(args.golden).read_text())
    queries = golden["queries"]
    embedder = get_embedder()
    if embedder is None:
        raise SystemExit("Embedder unavailable (OPENAI_API_KEY missing?).")

    embeddings = {q["id"]: await asyncio.to_thread(embedder.embed_one, q["query"]) for q in queries}

    # Warm-up: model load + connection pool, never timed.
    for config in CONFIGS:
        for q in queries:
            await run_once(config, q["query"], embeddings[q["id"]], args)

    per_query: dict[str, dict[str, dict]] = {}
    for config in CONFIGS:
        for q in queries:
            timings, last = [], None
            for _ in range(args.runs):
                last, elapsed_ms = await run_once(config, q["query"], embeddings[q["id"]], args)
                timings.append(elapsed_ms)
            row = score(last, set(q["relevant_budget_ids"]), args.top_k)
            row["latency_ms"] = statistics.median(timings)
            per_query.setdefault(q["id"], {})[config.name] = row

    summary = {}
    for config in CONFIGS:
        rows = [per_query[q["id"]][config.name] for q in queries]
        summary[config.name] = {
            "search_mode": config.search_mode,
            "rerank": config.rerank,
            "recall_top_k": config.recall_top_k
            if (config.rerank or config.search_mode == "hybrid")
            else None,
            "precision_at_k": statistics.mean(r["precision"] for r in rows),
            "budget_recall_at_k": statistics.mean(r["budget_recall"] for r in rows),
            "median_latency_ms": statistics.median(r["latency_ms"] for r in rows),
        }
    return {
        "params": {
            "top_k": args.top_k,
            "distance_threshold": args.distance_threshold,
            "rrf_k": args.rrf_k,
            "runs": args.runs,
            "reranker_model": get_settings().RERANKER_MODEL,
        },
        # Optional per query: golden sets without it (e.g. the instructor's) report None.
        "ceiling_precision_at_k": (
            statistics.mean(q["max_chunk_precision_at_5"] for q in queries)
            if all("max_chunk_precision_at_5" in q for q in queries)
            else None
        ),
        "summary": summary,
        "per_query": per_query,
    }


def to_markdown(report: dict) -> str:
    k = report["params"]["top_k"]
    lines = [
        f"| Config | Mode | Rerank | precision@{k} | budget recall@{k} | median latency (ms) |",
        "|---|---|---|---|---|---|",
    ]
    for name, s in report["summary"].items():
        rerank = f"yes (recall {s['recall_top_k']})" if s["rerank"] else "no"
        lines.append(
            f"| {name} | {s['search_mode']} | {rerank} | {s['precision_at_k']:.2f} "
            f"| {s['budget_recall_at_k']:.2f} | {s['median_latency_ms']:.0f} |"
        )
    if report["ceiling_precision_at_k"] is not None:
        ceiling = report["ceiling_precision_at_k"]
        lines.append(f"\nCeiling precision@{k} (golden-set average): {ceiling:.2f}")
    lines.append("")

    configs = list(report["summary"])
    lines.append("| Query | " + " | ".join(f"{c} P@{k}" for c in configs) + " |")
    lines.append("|---|" + "---|" * len(configs))
    for qid, by_config in report["per_query"].items():
        cells = [f"{by_config[c]['precision']:.1f}" for c in configs]
        lines.append(f"| {qid} | " + " | ".join(cells) + " |")

    lines.append("\nTop-k budgets per query (suffix of the budget id):\n")
    for qid, by_config in report["per_query"].items():
        lines.append(f"- **{qid}**")
        for c in configs:
            budgets = ", ".join((b or "?")[-3:] for b in by_config[c]["budgets"]) or "(empty)"
            flag = " — low_confidence" if by_config[c]["low_confidence"] else ""
            lines.append(f"  - {c}: {budgets}{flag}")
    return "\n".join(lines)


def parse_args():
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--golden", default=str(DEFAULT_GOLDEN))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--distance-threshold", type=float, default=settings.RETRIEVAL_DISTANCE_THRESHOLD
    )
    parser.add_argument("--rrf-k", type=int, default=settings.RRF_K)
    parser.add_argument("--runs", type=int, default=5, help="Timed runs per (query, config).")
    parser.add_argument("--json", help="Also write the full report to this path.")
    return parser.parse_args()


if __name__ == "__main__":
    # Keep stdout to the report: the pipeline logs every call at INFO.
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(30))
    cli_args = parse_args()
    report = asyncio.run(main(cli_args))
    if cli_args.json:
        Path(cli_args.json).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(to_markdown(report))

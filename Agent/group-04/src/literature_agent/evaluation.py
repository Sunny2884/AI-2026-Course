from __future__ import annotations

import csv
import math
from pathlib import Path
from statistics import mean


def query_metrics(ranked: list[str], gold: set[str], gains: dict[str, float] | None = None) -> dict[str, float]:
    top5 = ranked[:5]
    if not gold: raise ValueError("gold set is empty; exclude and report explicitly")
    hits = [i for i, x in enumerate(top5, 1) if x in gold]
    gains = gains or {x: 1.0 for x in gold}
    dcg = sum((2 ** gains.get(x, 0) - 1) / math.log2(i + 1) for i, x in enumerate(top5, 1))
    ideal = sorted((gains.get(x, 1.0) for x in gold), reverse=True)[:5]
    idcg = sum((2 ** g - 1) / math.log2(i + 1) for i, g in enumerate(ideal, 1))
    return {"recall@5": len(set(top5) & gold) / len(gold), "hit@5": float(bool(hits)),
            "mrr@5": 1 / hits[0] if hits else 0.0, "ndcg@5": dcg / idcg if idcg else 0.0,
            "recall@50": len(set(ranked[:50]) & gold) / len(gold)}


def summarize(rows: list[dict]) -> dict:
    keys = ["recall@5", "hit@5", "mrr@5", "ndcg@5", "recall@50"]
    valid = [r for r in rows if not r.get("excluded")]
    out = {k: mean(float(r[k]) for r in valid) if valid else 0.0 for k in keys}
    avg_retrieval = mean(float(r.get("retrieval_seconds", 0)) for r in valid) if valid else 0.0
    avg_ranking = mean(float(r.get("elapsed_seconds", 0)) for r in valid) if valid else 0.0
    out.update({"query_count": len(rows), "valid_query_count": len(valid),
                "excluded_empty_gold": sum(bool(r.get("excluded")) for r in rows),
                "average_retrieval_seconds": avg_retrieval,
                "average_ranking_seconds": avg_ranking,
                "average_seconds": avg_retrieval + avg_ranking,
                "failures": sum(bool(r.get("fallback")) for r in valid)})
    out["failure_rate"] = out["failures"] / len(valid) if valid else 0.0
    return out


def write_metrics_csv(path: str | Path, rows: list[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({k for row in rows for k in row})
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)

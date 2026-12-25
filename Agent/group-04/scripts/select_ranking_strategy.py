from __future__ import annotations

import json
import statistics
from pathlib import Path

from literature_agent.util import atomic_json


ROOT = Path(__file__).resolve().parents[1]
METHODS = {
    "E4": ("dev_e4_hybrid*", "original_query_bge"),
    "E5": ("dev_e5_hybrid*", "enhanced_query_bge"),
    "E6": ("dev_e6_hybrid*", "agent_strategy_selection"),
}


def main() -> int:
    strategies = {}
    for experiment, (pattern, strategy) in METHODS.items():
        runs = []
        for directory in sorted((ROOT / "results").glob(pattern)):
            path = directory / "metrics.json"
            if path.is_file():
                metrics = json.loads(path.read_text(encoding="utf-8"))
                runs.append({"run": directory.name, "ndcg@5": metrics["ndcg@5"],
                             "mrr@5": metrics["mrr@5"], "recall@5": metrics["recall@5"],
                             "failure_rate": metrics["failure_rate"]})
        ndcg = [run["ndcg@5"] for run in runs]
        failures = [run["failure_rate"] for run in runs]
        strategies[experiment] = {
            "strategy": strategy,
            "run_count": len(runs),
            "query_count_per_run": 10,
            "ndcg@5_mean": statistics.mean(ndcg),
            "ndcg@5_min": min(ndcg),
            "ndcg@5_std": statistics.pstdev(ndcg),
            "failure_rate_mean": statistics.mean(failures),
            "failure_rate_max": max(failures),
            "runs": runs,
        }
    eligible = {name: row for name, row in strategies.items() if row["failure_rate_max"] == 0}
    selected = max(eligible, key=lambda name: (eligible[name]["ndcg@5_mean"] - eligible[name]["ndcg@5_std"],
                                               eligible[name]["ndcg@5_min"], name))
    result = {
        "selection_rule": "Among zero-failure strategies, maximize mean nDCG@5 minus its run-to-run standard deviation; break ties by minimum nDCG@5.",
        "selected_experiment": selected,
        "selected_strategy": strategies[selected]["strategy"],
        "strategies": strategies,
        "caveat": "These archived runs reuse the same 10-query development smoke set; attempts are stability repeats, not independent samples.",
    }
    output = ROOT / "results/comparisons/ranking_strategy_selection.json"
    atomic_json(output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

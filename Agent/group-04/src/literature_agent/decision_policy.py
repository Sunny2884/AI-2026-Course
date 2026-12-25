from __future__ import annotations

import re
from typing import Any, Iterable

from .bm25 import BM25Index
from .models import Paper


_ENGLISH_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how",
    "in", "is", "of", "on", "or", "that", "the", "this", "to", "using", "with",
}


def content_tokens(value: str) -> set[str]:
    """Return stable query terms for conservative lexical policy checks."""
    tokens = re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", (value or "").lower())
    return {token for token in tokens if token not in _ENGLISH_STOPWORDS}


def exact_title_finish(query: str, ranked: Iterable[tuple[Paper, float]], config: dict[str, Any]) -> dict[str, Any] | None:
    """Bypass the coverage LLM only for a near-exact title match with an abstract.

    This deliberately avoids a raw BGE-score threshold: the archived development
    calibration did not find a threshold that was both useful and sufficiently safe.
    """
    if not config.get("agent_bypass_on_exact_title", True):
        return None
    query_terms = content_tokens(query)
    minimum_terms = int(config.get("agent_gate_min_query_terms", 3))
    if len(query_terms) < minimum_terms:
        return None
    threshold = float(config.get("agent_gate_title_coverage", 0.9))
    top_n = int(config.get("agent_gate_top_n", 3))
    best = None
    for paper, _score in list(ranked)[:top_n]:
        if not paper.abstract.strip():
            continue
        coverage = len(query_terms & content_tokens(paper.title)) / len(query_terms)
        if best is None or coverage > best[0]:
            best = (coverage, paper)
    if best is None or best[0] < threshold:
        return None
    return {
        "coverage_sufficient": True,
        "missing_aspect": "",
        "action": "finish",
        "search_query": "",
        "reason": f"Deterministic exact-title gate: {best[0]:.0%} query-term coverage in '{best[1].title}'.",
    }


def enforce_supplement_policy(decision: dict[str, Any], original_query: str,
                              config: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Reject redundant or untargeted supplemental queries without another LLM call."""
    diagnostics = {"requested_action": decision.get("action"), "policy_action": decision.get("action")}
    if decision.get("action") != "supplementary_search":
        return decision, diagnostics

    original_terms = content_tokens(original_query)
    supplement_terms = content_tokens(str(decision.get("search_query", "")))
    novelty = supplement_terms - original_terms
    overlap = len(original_terms & supplement_terms) / max(1, len(supplement_terms))
    diagnostics.update({
        "supplement_terms": sorted(supplement_terms),
        "novel_terms": sorted(novelty),
        "overlap_with_original": overlap,
    })
    minimum_novel = int(config.get("supplement_min_novel_terms", 1))
    maximum_overlap = float(config.get("supplement_max_original_overlap", 0.85))
    reasons = []
    if len(supplement_terms) < int(config.get("supplement_min_terms", 2)):
        reasons.append("supplemental query is too short")
    if len(novelty) < minimum_novel:
        reasons.append("supplemental query adds no targeted term")
    if overlap > maximum_overlap:
        reasons.append("supplemental query mostly repeats the original query")
    if not reasons:
        return decision, diagnostics

    diagnostics.update({"policy_action": "finish", "blocked_reasons": reasons})
    return {
        "coverage_sufficient": True,
        "missing_aspect": decision.get("missing_aspect", ""),
        "action": "finish",
        "search_query": "",
        "reason": "Supplement blocked by deterministic policy: " + "; ".join(reasons) + ".",
    }, diagnostics


def select_supplemental_candidates(original_query: str, supplemental_query: str,
                                   initial_ids: set[str], papers: list[Paper],
                                   limit: int) -> list[Paper]:
    """Remove duplicates and cheaply cap additions before the final BGE pass."""
    novel = [paper for paper in papers if paper.paper_id not in initial_ids]
    if not novel or limit <= 0:
        return []
    index = BM25Index.build((paper.paper_id, paper.title + " " + paper.abstract) for paper in novel)
    ranked_ids = [paper_id for paper_id, _ in index.search(original_query + " " + supplemental_query,
                                                            min(limit, len(novel)))]
    by_id = {paper.paper_id: paper for paper in novel}
    return [by_id[paper_id] for paper_id in ranked_ids]

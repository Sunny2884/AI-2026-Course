"""Official MCP server exposing literature retrieval, task-agent ranking and PDF tools."""
from __future__ import annotations

import json
import io
import os
import re
from contextlib import redirect_stdout
from pathlib import Path
from threading import Lock

from mcp.server.fastmcp import FastMCP

from .agents import rerank
from .bm25 import BM25Index
from .llm import LocalLLM
from .models import Paper, ParsedTask
from .online import download_pdf_markdown
from .sources import Sources, merge_deduplicate, search_papers
from .util import load_yaml, record_progress
from .adaptive_experiments import ADAPTIVE_SYSTEM, _valid_decision
from .bge_reranker import BGEReranker
from .decision_policy import enforce_supplement_policy, exact_title_finish, select_supplemental_candidates

ROOT = Path(__file__).resolve().parents[2]
ONLINE = load_yaml(ROOT / "config/online.yaml")
MODEL = load_yaml(ROOT / "config/model.yaml")
if os.getenv("LLAMA_BASE_URL"):
    MODEL["base_url"] = os.environ["LLAMA_BASE_URL"]
if os.getenv("LLAMA_MODEL_NAME"):
    MODEL["model"] = os.environ["LLAMA_MODEL_NAME"]
HYBRID = load_yaml(ROOT / "config/hybrid.yaml")
OPTIMIZED = load_yaml(ROOT / "config/optimized.yaml")
mcp = FastMCP("literature-search-mcp")


class _LazyEmbeddingModels:
    """Load Dense/BGE models on first optimized request and reuse them safely."""
    def __init__(self):
        self.dense = None
        self.reranker = None

    def get_dense(self):
        if self.dense is None:
            from sentence_transformers import SentenceTransformer
            self.dense = SentenceTransformer(HYBRID["dense_model"], device=HYBRID.get("dense_device", "cuda"))
            self.dense.max_seq_length = int(HYBRID.get("dense_max_length", 512))
        return self.dense

    def get_reranker(self):
        if self.reranker is None:
            self.reranker = BGEReranker(
                HYBRID["reranker_model"], HYBRID.get("reranker_device", "cuda"),
                bool(HYBRID.get("reranker_fp16", True)), int(HYBRID.get("reranker_batch_size", 8)),
                int(HYBRID.get("reranker_max_length", 512)))
        return self.reranker

    def close(self):
        if self.reranker is not None:
            self.reranker.close()
        self.reranker = None
        self.dense = None
        try:
            import gc
            import torch
            gc.collect()
            torch.cuda.empty_cache()
        except Exception:
            pass


_EMBEDDING_MODELS = _LazyEmbeddingModels()
_EMBEDDING_LOCK = Lock()


def _safe_run_dir(value: str) -> Path:
    base = (ROOT / "reports/runs").resolve()
    target = (base / value).resolve()
    if target != base and base not in target.parents:
        raise ValueError("run directory must stay under reports/runs")
    target.mkdir(parents=True, exist_ok=True)
    return target


@mcp.tool()
def search_multi_source(query: str, per_source_limit: int = 50, candidate_limit: int = 50,
                       run_id: str | None = None) -> str:
    """Search configured sources, deduplicate, and BM25-rank candidates."""
    log = _safe_run_dir(run_id) / "tool_calls.jsonl" if run_id else None
    return json.dumps(search_papers(query, ONLINE, per_source_limit, candidate_limit, error_log=log),
                      ensure_ascii=False)


@mcp.tool()
def task_agent_rerank(research_task: str, parsed_task_json: str, papers_json: str, top_k: int = 5) -> str:
    """Use the local Llama task agent to relevance-score candidates and return Top-k."""
    parsed_raw = json.loads(parsed_task_json)
    parsed = ParsedTask.from_dict(parsed_raw, research_task)
    papers = [Paper.from_dict(x) for x in json.loads(papers_json)]
    ranked, batches = rerank(LocalLLM(MODEL), research_task, parsed, papers, int(MODEL.get("batch_size", 5)))
    return json.dumps({"top_k": [p.to_dict() for p in ranked[:max(1, top_k)]],
        "ranked_candidates": [p.to_dict() for p in ranked],
        "ranked_count": len(ranked), "agent_batches": batches,
        "fallback_batches": sum(bool(x["fallback"]) for x in batches)}, ensure_ascii=False)


def _hybrid_bge(query: str, papers: list[Paper], limit: int = 50, *, embedding_cache=None):
    """Hybrid retrieval over real online candidates, followed by BGE scoring."""
    if not papers:
        return []
    import numpy as np
    embedding_cache = embedding_cache if embedding_cache is not None else {}
    with _EMBEDDING_LOCK:
        bm=BM25Index.build((p.paper_id,p.title+" "+p.abstract) for p in papers)
        bm_ids=[x[0] for x in bm.search(query,min(50,len(papers)))]
        dense=_EMBEDDING_MODELS.get_dense()
        missing=[p for p in papers if p.paper_id not in embedding_cache]
        if missing:
            vectors=dense.encode([p.title+"\n"+p.abstract for p in missing],
                batch_size=int(HYBRID.get("dense_batch_size",64)),normalize_embeddings=True,convert_to_numpy=True)
            embedding_cache.update({paper.paper_id: vector for paper,vector in zip(missing,vectors)})
        de=np.stack([embedding_cache[p.paper_id] for p in papers])
        qe=dense.encode([HYBRID.get("dense_query_prefix","")+query],normalize_embeddings=True,convert_to_numpy=True)[0]
        dense_ids=[papers[i].paper_id for i in np.argsort(-(de@qe))[:min(50,len(papers))]]
        fused={}
        for ids in (bm_ids,dense_ids):
            for rank,pid in enumerate(ids,1): fused[pid]=fused.get(pid,0)+1/(60+rank)
        by={p.paper_id:p for p in papers}
        ids=[x[0] for x in sorted(fused.items(),key=lambda x:(-x[1],x[0]))[:limit]]
        scores,_=_EMBEDDING_MODELS.get_reranker().score(query,[by[x].title+"\n"+by[x].abstract for x in ids])
        return [(by[paper_id], float(score)) for paper_id, score in sorted(zip(ids, scores), key=lambda row: (-row[1], row[0]))]


@mcp.tool()
def optimized_adaptive_search(research_task: str, query: str, top_k: int = 5,
                              run_id: str | None = None) -> str:
    """Run real multi-source Hybrid+BGE retrieval and one controlled task-agent supplement."""
    log = _safe_run_dir(run_id) / "tool_calls.jsonl" if run_id else None
    groups,errors=Sources(ONLINE).search_all(query,int(ONLINE.get("per_source_limit",50)),error_log=log)
    initial_all=merge_deduplicate(groups)
    record_progress(log, "search_bge", papers_total=len(initial_all))
    embedding_cache={}
    initial_ranked=_hybrid_bge(research_task,initial_all,50,embedding_cache=embedding_cache)
    evidence=[{"title":p.title,"abstract":p.abstract[:900]} for p, _ in initial_ranked[:10]]
    decision=exact_title_finish(research_task,initial_ranked,OPTIMIZED)
    decision_source="deterministic_exact_title" if decision else "llama_coverage_agent"
    if decision is None:
        llm=LocalLLM(MODEL)
        record_progress(log, "search_coverage")
        try: decision=llm.json_chat(ADAPTIVE_SYSTEM,json.dumps({"query":research_task,"top_10":evidence},ensure_ascii=False))
        except Exception as exc: decision=None; decision_error=str(exc)
    valid,validation_error=_valid_decision(decision)
    if not valid:
        decision={"coverage_sufficient":True,"missing_aspect":"","action":"finish","search_query":"","reason":"Invalid Agent output; fallback to initial ranking."}
        decision_source="safe_fallback"
    decision,policy=enforce_supplement_policy(decision,research_task,OPTIMIZED)
    supplemental_counts={}; supplemental_errors={}; added=[]; final_all=initial_all
    supplemental_discovered=0
    if decision["action"]=="supplementary_search":
        extra_groups,supplemental_errors=Sources(ONLINE).search_all(
            decision["search_query"], int(OPTIMIZED.get("supplement_per_source_limit",10)), error_log=log, phase="supplement")
        supplemental_counts={k:len(v) for k,v in extra_groups.items()}; extra=merge_deduplicate(extra_groups)
        old={p.paper_id for p in initial_all}; supplemental_discovered=sum(p.paper_id not in old for p in extra)
        selected=select_supplemental_candidates(research_task,decision["search_query"],old,extra,
                                                int(OPTIMIZED.get("max_new_candidates",20)))
        added=[p.paper_id for p in selected]
        initial_top=[paper for paper,_ in initial_ranked]
        final_all=merge_deduplicate({"initial":initial_top,"supplemental":selected})
        final_all=final_all[:int(OPTIMIZED.get("max_final_candidates",70))]
    final_ranked = initial_ranked
    if decision["action"] == "supplementary_search":
        record_progress(log, "search_bge", phase="supplement", papers_total=len(final_all))
        final_ranked = _hybrid_bge(research_task, final_all, 50, embedding_cache=embedding_cache)
    reuse=os.getenv("LIT_AGENT_REUSE_EMBEDDING_MODELS",str(OPTIMIZED.get("reuse_embedding_models",True))).lower()
    if reuse in {"0","false","no"}:
        _EMBEDDING_MODELS.close()
    candidates = [{**paper.to_dict(), "bge_score": score, "final_rank": rank}
                  for rank, (paper, score) in enumerate(final_ranked, 1)]
    return json.dumps({"top_k":candidates[:max(1,top_k)], "ranked_candidates": candidates,
        "source_counts":{k:len(v) for k,v in groups.items()},"source_errors":errors,
        "raw_total":sum(map(len,groups.values())),"deduplicated_candidates":len(initial_all),
        "initial_ranked_ids":[p.paper_id for p, _ in initial_ranked],"decision":decision,"decision_valid":valid,
        "decision_source":decision_source,"decision_policy":policy,
        "decision_error":validation_error or locals().get("decision_error"),"supplemental_source_counts":supplemental_counts,
        "supplemental_source_errors":supplemental_errors,"new_candidate_ids":added,
        "supplemental_discovered":supplemental_discovered,"supplemental_selected":len(added),
        "final_candidate_count":len(final_all),"final_ranked_ids":[p.paper_id for p, _ in final_ranked]},ensure_ascii=False)


@mcp.tool()
def download_and_convert_papers(papers_json: str, run_id: str) -> str:
    """Download public Top-k PDFs and convert them to Markdown with PyMuPDF4LLM."""
    run_dir = _safe_run_dir(run_id); results = []
    log = run_dir / "tool_calls.jsonl"
    papers = json.loads(papers_json)
    record_progress(log, "report_pdfs", completed=0, total=len(papers))
    for index, raw in enumerate(papers, 1):
        paper = Paper.from_dict(raw)
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", paper.paper_id)

        def progress(step):
            record_progress(log, "report_pdfs", completed=index - 1, total=len(papers), step=step)

        with redirect_stdout(io.StringIO()):  # Keep converter output off the MCP stdio stream.
            result = download_pdf_markdown(paper, run_dir / "papers" / safe, ONLINE, progress=progress)
        results.append(result)
        record_progress(log, "report_pdfs", completed=index, total=len(papers))
    return json.dumps({"papers": results}, ensure_ascii=False)


def main():
    mcp.run(transport="stdio")


if __name__ == "__main__": main()

from __future__ import annotations

from .llm import LocalLLM
from .models import Paper, ParsedTask

TASK_SYSTEM = """You parse literature-search requests. Return JSON only with keys keywords,
expanded_queries, focus_topics, filters. Preserve only explicit filters; never invent years,
venues, languages, or study types. Use short strings."""
RANK_SYSTEM = """You are a conservative academic relevance judge. Score each supplied paper
0-100 using direct question relevance, topic coverage, and domain/method fit; do not reward
surface keyword overlap alone. Return JSON object {\"scores\":[{\"paper_id\":str,
\"score\":number,\"reason\":str}]}. Each reason must be at most 12 words. Score every ID
exactly once and never create IDs."""


def parse_task(llm: LocalLLM, request: str) -> ParsedTask:
    return ParsedTask.from_dict(llm.json_chat(TASK_SYSTEM, request), request)


def rerank(llm: LocalLLM, request: str, parsed: ParsedTask, papers: list[Paper], batch_size: int = 5) -> tuple[list[Paper], list[dict]]:
    logs: list[dict] = []
    batches=[papers[start:start+batch_size] for start in range(0,len(papers),batch_size)]
    payloads=[{"request":request,"task":parsed.__dict__,"papers":[
        {"paper_id":p.paper_id,"title":p.title,"abstract":p.abstract[:2500]} for p in batch]} for batch in batches]
    try: outputs=llm.json_chat_batch(RANK_SYSTEM,[__import__("json").dumps(x,ensure_ascii=False) for x in payloads])
    except Exception: outputs=[None]*len(batches)
    for batch,out in zip(batches,outputs):
        fallback = False
        try:
            if out is None: raise ValueError("batched inference failed")
            scores = out if isinstance(out, list) else out.get("scores", [])
            by_id = {str(x["paper_id"]): x for x in scores}
            if set(by_id) != {p.paper_id for p in batch}: raise ValueError("missing/duplicate/unknown IDs")
            for p in batch:
                item = by_id[p.paper_id]; p.agent_score = max(0.0, min(100.0, float(item["score"])))
                p.agent_reason = str(item.get("reason", ""))
        except Exception as exc:
            fallback = True
            for p in batch: p.agent_score = p.initial_score; p.agent_reason = f"BM25 fallback: {exc}"
        logs.append({"paper_ids": [p.paper_id for p in batch], "fallback": fallback})
    ranked = sorted(papers, key=lambda p: (-(p.agent_score or 0), -p.initial_score, p.paper_id))
    for i, p in enumerate(ranked, 1): p.final_rank = i
    return ranked, logs


def rerank_many(llm: LocalLLM, jobs: list[tuple[str, ParsedTask, list[Paper]]],
                batch_size: int = 5) -> list[tuple[list[Paper], list[dict]]]:
    """Apply the exact single-query prompt/scoring policy to several queries per GPU call."""
    import json
    flat=[]; owners=[]
    for job_index,(request,parsed,papers) in enumerate(jobs):
        for start in range(0,len(papers),batch_size):
            batch=papers[start:start+batch_size]
            flat.append(json.dumps({"request":request,"task":parsed.__dict__,"papers":[
                {"paper_id":p.paper_id,"title":p.title,"abstract":p.abstract[:2500]} for p in batch
            ]},ensure_ascii=False))
            owners.append((job_index,batch))
    try: outputs=llm.json_chat_batch(RANK_SYSTEM,flat)
    except Exception: outputs=[None]*len(flat)
    logs=[[] for _ in jobs]
    for (job_index,batch),out in zip(owners,outputs):
        fallback=False
        try:
            if out is None: raise ValueError("batched inference failed")
            scores=out if isinstance(out,list) else out.get("scores",[])
            by_id={str(x["paper_id"]):x for x in scores}
            if set(by_id)!={p.paper_id for p in batch}: raise ValueError("missing/duplicate/unknown IDs")
            for p in batch:
                item=by_id[p.paper_id]
                p.agent_score=max(0.0,min(100.0,float(item["score"])))
                p.agent_reason=str(item.get("reason",""))
        except Exception as exc:
            fallback=True
            for p in batch:
                p.agent_score=p.initial_score; p.agent_reason=f"BGE fallback: {exc}"
        logs[job_index].append({"paper_ids":[p.paper_id for p in batch],"fallback":fallback})
    results=[]
    for (_,_,papers),job_logs in zip(jobs,logs):
        ranked=sorted(papers,key=lambda p:(-(p.agent_score or 0),-p.initial_score,p.paper_id))
        for i,p in enumerate(ranked,1): p.final_rank=i
        results.append((ranked,job_logs))
    return results

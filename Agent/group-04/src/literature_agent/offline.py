from __future__ import annotations

import json
import time
from pathlib import Path

from .agents import rerank
from .bm25 import BM25Index
from .evaluation import query_metrics, summarize, write_metrics_csv
from .models import Paper, ParsedTask
from .util import append_jsonl, atomic_json, read_jsonl


def build_candidates(corpus: list[dict], queries: list[dict], cfg: dict, path: str | Path):
    index=BM25Index.build(((x["paper_id"],x["title"]+" "+x["abstract"]) for x in corpus),cfg.get("bm25_k1",1.5),cfg.get("bm25_b",.75))
    done={x["query_id"] for x in read_jsonl(path)}
    for q in queries:
        if q["query_id"] in done: continue
        t=time.perf_counter(); hits=index.search(q["query"],cfg.get("candidate_k",50))
        append_jsonl(path,[{"query_id":q["query_id"],"elapsed_seconds":time.perf_counter()-t,
            "candidates":[{"paper_id":pid,"bm25_score":score,"bm25_rank":i} for i,(pid,score) in enumerate(hits,1)]}])


def run_baseline(queries, candidates_path, output_dir, method="bm25", corpus=None, llm=None, model_cfg=None):
    out=Path(output_dir); pred=out/"predictions.jsonl"; done={x["query_id"] for x in read_jsonl(pred)}
    cand={x["query_id"]:x for x in read_jsonl(candidates_path)}; corpus_by={x["paper_id"]:x for x in (corpus or [])}
    q_by={x["query_id"]:x for x in queries}
    for qid,q in q_by.items():
        if qid in done: continue
        c=cand[qid]["candidates"]; fallback=False; start=time.perf_counter(); score_logs=[]
        if method=="agent":
            papers=[Paper(x["paper_id"],corpus_by[x["paper_id"]]["title"],corpus_by[x["paper_id"]]["abstract"],initial_score=x["bm25_score"]) for x in c]
            parsed=ParsedTask(q["query"],[],[q["query"]],[],{})
            ranked,score_logs=rerank(llm,q["query"],parsed,papers,int(model_cfg.get("batch_size",5)))
            ids=[p.paper_id for p in ranked]; fallback=any(x["fallback"] for x in score_logs)
            append_jsonl(out/"agent_scores.jsonl",[{"query_id":qid,"papers":[p.to_dict() for p in ranked],"batches":score_logs}])
        else: ids=[x["paper_id"] for x in c]
        append_jsonl(pred,[{"query_id":qid,"ranked_ids":ids,"top5":ids[:5],"elapsed_seconds":time.perf_counter()-start,
            "retrieval_seconds":cand[qid].get("elapsed_seconds",0),"fallback":fallback}])
    rows=[]
    for p in read_jsonl(pred):
        q=q_by[p["query_id"]]
        if not q["gold_ids"]: rows.append({"query_id":p["query_id"],"excluded":True}); continue
        rows.append({"query_id":p["query_id"],**query_metrics(p["ranked_ids"],set(q["gold_ids"]),q.get("gains")),
            "elapsed_seconds":p["elapsed_seconds"],"retrieval_seconds":p.get("retrieval_seconds",0),
            "fallback":p["fallback"],"excluded":False})
    write_metrics_csv(out/"per_query_metrics.csv",rows); atomic_json(out/"metrics.json",summarize(rows)); return summarize(rows)


def compare(a: dict,b: dict,out_dir):
    keys=["recall@5","hit@5","mrr@5","ndcg@5","recall@50","average_seconds","failure_rate"]
    rows=[{"metric":k,"bm25":a.get(k,0),"bm25_agent":b.get(k,0),"absolute_change":b.get(k,0)-a.get(k,0)} for k in keys]
    out=Path(out_dir); write_metrics_csv(out/"baseline_comparison.csv",rows)
    lines=["# Baseline comparison","","| Metric | BM25 | BM25 + Agent | Absolute change |","|---|---:|---:|---:|"]
    lines += [f"| {r['metric']} | {r['bm25']:.6f} | {r['bm25_agent']:.6f} | {r['absolute_change']:+.6f} |" for r in rows]
    (out/"baseline_comparison.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def write_failure_analysis(predictions_path, scores_path, output_path):
    predictions={x["query_id"]:x for x in read_jsonl(predictions_path)}
    scores={x["query_id"]:x for x in read_jsonl(scores_path)}
    rows=[]
    for qid,pred in predictions.items():
        batches=scores.get(qid,{}).get("batches",[])
        failed=sum(bool(x.get("fallback")) for x in batches)
        if failed:
            rows.append({"query_id":qid,"fallback":True,"failed_batches":failed,
                         "total_batches":len(batches),"elapsed_seconds":pred.get("elapsed_seconds",0)})
    write_metrics_csv(output_path,rows)

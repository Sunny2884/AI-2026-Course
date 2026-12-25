from __future__ import annotations

import csv
import json
import time
from pathlib import Path

from .agents import rerank_many
from .bge_reranker import BGEReranker
from .evaluation import query_metrics, summarize, write_metrics_csv
from .models import Paper, ParsedTask
from .util import append_jsonl, atomic_json, read_jsonl


def _assets(queries,candidates_path,corpus):
    q_by={x["query_id"]:x for x in queries}
    cand={x["query_id"]:x for x in read_jsonl(candidates_path)}
    corpus_by={x["paper_id"]:x for x in corpus}
    missing=set(q_by)-set(cand)
    if missing: raise ValueError(f"candidate file missing {len(missing)} fixed queries")
    if any(len(cand[q]["candidates"]) != 50 for q in q_by):
        raise ValueError("all experiments require the unchanged BM25 Top-50")
    return q_by,cand,corpus_by


def _evaluate(queries,pred_path,out):
    q_by={x["query_id"]:x for x in queries}; rows=[]
    for p in read_jsonl(pred_path):
        q=q_by[p["query_id"]]
        if not q["gold_ids"]: rows.append({"query_id":p["query_id"],"excluded":True}); continue
        rows.append({"query_id":p["query_id"],**query_metrics(p["ranked_ids"],set(q["gold_ids"]),q.get("gains")),
            "elapsed_seconds":p["elapsed_seconds"],"retrieval_seconds":p.get("retrieval_seconds",0),
            "fallback":p.get("fallback",False),"excluded":False})
    write_metrics_csv(Path(out)/"per_query_metrics.csv",rows)
    metrics=summarize(rows); atomic_json(Path(out)/"metrics.json",metrics); return metrics


def run_e2(queries,candidates_path,corpus,out_dir,cfg):
    out=Path(out_dir); out.mkdir(parents=True,exist_ok=True)
    pred=out/"predictions.jsonl"; scores_path=out/"bge_scores.jsonl"
    done={x["query_id"] for x in read_jsonl(pred)}
    q_by,cand,corpus_by=_assets(queries,candidates_path,corpus)
    model=BGEReranker(cfg["model"],cfg.get("device","cuda"),bool(cfg.get("use_fp16",True)),
                      int(cfg.get("batch_size",8)),int(cfg.get("max_length",512)))
    try:
        for qid,q in q_by.items():
            if qid in done: continue
            candidates=cand[qid]["candidates"]
            documents=[corpus_by[x["paper_id"]]["title"]+"\n"+corpus_by[x["paper_id"]]["abstract"] for x in candidates]
            fallback=False; error=None; start=time.perf_counter()
            try:
                bge_scores,inference_seconds=model.score(q["query"],documents)
                ranked=sorted(zip(candidates,bge_scores),key=lambda z:(-z[1],z[0]["bm25_rank"],z[0]["paper_id"]))
            except Exception as exc:
                fallback=True; error=f"{type(exc).__name__}: {exc}"; inference_seconds=time.perf_counter()-start
                ranked=[(x,float(x["bm25_score"])) for x in candidates]
            rows=[]
            for rank,(item,score) in enumerate(ranked,1):
                rows.append({"paper_id":item["paper_id"],"bm25_rank":item["bm25_rank"],
                    "bm25_score":item["bm25_score"],"bge_score":score,"bge_rank":rank})
            ids=[x["paper_id"] for x in rows]
            append_jsonl(scores_path,[{"query_id":qid,"papers":rows,"fallback":fallback,"error":error,
                                      "inference_seconds":inference_seconds}])
            append_jsonl(pred,[{"query_id":qid,"ranked_ids":ids,"top5":ids[:5],
                "elapsed_seconds":time.perf_counter()-start,"retrieval_seconds":cand[qid].get("elapsed_seconds",0),
                "fallback":fallback,"error":error}])
    finally:
        model.close()
    return _evaluate(queries,pred,out)


def run_e3(queries,candidates_path,corpus,e2_scores_path,out_dir,llm,model_cfg,cfg):
    out=Path(out_dir); out.mkdir(parents=True,exist_ok=True)
    pred=out/"predictions.jsonl"; score_path=out/"joint_scores.jsonl"
    done={x["query_id"] for x in read_jsonl(pred)}
    q_by,cand,corpus_by=_assets(queries,candidates_path,corpus)
    e2={x["query_id"]:x for x in read_jsonl(e2_scores_path)}
    if set(q_by)-set(e2): raise ValueError("E2 scores must be complete before E3")
    top_n=int(cfg.get("bge_top_n",15)); batch=int(cfg.get("llama_batch_size",model_cfg.get("batch_size",5)))
    pending=[(qid,q) for qid,q in q_by.items() if qid not in done]
    query_batch=int(cfg.get("llama_query_batch",3))
    for offset in range(0,len(pending),query_batch):
        group=pending[offset:offset+query_batch]; prepared=[]; starts={}
        for qid,q in group:
            starts[qid]=time.perf_counter(); selected=e2[qid]["papers"][:top_n]; papers=[]
            for x in selected:
                c=corpus_by[x["paper_id"]]
                papers.append(Paper(x["paper_id"],c["title"],c["abstract"],initial_score=float(x["bge_score"])))
            prepared.append((q["query"],ParsedTask(q["query"],[],[q["query"]],[],{}),papers))
        results=rerank_many(llm,prepared,batch)
        group_elapsed=time.perf_counter()-min(starts.values())
        for (qid,q),(ranked,logs) in zip(group,results):
            bge=e2[qid]["papers"]; selected=bge[:top_n]
            fallback=any(x["fallback"] for x in logs); top15=[p.paper_id for p in ranked]
            remaining=[x["paper_id"] for x in bge[top_n:]]; ids=top15+remaining
            gold=set(q["gold_ids"]); top50_ids={x["paper_id"] for x in bge}
            coverage={"gold_total":len(gold),"gold_in_bm25_top50":len(gold & top50_ids),
                      "gold_in_bge_top15":len(gold & set(top15)),
                      "gold_lost_by_top15":len((gold & top50_ids)-set(top15))}
            append_jsonl(score_path,[{"query_id":qid,"bge_top15":selected,
                "llama_ranked_top15":[p.to_dict() for p in ranked],"batches":logs,"coverage":coverage}])
            append_jsonl(pred,[{"query_id":qid,"ranked_ids":ids,"top5":ids[:5],
                "elapsed_seconds":group_elapsed/len(group),"retrieval_seconds":cand[qid].get("elapsed_seconds",0),
                "fallback":fallback}])
    metrics=_evaluate(queries,pred,out)
    coverage_rows=[x["coverage"] for x in read_jsonl(score_path)]
    metrics["bge_top15_gold_coverage_of_top50"]=(sum(x["gold_in_bge_top15"] for x in coverage_rows)/
        sum(x["gold_in_bm25_top50"] for x in coverage_rows)) if sum(x["gold_in_bm25_top50"] for x in coverage_rows) else 0
    metrics["gold_lost_by_top15_total"]=sum(x["gold_lost_by_top15"] for x in coverage_rows)
    atomic_json(out/"metrics.json",metrics); return metrics


def build_comparison(queries,results_root):
    root=Path(results_root)
    methods={"E0":root/"baseline_bm25","E1":root/"baseline_agent","E2":root/"e2_bge","E3":root/"e3_bge_llama"}
    metrics={k:json.loads((p/"metrics.json").read_text()) for k,p in methods.items()}
    keys=["recall@5","hit@5","mrr@5","ndcg@5","recall@50","average_seconds","failure_rate"]
    rows=[{"experiment":name,**{k:m.get(k,0) for k in keys}} for name,m in metrics.items()]
    out=root/"comparisons"; out.mkdir(parents=True,exist_ok=True); write_metrics_csv(out/"e0_e3_comparison.csv",rows)
    lines=["# E0–E3 comparison","","| Experiment | Recall@5 | Hit@5 | MRR@5 | nDCG@5 | Recall@50 | Avg seconds | Failure rate |","|---|---:|---:|---:|---:|---:|---:|---:|"]
    lines += [f"| {r['experiment']} | {r['recall@5']:.6f} | {r['hit@5']:.6f} | {r['mrr@5']:.6f} | {r['ndcg@5']:.6f} | {r['recall@50']:.6f} | {r['average_seconds']:.4f} | {r['failure_rate']:.6f} |" for r in rows]
    (out/"e0_e3_comparison.md").write_text("\n".join(lines)+"\n")
    per={name:{r["query_id"]:r for r in _read_csv(path/"per_query_metrics.csv")} for name,path in methods.items()}
    changes=[]
    for q in queries:
        qid=q["query_id"]
        row={"query_id":qid,"query":q["query"]}
        for name in methods:
            for k in ("recall@5","mrr@5","ndcg@5"):
                row[f"{name}_{k}"]=float(per[name][qid][k])
        row["E2_minus_E1_ndcg"]=row["E2_ndcg@5"]-row["E1_ndcg@5"]
        row["E3_minus_E2_ndcg"]=row["E3_ndcg@5"]-row["E2_ndcg@5"]
        changes.append(row)
    write_metrics_csv(out/"per_query_rank_changes.csv",changes)
    coverage=[x["coverage"]|{"query_id":x["query_id"]} for x in read_jsonl(methods["E3"]/"joint_scores.jsonl")]
    write_metrics_csv(out/"e3_top15_coverage.csv",coverage)
    improved=sorted((x for x in changes if x["E3_minus_E2_ndcg"]>0),key=lambda x:-x["E3_minus_E2_ndcg"])
    harmed=sorted((x for x in changes if x["E3_minus_E2_ndcg"]<0),key=lambda x:x["E3_minus_E2_ndcg"])
    analysis={"E2_minus_E1":{k:metrics["E2"][k]-metrics["E1"][k] for k in keys[:4]},
              "E3_minus_E2":{k:metrics["E3"][k]-metrics["E2"][k] for k in keys[:4]},
              "e3_improved_query_count":len(improved),"e3_harmed_query_count":len(harmed),
              "top_improved":improved[:10],"top_harmed":harmed[:10],
              "bge_top15_gold_coverage_of_top50":metrics["E3"].get("bge_top15_gold_coverage_of_top50"),
              "gold_lost_by_top15_total":metrics["E3"].get("gold_lost_by_top15_total")}
    atomic_json(out/"e0_e3_analysis.json",analysis); return rows,analysis


def _read_csv(path):
    with open(path,encoding="utf-8") as f: return list(csv.DictReader(f))

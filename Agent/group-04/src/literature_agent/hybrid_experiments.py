from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Callable

import numpy as np

from .agents import RANK_SYSTEM
from .bge_reranker import BGEReranker
from .bm25 import BM25Index
from .evaluation import query_metrics, summarize, write_metrics_csv
from .util import append_jsonl, atomic_json, read_jsonl

DECISION_SYSTEM = """You are a research-retrieval decision agent. Analyze only the user query.
Return one JSON object with exactly these keys: core_topic (string), research_focus (string),
required_aspects (array of short strings), exclusion_criteria (array of short strings),
refined_query (string), strategy (one of original, enhanced, dual).
Use at most 3 required aspects and 2 exclusions; keep every string under 25 words.
Choose original when the query is already precise; enhanced when clarification materially helps;
dual when lexical wording and semantic intent are both important. Never mention paper IDs, rankings,
relevance labels, gold data, or evaluation metrics. Do not answer the research question."""
DECISION_SYSTEM += """ Apply this fixed checklist: choose original for a detailed query that already
states a specific method, claim, dataset, or comparison; choose dual when exact names/acronyms and
broader semantic constraints must both be preserved; choose enhanced only for vague or broad queries
whose intent is underspecified. Do not choose enhanced merely because rewriting is possible."""


def build_dense_index(corpus: list[dict], index_dir: Path, cfg: dict):
    from sentence_transformers import SentenceTransformer
    index_dir.mkdir(parents=True,exist_ok=True)
    emb_path=index_dir/"bge_base_en_v1_5.fp16.npy"; ids_path=index_dir/"bge_base_en_v1_5.ids.json"
    if emb_path.exists() and ids_path.exists(): return emb_path,ids_path
    model=SentenceTransformer(cfg["dense_model"],device=cfg.get("dense_device","cuda"))
    model.max_seq_length=int(cfg.get("dense_max_length",512))
    docs=[x["title"]+"\n"+x["abstract"] for x in corpus]
    emb=model.encode(docs,batch_size=int(cfg.get("dense_batch_size",64)),normalize_embeddings=True,
        convert_to_numpy=True,show_progress_bar=True).astype("float16")
    np.save(emb_path,emb); atomic_json(ids_path,[x["paper_id"] for x in corpus])
    del model; __import__("torch").cuda.empty_cache(); return emb_path,ids_path


def build_hybrid_candidates(queries,corpus,index_dir,out_path,cfg,bm25_candidates_path=None):
    from sentence_transformers import SentenceTransformer
    done={x["query_id"] for x in read_jsonl(out_path)}
    emb=np.load(index_dir/"bge_base_en_v1_5.fp16.npy",mmap_mode="r")
    ids=json.loads((index_dir/"bge_base_en_v1_5.ids.json").read_text())
    bm25_saved={x["query_id"]:x for x in read_jsonl(bm25_candidates_path)} if bm25_candidates_path else None
    bm25=None
    if bm25_saved is None:
        bm25=BM25Index.build(((x["paper_id"],x["title"]+" "+x["abstract"]) for x in corpus))
    model=SentenceTransformer(cfg["dense_model"],device=cfg.get("dense_device","cuda"))
    model.max_seq_length=int(cfg.get("dense_max_length",512)); prefix=cfg.get("dense_query_prefix","")
    pending=[q for q in queries if q["query_id"] not in done]
    if not pending:
        del model; __import__("torch").cuda.empty_cache(); return
    encode_started=time.perf_counter()
    query_emb=model.encode([prefix+q["query"] for q in pending],batch_size=64,
        normalize_embeddings=True,convert_to_numpy=True,show_progress_bar=True).astype("float32")
    query_encode_seconds=(time.perf_counter()-encode_started)/len(pending)
    # Corpus embeddings are only ~100 MB; float32 matrix multiplication is deterministic and fast.
    corpus_matrix=np.asarray(emb,dtype="float32")
    for q,qe in zip(pending,query_emb):
        start=time.perf_counter(); scores=corpus_matrix@qe
        k=int(cfg.get("dense_top_k",50)); idx=np.argpartition(scores,-k)[-k:]
        idx=idx[np.argsort(-scores[idx],kind="stable")]
        dense=[{"paper_id":ids[i],"dense_score":float(scores[i]),"dense_rank":r} for r,i in enumerate(idx,1)]
        if bm25_saved is not None: bm=bm25_saved[q["query_id"]]["candidates"][:int(cfg.get("bm25_top_k",50))]
        else:
            bm=[{"paper_id":pid,"bm25_score":score,"bm25_rank":r} for r,(pid,score) in enumerate(bm25.search(q["query"],int(cfg.get("bm25_top_k",50))),1)]
        by={}
        rrf_k=float(cfg.get("rrf_k",60))
        for x in bm:
            z=by.setdefault(x["paper_id"],{"paper_id":x["paper_id"],"bm25_rank":None,"bm25_score":None,"dense_rank":None,"dense_score":None,"rrf_score":0.0})
            z.update({"bm25_rank":x["bm25_rank"],"bm25_score":x["bm25_score"]}); z["rrf_score"]+=1/(rrf_k+x["bm25_rank"])
        for x in dense:
            z=by.setdefault(x["paper_id"],{"paper_id":x["paper_id"],"bm25_rank":None,"bm25_score":None,"dense_rank":None,"dense_score":None,"rrf_score":0.0})
            z.update({"dense_rank":x["dense_rank"],"dense_score":x["dense_score"]}); z["rrf_score"]+=1/(rrf_k+x["dense_rank"])
        fused=sorted(by.values(),key=lambda x:(-x["rrf_score"],x["bm25_rank"] or 10**9,x["dense_rank"] or 10**9,x["paper_id"]))[:int(cfg.get("hybrid_top_k",50))]
        for rank,x in enumerate(fused,1): x["rrf_rank"]=rank
        append_jsonl(out_path,[{"query_id":q["query_id"],"query":q["query"],"bm25_top50":bm,"dense_top50":dense,
            "candidates":fused,"dense_query_seconds":query_encode_seconds,
            "elapsed_seconds":time.perf_counter()-start+query_encode_seconds}])
    del model; __import__("torch").cuda.empty_cache()


def generate_decisions(queries,out_path,llm):
    done={x["query_id"] for x in read_jsonl(out_path)}; pending=[x for x in queries if x["query_id"] not in done]
    size=int(llm.config.get("parallel_prompts",10))
    for offset in range(0,len(pending),size):
        group=pending[offset:offset+size]; started=time.perf_counter()
        users=[json.dumps({"query":x["query"]},ensure_ascii=False) for x in group]
        try: outputs=llm.json_chat_batch(DECISION_SYSTEM,users)
        except Exception: outputs=[None]*len(users)
        base_elapsed=(time.perf_counter()-started)/len(group)
        for q,out in zip(group,outputs):
            item_started=time.perf_counter(); valid,error=_validate_decision(out)
            if not valid:
                try:
                    out=llm.json_chat(DECISION_SYSTEM,json.dumps({"query":q["query"]},ensure_ascii=False))
                    valid,error=_validate_decision(out)
                except Exception as exc:
                    error=f"batch invalid; individual retry failed: {exc}"
            decision=out if valid else {"core_topic":"","research_focus":"","required_aspects":[],"exclusion_criteria":[],
                "refined_query":q["query"],"strategy":"original"}
            append_jsonl(out_path,[{"query_id":q["query_id"],"query":q["query"],"decision":decision,
                "valid":valid,"error":error,"prompt_version":"decision_v1",
                "elapsed_seconds":base_elapsed+(time.perf_counter()-item_started)}])


def _validate_decision(x):
    try:
        if not isinstance(x,dict): raise ValueError("not an object")
        allowed={"core_topic","research_focus","required_aspects","exclusion_criteria","refined_query","strategy"}
        if set(x) != allowed: raise ValueError(f"unexpected decision keys: {sorted(set(x)-allowed)}")
        for k in ("core_topic","research_focus","refined_query"):
            if not isinstance(x.get(k),str) or not x[k].strip(): raise ValueError(f"invalid {k}")
        for k in ("required_aspects","exclusion_criteria"):
            if not isinstance(x.get(k),list) or not all(isinstance(v,str) for v in x[k]): raise ValueError(f"invalid {k}")
        if x.get("strategy") not in {"original","enhanced","dual"}: raise ValueError("invalid strategy")
        return True,None
    except Exception as exc: return False,str(exc)


def enhanced_query(query,decision):
    aspects="; ".join(decision["required_aspects"])
    exclusions="; ".join(decision["exclusion_criteria"])
    return (f"{decision['refined_query']} Core topic: {decision['core_topic']}. Research focus: "
            f"{decision['research_focus']}. Required aspects: {aspects or 'none'}. "
            f"Exclude: {exclusions or 'none'}. Original query: {query}")


def run_bge_condition(queries,candidate_path,corpus,out_dir,cfg,query_builder: Callable,decisions_path=None):
    out=Path(out_dir); out.mkdir(parents=True,exist_ok=True); pred=out/"predictions.jsonl"; score_path=out/"scores.jsonl"
    done={x["query_id"] for x in read_jsonl(pred)}; cand={x["query_id"]:x for x in read_jsonl(candidate_path)}
    corpus_by={x["paper_id"]:x for x in corpus}; decisions={x["query_id"]:x for x in read_jsonl(decisions_path)} if decisions_path else {}
    model=BGEReranker(cfg["reranker_model"],cfg.get("reranker_device","cuda"),bool(cfg.get("reranker_fp16",True)),int(cfg.get("reranker_batch_size",8)),int(cfg.get("reranker_max_length",512)))
    try:
        for q in queries:
            qid=q["query_id"]
            if qid in done: continue
            decision=decisions.get(qid); scoring_query=query_builder(q,decision); start=time.perf_counter(); fallback=False; error=None
            candidates=cand[qid]["candidates"]; docs=[corpus_by[x["paper_id"]]["title"]+"\n"+corpus_by[x["paper_id"]]["abstract"] for x in candidates]
            try:
                scores,infer=model.score(scoring_query,docs)
                ranked=sorted(zip(candidates,scores),key=lambda z:(-z[1],z[0]["rrf_rank"],z[0]["paper_id"]))
            except Exception as exc:
                fallback=True; error=f"{type(exc).__name__}: {exc}"; infer=time.perf_counter()-start
                ranked=[(x,float(x["rrf_score"])) for x in candidates]
            rows=[{**item,"bge_score":score,"bge_rank":rank} for rank,(item,score) in enumerate(ranked,1)]
            ids=[x["paper_id"] for x in rows]
            append_jsonl(score_path,[{"query_id":qid,"scoring_query":scoring_query,"papers":rows,"fallback":fallback,"error":error,"inference_seconds":infer}])
            decision_seconds=float(decision.get("elapsed_seconds",0)) if decision else 0.0
            append_jsonl(pred,[{"query_id":qid,"ranked_ids":ids,"top5":ids[:5],"elapsed_seconds":time.perf_counter()-start+decision_seconds,
                "retrieval_seconds":cand[qid].get("elapsed_seconds",0),"fallback":fallback}])
    finally: model.close()
    return evaluate(queries,pred,out)


def run_e6(queries,candidate_path,e4_scores,e5_scores,decisions_path,out_dir):
    out=Path(out_dir); out.mkdir(parents=True,exist_ok=True); pred=out/"predictions.jsonl"; detail=out/"strategy_results.jsonl"
    done={x["query_id"] for x in read_jsonl(pred)}; cand={x["query_id"]:x for x in read_jsonl(candidate_path)}
    raw={x["query_id"]:x for x in read_jsonl(e4_scores)}; enhanced={x["query_id"]:x for x in read_jsonl(e5_scores)}; decisions={x["query_id"]:x for x in read_jsonl(decisions_path)}
    for q in queries:
        qid=q["query_id"]
        if qid in done: continue
        start=time.perf_counter(); d=decisions[qid]; strategy=d["decision"]["strategy"] if d["valid"] else "original"; fallback=not d["valid"]
        r0=raw[qid]["papers"]; r1=enhanced[qid]["papers"]
        if strategy=="original": ranked=r0; scoring_seconds=float(raw[qid].get("inference_seconds",0))
        elif strategy=="enhanced": ranked=r1; scoring_seconds=float(enhanced[qid].get("inference_seconds",0))
        else:
            by={x["paper_id"]:{"paper_id":x["paper_id"],"raw_rank":x["bge_rank"],"enhanced_rank":None,"fusion_score":1/(60+x["bge_rank"])} for x in r0}
            for x in r1:
                z=by[x["paper_id"]]; z["enhanced_rank"]=x["bge_rank"]; z["fusion_score"]+=1/(60+x["bge_rank"])
            ranked=sorted(by.values(),key=lambda x:(-x["fusion_score"],x["raw_rank"],x["enhanced_rank"],x["paper_id"]))
            scoring_seconds=float(raw[qid].get("inference_seconds",0))+float(enhanced[qid].get("inference_seconds",0))
        ids=[x["paper_id"] for x in ranked]
        append_jsonl(detail,[{"query_id":qid,"strategy":strategy,"strategy_reason":f"Agent selected: {strategy}" if d["valid"] else "Invalid output; E4 fallback","valid":d["valid"],"top5":ids[:5]}])
        elapsed=time.perf_counter()-start+float(d.get("elapsed_seconds",0))+scoring_seconds
        append_jsonl(pred,[{"query_id":qid,"ranked_ids":ids,"top5":ids[:5],"elapsed_seconds":elapsed,
            "retrieval_seconds":cand[qid].get("elapsed_seconds",0),"fallback":fallback}])
    return evaluate(queries,pred,out)


def evaluate(queries,pred_path,out):
    q_by={x["query_id"]:x for x in queries}; rows=[]
    for p in read_jsonl(pred_path):
        q=q_by[p["query_id"]]
        rows.append({"query_id":p["query_id"],**query_metrics(p["ranked_ids"],set(q["gold_ids"]),q.get("gains")),
            "elapsed_seconds":p["elapsed_seconds"],"retrieval_seconds":p.get("retrieval_seconds",0),"fallback":p.get("fallback",False),"excluded":False})
    write_metrics_csv(Path(out)/"per_query_metrics.csv",rows); metrics=summarize(rows); atomic_json(Path(out)/"metrics.json",metrics); return metrics


def compare_e0_e6(queries,results_root):
    root=Path(results_root); names={"E0":"baseline_bm25","E1":"baseline_agent","E2":"e2_bge","E3":"e3_bge_llama","E4":"e4_hybrid_bge","E5":"e5_hybrid_task_bge","E6":"e6_hybrid_decision"}
    metrics={k:json.loads((root/v/"metrics.json").read_text()) for k,v in names.items()}
    keys=["recall@5","hit@5","mrr@5","ndcg@5","recall@50","average_seconds","failure_rate"]
    rows=[{"experiment":k,**{x:metrics[k][x] for x in keys}} for k in names]
    comp=root/"comparisons"; write_metrics_csv(comp/"e0_e6_comparison.csv",rows)
    lines=["# E0–E6 指标对比","","| 实验 | Recall@5 | Hit@5 | MRR@5 | nDCG@5 | Recall@50 | 平均秒数 | 失败率 |","|---|---:|---:|---:|---:|---:|---:|---:|"]
    lines += [f"| {r['experiment']} | {r['recall@5']:.6f} | {r['hit@5']:.6f} | {r['mrr@5']:.6f} | {r['ndcg@5']:.6f} | {r['recall@50']:.6f} | {r['average_seconds']:.4f} | {r['failure_rate']:.6f} |" for r in rows]
    (comp/"e0_e6_comparison.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    per={k:{r["query_id"]:r for r in csv.DictReader(open(root/v/"per_query_metrics.csv",encoding="utf-8"))} for k,v in names.items()}
    decisions={x["query_id"]:x for x in read_jsonl(root/"e6_hybrid_decision/strategy_results.jsonl")}
    changes=[]
    for q in queries:
        qid=q["query_id"]; row={"query_id":qid,"query":q["query"],"strategy":decisions[qid]["strategy"]}
        for k in names:
            for metric in ("recall@5","mrr@5","ndcg@5"): row[f"{k}_{metric}"]=float(per[k][qid][metric])
        row["E5_minus_E4_ndcg"]=row["E5_ndcg@5"]-row["E4_ndcg@5"]
        row["E6_minus_E4_ndcg"]=row["E6_ndcg@5"]-row["E4_ndcg@5"]
        changes.append(row)
    write_metrics_csv(comp/"e4_e6_per_query_changes.csv",changes)
    freq={s:sum(x["strategy"]==s for x in decisions.values()) for s in ("original","enhanced","dual")}
    improved=sorted((x for x in changes if x["E6_minus_E4_ndcg"]>0),key=lambda x:-x["E6_minus_E4_ndcg"])
    harmed=sorted((x for x in changes if x["E6_minus_E4_ndcg"]<0),key=lambda x:x["E6_minus_E4_ndcg"])
    analysis={"E6_minus_E4":{k:metrics["E6"][k]-metrics["E4"][k] for k in keys[:4]},"strategy_frequency":freq,
        "improved_queries":len(improved),"harmed_queries":len(harmed),"unchanged_queries":len(changes)-len(improved)-len(harmed),
        "top_improved":improved[:10],"top_harmed":harmed[:10]}
    atomic_json(comp/"e4_e6_analysis.json",analysis); return rows,analysis

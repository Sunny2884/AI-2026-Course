from __future__ import annotations

import json
import csv
import time
from pathlib import Path

import numpy as np

from .bge_reranker import BGEReranker
from .bm25 import BM25Index
from .hybrid_experiments import evaluate
from .decision_policy import enforce_supplement_policy, exact_title_finish
from .models import Paper
from .util import append_jsonl, atomic_json, read_jsonl

ADAPTIVE_SYSTEM = """You are the task agent inside a literature-search MCP service. Diagnose
the coverage of the supplied top-10 papers for the research query. Return exactly one JSON object:
{"coverage_sufficient": boolean, "missing_aspect": string, "action": "finish" or
"supplementary_search", "search_query": string, "reason": string}. Request at most one targeted
supplementary search. Keep search_query under 20 words and focused on the single most important
missing aspect; do not concatenate fields or repeat the original query verbatim. Choose finish when
the candidates cover the core intent. Never mention or infer gold labels, paper IDs, metrics, or
evaluation. Do not select papers and do not assign relevance scores."""


def _valid_decision(value):
    try:
        if not isinstance(value, dict): raise ValueError("not an object")
        required={"coverage_sufficient","missing_aspect","action","search_query","reason"}
        if set(value) != required: raise ValueError("invalid keys")
        if not isinstance(value["coverage_sufficient"],bool): raise ValueError("coverage_sufficient must be boolean")
        if value["action"] not in {"finish","supplementary_search"}: raise ValueError("invalid action")
        if not all(isinstance(value[k],str) for k in ("missing_aspect","search_query","reason")): raise ValueError("text fields must be strings")
        if not value["reason"].strip(): raise ValueError("empty reason")
        if value["action"]=="supplementary_search":
            if value["coverage_sufficient"]: raise ValueError("supplement conflicts with sufficient coverage")
            if not value["missing_aspect"].strip(): raise ValueError("missing_aspect required for supplement")
            if not value["search_query"].strip(): raise ValueError("empty search_query")
        else:
            if not value["coverage_sufficient"]: raise ValueError("finish conflicts with insufficient coverage")
            if value["search_query"].strip(): raise ValueError("finish must not include search_query")
        if len(value["search_query"].split())>20: raise ValueError("search_query too long")
        return True,None
    except Exception as exc: return False,str(exc)


def generate_adaptive_decisions(queries, e4_scores_path, corpus, out_path, llm, policy_cfg=None):
    policy_cfg=policy_cfg or {}
    done={x["query_id"] for x in read_jsonl(out_path)}
    by_paper={x["paper_id"]:x for x in corpus}; scores={x["query_id"]:x for x in read_jsonl(e4_scores_path)}
    pending=[q for q in queries if q["query_id"] not in done]; batch=int(llm.config.get("parallel_prompts",10))
    for start in range(0,len(pending),batch):
        group=pending[start:start+batch]; users=[]; user_indexes=[]; values=[None]*len(group); sources=[None]*len(group)
        for group_index,q in enumerate(group):
            papers=[]
            for row in scores[q["query_id"]]["papers"][:10]:
                p=by_paper[row["paper_id"]]
                papers.append({"title":p["title"],"abstract":p["abstract"][:900]})
            gate=exact_title_finish(q["query"],[(Paper.from_dict(by_paper[row["paper_id"]]),
                float(row.get("bge_score",row.get("score",0)))) for row in scores[q["query_id"]]["papers"][:10]],policy_cfg)
            if gate:
                values[group_index]=gate; sources[group_index]="deterministic_exact_title"
            else:
                users.append(json.dumps({"query":q["query"],"top_10":papers},ensure_ascii=False))
                user_indexes.append(group_index)
        began=time.perf_counter(); batch_error=None
        try: outputs=llm.json_chat_batch(ADAPTIVE_SYSTEM,users) if users else []
        except Exception as exc: outputs=[None]*len(users); batch_error=str(exc)
        elapsed=(time.perf_counter()-began)/max(1,len(users)) if users else 0.
        for group_index,output in zip(user_indexes,outputs):
            values[group_index]=output; sources[group_index]="llama_coverage_agent"
        for q,value,source in zip(group,values,sources):
            valid,error=_valid_decision(value)
            if not valid:
                value={"coverage_sufficient":True,"missing_aspect":"","action":"finish","search_query":"","reason":"Invalid Agent output; safe fallback to initial Hybrid+BGE ranking."}
                source="safe_fallback"
            value,policy=enforce_supplement_policy(value,q["query"],policy_cfg)
            append_jsonl(out_path,[{"query_id":q["query_id"],"query":q["query"],"decision":value,
                "valid":valid,"error":error or (batch_error if not valid else None),
                "decision_source":source,"decision_policy":policy,
                "prompt_version":"adaptive_v2","elapsed_seconds":elapsed if source=="llama_coverage_agent" else 0.}])


class SupplementalRetriever:
    def __init__(self, corpus, dense_index_dir, cfg):
        from sentence_transformers import SentenceTransformer
        self.corpus=corpus; self.by={x["paper_id"]:x for x in corpus}
        self.bm25=BM25Index.build((x["paper_id"],x["title"]+" "+x["abstract"]) for x in corpus)
        self.emb=np.load(Path(dense_index_dir)/"bge_base_en_v1_5.fp16.npy",mmap_mode="r")
        self.ids=json.loads((Path(dense_index_dir)/"bge_base_en_v1_5.ids.json").read_text())
        self.model=SentenceTransformer(cfg["dense_model"],device=cfg.get("dense_device","cuda")); self.cfg=cfg

    def search(self, query, limit=50):
        prefix=self.cfg.get("dense_query_prefix","")
        qe=self.model.encode([prefix+query],normalize_embeddings=True,convert_to_numpy=True)[0].astype("float32")
        # Reuse the float32 corpus matrix after the first supplemental search.
        self.emb = np.asarray(self.emb, dtype=np.float32)
        scores=self.emb@qe; k=min(limit,len(scores)); idx=np.argpartition(scores,-k)[-k:]
        idx=idx[np.argsort(-scores[idx],kind="stable")]
        dense=[self.ids[i] for i in idx]; bm=[x[0] for x in self.bm25.search(query,limit)]
        fused={}
        for name,ids in (("bm25",bm),("dense",dense)):
            for rank,pid in enumerate(ids,1): fused[pid]=fused.get(pid,0)+1/(60+rank)
        return [x[0] for x in sorted(fused.items(),key=lambda x:(-x[1],x[0]))[:limit]]

    def close(self):
        del self.model
        del self.emb
        try: __import__("torch").cuda.empty_cache()
        except Exception: pass


def run_e7(queries, hybrid_candidates_path, e4_scores_path, decisions_path, corpus, dense_index_dir, out_dir, cfg):
    out=Path(out_dir); out.mkdir(parents=True,exist_ok=True); pred=out/"predictions.jsonl"; detail=out/"adaptive_results.jsonl"
    done={x["query_id"] for x in read_jsonl(pred)}; initial={x["query_id"]:x for x in read_jsonl(hybrid_candidates_path)}
    e4={x["query_id"]:x for x in read_jsonl(e4_scores_path)}; decisions={x["query_id"]:x for x in read_jsonl(decisions_path)}
    by={x["paper_id"]:x for x in corpus}; retriever=SupplementalRetriever(corpus,dense_index_dir,cfg)
    reranker=BGEReranker(cfg["reranker_model"],cfg.get("reranker_device","cuda"),bool(cfg.get("reranker_fp16",True)),int(cfg.get("reranker_batch_size",8)),int(cfg.get("reranker_max_length",512)))
    try:
        for q in queries:
            qid=q["query_id"]
            if qid in done: continue
            began=time.perf_counter(); d=decisions[qid]; base=[x["paper_id"] for x in initial[qid]["candidates"]]
            decision,policy=enforce_supplement_policy(d["decision"],q["query"],cfg)
            supplement=[]; action=decision["action"] if d["valid"] else "finish"; error=None
            try:
                if action=="supplementary_search":
                    supplement=retriever.search(decision["search_query"],int(cfg.get("supplement_candidate_limit",20)))
                final=list(base)
                for pid in supplement:
                    if pid not in final: final.append(pid)
                docs=[by[pid]["title"]+"\n"+by[pid]["abstract"] for pid in final]
                scores,infer=reranker.score(q["query"],docs)
                ranked=[pid for pid,_ in sorted(zip(final,scores),key=lambda x:(-x[1],x[0]))]
                fallback=False
            except Exception as exc:
                error=f"{type(exc).__name__}: {exc}"; ranked=[x["paper_id"] for x in e4[qid]["papers"]]; infer=0.; fallback=True
            new=[pid for pid in supplement if pid not in base]
            append_jsonl(detail,[{"query_id":qid,"decision":decision,"decision_valid":d["valid"],
                "decision_source":d.get("decision_source","archived_llama_coverage_agent"),"decision_policy":policy,"initial_candidate_ids":base,
                "supplemental_candidate_ids":supplement,"new_candidate_ids":new,"final_candidate_ids":final if not fallback else base,
                "final_ranked_ids":ranked,"fallback":fallback,"error":error,"bge_seconds":infer}])
            append_jsonl(pred,[{"query_id":qid,"ranked_ids":ranked,"top5":ranked[:5],
                "elapsed_seconds":time.perf_counter()-began+float(d.get("elapsed_seconds",0)),
                "retrieval_seconds":initial[qid].get("elapsed_seconds",0),"fallback":fallback or not d["valid"]}])
    finally:
        reranker.close(); retriever.close()
    metrics=evaluate(queries,pred,out)
    rows=read_jsonl(detail); metrics.update({"supplement_trigger_rate":sum(x["decision"]["action"]=="supplementary_search" for x in rows)/len(rows),
        "average_new_candidates":sum(len(x["new_candidate_ids"]) for x in rows)/len(rows),
        "decision_valid_rate":sum(x["decision_valid"] for x in rows)/len(rows),
        "decision_fallback_rate":sum(x["fallback"] or not x["decision_valid"] for x in rows)/len(rows)})
    atomic_json(out/"metrics.json",metrics); return metrics


def compare_e1_e7(queries, results_root, optimized_dir="e7_adaptive", optimized_label="E7"):
    root=Path(results_root); e1=json.loads((root/"baseline_agent/metrics.json").read_text()); e7=json.loads((root/optimized_dir/"metrics.json").read_text())
    keys=["recall@5","hit@5","mrr@5","ndcg@5","recall@50","average_seconds","failure_rate"]
    comp=root/"comparisons"; comp.mkdir(parents=True,exist_ok=True)
    slug=optimized_label.lower()
    lines=[f"# Baseline E1 vs Optimized {optimized_label}","","| 实验 | Recall@5 | Hit@5 | MRR@5 | nDCG@5 | Recall@50 | 平均秒数 | 失败率 |","|---|---:|---:|---:|---:|---:|---:|---:|",
        "| E1 | "+" | ".join(f"{e1[k]:.6f}" for k in keys)+" |",f"| {optimized_label} | "+" | ".join(f"{e7[k]:.6f}" for k in keys)+" |",
        "",f"E1→{optimized_label} 的变化不能全部归因于 Agent，因为检索和重排模块也从 BM25+Llama 改为 Hybrid+BGE。"]
    (comp/f"e1_{slug}_comparison.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    per={}
    for name,path in (("E1",root/"baseline_agent/per_query_metrics.csv"),(optimized_label,root/optimized_dir/"per_query_metrics.csv")):
        per[name]={x["query_id"]:x for x in csv.DictReader(path.open(encoding="utf-8"))}
    rows=[]
    for q in queries:
        qid=q["query_id"]; delta=float(per[optimized_label][qid]["ndcg@5"])-float(per["E1"][qid]["ndcg@5"])
        rows.append({"query_id":qid,"query":q["query"],"E1_ndcg@5":per["E1"][qid]["ndcg@5"],f"{optimized_label}_ndcg@5":per[optimized_label][qid]["ndcg@5"],"delta_ndcg@5":delta,
            "change":"improved" if delta>0 else "harmed" if delta<0 else "unchanged"})
    from .evaluation import write_metrics_csv
    write_metrics_csv(comp/f"e1_{slug}_per_query_changes.csv",rows)
    summary={"E1":e1,optimized_label:e7,"delta":{k:e7[k]-e1[k] for k in keys},"improved":sum(x["change"]=="improved" for x in rows),
        "harmed":sum(x["change"]=="harmed" for x in rows),"unchanged":sum(x["change"]=="unchanged" for x in rows)}
    atomic_json(comp/f"e1_{slug}_analysis.json",summary); return summary

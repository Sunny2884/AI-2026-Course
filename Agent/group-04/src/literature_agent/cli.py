from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

from .litsearch import create_splits, load_json, load_litsearch
from .llm import LocalLLM
from .offline import build_candidates, compare, run_baseline
from .online import run_online
from .orchestrator import ensure_model_server, report_from_papers, run_research
from .rerank_experiments import build_comparison, run_e2, run_e3
from .hybrid_experiments import (build_dense_index, build_hybrid_candidates, compare_e0_e6,
    enhanced_query, generate_decisions, run_bge_condition, run_e6)
from .adaptive_experiments import compare_e1_e7, generate_adaptive_decisions, run_e7
from .util import atomic_json, load_yaml, runtime_manifest, setup_logging

ROOT=Path(__file__).resolve().parents[2]

def configs(args):
    model=load_yaml(args.model_config)
    if os.getenv("LLAMA_BASE_URL"): model["base_url"]=os.environ["LLAMA_BASE_URL"]
    if os.getenv("LLAMA_MODEL_NAME"): model["model"]=os.environ["LLAMA_MODEL_NAME"]
    return load_yaml(args.offline_config),model,load_yaml(args.online_config)

def main(argv=None):
    p=argparse.ArgumentParser(prog="lit-agent"); p.add_argument("--offline-config",default=str(ROOT/"config/offline.yaml")); p.add_argument("--model-config",default=str(ROOT/"config/model.yaml")); p.add_argument("--online-config",default=str(ROOT/"config/online.yaml"))
    sub=p.add_subparsers(dest="command",required=True)
    sub.add_parser("doctor")
    s=sub.add_parser("prepare"); s.add_argument("--force",action="store_true")
    sub.add_parser("candidates")
    s=sub.add_parser("baseline"); s.add_argument("--method",choices=["bm25","agent","all"],default="all")
    s=sub.add_parser("online"); s.add_argument("query"); s.add_argument("--report",default="reports/online_report.md")
    s=sub.add_parser("research"); s.add_argument("query"); s.add_argument("--run-id"); s.add_argument("--top-k",type=int); s.add_argument("--mode",choices=["baseline","optimized"],default="baseline")
    s.add_argument("--search-only",action="store_true")
    s=sub.add_parser("report-selection"); s.add_argument("--run-id",required=True)
    s=sub.add_parser("rerank-experiment"); s.add_argument("--method",choices=["e2","e3","compare"],required=True); s.add_argument("--reranker-config",default=str(ROOT/"config/reranker.yaml"))
    s=sub.add_parser("hybrid-experiment"); s.add_argument("--stage",choices=["index","dev","candidates","decisions","e4","e5","e6","e7-decisions","e7","e8-decisions","e8","compare"],required=True); s.add_argument("--hybrid-config",default=str(ROOT/"config/hybrid.yaml"))
    args=p.parse_args(argv); off,model,on=configs(args); setup_logging(ROOT/"logs/run.log")
    if args.command=="doctor":
        status={"root":str(ROOT),"model":False,"model_error":None}
        try: status["model_details"]=LocalLLM(model).health(); status["model"]=True
        except Exception as exc: status["model_error"]=str(exc)
        print(json.dumps(status,ensure_ascii=False,indent=2)); return 0 if status["model"] else 2
    if args.command=="prepare":
        queries,corpus,meta=load_litsearch(off); create_splits(queries,{x["paper_id"] for x in corpus},ROOT/"data/splits",off["seed"],off["test_size"],meta)
        atomic_json(ROOT/"data/litsearch/corpus.json",corpus); atomic_json(ROOT/"results/manifests/run_config.json",runtime_manifest({"offline":off,"model":model})); return 0
    queries=load_json(ROOT/"data/splits/test_200.json") if (ROOT/"data/splits/test_200.json").exists() else None
    corpus=load_json(ROOT/"data/litsearch/corpus.json") if (ROOT/"data/litsearch/corpus.json").exists() else None
    if args.command=="hybrid-experiment":
        if not corpus: p.error("run prepare first")
        h=load_yaml(args.hybrid_config); index_dir=ROOT/"data/indexes/dense"
        if args.stage=="index": result={"index":[str(x) for x in build_dense_index(corpus,index_dir,h)]}
        elif args.stage=="dev":
            dev=load_json(ROOT/"data/splits/dev.json")[:int(h.get("dev_smoke_queries",10))]
            build_dense_index(corpus,index_dir,h); cp=ROOT/"data/indexes/hybrid_dev10.jsonl"
            build_hybrid_candidates(dev,corpus,index_dir,cp,h)
            server=ensure_model_server(ROOT,model)
            try: generate_decisions(dev,ROOT/"results/dev_hybrid_decisions.jsonl",LocalLLM({**model,"max_tokens":600}))
            finally:
                if server is not None: server.terminate(); server.wait(timeout=20)
            d=ROOT/"results/dev_hybrid_decisions.jsonl"
            a=run_bge_condition(dev,cp,corpus,ROOT/"results/dev_e4_hybrid",h,lambda q,_:q["query"])
            b=run_bge_condition(dev,cp,corpus,ROOT/"results/dev_e5_hybrid",h,lambda q,x:enhanced_query(q["query"],x["decision"]),d)
            c=run_e6(dev,cp,ROOT/"results/dev_e4_hybrid/scores.jsonl",ROOT/"results/dev_e5_hybrid/scores.jsonl",d,ROOT/"results/dev_e6_hybrid")
            result={"E4":a,"E5":b,"E6":c}
        elif args.stage=="candidates":
            if not queries: p.error("missing fixed test split")
            build_dense_index(corpus,index_dir,h); build_hybrid_candidates(queries,corpus,index_dir,ROOT/"data/indexes/hybrid_top50.jsonl",h,ROOT/"data/indexes/top50.jsonl"); result={"candidates":"complete"}
        elif args.stage=="decisions":
            server=ensure_model_server(ROOT,model)
            try: generate_decisions(queries,ROOT/"results/hybrid_decisions.jsonl",LocalLLM({**model,"max_tokens":600}))
            finally:
                if server is not None: server.terminate(); server.wait(timeout=20)
            result={"decisions":"complete"}
        elif args.stage=="e4": result=run_bge_condition(queries,ROOT/"data/indexes/hybrid_top50.jsonl",corpus,ROOT/"results/e4_hybrid_bge",h,lambda q,_:q["query"])
        elif args.stage=="e5": result=run_bge_condition(queries,ROOT/"data/indexes/hybrid_top50.jsonl",corpus,ROOT/"results/e5_hybrid_task_bge",h,lambda q,x:enhanced_query(q["query"],x["decision"]),ROOT/"results/hybrid_decisions.jsonl")
        elif args.stage=="e6": result=run_e6(queries,ROOT/"data/indexes/hybrid_top50.jsonl",ROOT/"results/e4_hybrid_bge/scores.jsonl",ROOT/"results/e5_hybrid_task_bge/scores.jsonl",ROOT/"results/hybrid_decisions.jsonl",ROOT/"results/e6_hybrid_decision")
        elif args.stage in ("e7-decisions","e8-decisions"):
            server=ensure_model_server(ROOT,model)
            decision_path=ROOT/("results/e8_controlled_decisions.jsonl" if args.stage=="e8-decisions" else "results/e7_adaptive_decisions.jsonl")
            try: generate_adaptive_decisions(queries,ROOT/"results/e4_hybrid_bge/scores.jsonl",corpus,decision_path,LocalLLM({**model,"max_tokens":300}),load_yaml(ROOT/"config/optimized.yaml"))
            finally:
                if server is not None: server.terminate(); server.wait(timeout=20)
            result={"decisions":"complete"}
        elif args.stage in ("e7","e8"):
            controlled=args.stage=="e8"
            decision_path=ROOT/("results/e8_controlled_decisions.jsonl" if controlled else "results/e7_adaptive_decisions.jsonl")
            output_path=ROOT/("results/e8_controlled" if controlled else "results/e7_adaptive")
            result=run_e7(queries,ROOT/"data/indexes/hybrid_top50.jsonl",ROOT/"results/e4_hybrid_bge/scores.jsonl",decision_path,corpus,index_dir,output_path,{**h,**load_yaml(ROOT/"config/optimized.yaml")})
            result["comparison"]=compare_e1_e7(queries,ROOT/"results","e8_controlled","E8") if controlled else compare_e1_e7(queries,ROOT/"results")
        else: result={"comparison":compare_e0_e6(queries,ROOT/"results")}
        print(json.dumps(result,ensure_ascii=False,indent=2)); return 0
    if args.command=="rerank-experiment":
        if not queries or not corpus or not (ROOT/"data/indexes/top50.jsonl").exists(): p.error("Baseline assets are incomplete")
        rerank_cfg=load_yaml(args.reranker_config)
        if args.method=="e2": result=run_e2(queries,ROOT/"data/indexes/top50.jsonl",corpus,ROOT/"results/e2_bge",rerank_cfg)
        elif args.method=="e3":
            server=ensure_model_server(ROOT,model)
            try: result=run_e3(queries,ROOT/"data/indexes/top50.jsonl",corpus,ROOT/"results/e2_bge/bge_scores.jsonl",ROOT/"results/e3_bge_llama",LocalLLM(model),model,rerank_cfg)
            finally:
                if server is not None: server.terminate(); server.wait(timeout=20)
        else: result={"comparison":build_comparison(queries,ROOT/"results")}
        print(json.dumps(result,ensure_ascii=False,indent=2)); return 0
    if args.command=="candidates":
        if not queries or not corpus: p.error("run prepare first")
        build_candidates(corpus,queries,off,ROOT/"data/indexes/top50.jsonl"); return 0
    if args.command=="baseline":
        if not queries or not corpus or not (ROOT/"data/indexes/top50.jsonl").exists(): p.error("run prepare and candidates first")
        a=b=None
        if args.method in ("bm25","all"): a=run_baseline(queries,ROOT/"data/indexes/top50.jsonl",ROOT/"results/baseline_bm25","bm25")
        if args.method in ("agent","all"): b=run_baseline(queries,ROOT/"data/indexes/top50.jsonl",ROOT/"results/baseline_agent","agent",corpus,LocalLLM(model),model)
        if args.method=="all": compare(a,b,ROOT/"results/comparisons")
        print(json.dumps({"bm25":a,"agent":b},ensure_ascii=False,indent=2)); return 0
    if args.command=="online":
        top,meta=run_online(args.query,on,model,LocalLLM(model),ROOT/args.report)
        print(json.dumps({"top5":[x.to_dict() for x in top],**meta},ensure_ascii=False,indent=2)); return 0
    if args.command in ("research", "report-selection"):
        selection = json.load(sys.stdin) if args.command == "report-selection" else None
        server=ensure_model_server(ROOT,model)
        try:
            if selection is None:
                result=asyncio.run(run_research(ROOT,args.query,on,model,args.run_id,args.top_k,args.mode,search_only=args.search_only))
            else:
                result=asyncio.run(report_from_papers(ROOT,args.run_id,selection["request"],selection["mode"],
                    selection["papers"],selection["search"],on,model))
            print(json.dumps(result,ensure_ascii=False,indent=2)); return 0
        finally:
            if server is not None:
                server.terminate()
                try: server.wait(timeout=20)
                except subprocess.TimeoutExpired: server.kill()

if __name__=="__main__": raise SystemExit(main())

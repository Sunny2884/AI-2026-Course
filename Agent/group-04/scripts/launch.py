from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from literature_agent.model_discovery import find_complete_models, model_weight_bytes

ROOT=Path(__file__).resolve().parents[1]


def run(*args):
    return subprocess.call([sys.executable,"-m","literature_agent.cli",*map(str,args)],cwd=ROOT)


def doctor():
    required={"fixed_queries":ROOT/"data/splits/test_200.json","corpus":ROOT/"data/litsearch/corpus.json",
        "bm25_top50":ROOT/"data/indexes/top50.jsonl","hybrid_top50":ROOT/"data/indexes/hybrid_top50.jsonl",
        "dense_vectors":ROOT/"data/indexes/dense/bge_base_en_v1_5.fp16.npy"}
    models=discover_models()
    status={"project_root":str(ROOT),"python":sys.executable,"resources":{k:{"path":str(v.relative_to(ROOT)),"exists":v.exists(),"bytes":v.stat().st_size if v.exists() else None} for k,v in required.items()},"models":models}
    try:
        import torch
        status["gpu"]={"available":torch.cuda.is_available(),"name":torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "memory_gib":round(torch.cuda.get_device_properties(0).total_memory/2**30,1) if torch.cuda.is_available() else None}
    except Exception as exc: status["gpu"]={"available":False,"error":str(exc)}
    print(json.dumps(status,ensure_ascii=False,indent=2))
    return 0 if all(x["exists"] for x in status["resources"].values()) else 2


def discover_models():
    llama=[]
    for value in (os.getenv("LLAMA_MODEL_PATH"),os.getenv("LIT_AGENT_LLAMA_MODEL")):
        if value and model_weight_bytes(Path(value)) > 0:
            llama.append({"path":value,"source":"environment","weight_bytes":model_weight_bytes(Path(value))})
    configured=ROOT/"config/model.yaml"
    if configured.exists():
        import yaml
        value=yaml.safe_load(configured.read_text()).get("model")
        if value and model_weight_bytes(Path(value)) > 0 and value not in {x["path"] for x in llama}:
            llama.append({"path":value,"source":"config","weight_bytes":model_weight_bytes(Path(value))})
    for path,size in find_complete_models(ROOT/"models",Path("/data"),Path.home()/".cache/huggingface/hub"):
        if str(path) not in {x["path"] for x in llama}:
            llama.append({"path":str(path),"source":"local_scan","weight_bytes":size})
    return {"llama":llama,"dense":"BAAI/bge-base-en-v1.5 (cache/download)","reranker":"BAAI/bge-reranker-v2-m3 (cache/download)",
        "llama_service":os.getenv("LLAMA_BASE_URL","http://127.0.0.1:8080/v1")}


def main(argv=None):
    if argv is None: argv=sys.argv[1:]
    if not argv:
        print("1) doctor  2) baseline online  3) optimized online  4) baseline offline  5) optimized offline  6) compare")
        choice=input("Select: ").strip(); argv={"1":["doctor"],"2":["--mode","baseline","--task","online"],"3":["--mode","optimized","--task","online"],"4":["--mode","baseline","--task","offline"],"5":["--mode","optimized","--task","offline"],"6":["--task","compare"]}.get(choice,[])
    if argv==["setup"]:
        print("Run: python3 -m venv --system-site-packages .venv && .venv/bin/pip install -e . pytest"); return 0
    if argv==["doctor"]: return doctor()
    p=argparse.ArgumentParser(description="Unified Baseline/Optimized launcher")
    p.add_argument("--mode",choices=["baseline","optimized"]); p.add_argument("--task",choices=["online","offline","compare"],required=True)
    q=p.add_mutually_exclusive_group(); q.add_argument("--query"); q.add_argument("--query-file",type=Path)
    p.add_argument("--top-k",type=int,default=5); p.add_argument("--run-id")
    a=p.parse_args(argv)
    if a.top_k<1 or a.top_k>20: p.error("--top-k must be between 1 and 20")
    if a.task=="compare":
        path=ROOT/"results/comparisons/e1_e8_comparison.md"
        if not path.exists(): path=ROOT/"results/comparisons/e1_e7_comparison.md"
        if not path.exists(): p.error("E1/E8 comparison does not exist; run optimized offline first")
        print(path.read_text()); return 0
    if not a.mode: p.error("--mode is required for online/offline")
    if a.task=="online":
        query=a.query or (a.query_file.read_text(encoding="utf-8").strip() if a.query_file else None)
        if not query: p.error("online task requires --query or --query-file")
        return run("research",query,"--mode",a.mode,"--top-k",a.top_k,*(["--run-id",a.run_id] if a.run_id else []))
    if a.mode=="baseline": return run("baseline","--method","agent")
    rc=run("hybrid-experiment","--stage","e8-decisions")
    return rc or run("hybrid-experiment","--stage","e8")

if __name__=="__main__": raise SystemExit(main())

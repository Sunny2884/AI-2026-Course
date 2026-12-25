from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from functools import partial
from pathlib import Path

from .agents import parse_task
from .llm import LocalLLM
from .mcp_client import LoggedMCPClient
from .model_discovery import find_complete_models, model_weight_bytes
from .models import ParsedTask
from .research_reporting import build_paper_note, build_synthesis
from .util import append_jsonl, atomic_json, record_progress


async def run_research(root: Path, request: str, online_cfg: dict, model_cfg: dict,
                       run_id: str | None = None, top_k: int | None = None, mode: str = "baseline",
                       *, search_only: bool = False) -> dict:
    run_id=run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir=root/"reports/runs"/run_id; run_dir.mkdir(parents=True,exist_ok=True)
    log_path=run_dir/"tool_calls.jsonl"; timings={}; total=time.perf_counter()
    llm=LocalLLM(model_cfg)

    record_progress(log_path, "search_parse")
    start = time.perf_counter()
    try:
        parsed = parse_task(llm, request)
    except (RuntimeError, TypeError, ValueError) as error:
        parsed = ParsedTask(request, [], [request], [], {})
        append_jsonl(log_path, [{"event": "plan_fallback", "error": str(error)[:300]}])
    timings["main_agent_parse"] = time.perf_counter() - start
    atomic_json(run_dir/"task.json",parsed.__dict__)
    append_jsonl(log_path,[{"event":"main_agent_plan","request":request,"parsed_task":parsed.__dict__}])

    client=LoggedMCPClient(root,log_path)
    async with client.connect() as tools:
        query=(parsed.expanded_queries or [request])[0]
        if mode=="optimized":
            ranked,t=await tools.call("optimized_adaptive_search",{"research_task":request,"query":query,
                "top_k":int(top_k or online_cfg.get("top_k",5)),"run_id":run_id})
            search=ranked; timings["mcp_hybrid_bge_adaptive"]=t; atomic_json(run_dir/"agent_decisions.json",ranked)
        else:
            search,t=await tools.call("search_multi_source",{"query":query,
                "per_source_limit":int(online_cfg.get("per_source_limit",50)),
                "candidate_limit":int(online_cfg.get("candidate_limit",50)),"run_id":run_id})
            timings["mcp_search"]=t; atomic_json(run_dir/"search_results.json",search)
            record_progress(log_path, "search_llama", papers_total=len(search["papers"]))
            ranked,t=await tools.call("task_agent_rerank",{"research_task":request,
                "parsed_task_json":json.dumps(parsed.__dict__,ensure_ascii=False),"papers_json":json.dumps(search["papers"],ensure_ascii=False),
                "top_k":int(top_k or online_cfg.get("top_k",5))})
            timings["task_agent_rerank"]=t
        atomic_json(run_dir/"ranked_top_k.json",ranked)
        if search_only:
            return {"run_id": run_id, "mode": mode, "count": len(ranked["top_k"]), "timings": timings}
        fetched = await _fetch_papers(tools, run_id, run_dir, ranked["top_k"], timings)

    return _write_report(run_id, run_dir, request, mode, online_cfg, llm, search, ranked["top_k"], fetched, timings, total)


async def report_from_papers(root: Path, run_id: str, request: str, mode: str,
                             papers: list[dict], search: dict, online_cfg: dict, model_cfg: dict) -> dict:
    run_dir = root / "reports/runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(run_dir / "task.json", {"original_request": request})
    atomic_json(run_dir / "ranked_top_k.json", {"top_k": papers})
    timings = {}
    started = time.perf_counter()
    async with LoggedMCPClient(root, run_dir / "tool_calls.jsonl").connect() as tools:
        fetched = await _fetch_papers(tools, run_id, run_dir, papers, timings)
    return _write_report(run_id, run_dir, request, mode, online_cfg, LocalLLM(model_cfg), search, papers,
                         fetched, timings, started)


async def _fetch_papers(tools, run_id: str, run_dir: Path, papers: list[dict], timings: dict) -> list[dict]:
    result, elapsed = await tools.call("download_and_convert_papers", {
        "papers_json": json.dumps(papers, ensure_ascii=False), "run_id": run_id})
    timings["pdf_download_convert"] = elapsed
    atomic_json(run_dir / "download_manifest.json", result)
    return result["papers"]


def _write_report(run_id, run_dir, request, mode, online_cfg, llm, search, papers, fetched, timings, total):
    notes=[]; start=time.perf_counter()
    log_path = run_dir / "tool_calls.jsonl"
    for index, item in enumerate(fetched, 1):
        paper_id=item["paper"]["paper_id"].replace(":","_").replace("/","_")
        progress = partial(record_progress, log_path, paper_index=index, papers_total=len(fetched))
        notes.append(build_paper_note(llm,request,item,run_dir/"papers"/paper_id,
            int(online_cfg.get("max_paper_chunks",8)),int(online_cfg.get("chunk_chars",5000)),
            progress=progress))
    timings["paper_summaries"]=time.perf_counter()-start
    atomic_json(run_dir/"paper_notes_manifest.json",[{k:v for k,v in x.items() if k!="summary"} for x in notes])

    start=time.perf_counter(); md,docx=build_synthesis(llm,request,notes,run_dir,
        progress=partial(record_progress, log_path, papers_total=len(fetched)))
    timings["synthesis_report"]=time.perf_counter()-start; timings["total"]=time.perf_counter()-total
    manifest={"run_id":run_id,"mode":mode,"request":request,"source_counts":search.get("source_counts",{}),
        "source_errors":search.get("source_errors",{}),"raw_total":search.get("raw_total",0),
        "deduplicated_candidates":search.get("deduplicated_candidates",len(papers)),
        "top_k":[{"paper_id":x["paper_id"],"title":x["title"],"agent_score":x.get("agent_score")} for x in papers],
        "download_statuses":[{"paper_id":x["paper"]["paper_id"],"status":x["status"],"markdown_path":x["markdown_path"]} for x in fetched],
        "paper_summaries":[x["summary_path"] for x in notes],"report_markdown":str(md),"report_docx":str(docx),
        "timings":timings,"mcp_tool_log":str(run_dir/"tool_calls.jsonl")}
    atomic_json(run_dir/"run_manifest.json",manifest); return manifest


def ensure_model_server(root: Path, model_cfg: dict):
    llm=LocalLLM(model_cfg)
    try: llm.health(); return None
    except Exception: pass
    model_path=os.getenv("LLAMA_MODEL_PATH") or model_cfg.get("model")
    if model_weight_bytes(Path(str(model_path))) <= 0:
        candidates=find_complete_models(root/"models",Path("/data"),Path.home()/".cache/huggingface/hub")
        if not candidates: raise FileNotFoundError("Llama model not found; set LLAMA_MODEL_PATH or place it under models/")
        model_path=str(candidates[0][0])
    if Path(model_path).suffix.lower() == ".gguf":
        server_path = Path(os.getenv("LLAMA_SERVER_EXE", root/"tools/llama.cpp/llama-server.exe"))
        if not server_path.is_file():
            raise FileNotFoundError("GGUF model found but llama-server.exe is missing; set LLAMA_SERVER_EXE")
        command=[str(server_path),"--model",model_path,"--host","127.0.0.1","--port","8080",
                 "--ctx-size",str(model_cfg.get("context_tokens",4096)),"--n-gpu-layers","99"]
    else:
        command=[sys.executable,str(root/"scripts/transformers_server.py"),"--model",model_path,"--port","8080"]
    process=subprocess.Popen(command,cwd=root,stdout=(root/"logs/model_server.log").open("a"),
        stderr=subprocess.STDOUT)
    deadline=time.time()+240
    while time.time()<deadline:
        if process.poll() is not None: raise RuntimeError("local model server exited; see logs/model_server.log")
        try: llm.health(); return process
        except Exception: time.sleep(2)
    process.terminate(); raise TimeoutError("local model server did not become healthy")

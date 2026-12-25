"""Resume only the final synthesis after a validated partial online run."""
import argparse
import json
import time
from pathlib import Path

from literature_agent.llm import LocalLLM
from literature_agent.orchestrator import ensure_model_server
from literature_agent.research_reporting import build_synthesis
from literature_agent.util import atomic_json, load_yaml, read_jsonl

def main():
    p=argparse.ArgumentParser(); p.add_argument("--run-id",required=True); p.add_argument("--query",required=True); args=p.parse_args()
    root=Path(__file__).resolve().parents[1]; run=root/"reports/runs"/args.run_id
    notes=[]
    for item in json.load(open(run/"paper_notes_manifest.json",encoding="utf-8")):
        item["summary"]=Path(item["summary_path"]).read_text(encoding="utf-8"); notes.append(item)
    model_cfg=load_yaml(root/"config/model.yaml"); server=ensure_model_server(root,model_cfg)
    try:
        start=time.perf_counter(); md,docx=build_synthesis(LocalLLM(model_cfg),args.query,notes,run)
    finally:
        if server is not None:
            server.terminate(); server.wait(timeout=20)
    task=json.load(open(run/"task.json",encoding="utf-8")); search=json.load(open(run/"search_results.json",encoding="utf-8")); ranked=json.load(open(run/"ranked_top_k.json",encoding="utf-8")); fetched=json.load(open(run/"download_manifest.json",encoding="utf-8"))
    tool_results=[x for x in read_jsonl(run/"tool_calls.jsonl") if x.get("event")=="tool_result"]
    tool_calls=[x for x in read_jsonl(run/"tool_calls.jsonl") if x.get("event")=="tool_call"]
    timings={x["tool"]:x["elapsed_seconds"] for x in tool_results[-3:]}; timings["synthesis_report"]=time.perf_counter()-start
    download_call=next((x for x in reversed(tool_calls) if x.get("tool")=="download_and_convert_papers"),None)
    if download_call and notes:
        download_end=download_call["started_at"]+timings.get("download_and_convert_papers",0)
        timings["paper_summaries"]=max(0,max(Path(x["summary_path"]).stat().st_mtime for x in notes)-download_end)
    timings["total_wall_clock_approx"]=max(0,md.stat().st_mtime-(run/"task.json").stat().st_mtime)
    manifest={"run_id":args.run_id,"request":args.query,"parsed_task":task,"source_counts":search["source_counts"],"source_errors":search["source_errors"],"raw_total":search["raw_total"],"deduplicated_candidates":search["deduplicated_candidates"],"top_k":[{"paper_id":x["paper_id"],"title":x["title"],"agent_score":x["agent_score"]} for x in ranked["top_k"]],"download_statuses":[{"paper_id":x["paper"]["paper_id"],"status":x["status"],"markdown_path":x["markdown_path"]} for x in fetched["papers"]],"paper_summaries":[x["summary_path"] for x in notes],"report_markdown":str(md),"report_docx":str(docx),"timings":timings,"mcp_tool_log":str(run/"tool_calls.jsonl"),"resumed_final_stage":True}
    atomic_json(run/"run_manifest.json",manifest); print(json.dumps(manifest,ensure_ascii=False,indent=2))

if __name__=="__main__": main()

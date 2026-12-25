import asyncio
import argparse
import json
from pathlib import Path

from literature_agent.mcp_client import LoggedMCPClient

async def main(query: str | None, run_id: str, download_first: bool, paper_file: Path | None):
    root=Path(__file__).resolve().parents[1]
    log_path=root/"reports"/"runs"/run_id/"mcp_smoke.jsonl"
    log_path.parent.mkdir(parents=True,exist_ok=True)
    async with LoggedMCPClient(root,log_path).connect() as client:
        print("MCP stdio connection and tool discovery: OK")
        if paper_file is not None:
            saved=json.loads(paper_file.read_text(encoding="utf-8"))
            paper=next((item for item in saved.get("papers",[]) if item.get("pdf_url")),None)
            if paper is None:
                raise RuntimeError("saved search returned no public PDF candidate")
            pdf_result,_=await client.call("download_and_convert_papers",{
                "papers_json":json.dumps([paper],ensure_ascii=False),"run_id":run_id,
            })
            pdf_output=log_path.parent/"pdf_result.json"
            pdf_output.write_text(json.dumps(pdf_result,ensure_ascii=False,indent=2),encoding="utf-8")
            print(json.dumps({"pdf_result":str(pdf_output),"paper":paper.get("title")},ensure_ascii=False,indent=2))
        if query:
            result,_=await client.call("search_multi_source",{
                "query":query,"per_source_limit":5,"candidate_limit":10,"run_id":run_id,
            })
            output=log_path.parent/"search_result.json"
            output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
            print(json.dumps({
                "result":str(output),
                "source_counts":result.get("source_counts",{}),
                "source_errors":result.get("source_errors",{}),
                "deduplicated_candidates":result.get("deduplicated_candidates",0),
            },ensure_ascii=False,indent=2))
            if download_first:
                paper=next((item for item in result.get("papers",[]) if item.get("pdf_url")),None)
                if paper is None:
                    raise RuntimeError("search returned no public PDF candidate")
                pdf_result,_=await client.call("download_and_convert_papers",{
                    "papers_json":json.dumps([paper],ensure_ascii=False),"run_id":run_id,
                })
                pdf_output=log_path.parent/"pdf_result.json"
                pdf_output.write_text(json.dumps(pdf_result,ensure_ascii=False,indent=2),encoding="utf-8")
                print(json.dumps({"pdf_result":str(pdf_output),"paper":paper.get("title")},ensure_ascii=False,indent=2))

if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--query")
    parser.add_argument("--run-id",default="mcp-smoke")
    parser.add_argument("--download-first",action="store_true")
    parser.add_argument("--paper-file",type=Path)
    args=parser.parse_args()
    asyncio.run(main(args.query,args.run_id,args.download_first,args.paper_file))

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path

import httpx

from .agents import parse_task, rerank
from .bm25 import BM25Index
from .sources import Sources, merge_deduplicate

SUMMARY_SYSTEM="""Summarize the supplied paper evidence in 2-4 factual sentences for the
user's literature request. Use only the evidence. Return JSON {\"summary\": string}; if the
evidence is insufficient, say so explicitly. Do not infer unobserved full-text claims."""

def summarize_paper(llm, request, paper):
    evidence=(paper.full_text or paper.abstract)[:6000]
    if not evidence:
        paper.content_summary="无可用摘要或全文，无法生成内容总结。"; return
    try:
        import json
        out=llm.json_chat(SUMMARY_SYSTEM,json.dumps({"request":request,"paper_id":paper.paper_id,"title":paper.title,"evidence":evidence},ensure_ascii=False))
        paper.content_summary=str(out["summary"])
    except Exception:
        # Honest extractive fallback: evidence is never turned into invented claims.
        paper.content_summary="证据节选（摘要生成失败）："+evidence[:800].replace("\n"," ")


def fetch_fulltext(paper, cache_dir, timeout=60):
    if not paper.pdf_url: paper.pdf_status="no_pdf_url"; return
    try:
        path=Path(cache_dir)/"pdf"/(re.sub(r"[^A-Za-z0-9_.-]","_",paper.paper_id)+".pdf"); path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists():
            r=Sources({"request_timeout_seconds":timeout,"request_retries":2,
                       "retry_base_seconds":2,"retry_max_seconds":15})._get(paper.pdf_url)
            if not r.content.startswith(b"%PDF"): raise ValueError("response is not PDF")
            path.write_bytes(r.content)
        import fitz
        with fitz.open(path) as doc: paper.full_text="\n".join(page.get_text() for page in doc)[:120000]
        paper.pdf_status="parsed"
    except Exception as exc: paper.pdf_status="failed:"+str(exc)[:160]


def _write_artifact(path: Path, content: bytes) -> None:
    descriptor, name = tempfile.mkstemp(dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(content)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def download_pdf_markdown(paper, paper_dir: Path, config: dict, *, progress=None) -> dict:
    paper_dir.mkdir(parents=True, exist_ok=True)
    pdf = paper_dir / "paper.pdf"
    markdown = paper_dir / "fulltext.md"
    status = "no_pdf_url"
    error = converter = None
    if paper.pdf_url:
        try:
            if not pdf.is_file():
                if progress:
                    progress("pdf_download")
                response = Sources({**config,"request_timeout_seconds":config.get("pdf_timeout_seconds",60)})._get(paper.pdf_url)
                if not response.content.startswith(b"%PDF"):
                    raise ValueError("response is not a PDF")
                _write_artifact(pdf, response.content)
            if progress:
                progress("pdf_convert")
            import fitz
            with fitz.open(pdf) as document:
                try:
                    import pymupdf4llm
                    text = pymupdf4llm.to_markdown(document, show_progress=False)
                    converter = "pymupdf4llm"
                except Exception:
                    text = "\n\n".join(page.get_text() for page in document)
                    converter = "pymupdf_fallback"
            if not text.strip():
                raise ValueError("PDF conversion produced empty text")
            _write_artifact(markdown, text.encode("utf-8"))
            status = "converted"
        except Exception as exc:
            status, error, converter = "failed", str(exc)[:300], None
    return {"paper": paper.to_dict(), "status": status, "error": error,
            "pdf_path": str(pdf) if pdf.is_file() else None,
            "markdown_path": str(markdown) if markdown.is_file() else None, "converter": converter}


def report(path,request,parsed,groups,errors,all_papers,top):
    lines=["# 文献检索报告","",f"**用户任务：** {request}","",f"**检索词：** {', '.join(parsed.expanded_queries or [request])}","",
        "## 检索统计","",f"- 各源原始数量：{', '.join(f'{k}={len(v)}' for k,v in groups.items())}",f"- 合并去重后：{len(all_papers)}",f"- 来源错误：{errors or '无'}","","## Top-5","" ]
    for p in top:
        lines += [f"### {p.final_rank}. {p.title}","",f"- 作者：{', '.join(p.authors) or '未知'}；年份：{p.year or '未知'}",f"- 链接：{p.url or p.pdf_url or '无'}",f"- Agent 分数：{p.agent_score}；理由：{p.agent_reason}",f"- PDF 状态：{p.pdf_status}","",f"**基于{'全文' if p.full_text else '摘要'}的内容总结：** {p.content_summary}","" ]
    lines += ["## 总体说明","","本报告仅依据上述实际获取的元数据、摘要或已解析全文生成；未获取全文的论文明确标记，不推断其全文内容。"]
    Path(path).parent.mkdir(parents=True,exist_ok=True); Path(path).write_text("\n".join(lines)+"\n",encoding="utf-8")


def run_online(request,cfg,model_cfg,llm,report_path):
    parsed=parse_task(llm,request); query=(parsed.expanded_queries or [request])[0]
    groups,errors=Sources(cfg).search_all(query,int(cfg.get("per_source_limit",50))); papers=merge_deduplicate(groups)
    idx=BM25Index.build(((p.paper_id,p.title+" "+p.abstract) for p in papers))
    scores=dict(idx.search(request,min(len(papers),int(cfg.get("candidate_limit",50)))))
    candidates=[p for p in papers if p.paper_id in scores]
    for p in candidates: p.initial_score=scores[p.paper_id]
    candidates.sort(key=lambda p:(-p.initial_score,p.paper_id)); ranked,logs=rerank(llm,request,parsed,candidates,int(model_cfg.get("batch_size",5))); top=ranked[:int(cfg.get("top_k",5))]
    if cfg.get("download_pdfs",True):
        for p in top: fetch_fulltext(p,cfg.get("cache_dir","data/online_cache"),cfg.get("pdf_timeout_seconds",60))
    for p in top: summarize_paper(llm,request,p)
    report(report_path,request,parsed,groups,errors,papers,top); return top,{"source_errors":errors,"agent_batches":logs}

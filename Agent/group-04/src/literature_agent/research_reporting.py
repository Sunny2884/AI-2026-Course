from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .llm import LocalLLM
from .util import atomic_json

EVIDENCE_SYSTEM = """Extract structured evidence from one paper chunk. Use only supplied text.
Return JSON with keys research_problem, methods, experiments_results, contributions,
limitations, relevance, evidence. Each value except evidence is a short string; evidence is a
list of at most 3 short verbatim snippets. Use 'not stated in this chunk' when absent."""

PAPER_SYSTEM = """Write a factual Markdown paper note from structured evidence. Never add
numbers, methods or conclusions absent from evidence. Required headings: 基本信息, 研究问题和背景,
核心方法与技术路线, 实验设计及主要结果, 主要贡献, 存在的局限性, 与用户研究任务的相关性,
证据索引. Mark clearly whether it is based on full text or abstract only. Cite evidence items
as [E1], [E2], etc. Return Markdown only."""

SYNTHESIS_SYSTEM = """Write an analytical Chinese Markdown research report for the user's
research task using only the supplied paper notes. Compare and synthesize across papers; do
not concatenate notes. Dynamically adapt sections while covering background, current work,
methods, comparisons, findings, limitations, future directions, conclusion, and references.
Every paper claim must cite one or more supplied IDs like [P1]. Do not invent references,
experiments or findings. End with a 参考文献 section containing only supplied papers. Return
Markdown only. Do not name a best method unless papers were evaluated on directly comparable
benchmarks and the supplied evidence supports that comparison. Preserve each paper's exact
method category and name from its note; do not reclassify an order-free method as dynamic or
a scoring framework as multi-task learning. State a limitation only when explicitly present
in the supplied note; otherwise write that the paper note does not explicitly report one.
Never infer a limitation merely because an evaluation or dataset is not mentioned."""
SYNTHESIS_SYSTEM += """ Do not use speculative limitation phrases such as 'may not be
applicable', 'it is worth noting', or claims that a paper does not address something unless
the supplied note explicitly says so. Future directions must be grounded in supplied notes;
otherwise label them explicitly as cross-paper synthesis rather than a reported finding."""

_EVIDENCE_TEXT_FIELDS = ("research_problem", "methods", "experiments_results", "contributions",
                         "limitations", "relevance")


def validate_chunk_evidence(value: Any, chunk_text: str) -> dict[str, Any]:
    """Keep a stable evidence schema and discard quotes absent from the source chunk."""
    if not isinstance(value, dict):
        value = {}
    result = {}
    for key in _EVIDENCE_TEXT_FIELDS:
        item = value.get(key, "not stated in this chunk")
        result[key] = item.strip() if isinstance(item, str) and item.strip() else "not stated in this chunk"
    compact_chunk = " ".join(chunk_text.split()).lower()
    quotes = value.get("evidence", [])
    if not isinstance(quotes, list):
        quotes = []
    verified = []
    for quote in quotes[:3]:
        if not isinstance(quote, str) or not quote.strip():
            continue
        candidate = " ".join(quote.split())
        if candidate.lower() in compact_chunk:
            verified.append(candidate)
    if not verified and chunk_text.strip():
        verified = [" ".join(chunk_text[:500].split())]
        result["evidence_fallback"] = True
    result["evidence"] = verified
    return result


def split_markdown(text: str, max_chars: int = 5000, max_chunks: int = 8) -> list[dict[str, str]]:
    sections=[]; heading="正文"; buffer=[]
    for line in text.splitlines():
        if re.match(r"^#{1,6}\s+", line):
            if buffer: sections.append((heading, "\n".join(buffer)))
            heading=line.lstrip("# ").strip() or "正文"; buffer=[]
        else: buffer.append(line)
    if buffer: sections.append((heading, "\n".join(buffer)))
    chunks=[]
    for heading, body in sections:
        body=body.strip()
        for start in range(0,len(body),max_chars):
            part=body[start:start+max_chars].strip()
            if part: chunks.append({"heading":heading,"text":part})
    if len(chunks) <= max_chunks: return chunks
    # Preserve beginning/end plus evenly-spaced middle evidence for long papers.
    indices=sorted(set(round(i*(len(chunks)-1)/(max_chunks-1)) for i in range(max_chunks)))
    return [chunks[i] for i in indices]


def _clean_markdown(value: str) -> str:
    return value.strip().removeprefix("```markdown").removeprefix("```").removesuffix("```").strip()


def _chat_text(llm: LocalLLM, system: str, user: str) -> str:
    # LocalLLM's JSON helper is intentionally not used for Markdown generation.
    import httpx
    cfg=llm.config
    payload={"model":cfg["model"],"temperature":0.0,"max_tokens":cfg.get("report_max_tokens",1200),
             "messages":[{"role":"system","content":system},{"role":"user","content":user}]}
    with httpx.Client(timeout=cfg.get("timeout_seconds",180)) as client:
        r=client.post(cfg["base_url"].rstrip("/")+"/chat/completions",
            headers={"Authorization":"Bearer "+cfg.get("api_key","local")},json=payload)
        r.raise_for_status(); return _clean_markdown(r.json()["choices"][0]["message"]["content"])


def build_paper_note(llm: LocalLLM, request: str, item: dict[str, Any], paper_dir: Path,
                     max_chunks=8, chunk_chars=5000, *, progress=None) -> dict[str, Any]:
    paper=item["paper"]; md_path=item.get("markdown_path")
    fulltext=bool(md_path and Path(md_path).exists())
    text=Path(md_path).read_text(encoding="utf-8",errors="replace") if fulltext else paper.get("abstract","")
    chunks=split_markdown(text,chunk_chars,max_chunks) if text else []
    evidence=[]
    if progress:
        progress("report_evidence", completed=0, total=len(chunks))
    payloads=[json.dumps({"research_task":request,"paper_title":paper["title"],"chunk_id":f"C{i}",**chunk},
                         ensure_ascii=False) for i,chunk in enumerate(chunks,1)]
    raw_notes=[]
    if payloads and hasattr(llm,"json_chat_batch"):
        try:
            raw_notes=llm.json_chat_batch(EVIDENCE_SYSTEM,payloads)
        except Exception:
            raw_notes=[]
    if len(raw_notes)!=len(chunks):
        raw_notes=[]
        for payload in payloads:
            try: raw_notes.append(llm.json_chat(EVIDENCE_SYSTEM,payload))
            except Exception as exc: raw_notes.append({"error":str(exc)})
    for i,(chunk,raw_note) in enumerate(zip(chunks,raw_notes),1):
        note=validate_chunk_evidence(raw_note,chunk["text"])
        evidence.append({"chunk_id":f"C{i}","heading":chunk["heading"],"note":note})
        if progress:
            progress("report_evidence", completed=i, total=len(chunks))
    evidence_index=[]
    for chunk in evidence:
        for quote in chunk["note"].get("evidence",[]):
            evidence_index.append({"evidence_id":f"E{len(evidence_index)+1}","chunk_id":chunk["chunk_id"],
                                   "heading":chunk["heading"],"quote":quote})
    atomic_json(paper_dir/"evidence.json",{"source":"full_text" if fulltext else "abstract_only",
        "chunks":evidence,"evidence_index":evidence_index})
    bibliography={k:paper.get(k) for k in ("paper_id","title","authors","year","source_names","url","pdf_url")}
    prompt=json.dumps({"research_task":request,"basis":"全文" if fulltext else "仅基于摘要",
        "bibliography":bibliography,"structured_evidence":evidence,"evidence_index":evidence_index},ensure_ascii=False)
    if progress:
        progress("report_note")
    try: markdown=_chat_text(llm,PAPER_SYSTEM,prompt)
    except Exception:
        markdown=_fallback_paper_note(bibliography,evidence,fulltext)
    required=["基本信息","研究问题和背景","核心方法与技术路线","实验设计及主要结果","主要贡献","存在的局限性","与用户研究任务的相关性"]
    used_evidence=set(re.findall(r"\[(E\d+)\]",markdown))
    valid_evidence={item["evidence_id"] for item in evidence_index}
    if (len(markdown)<300 or any(x not in markdown for x in required)
            or bool(used_evidence-valid_evidence) or (valid_evidence and not used_evidence)):
        markdown=_fallback_paper_note(bibliography,evidence,fulltext)
    summary_path=paper_dir/"summary.md"; summary_path.write_text(markdown+"\n",encoding="utf-8")
    return {"paper":paper,"basis":"full_text" if fulltext else "abstract_only",
            "evidence_path":str(paper_dir/"evidence.json"),"summary_path":str(summary_path),"summary":markdown}


def _fallback_paper_note(bib,evidence,fulltext):
    snippets=[]
    for x in evidence:
        for value in x.get("note",{}).get("evidence",[]) if isinstance(x.get("note"),dict) else []:
            snippets.append(str(value))
    evidence_text="\n".join(f"- [E{i}] {x}" for i,x in enumerate(snippets[:12],1)) or "- 无可用证据。"
    return f"""# {bib.get('title','未命名论文')}

> 证据范围：{'全文' if fulltext else '仅基于摘要'}；自动结构化生成失败，以下使用保守证据摘录。

## 基本信息

- 作者：{', '.join(bib.get('authors') or []) or '未知'}
- 年份：{bib.get('year') or '未知'}
- 来源：{', '.join(bib.get('source_names') or []) or '未知'}

## 研究问题和背景

未能从现有证据可靠结构化，请参见证据索引。

## 核心方法与技术路线

未能从现有证据可靠结构化，请参见证据索引。

## 实验设计及主要结果

未能从现有证据可靠结构化，请参见证据索引。

## 主要贡献

未能从现有证据可靠结构化，请参见证据索引。

## 存在的局限性

证据中未明确说明或提取失败。

## 与用户研究任务的相关性

以任务 Agent 的相关性评分和理由为准：{bib.get('agent_reason','未提供')}。

## 证据索引

{evidence_text}"""


def build_synthesis(llm: LocalLLM, request: str, notes: list[dict], run_dir: Path, *, progress=None) -> tuple[Path,Path]:
    supplied=[]
    for i,note in enumerate(notes,1):
        p=note["paper"]
        supplied.append({"citation_id":f"P{i}","title":p["title"],"authors":p.get("authors",[]),
                         "year":p.get("year"),"url":p.get("url") or p.get("pdf_url"),
                         "basis":note["basis"],"paper_note":note["summary"][:9000]})
    base_prompt={"research_task":request,"requirements":[
        "Discuss every supplied paper at least once in the body",
        "Use exact square-bracket citations [P1], [P2], etc. immediately after claims",
        "Do not compare which paper is better unless evidence uses a common benchmark"],"papers":supplied}
    valid_ids={x["citation_id"] for x in supplied}; errors=[]; body=""
    for attempt in range(1,4):
        if progress:
            progress("report_synthesis", attempt=attempt)
        prompt={**base_prompt,"previous_validation_errors":errors}
        generated=_chat_text(llm,SYNTHESIS_SYSTEM,json.dumps(prompt,ensure_ascii=False))
        (run_dir/f"综合研究报告.draft{attempt}.md").write_text(generated+"\n",encoding="utf-8")
        generated=re.sub(r"\((P\d+)\)",r"[\1]",generated)
        body=re.split(r"(?im)^#{1,6}\s+(?:参考文献|references)\s*$",generated,maxsplit=1)[0].rstrip()
        errors=validate_synthesis_body(body,valid_ids)
        if not errors: break
    if errors: raise ValueError("invalid synthesis report after retries: "+"; ".join(errors))
    if progress:
        progress("report_export")
    # References are deterministic metadata, never model-authored.
    references=["## 参考文献",""]
    for paper in supplied:
        authors=", ".join(paper["authors"]) or "作者未知"
        references.append(f"- [{paper['citation_id']}] {authors}. {paper['title']}. {paper['year'] or '年份未知'}. {paper['url'] or '无公开链接'}")
    markdown = body + "\n\n" + "\n".join(references)
    md_path=run_dir/"综合研究报告.md"; md_path.write_text(markdown+"\n",encoding="utf-8")
    docx_path=run_dir/"综合研究报告.docx"; markdown_to_docx(markdown,docx_path)
    return md_path,docx_path


def validate_synthesis_body(body: str, valid_ids: set[str]) -> list[str]:
    """Validate citation membership, paper coverage and high-risk unsupported claims."""
    body_used=set(re.findall(r"\[(P\d+)\]",body)); invalid=body_used-valid_ids; missing_papers=valid_ids-body_used
    semantic_sections=[("研究","背景","Background"),("方法","技术","路线","Method","Comparison"),
                       ("不足","局限","挑战","Limitation"),("总结","结论","Conclusion")]
    missing_sections=[group for group in semantic_sections if not any(x in body for x in group)]
    unsupported=bool(re.search(r"(?i)\b(best method|more effective than|superior to)\b",body))
    inferred_limitations=bool(re.search(
        r"(?i)\b(did not evaluate|does not evaluate|not evaluated on|fails to evaluate|"
        r"may not be applicable|it is worth noting|does not address)\b", body))
    errors=[]
    if len(body)<800: errors.append(f"body too short: {len(body)}")
    if invalid: errors.append(f"invalid citations: {sorted(invalid)}")
    if missing_papers: errors.append(f"papers not discussed in body: {sorted(missing_papers)}")
    if missing_sections: errors.append(f"missing semantic sections: {missing_sections}")
    if unsupported: errors.append("unsupported cross-paper superiority claim")
    if inferred_limitations: errors.append("limitation inferred from missing evaluation evidence")
    return errors


def markdown_to_docx(markdown: str, path: Path):
    from docx import Document
    doc=Document()
    for line in markdown.splitlines():
        if line.startswith("### "): doc.add_heading(line[4:],level=3)
        elif line.startswith("## "): doc.add_heading(line[3:],level=2)
        elif line.startswith("# "): doc.add_heading(line[2:],level=1)
        elif line.startswith("- "): doc.add_paragraph(line[2:],style="List Bullet")
        elif line.strip(): doc.add_paragraph(line)
    doc.save(path)

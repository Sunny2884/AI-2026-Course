import asyncio
import json
import threading
from contextlib import asynccontextmanager
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

import httpx
import pytest

from literature_agent.research_reporting import split_markdown, validate_chunk_evidence, validate_synthesis_body

def test_markdown_chunking_preserves_headings_and_limits():
    text="# Intro\n"+("a"*120)+"\n## Method\n"+("b"*120)
    chunks=split_markdown(text,max_chars=50,max_chunks=4)
    assert len(chunks)==4
    assert chunks[0]["heading"]=="Intro" and chunks[-1]["heading"]=="Method"
    assert all(len(x["text"])<=50 for x in chunks)


def test_evidence_quotes_must_exist_in_source_chunk():
    value={"methods":"A method","evidence":["exact source sentence","invented result"]}
    checked=validate_chunk_evidence(value,"The exact source sentence appears here.")
    assert checked["evidence"]==["exact source sentence"]
    assert checked["limitations"]=="not stated in this chunk"


def test_synthesis_rejects_unknown_citation():
    body=("研究背景和方法比较以及局限和结论。"*70)+" [P1] [P9]"
    errors=validate_synthesis_body(body,{"P1"})
    assert any("invalid citations" in error for error in errors)


def test_web_paper_fulltext_converts_previews_and_downloads(tmp_path, monkeypatch):
    from scripts import web_server
    fitz = pytest.importorskip("fitz", reason="full PDF test requires the project PyMuPDF dependency")

    run = tmp_path / "example-run"
    run.mkdir()
    paper_id = "doi:10.1234/example"
    pdf_url = "https://example.test/paper.pdf"
    record = {"papers": [{"paper_id": paper_id, "title": "Example paper", "pdf_url": pdf_url}]}
    (run / "search_results.json").write_text(json.dumps(record), encoding="utf-8")
    with fitz.open() as document:
        document.new_page().insert_text((72, 96), "Example full text from the PDF.")
        pdf_bytes = document.tobytes()
    calls = []

    def download(url, **kwargs):
        calls.append(url)
        return httpx.Response(200, content=pdf_bytes, request=httpx.Request("GET", url))

    monkeypatch.setattr(web_server, "RUNS", tmp_path)
    monkeypatch.setattr(httpx, "get", download)
    with web_server.create_server(0) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}/api/runs/example-run"
        fulltext = f"{base}/papers/{quote(paper_id, safe='')}/fulltext"
        try:
            with urlopen(base, timeout=5) as response:
                assert json.load(response)["papers"][0]["has_fulltext"] is False
            request = Request(fulltext, data=b"{}", headers={"Content-Type": "application/json"})
            for _ in range(2):
                with urlopen(request, timeout=10) as response:
                    converted = json.load(response)["markdown"]
                    assert "Example full text from the PDF." in converted
            assert calls == [pdf_url]
            with urlopen(fulltext, timeout=5) as response:
                assert json.load(response)["markdown"] == converted
            with urlopen(fulltext + ".md", timeout=5) as response:
                assert response.read().decode() == converted
                assert "attachment" in response.headers["Content-Disposition"]
            with urlopen(fulltext + "/progress", timeout=5) as response:
                progress = json.load(response)
                assert progress["stage"] == "pdf_ready"
                assert progress["started_at"] <= progress["timestamp"]
            with pytest.raises(HTTPError) as error:
                urlopen(f"{base}/papers/{quote('../private', safe='')}/fulltext", timeout=5)
            assert error.value.code == 404
            assert calls == [pdf_url]
        finally:
            server.shutdown()
            thread.join(timeout=5)


def test_optimized_search_uses_original_question_if_model_plan_is_invalid(tmp_path, monkeypatch):
    pytest.importorskip("mcp", reason="MCP orchestration test requires the full project environment")
    from literature_agent import orchestrator
    from literature_agent.util import read_jsonl

    calls = []

    def invalid_plan(llm, question):
        raise RuntimeError("Malformed JSON")

    class FakeClient:
        def __init__(self, root, log_path):
            self.log_path = log_path

        @asynccontextmanager
        async def connect(self):
            yield self

        async def call(self, name, arguments):
            assert any(event["event"] == "plan_fallback" for event in read_jsonl(self.log_path))
            calls.append((name, arguments))
            return {"top_k": []}, 0.0

    monkeypatch.setattr(orchestrator, "parse_task", invalid_plan)
    monkeypatch.setattr(orchestrator, "LoggedMCPClient", FakeClient)
    result = asyncio.run(orchestrator.run_research(tmp_path, "原问题", {}, {}, "example-run", 5,
                                                   "optimized", search_only=True))
    assert result["count"] == 0
    assert calls == [("optimized_adaptive_search", {"research_task": "原问题", "query": "原问题",
                                                    "top_k": 5, "run_id": "example-run"})]


def test_report_emits_paper_evidence_progress(tmp_path, monkeypatch):
    from literature_agent import research_reporting

    trace = []

    class FakeModel:
        def json_chat(self, system, payload):
            return {"evidence": ["Sample evidence"]}

    def progress(stage, **detail):
        trace.append((stage, detail.get("completed"), detail.get("total")))

    monkeypatch.setattr(research_reporting, "_chat_text", lambda *_: "")
    item = {"paper": {"paper_id": "one", "title": "Test paper", "abstract": "a" * 25}}
    research_reporting.build_paper_note(FakeModel(), "Question", item, tmp_path,
                                         max_chunks=3, chunk_chars=10, progress=progress)

    assert trace == [("report_evidence", 0, 3), ("report_evidence", 1, 3),
                     ("report_evidence", 2, 3), ("report_evidence", 3, 3),
                     ("report_note", None, None)]


def test_report_batches_chunk_evidence_when_supported(tmp_path, monkeypatch):
    from literature_agent import research_reporting

    class BatchModel:
        calls=0
        def json_chat_batch(self,system,payloads):
            self.calls+=1
            return [{"evidence":["a"*10]} for _ in payloads]

    model=BatchModel()
    monkeypatch.setattr(research_reporting,"_chat_text",lambda *_:"")
    item={"paper":{"paper_id":"one","title":"Test paper","abstract":"a"*30}}
    research_reporting.build_paper_note(model,"Question",item,tmp_path,max_chunks=3,chunk_chars=10)
    assert model.calls==1

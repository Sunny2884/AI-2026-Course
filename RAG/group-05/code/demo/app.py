"""FastAPI web demo for the Qwen7B + CLM8B automatic-stop pipeline."""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles


ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = Path(__file__).resolve().parent / "static"
DATASET_PATH = Path(
    os.getenv(
        "DEMO_DATASET_PATH",
        str(ROOT / "evaluation" / "CriticRAG" / "dataset" / "2WikiMultiHopQA" / "test.json"),
    )
)
GENERATOR_URL = os.getenv("DEMO_GENERATOR_URL", "http://127.0.0.1:8101")
CRITIC_URL = os.getenv("DEMO_CRITIC_URL", "http://127.0.0.1:8102")
MAX_ITERS = int(os.getenv("DEMO_MAX_ITERS", "5"))
TOP_K = int(os.getenv("DEMO_TOP_K", "5"))
REQUEST_TIMEOUT = float(os.getenv("DEMO_REQUEST_TIMEOUT", "600"))
MOCK_MODE = os.getenv("DEMO_MOCK", "0") == "1"
GUIDED_QUESTION = "Which film was released more recently, Motel Hell or The Saxon Charm?"
GUIDED_INITIAL = (
    "Motel Hell is a 1948 film, while The Saxon Charm is a 1980 film. "
    "Therefore, The Saxon Charm was released more recently.\n"
    "Final answer: The Saxon Charm."
)

app = FastAPI(title="ReasonAlignment Auto-Stop Demo")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

_records: list[dict[str, Any]] | None = None
_records_lock = asyncio.Lock()


def _tokens(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[A-Za-z0-9][A-Za-z0-9_'-]*", text.lower())
        if len(token) > 1
    }


async def _load_records() -> list[dict[str, Any]]:
    global _records
    if _records is not None:
        return _records
    async with _records_lock:
        if _records is None:
            if not DATASET_PATH.exists():
                _records = []
            else:
                _records = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    return _records or []


def _format_docs(docs: list[dict[str, Any]]) -> str:
    chunks = []
    for index, doc in enumerate(docs, 1):
        title = str(doc.get("title", "Untitled"))
        text = str(doc.get("text", ""))
        chunks.append(f"Document {index} (Title: {title}): {text}")
    return "\n\n".join(chunks)


async def retrieve(question: str, top_k: int = TOP_K) -> list[dict[str, Any]]:
    records = await _load_records()
    query_tokens = _tokens(question)
    scored: list[tuple[float, dict[str, Any]]] = []
    for record in records:
        candidate_question = str(record.get("question", ""))
        candidate_tokens = _tokens(candidate_question)
        for doc in record.get("ctxs", [])[:top_k]:
            doc_text = f"{doc.get('title', '')} {doc.get('text', '')}"
            doc_tokens = _tokens(doc_text)
            question_overlap = len(query_tokens & candidate_tokens) / max(
                1, len(query_tokens)
            )
            document_overlap = len(query_tokens & doc_tokens) / max(1, len(query_tokens))
            score = 0.55 * question_overlap + 0.45 * document_overlap
            if candidate_question.strip().casefold() == question.strip().casefold():
                score += 2.0
            scored.append(
                (
                    score + float(doc.get("score") or 0.0) * 1e-4,
                    {
                        "title": doc.get("title", "Untitled"),
                        "text": doc.get("text", ""),
                        "score": round(score, 5),
                        "source_question": candidate_question,
                    },
                )
            )
    scored.sort(key=lambda item: item[0], reverse=True)
    unique: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for _, doc in scored:
        key = (str(doc["title"]), str(doc["text"]))
        if key in seen:
            continue
        seen.add(key)
        unique.append(doc)
        if len(unique) >= top_k:
            break
    return unique


def _initial_messages(question: str, docs_text: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "Read the retrieved documents and answer the question with a concise but "
                "well-supported rationale. End with a line beginning 'Final answer:'."
            ),
        },
        {
            "role": "user",
            "content": f"Question: {question}\n\nRetrieved documents:\n{docs_text}",
        },
    ]


def _critique_messages(question: str, docs_text: str, rationale: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You are the trained CLM critic for automatic stopping. Inspect the rationale "
                "against the retrieved documents. Your response MUST begin with exactly one "
                "control token: [Good] if the rationale is supported and complete, or [Bad] "
                "if it needs correction. After the token, give concise actionable feedback."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Question: {question}\n\nRetrieved documents:\n{docs_text}\n\n"
                f"Current rationale:\n{rationale}"
            ),
        },
    ]


def _refine_messages(question: str, docs_text: str, rationale: str, critique: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "Rewrite the rationale using the retrieved documents and the critic feedback. "
                "Correct unsupported claims, preserve useful evidence, and end with a line "
                "beginning 'Final answer:'."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Question: {question}\n\nRetrieved documents:\n{docs_text}\n\n"
                f"Current rationale:\n{rationale}\n\nCritique:\n{critique}"
            ),
        },
    ]


async def _worker_generate(url: str, messages: list[dict[str, str]], max_tokens: int) -> str:
    if MOCK_MODE:
        if url == CRITIC_URL:
            return "[Good] Mock critic accepted the rationale."
        return "Mock rationale based on the retrieved documents.\nFinal answer: demo answer"
    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
        response = await client.post(
            f"{url}/generate",
            json={"messages": messages, "max_tokens": max_tokens},
        )
        response.raise_for_status()
        payload = response.json()
        return str(payload["text"])


def _label(critique: str) -> str:
    text = critique.lstrip()
    if text.startswith("[Good]"):
        return "good"
    if text.startswith("[Bad]"):
        return "bad"
    return "unknown"


def _event(kind: str, payload: dict[str, Any]) -> str:
    return f"event: {kind}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


async def run_pipeline(question: str, showcase: str = "") -> AsyncIterator[str]:
    started = time.perf_counter()
    question = question.strip()
    if not question:
        yield _event("error", {"message": "请输入问题。"})
        return

    if showcase == "seeded_error":
        if MOCK_MODE:
            yield _event("error", {"message": "受控演示需要真实模型，不能在 mock 模式下运行。"})
            return
        if question != GUIDED_QUESTION:
            yield _event("error", {"message": "受控演示只支持页面中的指定问题。"})
            return

    docs = await retrieve(question)
    docs_text = _format_docs(docs)
    yield _event("retrieval", {"documents": docs, "count": len(docs), "mode": "seeded_error" if showcase == "seeded_error" else "live"})

    rationale = (
        GUIDED_INITIAL
        if showcase == "seeded_error"
        else await _worker_generate(GENERATOR_URL, _initial_messages(question, docs_text), 1024)
    )
    revisions = 0
    timeline: list[dict[str, Any]] = [
        {"iteration": 0, "type": "initial", "rationale": rationale}
    ]
    yield _event("initial", {"rationale": rationale, "iteration": 0, "seeded": showcase == "seeded_error"})

    stop_reason = "max_iterations"
    for iteration in range(1, MAX_ITERS + 1):
        critique = await _worker_generate(
            CRITIC_URL,
            _critique_messages(question, docs_text, rationale),
            256,
        )
        label = _label(critique)
        step = {"iteration": iteration, "type": "critique", "label": label, "critique": critique}
        timeline.append(step)
        yield _event("critique", step)
        if label == "good":
            stop_reason = "critic_good"
            break
        rationale = await _worker_generate(
            GENERATOR_URL,
            _refine_messages(question, docs_text, rationale, critique),
            1024,
        )
        revisions += 1
        step = {"iteration": iteration, "type": "refinement", "rationale": rationale}
        timeline.append(step)
        yield _event("refinement", step)
        if iteration == MAX_ITERS:
            break

    elapsed = time.perf_counter() - started
    result = {
        "question": question,
        "documents": docs,
        "timeline": timeline,
        "final_rationale": rationale,
        "revisions": revisions,
        "elapsed_seconds": round(elapsed, 3),
        "stop_reason": stop_reason,
        "stop_iteration": next(
            (item["iteration"] for item in reversed(timeline) if item["type"] == "critique" and item.get("label") == "good"),
            MAX_ITERS,
        ),
        "max_iterations": MAX_ITERS,
        "mode": "seeded_error" if showcase == "seeded_error" else "live",
    }
    yield _event("complete", result)


@app.get("/", response_class=HTMLResponse)
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "mock": MOCK_MODE,
        "generator_url": GENERATOR_URL,
        "critic_url": CRITIC_URL,
        "dataset": str(DATASET_PATH),
        "max_iterations": MAX_ITERS,
    }


@app.post("/api/run/stream")
async def run_stream(request: Request) -> StreamingResponse:
    body = await request.json()
    question = str(body.get("question", ""))
    showcase = str(body.get("showcase", ""))
    return StreamingResponse(run_pipeline(question, showcase), media_type="text/event-stream")

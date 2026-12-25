from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, field
from typing import Any


def normalize_title(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


@dataclass
class Paper:
    paper_id: str
    title: str
    abstract: str = ""
    authors: list[str] = field(default_factory=list)
    year: int | None = None
    doi: str | None = None
    arxiv_id: str | None = None
    source_ids: dict[str, str] = field(default_factory=dict)
    source_names: list[str] = field(default_factory=list)
    url: str | None = None
    pdf_url: str | None = None
    initial_score: float = 0.0
    agent_score: float | None = None
    final_rank: int | None = None
    agent_reason: str = ""
    pdf_status: str = "not_attempted"
    full_text: str = ""
    content_summary: str = ""

    @classmethod
    def stable_id(cls, *, doi: str | None = None, arxiv_id: str | None = None,
                  source: str = "", source_id: str = "", title: str = "") -> str:
        if doi:
            return "doi:" + doi.lower().removeprefix("https://doi.org/")
        if arxiv_id:
            return "arxiv:" + arxiv_id.lower().removeprefix("arxiv:")
        if source and source_id:
            return f"{source}:{source_id}"
        return "title:" + hashlib.sha256(normalize_title(title).encode()).hexdigest()[:24]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Paper":
        allowed = cls.__dataclass_fields__.keys()
        return cls(**{k: v for k, v in data.items() if k in allowed})


@dataclass
class ParsedTask:
    original_request: str
    keywords: list[str]
    expanded_queries: list[str]
    focus_topics: list[str]
    filters: dict[str, Any]

    @classmethod
    def from_dict(cls, data: dict[str, Any], original: str) -> "ParsedTask":
        filters = data.get("filters", {})
        # A malformed/non-object filter value is unsafe: silently applying a model-
        # invented restriction could remove valid papers, so Baseline discards it.
        if not isinstance(filters, dict): filters = {}
        return cls(original, list(data.get("keywords", [])),
                   list(data.get("expanded_queries", [])),
                   list(data.get("focus_topics", [])), filters)

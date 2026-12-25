from __future__ import annotations

import json
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from .util import append_jsonl


class LoggedMCPClient:
    def __init__(self, root: Path, log_path: Path):
        env = os.environ.copy(); env["PYTHONPATH"] = str(root / "src")
        self.params = StdioServerParameters(command=sys.executable,
            args=["-m", "literature_agent.mcp_server"], cwd=str(root), env=env)
        self.log_path = log_path

    @asynccontextmanager
    async def connect(self):
        async with stdio_client(self.params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools = await session.list_tools()
                append_jsonl(self.log_path, [{"event": "mcp_connected", "tools": [x.name for x in tools.tools]}])
                yield _Session(session, self.log_path)


class _Session:
    def __init__(self, session, log_path): self.session, self.log_path = session, log_path

    async def call(self, name: str, arguments: dict):
        start = time.perf_counter()
        append_jsonl(self.log_path, [{"event": "tool_call", "tool": name, "arguments": arguments,
                                     "started_at": time.time()}])
        result = await self.session.call_tool(name, arguments=arguments)
        elapsed = time.perf_counter() - start
        texts = [x.text for x in result.content if getattr(x, "type", None) == "text"]
        if result.isError: raise RuntimeError(f"MCP tool {name} failed: {' '.join(texts)}")
        value = json.loads("\n".join(texts))
        append_jsonl(self.log_path, [{"event": "tool_result", "tool": name, "elapsed_seconds": elapsed,
                                     "summary": _summarize(name, value)}])
        return value, elapsed


def _summarize(name, value):
    if name == "search_multi_source": return {k: value.get(k) for k in ("source_counts", "source_errors", "raw_total", "deduplicated_candidates")}
    if name == "task_agent_rerank": return {k: value.get(k) for k in ("ranked_count", "fallback_batches")}
    if name == "download_and_convert_papers": return {"statuses": [x["status"] for x in value.get("papers", [])]}
    return {"keys": list(value) if isinstance(value, dict) else None}

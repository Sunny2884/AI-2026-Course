from __future__ import annotations

import json
import re
from typing import Any

import httpx


def _first_json(text: str) -> Any:
    starts=[i for i in (text.find("{"),text.find("[")) if i >= 0]
    if not starts: raise ValueError("model returned no JSON")
    value,_=json.JSONDecoder().raw_decode(text[min(starts):])
    return value


class LocalLLM:
    def __init__(self, config: dict[str, Any]): self.config = config

    def health(self) -> dict[str, Any]:
        with httpx.Client(timeout=5) as client:
            r = client.get(self.config["base_url"].rstrip("/") + "/models")
            r.raise_for_status(); return r.json()

    def json_chat(self, system: str, user: str) -> Any:
        last: Exception | None = None
        for _ in range(int(self.config.get("retries", 2)) + 1):
            try:
                payload = {"model": self.config["model"], "temperature": self.config.get("temperature", 0),
                    "max_tokens": self.config.get("max_tokens", 1200),
                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                    "response_format": {"type": "json_object"}}
                with httpx.Client(timeout=self.config.get("timeout_seconds", 120)) as client:
                    r = client.post(self.config["base_url"].rstrip("/") + "/chat/completions",
                        headers={"Authorization": "Bearer " + self.config.get("api_key", "local")}, json=payload)
                    r.raise_for_status(); text = r.json()["choices"][0]["message"]["content"]
                return _first_json(text)
            except Exception as exc: last = exc
        raise RuntimeError(f"local LLM failed after retries: {last}")

    def json_chat_batch(self, system: str, users: list[str]) -> list[Any]:
        if not self.config.get("batch_endpoint", False):
            return [self.json_chat(system, user) for user in users]
        out=[]
        parallel=int(self.config.get("parallel_prompts",3))
        for start in range(0,len(users),parallel):
            requests=[{"model":self.config["model"],"temperature":self.config.get("temperature",0),
                "max_tokens":self.config.get("max_tokens",600),"messages":[{"role":"system","content":system},{"role":"user","content":u}],
                "response_format":{"type":"json_object"}} for u in users[start:start+parallel]]
            with httpx.Client(timeout=max(self.config.get("timeout_seconds",180),600)) as client:
                r=client.post(self.config["base_url"].rstrip("/")+"/chat/completions/batch",json={"requests":requests}); r.raise_for_status()
            for answer in r.json()["answers"]:
                try: out.append(_first_json(answer))
                except (json.JSONDecodeError,ValueError): out.append(None)
        return out

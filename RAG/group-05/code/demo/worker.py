"""Small vLLM HTTP worker used by the interactive demo."""

from __future__ import annotations

import argparse
import os
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field


class GenerateRequest(BaseModel):
    messages: list[dict[str, str]]
    max_tokens: int = Field(default=1024, ge=1, le=4096)


def create_app(model_path: str, role: str, tensor_parallel_size: int) -> FastAPI:
    from vllm import LLM, SamplingParams

    print(f"Loading {role} model: {model_path}", flush=True)
    llm = LLM(
        model=model_path,
        tensor_parallel_size=tensor_parallel_size,
        max_model_len=int(os.getenv("DEMO_MAX_MODEL_LEN", "8192")),
        dtype="bfloat16",
        seed=42,
    )
    app = FastAPI(title=f"ReasonAlignment {role} worker")

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "role": role, "model": model_path}

    @app.post("/generate")
    async def generate(request: GenerateRequest) -> dict[str, str]:
        params = SamplingParams(
            temperature=0.0,
            top_p=1.0,
            max_tokens=request.max_tokens,
        )
        outputs = llm.chat([request.messages], params)
        return {"text": outputs[0].outputs[0].text}

    return app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--role", required=True, choices=["generator", "critic"])
    parser.add_argument("--model", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--tensor-parallel-size", type=int, default=2)
    args = parser.parse_args()

    import uvicorn

    uvicorn.run(
        create_app(args.model, args.role, args.tensor_parallel_size),
        host="127.0.0.1",
        port=args.port,
        log_level="info",
    )


if __name__ == "__main__":
    main()

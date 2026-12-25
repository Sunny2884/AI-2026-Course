"""Minimal localhost OpenAI-compatible server for the installed Llama model."""
from __future__ import annotations

import argparse
import json
import logging
import os
from typing import Any

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str
    messages: list[Message]
    temperature: float = 0.0
    max_tokens: int = 1200
    response_format: dict[str, Any] | None = None

class BatchRequest(BaseModel):
    requests: list[ChatRequest]


def build_app(model_path: str, quantization: str = "auto") -> FastAPI:
    app = FastAPI(title="Local Llama OpenAI-compatible server")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    memory_gib = torch.cuda.get_device_properties(0).total_memory / 2**30 if torch.cuda.is_available() else 0
    use_4bit = quantization == "4bit" or (quantization == "auto" and memory_gib < 24)
    model_kwargs = {
        "torch_dtype": torch.float16,
        "device_map": "auto" if use_4bit else "cuda",
        "local_files_only": True,
        "low_cpu_mem_usage": True,
    }
    if use_4bit:
        gpu_budget_gib = max(3, int(memory_gib) - 5)
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            llm_int8_enable_fp32_cpu_offload=True,
        )
        model_kwargs["max_memory"] = {0: f"{gpu_budget_gib}GiB", "cpu": "32GiB"}
        model_kwargs["offload_folder"] = os.path.join(os.getenv("HF_HOME", "."), "model_offload")
        model_kwargs["offload_state_dict"] = True
    logging.info("loading model=%s quantization=%s gpu_memory_gib=%.1f",
                 model_path, "4bit" if use_4bit else "fp16", memory_gib)
    model = AutoModelForCausalLM.from_pretrained(model_path, **model_kwargs).eval()

    def greedy_batch(inputs, max_new_tokens):
        """Greedy decoding without materializing prefill logits for every token."""
        attention=inputs.attention_mask
        generated=[]; finished=torch.zeros(inputs.input_ids.shape[0],dtype=torch.bool,device=model.device)
        configured=model.generation_config.eos_token_id
        eos_ids=set(configured if isinstance(configured,list) else [configured])
        eos_ids.add(tokenizer.eos_token_id)
        with torch.inference_mode():
            base=model.model(input_ids=inputs.input_ids,attention_mask=attention,use_cache=True,return_dict=True)
            logits=model.lm_head(base.last_hidden_state[:,-1:,:]).float()[:, -1, :]
            cache=base.past_key_values
            for _ in range(max_new_tokens):
                token=logits.argmax(dim=-1); token=torch.where(finished,torch.full_like(token,tokenizer.eos_token_id),token)
                generated.append(token)
                for eos_id in eos_ids: finished |= token.eq(eos_id)
                if finished.all(): break
                attention=torch.cat([attention,torch.ones((attention.shape[0],1),dtype=attention.dtype,device=attention.device)],dim=1)
                base=model.model(input_ids=token[:,None],attention_mask=attention,past_key_values=cache,use_cache=True,return_dict=True)
                cache=base.past_key_values; logits=model.lm_head(base.last_hidden_state[:,-1:,:]).float()[:, -1, :]
        return torch.stack(generated,dim=1)

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": model_path, "object": "model"}]}

    @app.post("/v1/chat/completions")
    def chat(req: ChatRequest):
        try:
            messages = [x.model_dump() for x in req.messages]
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(text, return_tensors="pt").to(model.device)
            kwargs = {"max_new_tokens": min(req.max_tokens, 2400), "do_sample": req.temperature > 0,
                      "pad_token_id": tokenizer.eos_token_id}
            if req.temperature > 0: kwargs["temperature"] = req.temperature
            with torch.inference_mode(): output = model.generate(**inputs, **kwargs)
            answer = tokenizer.decode(output[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)
            # Strip common fenced JSON wrappers without attempting to alter content.
            answer = answer.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
            return {"id": "local", "object": "chat.completion", "model": req.model,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": answer}, "finish_reason": "stop"}]}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/v1/chat/completions/batch")
    def chat_batch(batch: BatchRequest):
        try:
            texts=[tokenizer.apply_chat_template([x.model_dump() for x in req.messages],tokenize=False,add_generation_prompt=True) for req in batch.requests]
            inputs=tokenizer(texts,return_tensors="pt",padding=True,truncation=True,max_length=3400).to(model.device)
            max_new=min(max(req.max_tokens for req in batch.requests),1200)
            output=greedy_batch(inputs,max_new)
            answers=[]
            for row in output:
                answer=tokenizer.decode(row,skip_special_tokens=True).strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
                answers.append(answer)
            return {"answers":answers}
        except Exception as exc:
            logging.exception("batched generation failed")
            if torch.cuda.is_available(): torch.cuda.empty_cache()
            raise HTTPException(status_code=500,detail=str(exc)) from exc

    return app


def main():
    p=argparse.ArgumentParser(); p.add_argument("--model",default=os.environ.get("LLAMA_MODEL_PATH","Meta-Llama-3-8B-Instruct"))
    p.add_argument("--host",default="127.0.0.1"); p.add_argument("--port",type=int,default=8080)
    p.add_argument("--quantization",choices=["auto","4bit","fp16"],default="auto"); args=p.parse_args()
    import uvicorn
    uvicorn.run(build_app(args.model,args.quantization),host=args.host,port=args.port,workers=1)


if __name__ == "__main__": main()

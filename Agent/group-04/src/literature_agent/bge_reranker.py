from __future__ import annotations

import time
from dataclasses import dataclass


@dataclass
class BGEReranker:
    model_name: str
    device: str = "cuda"
    use_fp16: bool = True
    batch_size: int = 8
    max_length: int = 512

    def __post_init__(self):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        dtype = torch.float16 if self.use_fp16 and self.device.startswith("cuda") else torch.float32
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name, torch_dtype=dtype, trust_remote_code=True
        ).to(self.device)
        self.model.eval()

    def score(self, query: str, documents: list[str]) -> tuple[list[float], float]:
        """Score every query/document pair without using relevance labels."""
        scores=[]; start=time.perf_counter()
        with self.torch.inference_mode():
            for offset in range(0,len(documents),self.batch_size):
                batch=documents[offset:offset+self.batch_size]
                encoded=self.tokenizer(
                    [query]*len(batch), batch, padding=True, truncation=True,
                    max_length=self.max_length, return_tensors="pt"
                ).to(self.device)
                logits=self.model(**encoded,return_dict=True).logits.view(-1).float()
                scores.extend(float(x) for x in logits.cpu())
        return scores,time.perf_counter()-start

    def close(self):
        import gc
        del self.model
        gc.collect()
        if self.device.startswith("cuda"):
            self.torch.cuda.empty_cache()


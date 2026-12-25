"""Four-GPU QLoRA SFT warm start for the AlignRAG stop decision."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, DistributedSampler


@dataclass
class Config:
    base_model: str
    max_sequence_tokens: int = 2048
    max_target_tokens: int = 128
    epochs: int = 1
    gradient_accumulation: int = 4
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    action_weight: float = 4.0
    lora_rank: int = 16
    lora_alpha: int = 64
    seed: int = 42

    def validate(self) -> None:
        if self.max_sequence_tokens < 256 or self.max_target_tokens < 8:
            raise ValueError("token budgets are too small")
        if self.epochs < 1 or self.gradient_accumulation < 1 or self.lora_rank < 1:
            raise ValueError("epochs, accumulation and LoRA rank must be positive")
        if self.action_weight < 1 or self.learning_rate <= 0:
            raise ValueError("action weight and learning rate are invalid")


class StopDataset(Dataset):
    def __init__(self, path: Path, tokenizer, config: Config):
        with path.open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        self.items = []
        for row in rows:
            target = row["target"]
            action = "[Good]" if row["label"] == "good" else "[Bad]"
            if not target.startswith(action):
                raise ValueError(f"target label mismatch for qid {row['qid']}")
            prompt = tokenizer.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=True)
            prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
            target_ids = tokenizer(target, add_special_tokens=False).input_ids[:config.max_target_tokens - 1]
            target_ids.append(tokenizer.eos_token_id)
            prompt_ids = prompt_ids[-(config.max_sequence_tokens - len(target_ids)):]
            if not prompt_ids or not target_ids:
                raise ValueError(f"empty tokenization for qid {row['qid']}")
            action_tokens = min(len(tokenizer(action, add_special_tokens=False).input_ids), len(target_ids))
            self.items.append((prompt_ids + target_ids,
                               [-100] * len(prompt_ids) + target_ids,
                               [0] * len(prompt_ids) + [1] * action_tokens + [0] * (len(target_ids) - action_tokens)))
        if not self.items:
            raise ValueError(f"no usable examples in {path}")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        return self.items[index]


def weighted_loss(model, item, device, action_weight: float) -> torch.Tensor:
    ids, labels, action_mask = item
    ids = torch.tensor(ids, device=device, dtype=torch.long).unsqueeze(0)
    labels = torch.tensor(labels, device=device, dtype=torch.long).unsqueeze(0)
    action_mask = torch.tensor(action_mask[1:], device=device, dtype=torch.float32)
    logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits[:, :-1, :]
    shifted = labels[:, 1:]
    losses = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(),
                             shifted.reshape(-1), ignore_index=-100, reduction="none")
    valid = shifted.reshape(-1).ne(-100)
    weights = 1.0 + (action_weight - 1.0) * action_mask
    return (losses * weights * valid).sum() / (weights * valid).sum().clamp_min(1.0)


def train(config: Config, data_dir: Path, output_dir: Path, max_steps: int = 0) -> None:
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    dist.init_process_group("nccl")
    rank = dist.get_rank()
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = dist.get_world_size()
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    torch.manual_seed(config.seed + rank)
    torch.cuda.manual_seed_all(config.seed + rank)
    tokenizer = AutoTokenizer.from_pretrained(config.base_model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        config.base_model, torch_dtype=torch.float16,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                               bnb_4bit_compute_dtype=torch.float16,
                                               bnb_4bit_use_double_quant=True),
        device_map={"": local_rank},
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=config.lora_rank, lora_alpha=config.lora_alpha, lora_dropout=0.0,
        bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    ))
    model.train()
    wrapped = DistributedDataParallel(model, device_ids=[local_rank], output_device=local_rank,
                                      find_unused_parameters=False)
    dataset = StopDataset(data_dir / "train.jsonl", tokenizer, config)
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True,
                                 seed=config.seed, drop_last=True)
    loader = DataLoader(dataset, batch_size=1, sampler=sampler, collate_fn=lambda batch: batch[0])
    optimizer = torch.optim.AdamW((p for p in wrapped.parameters() if p.requires_grad),
                                  lr=config.learning_rate, weight_decay=config.weight_decay)
    scaler = torch.amp.GradScaler("cuda")
    steps_per_epoch = len(loader) // config.gradient_accumulation
    if steps_per_epoch < 1:
        raise ValueError("too few examples for distributed gradient accumulation")
    total_steps = min(steps_per_epoch * config.epochs, max_steps) if max_steps else steps_per_epoch * config.epochs
    step = 0
    for epoch in range(config.epochs):
        sampler.set_epoch(epoch)
        optimizer.zero_grad(set_to_none=True)
        for item_index, item in enumerate(loader):
            if item_index >= steps_per_epoch * config.gradient_accumulation:
                break
            sync = (item_index + 1) % config.gradient_accumulation == 0
            with torch.amp.autocast("cuda", dtype=torch.float16):
                loss = weighted_loss(wrapped, item, device, config.action_weight)
            scaler.scale(loss / config.gradient_accumulation).backward()
            if sync:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_((p for p in wrapped.parameters() if p.requires_grad), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if rank == 0 and (step == 1 or step % 10 == 0):
                    print(f"SFT step {step}/{total_steps}, loss={float(loss.detach()):.4f}", flush=True)
                if step >= total_steps:
                    break
        if step >= total_steps:
            break
    dist.barrier()
    if rank == 0:
        wrapped.module.eval()
        validation = StopDataset(data_dir / "validation.jsonl", tokenizer, config)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            validation_losses = [float(weighted_loss(wrapped.module, validation[index], device,
                                                      config.action_weight))
                                 for index in range(min(32, len(validation)))]
        validation_loss = sum(validation_losses) / len(validation_losses)
        adapter_dir = output_dir / "adapter_final"
        adapter_dir.mkdir(parents=True, exist_ok=False)
        wrapped.module.save_pretrained(adapter_dir)
        tokenizer.save_pretrained(adapter_dir)
        (output_dir / "train_summary.json").write_text(json.dumps({
            "examples": len(dataset), "world_size": world_size, "steps": step,
            "epochs": config.epochs, "base_model": config.base_model,
            "effective_batch_size": world_size * config.gradient_accumulation,
            "validation_loss_32": validation_loss,
        }, indent=2), encoding="utf-8")
        print(f"SFT adapter saved to {adapter_dir}", flush=True)
    dist.barrier()
    dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=0, help="GPU smoke test limit")
    args = parser.parse_args()
    config = Config(**json.loads(args.config.read_text(encoding="utf-8")))
    config.validate()
    train(config, args.data_dir, args.output_dir, args.max_steps)


if __name__ == "__main__":
    main()

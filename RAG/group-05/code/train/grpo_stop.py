"""Online one-step GRPO for the AlignRAG [Good]/[Bad] stop decision.

The critic is the only trainable model. A frozen Qwen model supplies one
revision for sampled [Bad] actions and extracts ambiguous baseline claims.
Gold answers are consumed only by the reward scorer.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import torch

from eval.stop_policy import build_revision_messages, build_stop_messages, parse_stop_action
from train.stop_reward import (
    answer_quality,
    centered_advantages,
    extract_final_answer,
    normalize_answer,
    one_step_reward,
)


@dataclass
class Config:
    critic_model: str
    generator_model: str
    data_path: str
    output_dir: str
    critic_device: str = "cuda:0"
    generator_device: str = "cuda:1"
    group_size: int = 4
    max_action_resamples: int = 2
    max_iterations: int = 3
    max_states: int = 2000
    next_state_probability: float = 0.25
    n_docs: int = 5
    max_prompt_tokens: int = 1536
    max_action_tokens: int = 160
    max_revision_tokens: int = 320
    temperature: float = 0.8
    top_p: float = 0.95
    continue_cost: float = 0.05
    degradation_penalty: float = 0.5
    invalid_reward: float = -2.0
    learning_rate: float = 2e-7
    clip_epsilon: float = 0.1
    kl_coef: float = 0.02
    lora_rank: int = 16
    lora_alpha: int = 64
    critic_quantization: str = "4bit"
    save_every: int = 100
    seed: int = 42

    def validate(self) -> None:
        if self.group_size < 2 or self.max_iterations < 1 or self.max_states < 1:
            raise ValueError("group_size >= 2, max_iterations >= 1, and max_states >= 1 are required")
        if self.max_action_resamples < 0:
            raise ValueError("max_action_resamples must be non-negative")
        if not 0 <= self.next_state_probability <= 1:
            raise ValueError("next_state_probability must be in [0, 1]")
        if self.n_docs < 1 or self.max_prompt_tokens < 64 or self.max_action_tokens < 1:
            raise ValueError("invalid prompt, document, or completion budget")
        if self.continue_cost < 0 or self.degradation_penalty < 0 or self.kl_coef < 0:
            raise ValueError("cost, degradation penalty, and KL coefficient must be non-negative")
        if self.temperature <= 0 or not 0 < self.top_p <= 1:
            raise ValueError("sampling temperature and top_p must be positive")
        if not 0 < self.clip_epsilon < 1 or self.lora_rank < 1:
            raise ValueError("clip_epsilon must be in (0,1) and lora_rank positive")
        if self.critic_quantization not in {"4bit", "none"}:
            raise ValueError("critic_quantization must be 4bit or none")


def load_states(path: str, limit: int) -> deque[dict]:
    source = Path(path)
    if "test" in source.stem.casefold():
        raise ValueError("Refusing to train from a test split")
    states: deque[dict] = deque()
    with source.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            item = json.loads(line)
            if not all(item.get(key) for key in ("question", "answers", "ctxs")):
                continue
            rationale = str(item.get("current_answer") or item.get("rationale") or "")
            if not rationale:
                continue
            item["rationale"] = rationale
            item["iteration"] = 1
            item["history"] = ""
            states.append(item)
            if len(states) >= limit:
                break
    if not states:
        raise ValueError("No usable training records found")
    return states


def gold_aliases(state: dict) -> list[str]:
    values = state["answers"]
    if isinstance(values, str):
        return [values]
    return [str(value) for value in values]


def format_contexts(state: dict, n_docs: int) -> str:
    contexts = list(state["ctxs"][:n_docs])
    if len(contexts) >= 2:
        first, second = contexts[0].get("score"), contexts[1].get("score")
        if first is not None and second is not None and first > second:
            contexts.reverse()  # Match eval.data_utils.build_contexts.
    return "\n\n".join(
        f"Document {index} (Title: {context.get('title', '')}): {context.get('text', '')}"
        for index, context in enumerate(contexts, 1)
    ) + "\n\n"


def extraction_messages(question: str, rationale: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": "Extract only the answer actually concluded by the rationale. Do not solve the question. Output exactly 'Final answer: <short answer>' or 'Final answer: [UNKNOWN]' if no answer is concluded."},
        {"role": "user", "content": f"Question: {question}\nCurrent rationale: {rationale}"},
    ]


def baseline_claim(question: str, rationale: str) -> str | None:
    explicit = extract_final_answer(rationale)
    if explicit:
        return explicit
    tail = re.split(r"\b(?:therefore|thus|hence|in conclusion)\b", rationale, flags=re.I)
    if len(tail) < 2:
        return None
    last = tail[-1].strip()
    match = re.search(r"\b(?:the\s+)?answer\s+(?:is|was)\s+([^.!?\n]+)", last, re.I)
    if match:
        return match.group(1).strip()
    if re.match(r"\s*(?:are|is|was|were|do|does|did|can|could)\b", question, re.I):
        if re.search(r"\b(?:not\s+(?:from\s+)?the\s+same|different\s+country)\b", last, re.I):
            return "No"
        if re.search(r"\b(?:are|is|was|were)\s+(?:from\s+)?the\s+same\b", last, re.I):
            return "Yes"
    return None


def looks_like_abstention(rationale: str) -> bool:
    return bool(re.search(
        r"\b(?:cannot (?:be )?determine|insufficient information|not enough information|"
        r"no relevant document|no information to answer)\b",
        rationale, re.I,
    ))


class OnlineStopTrainer:
    def __init__(self, config: Config):
        config.validate()
        for model_path in (config.critic_model, config.generator_model):
            if not Path(model_path).is_dir():
                raise FileNotFoundError(f"Local model directory does not exist: {model_path}")
        self.config = config
        random.seed(config.seed)
        torch.manual_seed(config.seed)
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

        self.critic_tokenizer = AutoTokenizer.from_pretrained(config.critic_model)
        self.generator_tokenizer = AutoTokenizer.from_pretrained(config.generator_model)
        for tokenizer in (self.critic_tokenizer, self.generator_tokenizer):
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token = tokenizer.eos_token
            tokenizer.truncation_side = "left"
        self.generator_tokenizer.padding_side = "left"
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        if config.critic_quantization == "4bit":
            if not torch.cuda.is_available():
                raise RuntimeError("4-bit QLoRA requires CUDA")
            critic = AutoModelForCausalLM.from_pretrained(
                config.critic_model,
                dtype=dtype,
                quantization_config=BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=dtype,
                    bnb_4bit_use_double_quant=True,
                ),
                device_map={"": config.critic_device},
            )
            critic = prepare_model_for_kbit_training(critic, use_gradient_checkpointing=True)
        else:
            critic = AutoModelForCausalLM.from_pretrained(config.critic_model, dtype=dtype)
            critic.to(config.critic_device)
            critic.gradient_checkpointing_enable()
            critic.enable_input_require_grads()
        critic.config.use_cache = False
        self.critic = get_peft_model(
            critic,
            LoraConfig(
                r=config.lora_rank,
                lora_alpha=config.lora_alpha,
                lora_dropout=0.0,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            ),
        )
        self.critic.eval()
        self.generator = AutoModelForCausalLM.from_pretrained(config.generator_model, dtype=dtype)
        self.generator.to(config.generator_device).eval()
        for parameter in self.generator.parameters():
            parameter.requires_grad_(False)
        self.optimizer = torch.optim.AdamW(
            (parameter for parameter in self.critic.parameters() if parameter.requires_grad),
            lr=config.learning_rate,
        )

    def _encode(self, tokenizer, messages, device, max_tokens):
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        encoded = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_tokens, add_special_tokens=False)
        return encoded.input_ids.to(device)

    def _generate(self, model, tokenizer, messages, device, max_prompt, max_new, *, sample=False, count=1):
        ids = self._encode(tokenizer, messages, device, max_prompt)
        with torch.no_grad():
            outputs = model.generate(
                ids,
                attention_mask=torch.ones_like(ids),
                do_sample=sample,
                temperature=self.config.temperature if sample else None,
                top_p=self.config.top_p if sample else None,
                num_return_sequences=count,
                max_new_tokens=max_new,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=True,
            )
        completions = []
        for row in outputs[:, ids.shape[1]:]:
            eos = (row == tokenizer.eos_token_id).nonzero(as_tuple=False)
            if len(eos):
                row = row[:int(eos[0].item()) + 1]
            completions.append(row.detach().clone())
        return ids[0], completions

    def _token_log_probs(self, prompt_ids, completion_ids, *, reference=False):
        full = torch.cat([prompt_ids, completion_ids]).unsqueeze(0)
        context = self.critic.disable_adapter() if reference else nullcontext()
        with context:
            output = self.critic(full, use_cache=False)
        start = prompt_ids.numel() - 1
        logits = output.logits[:, start:start + completion_ids.numel(), :].float()
        selected = logits.gather(-1, completion_ids.view(1, -1, 1)).squeeze(-1)
        return (selected - logits.logsumexp(dim=-1)).squeeze(0)

    def _current_answer(self, state: dict) -> str | None:
        rationale = str(state["rationale"])
        answer = baseline_claim(str(state["question"]), rationale)
        if answer is None:
            if looks_like_abstention(rationale):
                return "[NO ANSWER]"
            _, completions = self._generate(
                self.generator, self.generator_tokenizer,
                extraction_messages(str(state["question"]), rationale),
                self.config.generator_device, 1024, 40,
            )
            extracted = self.generator_tokenizer.decode(completions[0], skip_special_tokens=True)
            answer = extract_final_answer(extracted)
            if answer and normalize_answer(answer) in {"yes", "no"}:
                # A bare "no" in "no information" is not a negative answer.
                answer = None
            if answer and normalize_answer(answer) not in normalize_answer(rationale):
                answer = None
        return answer

    def _revise_batch(self, state: dict, critiques: list[str], contexts: str) -> list[str]:
        if not critiques:
            return []
        tokenizer = self.generator_tokenizer
        prompts = [tokenizer.apply_chat_template(
            build_revision_messages(str(state["question"]), contexts, str(state["rationale"]), critique),
            tokenize=False, add_generation_prompt=True,
        ) for critique in critiques]
        encoded = tokenizer(
            prompts, return_tensors="pt", padding=True, truncation=True,
            max_length=self.config.max_prompt_tokens, add_special_tokens=False,
        ).to(self.config.generator_device)
        with torch.no_grad():
            outputs = self.generator.generate(
                **encoded, do_sample=False,
                max_new_tokens=self.config.max_revision_tokens,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=True,
            )
        return [
            tokenizer.decode(row[encoded.input_ids.shape[1]:], skip_special_tokens=True).strip()
            for row in outputs
        ]

    def rollout(self, state: dict) -> dict | None:
        self.critic.eval()
        answer = self._current_answer(state)
        if answer is None:
            return None
        current_quality = answer_quality(answer, gold_aliases(state))
        contexts = format_contexts(state, self.config.n_docs)
        messages = build_stop_messages(
            str(state["question"]), contexts, str(state["rationale"]),
            iteration=int(state["iteration"]), max_iterations=self.config.max_iterations,
            history=str(state.get("history", "")),
        )
        for draw in range(self.config.max_action_resamples + 1):
            prompt_ids, completions = self._generate(
                self.critic, self.critic_tokenizer, messages,
                self.config.critic_device, self.config.max_prompt_tokens,
                self.config.max_action_tokens, sample=True, count=self.config.group_size,
            )
            action_texts = [self.critic_tokenizer.decode(c, skip_special_tokens=True) for c in completions]
            parsed = [parse_stop_action(value) for value in action_texts]
            if {action for action, _ in parsed} >= {"stop", "continue"}:
                break
        continue_indices = [index for index, (action, _) in enumerate(parsed) if action == "continue"]
        revisions = self._revise_batch(
            state, [parsed[index][1] for index in continue_indices], contexts
        )
        revised_by_index = dict(zip(continue_indices, revisions))
        rows = []
        for index, (completion, text, (action, critique)) in enumerate(zip(completions, action_texts, parsed)):
            revised = revised_by_index.get(index)
            next_quality = None
            if action == "continue":
                next_answer = extract_final_answer(revised)
                next_quality = answer_quality(next_answer, gold_aliases(state)) if next_answer else 0
            reward = one_step_reward(
                action, current_quality, next_quality,
                continue_cost=self.config.continue_cost,
                degradation_penalty=self.config.degradation_penalty,
                invalid_reward=self.config.invalid_reward,
            )
            with torch.no_grad():
                old = self._token_log_probs(prompt_ids, completion).detach()
                reference = self._token_log_probs(prompt_ids, completion, reference=True).detach()
            rows.append({
                "completion": completion, "text": text, "action": action,
                "critique": critique, "revised": revised,
                "next_quality": next_quality, "reward": reward,
                "old": old, "reference": reference,
            })
        return {
            "state": state, "prompt_ids": prompt_ids, "current_answer": answer,
            "current_quality": current_quality, "rows": rows,
            "advantages": centered_advantages([row["reward"] for row in rows]),
            "action_draws": draw + 1,
        }

    def update(self, rollout: dict) -> dict:
        advantages = rollout["advantages"]
        if max(abs(value) for value in advantages) < 1e-8:
            return {"updated": False, "loss": 0.0, "kl": 0.0}
        self.critic.train()  # Transformers activates gradient checkpointing only in train mode.
        self.optimizer.zero_grad(set_to_none=True)
        policy_total = 0.0
        kl_total = 0.0
        for row, advantage in zip(rollout["rows"], advantages):
            current = self._token_log_probs(rollout["prompt_ids"], row["completion"])
            ratio = torch.exp((current - row["old"]).clamp(-20, 20))
            clipped = ratio.clamp(1 - self.config.clip_epsilon, 1 + self.config.clip_epsilon)
            a = torch.tensor(advantage, device=current.device)
            policy = -torch.minimum(ratio * a, clipped * a).mean()
            log_ref_ratio = (row["reference"] - current).clamp(-5, 5)
            kl = (torch.exp(log_ref_ratio) - log_ref_ratio - 1).mean()
            loss = (policy + self.config.kl_coef * kl) / len(advantages)
            loss.backward()
            policy_total += float(policy.detach()) / len(advantages)
            kl_total += float(kl.detach()) / len(advantages)
        torch.nn.utils.clip_grad_norm_(
            (parameter for parameter in self.critic.parameters() if parameter.requires_grad), 0.5
        )
        self.optimizer.step()
        self.critic.eval()
        return {"updated": True, "loss": policy_total, "kl": kl_total}

    def train(self, states: deque[dict]) -> None:
        output = Path(self.config.output_dir)
        output.mkdir(parents=True, exist_ok=True)
        updates = 0
        attempted = 0
        with (output / "stop_rollouts.jsonl").open("w", encoding="utf-8") as log:
            while states and attempted < self.config.max_states:
                state = states.popleft()
                started = time.perf_counter()
                rollout = self.rollout(state)
                attempted += 1
                if rollout is None:
                    log.write(json.dumps({"step": attempted, "skipped": "unreliable_current_answer"}) + "\n")
                    log.flush()
                    continue
                metrics = self.update(rollout)
                updates += int(metrics["updated"])
                rows = rollout["rows"]
                event = {
                    "step": attempted, "iteration": state["iteration"],
                    "current_quality": rollout["current_quality"],
                    "action_draws": rollout["action_draws"],
                    "actions": [row["action"] for row in rows],
                    "next_qualities": [row["next_quality"] for row in rows],
                    "rewards": [row["reward"] for row in rows],
                    "advantages": rollout["advantages"],
                    "seconds": round(time.perf_counter() - started, 3),
                    **metrics,
                }
                log.write(json.dumps(event, ensure_ascii=False) + "\n")
                log.flush()
                candidates = [
                    row for row in rows if row["action"] == "continue"
                    and extract_final_answer(row["revised"] or "")
                ]
                if (
                    candidates and state["iteration"] < self.config.max_iterations
                    and random.random() < self.config.next_state_probability
                ):
                    chosen = random.choice(candidates)  # Never choose using the gold reward.
                    next_state = dict(state)
                    next_state["rationale"] = chosen["revised"]
                    next_state["iteration"] += 1
                    next_state["history"] = chosen["critique"][:320]
                    states.appendleft(next_state)
                if self.config.save_every and metrics["updated"] and updates % self.config.save_every == 0:
                    self.critic.save_pretrained(output / f"adapter_step{updates}")
        self.critic.save_pretrained(output / "adapter_final")
        self.critic_tokenizer.save_pretrained(output / "adapter_final")
        (output / "summary.json").write_text(
            json.dumps({
                "attempted_states": attempted,
                "updates": updates,
                "critic_model": self.config.critic_model,
                "generator_model": self.config.generator_model,
                "group_size": self.config.group_size,
                "max_iterations": self.config.max_iterations,
                "max_states": self.config.max_states,
                "continue_cost": self.config.continue_cost,
                "degradation_penalty": self.config.degradation_penalty,
                "invalid_reward": self.config.invalid_reward,
                "learning_rate": self.config.learning_rate,
                "kl_coef": self.config.kl_coef,
                "seed": self.config.seed,
            }, indent=2), encoding="utf-8"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="JSON config with Config fields")
    parser.add_argument("--critic-model", help="Override the GRPO initialization checkpoint")
    parser.add_argument("--output-dir", help="Override the GRPO adapter/output directory")
    parser.add_argument("--check-data", action="store_true", help="Validate inputs without loading models")
    args = parser.parse_args()
    values = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.critic_model:
        values["critic_model"] = args.critic_model
    if args.output_dir:
        values["output_dir"] = args.output_dir
    config = Config(**values)
    config.validate()
    states = load_states(config.data_path, config.max_states)
    print(f"Loaded {len(states)} initial states")
    if not args.check_data:
        OnlineStopTrainer(config).train(states)


if __name__ == "__main__":
    main()

import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from eval.stop_policy import build_revision_messages, build_stop_messages, parse_stop_action
from train.grpo_stop import Config, OnlineStopTrainer, baseline_claim, format_contexts, load_states, looks_like_abstention
from train.stop_reward import (
    answer_quality,
    centered_advantages,
    extract_final_answer,
    one_step_reward,
)


def test_one_step_reward_prefers_answer_improvement_and_avoids_damage():
    assert one_step_reward("stop", 0) == 0
    assert one_step_reward("continue", 0, 1) == pytest.approx(0.95)
    assert one_step_reward("continue", 0, 0) == pytest.approx(-0.05)
    assert one_step_reward("continue", 1, 1) == pytest.approx(-0.05)
    assert one_step_reward("continue", 1, 0) == pytest.approx(-1.55)
    assert one_step_reward("invalid", 0) == -2
    assert centered_advantages([0, 0, -0.05, -0.05]) == pytest.approx([0.025, 0.025, -0.025, -0.025])


def test_reward_uses_final_answer_only_and_rejects_ambiguous_output():
    text = "Paris occurs in evidence.\nFinal answer: London."
    assert extract_final_answer(text) == "London"
    assert answer_quality("London", ["Paris"]) == 0
    assert extract_final_answer("Final answer: Paris\nFinal answer: London") is None
    assert extract_final_answer("Final answer: [UNKNOWN]") is None


def test_action_contract_and_prompts_do_not_contain_gold():
    messages = build_stop_messages("Where?", "Document 1: Rome", "Current answer: Rome", iteration=1, max_iterations=3)
    assert "secret_gold" not in str(messages)
    assert parse_stop_action("[Good] The answer is supported.") == ("stop", "")
    assert parse_stop_action("[Bad] Document 1 contradicts the year.") == ("continue", "Document 1 contradicts the year.")
    assert parse_stop_action("[Bad] It should be improved.") == ("invalid", "")
    revision = build_revision_messages("Where?", "Document 1: Rome", "Rome", "Check document 1")
    assert "Final answer:" in str(revision)


def test_training_loader_rejects_test_split_and_reads_initial_states(tmp_path):
    data = {"question": "Where?", "answers": ["Rome"], "ctxs": [{"title": "A", "text": "Rome"}], "current_answer": "Final answer: Milan"}
    train = tmp_path / "train_grpo.jsonl"
    train.write_text(json.dumps(data) + "\n", encoding="utf-8")
    states = load_states(str(train), 2)
    assert states[0]["iteration"] == 1
    assert baseline_claim("Where?", states[0]["rationale"]) == "Milan"
    with pytest.raises(ValueError, match="test split"):
        load_states(str(tmp_path / "test.jsonl"), 2)
    with pytest.raises(ValueError, match="group_size"):
        Config("a", "b", "c", "d", group_size=1).validate()


def test_context_order_matches_existing_inference_rule():
    state = {"ctxs": [
        {"title": "high", "text": "A", "score": 2.0},
        {"title": "low", "text": "B", "score": 1.0},
    ]}
    assert format_contexts(state, 2).startswith("Document 1 (Title: low): B")
    assert looks_like_abstention("The documents provide no information to answer this question.")


class TinyCritic(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(8, 8)
        self.head = torch.nn.Linear(8, 8)

    def forward(self, ids, use_cache=False):
        return SimpleNamespace(logits=self.head(self.embedding(ids)))

    def disable_adapter(self):
        return nullcontext()


def test_policy_update_uses_centered_advantages_without_models():
    trainer = OnlineStopTrainer.__new__(OnlineStopTrainer)
    trainer.config = Config("a", "b", "c", "d", critic_device="cpu", generator_device="cpu")
    trainer.critic = TinyCritic()
    trainer.optimizer = torch.optim.AdamW(trainer.critic.parameters(), lr=0.01)
    prompt = torch.tensor([1, 2])
    completions = [torch.tensor([3]), torch.tensor([4])]
    with torch.no_grad():
        rows = [
            {"completion": completion,
             "old": trainer._token_log_probs(prompt, completion).detach(),
             "reference": trainer._token_log_probs(prompt, completion).detach()}
            for completion in completions
        ]
    before = trainer.critic.head.weight.detach().clone()
    metrics = trainer.update({"prompt_ids": prompt, "rows": rows, "advantages": [0.5, -0.5]})
    assert metrics["updated"] is True
    assert not torch.equal(before, trainer.critic.head.weight)
    assert trainer.update({"prompt_ids": prompt, "rows": rows, "advantages": [0.0, 0.0]})["updated"] is False


def test_rollout_resamples_actions_before_calling_frozen_generator():
    trainer = OnlineStopTrainer.__new__(OnlineStopTrainer)
    trainer.config = Config("a", "b", "c", "d", critic_device="cpu", generator_device="cpu", group_size=2)
    trainer.critic = TinyCritic()
    trainer.critic_tokenizer = SimpleNamespace(decode=lambda ids, skip_special_tokens: {
        1: "[Bad] Check document 1.", 2: "[Good] Supported.",
    }[int(ids[0])])
    calls = {"draws": 0, "revisions": 0}

    def generate(*args, **kwargs):
        calls["draws"] += 1
        ids = [1, 1] if calls["draws"] == 1 else [1, 2]
        return torch.tensor([4, 5]), [torch.tensor([value]) for value in ids]

    def revise_batch(state, critiques, contexts):
        calls["revisions"] += 1
        return ["Final answer: Rome"] * len(critiques)

    trainer._generate = generate
    trainer._revise_batch = revise_batch
    trainer._token_log_probs = lambda *args, **kwargs: torch.zeros(1)
    state = {
        "question": "Where?", "answers": ["Rome"],
        "ctxs": [{"title": "A", "text": "Rome", "score": None}],
        "rationale": "Final answer: Milan", "iteration": 1, "history": "",
    }
    result = trainer.rollout(state)
    assert result["action_draws"] == 2
    assert [row["action"] for row in result["rows"]] == ["continue", "stop"]
    assert result["advantages"] == pytest.approx([0.475, -0.475])
    assert calls["revisions"] == 1

"""Auditable one-step rewards for the online stopping policy.

Gold answers are used here only. They must never be inserted into model prompts.
"""

from __future__ import annotations

import re
import string
from collections.abc import Sequence


FINAL_ANSWER = re.compile(r"(?im)^\s*final\s+answer\s*[:：]\s*(.*?)\s*$")
ARTICLES = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)
PUNCTUATION = str.maketrans("", "", string.punctuation + "，。！？；：“”‘’（）【】《》")
UNKNOWN = {"unknown", "cannot determine", "insufficient information", "not enough information"}


def normalize_answer(value: str) -> str:
    text = str(value or "").casefold().translate(PUNCTUATION)
    return " ".join(ARTICLES.sub(" ", text).split())


def extract_final_answer(text: str) -> str | None:
    matches = FINAL_ANSWER.findall(str(text or ""))
    if len(matches) != 1:
        return None
    answer = matches[0].strip(" \t\r\n*`\"“”'.。")
    if not answer or normalize_answer(answer) in UNKNOWN:
        return None
    if len(normalize_answer(answer).split()) > 16:
        return None
    return answer


def answer_quality(answer: str, gold_answers: Sequence[str]) -> int:
    """Score only an extracted short answer, never gold presence in a rationale."""
    normalized = normalize_answer(answer)
    if not normalized:
        raise ValueError("An empty answer cannot be scored")
    return int(any(normalized == normalize_answer(gold) for gold in gold_answers))


def one_step_reward(
    action: str,
    current_quality: int,
    next_quality: int | None = None,
    *,
    continue_cost: float = 0.05,
    degradation_penalty: float = 0.5,
    invalid_reward: float = -2.0,
) -> float:
    if current_quality not in (0, 1):
        raise ValueError("current_quality must be 0 or 1")
    if continue_cost < 0 or degradation_penalty < 0:
        raise ValueError("reward penalties must be non-negative")
    if action == "stop":
        return 0.0
    if action == "invalid":
        return float(invalid_reward)
    if action != "continue" or next_quality not in (0, 1):
        raise ValueError("CONTINUE needs a scored next answer")
    delta = next_quality - current_quality
    return float(delta - continue_cost - degradation_penalty * max(0, -delta))


def centered_advantages(rewards: Sequence[float]) -> list[float]:
    """Group-center without std normalization, preserving small cost differences."""
    if len(rewards) < 2:
        raise ValueError("GRPO needs at least two sampled actions")
    mean = sum(rewards) / len(rewards)
    return [float(reward - mean) for reward in rewards]

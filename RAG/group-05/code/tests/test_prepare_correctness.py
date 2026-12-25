from data.prepare_correctness import (
    CORRECTNESS_FILENAME,
    DEFAULT_RATIONALE_FILENAME,
    rationale_supports_answers,
)


def test_correctness_defaults_match_weak_rationale_source():
    assert DEFAULT_RATIONALE_FILENAME == 'train_rationale_2k_05b.json'
    assert CORRECTNESS_FILENAME == 'train_rationale_2k_05b_correct.npy'


def test_rationale_supports_answers_ignores_case_and_punctuation():
    assert rationale_supports_answers(['New York'], 'The answer is new-york.')


def test_rationale_supports_answers_rejects_missing_answer():
    assert not rationale_supports_answers(['Paris'], 'The answer is London.')

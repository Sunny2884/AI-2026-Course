from train.critic_labels import format_critic_rationale


def test_correct_rationale_gets_good_label_and_replaces_critique():
    result = format_critic_rationale("This synthesized critique must be discarded.", True)

    assert result == "[Good] This is a good rationale which can answer the question."
    assert "synthesized critique" not in result


def test_incorrect_rationale_gets_bad_label_and_keeps_critique():
    result = format_critic_rationale("The answer is unsupported.", False)

    assert result == "[Bad] It should be improved.\nThe answer is unsupported."

from pathlib import Path


def test_eval_critic_prompt_keeps_the_original_critique_instruction():
    prompt_source = (Path(__file__).parents[1] / 'eval' / 'data_prompt.py').read_text(encoding='utf-8')

    assert 'Please identify the weaknesses and hallucinations' in prompt_source
    assert 'Begin your critique with exactly [Good]' not in prompt_source


def test_auto_training_target_uses_the_authors_critique_wrapper():
    source = (Path(__file__).parents[1] / 'train' / 'data_critic.py').read_text(encoding='utf-8')

    assert '"The critique for the rationale is: {critique}"' in source
    assert 'Begin your critique with exactly [Good]' not in source

from pathlib import Path


SCRIPT = Path(__file__).parents[1] / 'run_local_eval.sh'


def test_phase_3_validates_critic_directory():
    content = SCRIPT.read_text(encoding='utf-8')

    assert '[[ "${PHASE}" == "2" || "${PHASE}" == "3" ]]' in content


def test_phase_3_rejects_same_generator_and_critic_model():
    content = SCRIPT.read_text(encoding='utf-8')

    assert '[[ "${PHASE}" == "3" && "${GENERATOR_MODEL}" == "${CRITIQUE_MODEL}" ]]' in content

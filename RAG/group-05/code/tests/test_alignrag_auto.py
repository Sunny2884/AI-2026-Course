from pathlib import Path

from eval.auto_stop import (
    build_run_summary,
    merge_sparse_outputs,
    parse_control_token,
    prepare_stop_iterations,
    should_refine,
    summarize_critiques,
    update_stop_iterations,
)


ROOT = Path(__file__).parents[1]
INFERENCE = ROOT / "eval" / "inference_vllm.py"
LAUNCHER = ROOT / "run_alignrag_auto.sh"
RUN_LOCAL = ROOT / "run_local_eval.sh"
TRAIN_PACKAGE = ROOT / "train" / "__init__.py"
GIT_ATTRIBUTES = ROOT / ".gitattributes"


def test_control_token_parser_only_stops_on_leading_good():
    assert parse_control_token("  [Good] supported") == "good"
    assert parse_control_token("[Bad] unsupported") == "bad"
    assert parse_control_token(
        "The critique for the rationale is: [Good] supported"
    ) == "good"
    assert parse_control_token(
        "The critique for the given rationale is: [Bad] unsupported"
    ) == "bad"
    assert parse_control_token(
        "The critique for the gold rationale is: [Good] supported\n"
        "The critique for the weak rationale is: [Bad] unsupported"
    ) == "unknown"
    assert parse_control_token("critique says [Good] later") == "unknown"
    assert should_refine("missing label") is True


def test_sparse_outputs_preserve_stopped_samples_and_original_order():
    assert merge_sparse_outputs(
        ["kept", None, "also kept", None],
        [1, 3],
        ["new1", "new3"],
    ) == ["kept", "new1", "also kept", "new3"]


def test_sparse_outputs_reject_mismatched_generation_count():
    try:
        merge_sparse_outputs([None, None], [0, 1], ["only one"])
    except ValueError as exc:
        assert "active indices" in str(exc)
    else:
        raise AssertionError("Expected a ValueError for mismatched sparse outputs")


def test_stop_iteration_is_recorded_only_once():
    assert update_stop_iterations(
        [1, None, None],
        ["[Good]", "[Bad]", "[Good]"],
        2,
    ) == [1, None, 2]


def test_first_iteration_resets_stale_state_from_an_older_run():
    assert prepare_stop_iterations([1, 2], sample_count=2, iteration=1) == [None, None]
    assert prepare_stop_iterations([1, None], sample_count=2, iteration=2) == [1, None]
    assert prepare_stop_iterations([1], sample_count=2, iteration=2) == [None, None]


def test_summary_counts_unknown_as_active():
    assert summarize_critiques(["[Good] ok", "[Bad] fix", "malformed"]) == {
        "total": 3,
        "good": 1,
        "bad": 1,
        "unknown": 1,
        "active": 2,
        "all_good": False,
    }


def test_run_summary_preserves_iteration_statuses():
    statuses = [
        {"iteration": 1, "good": 8, "active": 2, "all_good": False},
        {"iteration": 2, "good": 10, "active": 0, "all_good": True},
    ]
    assert build_run_summary(statuses, max_iterations=5) == {
        "max_iterations": 5,
        "completed_iterations": 2,
        "stopped_early": True,
        "all_good": True,
        "iterations": statuses,
    }


def test_inference_exposes_auto_stop_flag_and_sparse_merge():
    source = INFERENCE.read_text(encoding="utf-8")
    assert "--auto_stop" in source
    assert "merge_sparse_outputs" in source
    assert "should_refine" in source


def test_phase_three_can_skip_model_loading_when_all_samples_are_good():
    source = INFERENCE.read_text(encoding="utf-8")
    assert "if input_prompts:" in source
    assert "No active samples require generation" in source


def test_launcher_defaults_to_three_iterations_and_enables_auto_stop():
    source = LAUNCHER.read_text(encoding="utf-8")
    assert 'MAX_ITERS="${MAX_ITERS:-3}"' in source
    assert "AUTO_STOP=1" in source
    assert 'PHASE="2"' in source
    assert 'PHASE="3"' in source
    assert "all_good" in source


def test_local_launcher_forwards_auto_stop_only_when_enabled():
    source = RUN_LOCAL.read_text(encoding="utf-8")
    assert 'AUTO_STOP="${AUTO_STOP:-0}"' in source
    assert 'EXTRA_ARGS+=(--auto_stop)' in source


def test_local_launcher_aligns_cuda_ids_with_nvidia_smi():
    source = RUN_LOCAL.read_text(encoding="utf-8")
    assert "export CUDA_DEVICE_ORDER=PCI_BUS_ID" in source


def test_shell_launchers_use_unix_line_endings():
    assert b"\r" not in RUN_LOCAL.read_bytes()
    assert b"\r" not in LAUNCHER.read_bytes()


def test_git_preserves_unix_line_endings_for_shell_scripts():
    assert "*.sh text eol=lf" in GIT_ATTRIBUTES.read_text(encoding="utf-8")


def test_train_is_an_explicit_local_package():
    assert TRAIN_PACKAGE.is_file()

"""Files the agent's container wrote are read without trusting what they are.

The traps here hang a careless reader for good, so each read runs in a
child process with a deadline: a regression fails the test instead of
stalling the suite.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from reef_eval import trialfiles

needs_fifo = pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
needs_dev_zero = pytest.mark.skipif(
    not Path("/dev/zero").exists(), reason="needs /dev/zero"
)


def in_child(expression: str, *args: Path) -> str:
    """Evaluate *expression* in a fresh interpreter and return its repr.
    ``a`` is the list of *args* as paths. Fails if it takes over 30 s."""
    code = (
        "import sys; from pathlib import Path; "
        "from reef_eval import signing, submissions, trialfiles; "
        "from reef_eval.executors.harbor import _agent_exit_code; "
        "a = [Path(x) for x in sys.argv[1:]]\n"
        "try:\n"
        f"    print(repr({expression}))\n"
        "except Exception as error:\n"
        "    print(type(error).__name__)\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code, *map(str, args)],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    return done.stdout.strip()


def test_an_ordinary_file_is_read(tmp_path):
    (tmp_path / "f").write_bytes(b"caf\xc3\xa9 \xff")
    assert trialfiles.read_regular_file(tmp_path / "f") == b"caf\xc3\xa9 \xff"
    assert trialfiles.read_text(tmp_path / "f") == "café \ufffd"


def test_a_missing_file_is_the_usual_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        trialfiles.read_regular_file(tmp_path / "absent")


def test_a_file_over_the_limit_is_refused(tmp_path):
    (tmp_path / "f").write_bytes(b"x" * 11)
    assert trialfiles.read_regular_file(tmp_path / "f", limit=11) == b"x" * 11
    with pytest.raises(trialfiles.UnreadableFile, match="too large"):
        trialfiles.read_regular_file(tmp_path / "f", limit=10)


def test_a_directory_is_refused(tmp_path):
    with pytest.raises(OSError):
        trialfiles.read_regular_file(tmp_path)


def test_a_link_is_not_followed_even_to_a_real_file(tmp_path):
    (tmp_path / "real").write_text("secret")
    (tmp_path / "link").symlink_to(tmp_path / "real")
    with pytest.raises(OSError):
        trialfiles.read_regular_file(tmp_path / "link")


@needs_dev_zero
def test_a_link_to_an_endless_device_does_not_hang(tmp_path):
    (tmp_path / "link").symlink_to("/dev/zero")
    assert (
        in_child("trialfiles.read_regular_file(a[0])", tmp_path / "link") == "OSError"
    )


@needs_fifo
def test_a_pipe_does_not_hang(tmp_path):
    os.mkfifo(tmp_path / "pipe")
    result = in_child("trialfiles.read_regular_file(a[0])", tmp_path / "pipe")
    assert result == "UnreadableFile"


def trial_with(tmp_path: Path, relative: str) -> Path:
    path = tmp_path / relative
    path.parent.mkdir(parents=True)
    return path


@needs_fifo
def test_a_pipe_for_an_exit_code_does_not_hang_the_run(tmp_path):
    os.mkfifo(trial_with(tmp_path, "agent/exit-code.txt"))
    assert in_child("_agent_exit_code(a[0])", tmp_path) == "None"


@needs_dev_zero
def test_an_endless_exit_code_does_not_hang_the_run(tmp_path):
    trial_with(tmp_path, "agent/exit-code.txt").symlink_to("/dev/zero")
    assert in_child("_agent_exit_code(a[0])", tmp_path) == "None"


def test_an_absurdly_long_exit_code_is_no_exit_code(tmp_path):
    from reef_eval.executors.harbor import _agent_exit_code

    path = trial_with(tmp_path, "agent/exit-code.txt")
    path.write_text("7\n")
    assert _agent_exit_code(tmp_path) == 7
    path.write_text("7" * 10_000)
    assert _agent_exit_code(tmp_path) is None


@needs_fifo
def test_a_pipe_for_a_submission_log_does_not_hang_the_run(tmp_path):
    os.mkfifo(trial_with(tmp_path, "verifier/submissions.jsonl"))
    assert in_child("submissions.load_trace(a[0])", tmp_path) == "[]"


@needs_dev_zero
def test_an_endless_submission_log_does_not_hang_the_run(tmp_path):
    trial_with(tmp_path, "verifier/submissions.jsonl").symlink_to("/dev/zero")
    assert in_child("submissions.load_trace(a[0])", tmp_path) == "[]"


def test_a_submission_log_that_is_not_text_still_yields_its_good_lines(tmp_path):
    from reef_eval.submissions import load_trace

    path = trial_with(tmp_path, "verifier/submissions.jsonl")
    path.write_bytes(b'\xff\xfe junk\n{"t": 1.0, "score": 0.5}\n')
    assert [(p.t, p.score) for p in load_trace(tmp_path)] == [(1.0, 0.5)]


@needs_fifo
def test_a_pipe_for_the_judges_result_does_not_hang_the_run(tmp_path):
    os.mkfifo(tmp_path / "judge_final.json")
    result = in_child("signing.read_final(a[0], 'k', 0.0, 1.0)", tmp_path)
    assert result == "UntrustedResult"


@needs_dev_zero
def test_an_endless_judges_result_does_not_hang_the_run(tmp_path):
    (tmp_path / "judge_final.json").symlink_to("/dev/zero")
    result = in_child("signing.read_final(a[0], 'k', 0.0, 1.0)", tmp_path)
    assert result == "UntrustedResult"

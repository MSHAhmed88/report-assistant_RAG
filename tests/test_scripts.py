"""The shell scripts, with stand-ins for curl, sleep, Python and Qwen."""
import os
import subprocess

import pytest

from evals.reports import FOLDER


@pytest.fixture
def home(tmp_path):
    """A home folder in which each program only writes down that it was called. Qwen is ready unless ready is removed."""
    def program(path, body):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f'#!/bin/bash\necho "{path.name} $*" >> {tmp_path}/calls\n{body}\n')
        path.chmod(0o755)

    program(tmp_path / "bin" / "curl", f"test -e {tmp_path}/ready")
    program(tmp_path / "bin" / "sleep", "")
    program(tmp_path / "report-env" / "bin" / "python", "")
    program(tmp_path / "llama.cpp" / "build" / "bin" / "llama-server", "exec /bin/sleep 60")
    (tmp_path / "ready").touch()
    return tmp_path


def ask(home, *words):
    done = subprocess.run(["bash", "scripts/ask.sh", *words], cwd=FOLDER.parent, capture_output=True, text=True, timeout=50,
                          env={**os.environ, "HOME": str(home), "PATH": f"{home / 'bin'}:{os.environ['PATH']}"})
    return done, (home / "calls").read_text().splitlines()


def test_a_question_is_checked_before_qwen_is_needed(home):
    _, calls = ask(home, "Where are the factories?", "nvidia-2026")
    assert [call.split()[0] for call in calls] == ["python", "curl", "python"]
    assert "--check" in calls[0] and calls[2] == "python -m rag.ask Where are the factories? nvidia-2026"


@pytest.mark.parametrize("option", ["--list", "--help", "-h"])
def test_qwen_is_not_started_for_a_list_or_help(home, option):
    _, calls = ask(home, option)
    assert calls == [f"python -m rag.ask {option}"]


def test_a_question_may_contain_the_name_of_an_option(home):
    _, calls = ask(home, "What does the --list option do?", "nvidia-2026")
    assert any(call.startswith("curl") for call in calls)


def test_it_stops_if_qwen_never_gets_ready(home):
    (home / "ready").unlink()
    done, calls = ask(home, "Where are the factories?", "nvidia-2026")
    assert done.returncode == 1
    assert "took too long" in done.stdout
    assert sum(call.startswith("python") for call in calls) == 1  # only the check

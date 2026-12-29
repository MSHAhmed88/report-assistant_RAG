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
    return run(home, "scripts/ask.sh", *words)


def run(home, script, *words):
    done = subprocess.run(["bash", script, *words], cwd=FOLDER.parent, capture_output=True, text=True, timeout=50,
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


def test_the_app_uses_a_qwen_that_is_running(home):
    done, calls = run(home, "scripts/start_app.sh")
    assert done.returncode == 0 and [call.split()[0] for call in calls] == ["curl", "python"]
    assert calls[1] == "python -m rag.server"


def test_the_app_starts_qwen_if_needed_and_stops_it_afterwards(home):
    # Ready from the third time of asking
    (home / "ready").unlink()
    curl = home / "bin" / "curl"
    curl.write_text(curl.read_text().replace(f"test -e {home}/ready", f'test "$(grep -c ^curl {home}/calls)" -ge 3'))
    server = home / "llama.cpp" / "build" / "bin" / "llama-server"
    server.write_text(server.read_text().replace("exec /bin/sleep 60", f"echo $$ > {home}/pid\nexec /bin/sleep 60"))
    done, calls = run(home, "scripts/start_app.sh")
    assert done.returncode == 0 and "Starting Qwen..." in done.stdout and calls[-1] == "python -m rag.server"
    with pytest.raises(ProcessLookupError):
        os.kill(int((home / "pid").read_text()), 0)


def test_the_app_gives_back_the_memory_it_has_finished_with(home):
    """Otherwise it keeps about 300 MB after reading a report, and that pushes Qwen out of memory."""
    python = home / "report-env" / "bin" / "python"
    python.write_text(f'#!/bin/bash\necho "python limit=$MALLOC_MMAP_THRESHOLD_" >> {home}/calls\n')
    _, calls = run(home, "scripts/start_app.sh")
    assert calls[-1] == "python limit=1048576"

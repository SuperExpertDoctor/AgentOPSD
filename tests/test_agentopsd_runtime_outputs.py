import json
import os
import re
import socket
import subprocess
from argparse import Namespace
from datetime import datetime
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_SETUP = REPO_ROOT / "examples/agentopsd_trainer/runtime_outputs.sh"


@pytest.mark.parametrize("override", [None, "root", "directory"])
def test_run_outputs_are_isolated_and_respect_overrides(tmp_path, override):
    env = dict(os.environ, AGENTOPSD_REPO_ROOT=str(tmp_path))
    for name in ("AGENTOPSD_OUTPUT_ROOT", "AGENTOPSD_OUTPUT_DIR", "TENSORBOARD_DIR", "WANDB_DIR", "SAVE_CGTD_DEBUG_DIR"):
        env.pop(name, None)
    if override == "root":
        env["AGENTOPSD_OUTPUT_ROOT"] = str(tmp_path / "custom outputs")
    elif override == "directory":
        env["AGENTOPSD_OUTPUT_DIR"] = str(tmp_path / "explicit run")

    runs = []
    for _ in range(2):
        result = subprocess.run(
            ["bash", "-euc", 'experiment_name=example; source "$1"; printf "%s\\n" "$OUTPUT_DIR" "$AGENTOPSD_OUTPUT_DIR" "$TENSORBOARD_DIR" "$WANDB_DIR" "$SAVE_CGTD_DEBUG_DIR"', "bash", str(OUTPUT_SETUP)],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        output, exported, tensorboard, wandb, debug = map(Path, result.stdout.splitlines())
        assert output.is_dir()
        assert exported == output
        assert tensorboard == output / "tensorboard"
        assert wandb == output
        assert debug == output / "opsd_debug"
        if override == "directory":
            assert output == Path(env["AGENTOPSD_OUTPUT_DIR"])
        else:
            assert output.name == "example"
            assert output.parent.parent == Path(env.get("AGENTOPSD_OUTPUT_ROOT", tmp_path / "outputs"))
            assert re.fullmatch(r"\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}-\d+", output.parent.name)
        runs.append(output)
    assert (runs[0] == runs[1]) == (override == "directory")


@pytest.mark.parametrize("explicit_output", [False, True])
def test_retrieval_log_is_saved_with_run_outputs(tmp_path, monkeypatch, explicit_output):
    from examples.search.retriever import startup

    monkeypatch.setattr(startup, "ROOT", tmp_path)
    monkeypatch.delenv("AGENTOPSD_OUTPUT_DIR", raising=False)
    monkeypatch.setattr(startup, "check_resources", lambda *args: None)
    monkeypatch.setattr(startup, "wait_ready", lambda *args, **kwargs: None)
    monkeypatch.setattr(startup.lifecycle, "process_identity", lambda pid: (os.getuid(), 123))

    class Service:
        pid = 12345

    def launch(command, **kwargs):
        kwargs["stdout"].write("retrieval startup\n")
        return Service()

    monkeypatch.setattr(startup.subprocess, "Popen", launch)
    state = tmp_path / "state.json"
    output = tmp_path / "chosen run" if explicit_output else None
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    before = datetime.now()
    startup.start(Namespace(url=f"http://127.0.0.1:{port}/retrieve", gpu=0, owner_pid=os.getpid(), state_file=str(state), timeout=1, output_dir=output))
    log = Path(json.loads(state.read_text())["log_path"])
    if explicit_output:
        assert log == output / "retrieval.log"
    else:
        assert log.parent.parent.parent == tmp_path / "outputs"
        assert before <= datetime.strptime(log.parent.parent.name, "%Y-%m-%d_%H-%M-%S-%f") <= datetime.now()
    assert log.read_text() == "retrieval startup\n"
    assert not list(tmp_path.glob("retrieval_*.log"))


@pytest.mark.parametrize("path_source", ["default", "run", "explicit"])
def test_tensorboard_runtime_logs_use_outputs(tmp_path, monkeypatch, path_source):
    from verl.utils.tracking import _TensorboardAdapter

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TENSORBOARD_DIR", raising=False)
    monkeypatch.delenv("AGENTOPSD_OUTPUT_DIR", raising=False)
    if path_source in ("run", "explicit"):
        monkeypatch.setenv("AGENTOPSD_OUTPUT_DIR", str(tmp_path / "run"))
    if path_source == "explicit":
        monkeypatch.setenv("TENSORBOARD_DIR", str(tmp_path / "custom tensorboard"))

    adapter = _TensorboardAdapter()
    try:
        adapter.log({"score": 0.5}, step=1)
        log_dir = Path(adapter.writer.log_dir).resolve()
    finally:
        adapter.finish()
    if path_source == "default":
        assert log_dir.parent.parent == tmp_path / "outputs"
        assert log_dir.name == "tensorboard"
    elif path_source == "run":
        assert log_dir == tmp_path / "run/tensorboard"
    else:
        assert log_dir == tmp_path / "custom tensorboard"
    assert list(log_dir.glob("events.out.tfevents.*"))
    assert not (tmp_path / "tensorboard_log").exists()

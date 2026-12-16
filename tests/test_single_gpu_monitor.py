import json

from examples.agentopsd_trainer.monitor import inspect_run


def test_monitor_distinguishes_crash_stall_and_completion(tmp_path):
    log = tmp_path / "train.log"
    log.write_text("Rollout turn 1/2: active=8\n")
    now = log.stat().st_mtime
    assert inspect_run(tmp_path, log, True, now)["state"] == "running"
    assert inspect_run(tmp_path, log, True, now + 1000)["state"] == "stalled"
    assert inspect_run(tmp_path, log, False, now)["state"] == "failed"
    (tmp_path / "config.json").write_text(json.dumps({"max_updates": 1, "save_every": 5}))
    (tmp_path / "metrics.jsonl").write_text(json.dumps({"step": 1, "grad_norm": 0.42, "loss": 0.1}) + "\n")
    assert inspect_run(tmp_path, log, False, now)["state"] == "checkpoint_error"
    adapter = tmp_path / "checkpoint-1"
    adapter.mkdir()
    (adapter / "adapter_model.safetensors").write_bytes(b"data")
    (adapter / "adapter_config.json").write_text("{}")
    assert inspect_run(tmp_path, log, False, now)["state"] == "completed"


def test_monitor_flags_nonfinite_metrics(tmp_path):
    log = tmp_path / "train.log"
    log.write_text("step 1\n")
    (tmp_path / "metrics.jsonl").write_text('{"step":1,"loss":NaN}\n')
    assert inspect_run(tmp_path, log, True, 0)["state"] == "nonfinite"

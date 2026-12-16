"""Read-only monitor for a single run. Start inside a separate tmux session."""

import argparse
import json
import math
import subprocess
import time
from datetime import datetime
from pathlib import Path


def last_line(path):
    if not path.is_file():
        return ""
    with path.open("rb") as source:
        source.seek(max(0, path.stat().st_size - 8192))
        lines = source.read().decode(errors="replace").splitlines()
    return lines[-1] if lines else ""


def inspect_run(output, log, alive, now):
    config_path = output / "config.json"
    config = json.loads(config_path.read_text()) if config_path.is_file() else {}
    metrics = json.loads(last_line(output / "metrics.jsonl") or "{}")
    step = metrics.get("step", 0)
    age = int(now - log.stat().st_mtime) if log.is_file() else None
    state = "running" if alive else "failed"
    if alive and age is not None and age > 900:
        state = "stalled"
    if step == config.get("max_updates"):
        state = "completed"
    if step and (step == 1 or step % config.get("save_every", 1) == 0 or state == "completed"):
        folder = output / f"checkpoint-{step}"
        files = (folder / "adapter_model.safetensors", folder / "adapter_config.json")
        if not all(path.is_file() and path.stat().st_size for path in files):
            state = "checkpoint_error"
    if any(isinstance(v, float) and not math.isfinite(v) for v in metrics.values()):
        state = "nonfinite"
    return {"state": state, "step": step, "age_s": age, "last": last_line(log)[:180]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", help="Training session on the agentopsd tmux socket")
    parser.add_argument("output", type=Path)
    parser.add_argument("log", type=Path)
    parser.add_argument("--gpu", type=int, default=7)
    args = parser.parse_args()
    while True:
        alive = subprocess.run(["tmux", "-L", "agentopsd", "has-session", "-t", "=" + args.session],
                               stderr=subprocess.DEVNULL).returncode == 0
        try:
            sample = inspect_run(args.output, args.log, alive, time.time())
            query = subprocess.run(["nvidia-smi", "-i", str(args.gpu),
                                    "--query-gpu=utilization.gpu,memory.used,power.draw",
                                    "--format=csv,noheader,nounits"], text=True, capture_output=True, timeout=8)
            if query.returncode == 0:
                for key, value in zip(("gpu_pct", "used_mib", "watts"), query.stdout.strip().split(",")):
                    sample[key] = float(value) if value.strip() != "[N/A]" else None
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            sample = {"state": "read_error", "error": str(exc)}
        sample["time"] = datetime.now().astimezone().isoformat(timespec="seconds")
        print(json.dumps(sample, ensure_ascii=False), flush=True)
        if not alive:
            return 0 if sample["state"] == "completed" else 1
        time.sleep(20)


if __name__ == "__main__":
    raise SystemExit(main())

"""Pinned, offline CommerceAgentBench tasks and their official verifiers."""

import hashlib
import json
import os
import runpy
import subprocess
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory


# Only these audited verifiers from d38bd1711aa3926653452458a1be02c1efd12930
# are executed without the benchmark's Docker runtime. Hashes use LF endings.
REWARD_SHA256 = "269842f33e0664dcd347352850e8c353cfd12199d33db9cd60c4a405b62dd11a"
DEFAULT_TASKS = {
    "file-commerce-ops-search-ad-bid-optimization": (
        "file/commerce-ops/search-ad-bid-optimization",
        ("keyword_diagnosis.csv", "bid_plan.csv", "optimization_summary.json"),
        "bb3ae2a001ad4a37e619636953caf823d16eaf8efba77ad6338576a397d16343",
    ),
    "file-commerce-ops-thailand-gadgets-1111-promo-plan": (
        "file/commerce-ops/thailand-gadgets-1111-promo-plan",
        ("pricing_matrix.csv", "inventory_allocation.csv", "promotion_plan.json", "campaign_report.md"),
        "2e0487b24ed5ce8d41d7c68f1e4210f89672e48e85412edec23e31bb75fa3320",
    ),
    "cli-commerce-skincare-order-reconciliation": (
        "cli/commerce/skincare-order-reconciliation",
        ("unified_orders.csv", "exceptions.json", "sku_performance.csv", "monthly_summary.json"),
        "ebb3ad39481ab412991d15041ee87604a62c76d59c91366e2203d2e9c9c7e34c",
    ),
    "file-commerce-ops-lc-eco-tote-discrepancy-audit": (
        "file/commerce-ops/lc-eco-tote-discrepancy-audit",
        ("discrepancy_audit.json",),
        "b361ba1e026334cdd98759c6c8442ad2b9587ad665ba0eda3f48d1af2540deb3",
    ),
}
TASKS = {
    **DEFAULT_TASKS,
    "file-logistics-cargo-insurance-multiparty-allocation": (
        "file/logistics/cargo-insurance-multiparty-allocation",
        ("insurance_settlement.json",),
        "5468ffb9a25bd4507941b379ac543357ad88d751095449a4751a355fd01e78a2",
    ),
    "file-commerce-ops-multilang-rfq-contradiction-extract": (
        "file/commerce-ops/multilang-rfq-contradiction-extract",
        ("rfq_analysis.json",),
        "0f0c8a813deccec7dbae42bdc89b8453785afec5a7efd446e5459fba875785fa",
    ),
}


def _read_input(path):
    if path.suffix != ".pdf":
        return path.read_text(encoding="utf-8-sig")
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ImportError("The optional PDF tasks need pypdf: python -m pip install pypdf") from exc
    pages = []
    for number, page in enumerate(PdfReader(path).pages, 1):
        content = page.extract_text()
        if not content or not content.strip():
            raise ValueError(f"Cannot read page {number} as text: {path}")
        pages.append(f"[Page {number}]\n{content}")
    return "\n".join(pages)


def _verify(path, digest):
    if hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != digest:
        raise ValueError(f"Unrecognized CommerceAgentBench code: {path}. Use upstream d38bd17.")


@lru_cache(maxsize=4)
def _reward_functions(root):
    path = root / "bench_core/reward.py"
    _verify(path, REWARD_SHA256)
    return runpy.run_path(str(path))


@dataclass(frozen=True)
class Task:
    task_id: str
    root: Path
    instruction: str
    inputs: dict[str, str]
    deliverables: tuple[str, ...]

    def grade(self, outputs):
        relative, names, digest = TASKS[self.task_id]
        directory = self.root / "datasets_domain_v1" / relative
        verifier = directory / "grader/verify_task.py"
        _verify(verifier, digest)
        # Materialize only fixed filenames, never a model-supplied path.
        with TemporaryDirectory(prefix="agentopsd-cab-") as work:
            out = Path(work) / "outputs"
            out.mkdir()
            for name in names:
                if f"outputs/{name}" in outputs:
                    (out / name).write_text(outputs[f"outputs/{name}"], encoding="utf-8", newline="")
            reward_file = Path(work) / "reward.json"
            result = subprocess.run(
                [sys.executable, "-I", "-S", "-X", "utf8", str(verifier),
                 "--task-dir", str(directory), "--output-dir", str(out), "--reward-json", str(reward_file)],
                cwd=work, timeout=60, capture_output=True, stdin=subprocess.DEVNULL,
                env={key: os.environ[key] for key in ("SYSTEMROOT", "WINDIR") if key in os.environ},
            )
            if result.returncode not in (0, 6) or not reward_file.is_file():
                # Some upstream checks assume well-typed submissions (e.g.
                # exceptions.json must be an object). Do not lose a batch when
                # one malformed output triggers an uncaught parser exception.
                parser_errors = (b"AttributeError:", b"TypeError:", b"ValueError:", b"_csv.Error:",
                                 b"RecursionError:", b"IndexError:", b"OverflowError:")
                errors = result.stderr.splitlines()
                if outputs and result.returncode == 1 and errors and errors[-1].startswith(parser_errors):
                    return {"won": False, "capacity_score": 0.0, "checks_total": 0, "verifier_error": True}
                raise RuntimeError(f"CommerceAgentBench verifier failed for {self.task_id} (exit {result.returncode})")
            raw = json.loads(reward_file.read_text(encoding="utf-8"))
        functions = _reward_functions(self.root)
        final = functions["build_binary_final_reward"](raw, verifier_exit=result.returncode, agent_exec_returncode=0)
        capacity = functions["capacity_score"](final)
        if capacity is None:
            raise RuntimeError(f"No validation checks returned by {self.task_id}")
        # Reasons and check details may contain private reference answers.
        return {"won": final["passed"], "capacity_score": capacity, "checks_total": final["checks_total"]}


def load_tasks(root=None, task_ids=None):
    if task_ids is None:
        task_ids = os.getenv("COMMERCEAGENTBENCH_TASKS") or list(DEFAULT_TASKS)
    if isinstance(task_ids, str):
        task_ids = [item.strip() for item in task_ids.split(",")]
    if not task_ids or any(task_id not in TASKS for task_id in task_ids):
        raise ValueError(f"Unsupported CommerceAgentBench selection {task_ids}. Offline task IDs: {', '.join(TASKS)}")
    root = root or os.getenv("COMMERCEAGENTBENCH_ROOT")
    if not root:
        raise ValueError("Set COMMERCEAGENTBENCH_ROOT to a CommerceAgentBench checkout (d38bd17).")
    root = Path(root).expanduser().resolve()
    _reward_functions(root)
    tasks = []
    for task_id in task_ids:
        relative, names, digest = TASKS[task_id]
        directory = root / "datasets_domain_v1" / relative
        _verify(directory / "grader/verify_task.py", digest)
        for required in ("private/expected_answer.json", "rubric.json"):
            if not (directory / required).is_file():
                raise FileNotFoundError(directory / required)
        workspace = directory / "workspace"
        inputs = {
            file.relative_to(directory).as_posix(): _read_input(file)
            for file in sorted(workspace.rglob("*"))
            if file.is_file() and file.resolve().is_relative_to(workspace) and not file.is_symlink()
        }
        if not inputs:
            raise ValueError(f"Missing or empty public workspace: {workspace}")
        tasks.append(Task(task_id, root, (directory / "task.md").read_text(encoding="utf-8-sig"),
                          inputs, tuple(f"outputs/{name}" for name in names)))
    return tasks

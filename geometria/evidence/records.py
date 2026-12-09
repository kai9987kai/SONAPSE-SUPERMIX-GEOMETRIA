"""Append-only evidence registry. Every run produces one JSON record appended to evidence/runs/<campaign>.jsonl.

Records are never rewritten: `append` refuses to add a record whose experiment_id already exists, and there is no
update or delete API. Failed runs are recorded with status="failed" and the exception text.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import traceback
import uuid

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RUNS = os.path.join(ROOT, "evidence", "runs")

STATUSES = {"completed", "failed", "inconclusive", "screening"}


def canonical_hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_state(root=ROOT) -> dict:
    try:
        c = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        d = subprocess.run(["git", "-C", root, "status", "--porcelain"], capture_output=True, text=True, timeout=10)
        return {"commit": c.stdout.strip() or None, "dirty": bool(d.stdout.strip())}
    except Exception:  # noqa: BLE001
        return {"commit": None, "dirty": None}


def hardware() -> dict:
    info = {"platform": platform.platform(), "machine": platform.machine(), "processor": platform.processor(),
            "cpu_count": os.cpu_count(), "python": sys.version.split()[0]}
    try:
        import psutil  # optional
        info["ram_bytes"] = psutil.virtual_memory().total
    except Exception:  # noqa: BLE001
        if hasattr(os, "sysconf"):
            with contextlib.suppress(Exception):
                info["ram_bytes"] = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    return info


def runtime_versions() -> dict:
    v = {}
    for m in ("numpy", "torch", "scipy"):
        try:
            v[m] = __import__(m).__version__
        except Exception:  # noqa: BLE001
            v[m] = None
    return v


def peak_rss_bytes():
    try:
        import resource
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(r * (1 if sys.platform == "darwin" else 1024))
    except Exception:  # noqa: BLE001
        return None


def _existing_ids(path):
    if not os.path.exists(path):
        return set()
    with open(path, encoding="utf-8") as f:
        return {json.loads(line)["experiment_id"] for line in f if line.strip()}


def append(record: dict, campaign: str, runs_dir: str = RUNS) -> str:
    os.makedirs(runs_dir, exist_ok=True)
    path = os.path.join(runs_dir, f"{campaign}.jsonl")
    if record.get("status") not in STATUSES:
        raise ValueError(f"status must be one of {STATUSES}")
    if record["experiment_id"] in _existing_ids(path):
        raise ValueError(f"experiment_id {record['experiment_id']} already recorded; records are append-only")
    line = json.dumps(record, sort_keys=True, default=str)
    with open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")
        f.flush()
        os.fsync(f.fileno())
    return path


class Run:
    """Context manager producing one evidence record.

        with Run("campaign-c", "pico1-binary-sweep", config=cfg, seed=0, split="dev") as run:
            ...; run.results["success"] = 0.8; run.artifacts.append(path)
    An exception inside the block is recorded as status="failed" and re-raised.
    """

    def __init__(self, campaign, name, config, seed=None, split=None, dataset_revision=None, status="completed",
                 limitations=None, runs_dir=RUNS):
        self.campaign, self.runs_dir = campaign, runs_dir
        self.record = {
            "experiment_id": f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{uuid.uuid4().hex[:8]}",
            "name": name, "campaign": campaign, "git": git_state(), "config": config,
            "config_hash": canonical_hash(config), "seed": seed, "dataset_split": split,
            "dataset_revision": dataset_revision, "hardware": hardware(), "runtime_versions": runtime_versions(),
            "status": status, "limitations": limitations or [],
        }
        self.results, self.artifacts, self.baselines = {}, [], {}

    def __enter__(self):
        self._t0 = time.time()
        return self

    def __exit__(self, et, ev, tb):
        r = self.record
        r["duration_s"] = round(time.time() - self._t0, 3)
        r["peak_rss_bytes"] = peak_rss_bytes()
        r["results"], r["baseline_comparison"] = self.results, self.baselines
        r["artifacts"] = [{"path": os.path.relpath(p, ROOT).replace("\\", "/"), "sha256": sha256_file(p),
                           "bytes": os.path.getsize(p)} for p in self.artifacts if os.path.exists(p)]
        if et is not None:
            r["status"] = "failed"
            r["failure"] = "".join(traceback.format_exception_only(et, ev)).strip()
        append(r, self.campaign, self.runs_dir)
        return False


def read(campaign: str, runs_dir: str = RUNS) -> list:
    path = os.path.join(runs_dir, f"{campaign}.jsonl")
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

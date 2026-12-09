"""Machine-readable source and model registry.

`scan(paths)` inspects local git clones (it never clones or downloads anything itself) and records, per repository:
remote URL, exact commit, licence line, and every model-like artifact with bytes and SHA-256. Files larger than
`max_hash_bytes` are listed with size only, so huge checkpoints are never read in full by accident.
Fields such as verified capabilities or baseline results are only filled from evidence produced by GEOMETRIA runs;
anything else is marked "not verified".
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess

MODEL_EXT = {".pico", ".pico2", ".gmtr", ".pt", ".pth", ".ckpt", ".safetensors", ".npz", ".onnx", ".gguf", ".bin"}
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv"}


def _git(path, *args):
    try:
        r = subprocess.run(["git", "-C", path, *args], capture_output=True, text=True, timeout=20)
        return r.stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def _licence(path):
    for name in ("LICENSE", "LICENSE.md", "LICENCE", "COPYING"):
        p = os.path.join(path, name)
        if os.path.exists(p):
            with open(p, encoding="utf-8", errors="replace") as f:
                for line in f:
                    if line.strip():
                        return line.strip()
    return None


def scan_repo(path, max_hash_bytes=64 << 20):
    arts = []
    for root, dirs, files in os.walk(path):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for fn in files:
            ext = os.path.splitext(fn)[1].lower()
            if ext not in MODEL_EXT:
                continue
            p = os.path.join(root, fn)
            size = os.path.getsize(p)
            sha = None
            if size <= max_hash_bytes:
                with open(p, "rb") as f:
                    sha = hashlib.sha256(f.read()).hexdigest()
            arts.append({"path": os.path.relpath(p, path).replace("\\", "/"), "bytes": size, "sha256": sha,
                         "format": ext.lstrip("."), "verified_capabilities": "not verified",
                         "baseline_results": "not measured by GEOMETRIA"})
    arts.sort(key=lambda a: a["path"])
    return {"name": os.path.basename(os.path.abspath(path)), "remote": _git(path, "config", "--get", "remote.origin.url"),
            "commit": _git(path, "rev-parse", "HEAD"), "licence_first_line": _licence(path),
            "artifact_count": len(arts), "artifact_bytes": sum(a["bytes"] for a in arts), "artifacts": arts}


def scan(paths, max_hash_bytes=64 << 20):
    repos = []
    for base in paths:
        if os.path.isdir(os.path.join(base, ".git")):
            repos.append(scan_repo(base, max_hash_bytes))
            continue
        for d in sorted(os.listdir(base)):
            p = os.path.join(base, d)
            if os.path.isdir(os.path.join(p, ".git")):
                repos.append(scan_repo(p, max_hash_bytes))
    return {"schema": "geometria-registry-v1", "repositories": repos}


def write(reg, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(reg, f, indent=1, sort_keys=False)
    return path


if __name__ == "__main__":
    import sys
    print(json.dumps(scan(sys.argv[1:]), indent=1))

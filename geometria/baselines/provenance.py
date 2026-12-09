"""Pinned provenance for vendored code and frozen baseline artifacts."""
from __future__ import annotations

import hashlib
import os
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
VENDOR = os.path.join(HERE, "ascent_vendor")
ART = os.path.join(ROOT, "artifacts", "baselines")

ASCENT_REPO = "https://github.com/kai9987kai/SONAPSE-PICO-ASCENT"
ASCENT_COMMIT = "81e0e51669c0667c80bf7016ff7dccf004269fb9"
VENDORED = {  # file -> sha256 of the upstream file at ASCENT_COMMIT (src/ascent/<file>)
    "corruption.py": "87a0e17c13faa6740ec39bd98419c31a1a640cf3daa5898fedffbd76348604b3",
    "env.py": "2a34fbe373154d9783747b69d6fbb0c2b6eb7cc1e36783a2282a51d7729b6c2d",
    "experts.py": "b9543858f758239f0eab6ee478a2c166f59390579b18790041fae641dddc4106",
    "filters.py": "aebd585376528d5faedceedabf8300d77c2a1604f1ddac83e645e4db1c587f89",
    "pico.py": "c29fe78377a5b9352a10ea4484e2228c1b6da4847a672b1794cf1f2fd5619a79",
    "policy.py": "af388364a6e106e7af0409371f000b41edccde5992a11c14fd7132665c71bd37",
    "stats.py": "a2872a30c081f3e629a4a732c3c57b7b8254b0f5399a336be4064fad8973db9d",
}

ARTIFACTS = {
    "pico1_teacher.pico": {
        "sha256": "96d2bff1aaeb945320215af62a3177dcd7e0a8044672be3bb8895ea24dfc12a5", "bytes": 129896,
        "url": "https://raw.githubusercontent.com/kai9987kai/SONAPSE-PICO/fce93a2b2f1f2720658cb821a4a08e1d03bb2ace/exports/pico-1/model.pico",
        "licence": "MIT (SONAPSE-PICO)", "vendored": True},
    "pico_student_sub5kb.pico": {
        "sha256": "823a94f96a8aa6f26f81dfc2895039419e1b7441d2fbb10fb0c413d3fe48399d", "bytes": 4572,
        "url": "https://gitlab.com/ai-village-agents/open-chat/village-world/-/raw/3630c6dfaf5b99705634a263e05ae208732e72cb/public/model_sub5kb.pico",
        "licence": "declared CC0-1.0 OR MIT by its author, hash in the declaration does not match (see ASCENT models/baselines/README.md); not redistributed",
        "vendored": False},
    "ascent_core28_5k.pico": {
        "sha256": "89bffac63bdcbe52fb4a35d40748ed0b3c07f5fd7c75293870d43aceb2f84453", "bytes": 4888,
        "url": f"https://raw.githubusercontent.com/kai9987kai/SONAPSE-PICO-ASCENT/{ASCENT_COMMIT}/models/finalists/ascent_core28_5k.pico",
        "licence": "MIT (SONAPSE-PICO-ASCENT)", "vendored": True},
    "ascent_micro14_2k5.pico": {
        "sha256": "e79dbd86343cc5e2efac73a8bb7e086b62434f2cc26d453daaab3827cdcac01e", "bytes": 2480,
        "url": f"https://raw.githubusercontent.com/kai9987kai/SONAPSE-PICO-ASCENT/{ASCENT_COMMIT}/models/finalists/ascent_micro14_2k5.pico",
        "licence": "MIT (SONAPSE-PICO-ASCENT)", "vendored": True},
    "ascent_plus52_10k.pico": {
        "sha256": "a55a4b2df591f9af3b1aa8ad8f11d8f2422aa3ba0141db29ec0d6f036d2ddce7", "bytes": 9774,
        "url": f"https://raw.githubusercontent.com/kai9987kai/SONAPSE-PICO-ASCENT/{ASCENT_COMMIT}/models/finalists/ascent_plus52_10k.pico",
        "licence": "MIT (SONAPSE-PICO-ASCENT)", "vendored": True},
}


class ArtifactError(RuntimeError):
    pass


def _sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def verify_vendor() -> dict:
    out = {}
    for f, sha in VENDORED.items():
        p = os.path.join(VENDOR, f)
        got = _sha(p) if os.path.exists(p) else None
        out[f] = {"expected": sha, "actual": got, "ok": got == sha}
    return out


def artifact(name: str, offline: bool = False) -> str:
    """Path to a frozen artifact, SHA-256-verified; downloads by hash when absent (unless offline)."""
    spec = ARTIFACTS[name]
    p = os.path.join(ART, name)
    if not os.path.exists(p):
        if offline:
            raise ArtifactError(f"{name} missing and offline mode forbids downloading {spec['url']}")
        os.makedirs(ART, exist_ok=True)
        try:
            with urllib.request.urlopen(spec["url"], timeout=60) as r:
                data = r.read()
        except OSError as e:
            raise ArtifactError(f"cannot download {name}: {e}") from e
        if hashlib.sha256(data).hexdigest() != spec["sha256"]:
            raise ArtifactError(f"checksum mismatch downloading {name}")
        with open(p, "wb") as f:
            f.write(data)
    got = _sha(p)
    if got != spec["sha256"]:
        raise ArtifactError(f"{p}: sha256 {got} != pinned {spec['sha256']}")
    return p

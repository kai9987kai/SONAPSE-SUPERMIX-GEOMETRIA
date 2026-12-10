import json

from geometria import twin


def _fake(steps=0, seeds=2):
    jobs = [(arm, s) for s in range(seeds) for arm in ("a", "b")]
    return (lambda j: {"arm": j[0], "seed": j[1], "value": j[1] * 10}), jobs, {"experiment": "fake", "seeds": seeds}


def test_shard_run_skip_and_merge(tmp_path, monkeypatch):
    monkeypatch.setitem(twin.CAMPAIGNS, "fake", _fake)
    p = twin.plan("fake", 2)
    assert sorted(sum(p["shards"].values(), [])) == sorted(["a-0", "b-0", "a-1", "b-1"])
    d = str(tmp_path)
    assert all(s == "ran" for _, s in twin.run("fake", 0, 2, d))
    assert all(s.startswith("skipped") for _, s in twin.run("fake", 0, 2, d))
    files = sorted(str(f) for f in tmp_path.glob("*.json"))
    rep = twin.merge("fake", files)
    assert not rep["complete"] and len(rep["missing"]) == 2
    twin.run("fake", 1, 2, d)
    files = sorted(str(f) for f in tmp_path.glob("*.json"))
    assert twin.merge("fake", files)["complete"]
    assert not twin.merge("fake", files + files[:1])["complete"]  # duplicate rejected
    r = json.load(open(files[0])); r["result"]["value"] = 999
    json.dump(r, open(files[0], "w"))
    rep = twin.merge("fake", files)
    assert not rep["complete"] and "hash mismatch" in rep["errors"][0]

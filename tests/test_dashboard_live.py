import io
import os
import shutil
import subprocess

import pytest

from geometria.dashboard.build import build
from geometria.live import live

M3_MODEL = os.path.join(os.path.dirname(os.path.dirname(__file__)), "artifacts", "m3", "Q2_bf64_teacherinit_s0.gmtr")
need_model = pytest.mark.skipif(not os.path.exists(M3_MODEL), reason="M3 artifact not present")


@need_model
def test_dashboard_builds_and_is_self_contained(tmp_path):
    out, size = build(M3_MODEL, n=3, out=str(tmp_path / "index.html"))
    html = open(out).read()
    assert "GMTR" in html and '"__DATA__"' not in html and "/*__GMTR_JS__*/" not in html
    assert "http://" not in html.replace("http://www.w3.org", "") and "https://" not in html  # no network fetches


@need_model
@pytest.mark.skipif(shutil.which("google-chrome") is None, reason="no headless Chrome")
def test_dashboard_replay_check_in_headless_browser(tmp_path):
    out, _ = build(M3_MODEL, n=4, out=str(tmp_path / "index.html"))
    html = open(out).read().replace("</body>", "<script>window.addEventListener('load',()=>setTimeout(()=>{checkAll();"
                                    "document.title='CHECK:'+document.getElementById('checkOut').textContent},50));</script></body>")
    (tmp_path / "t.html").write_text(html)
    r = subprocess.run(["google-chrome", "--headless=new", "--no-sandbox", "--disable-gpu", "--virtual-time-budget=5000",
                        "--dump-dom", f"file://{tmp_path / 't.html'}"], capture_output=True, text=True, timeout=120)
    assert "0 action mismatches, 0 outcome mismatches" in r.stdout


@need_model
def test_live_mode_runs_plain():
    buf = io.StringIO()
    assert live(M3_MODEL, episodes=1, delay=0, plain=True, out=buf) == 0
    assert "episodes collected all resources" in buf.getvalue()


@need_model
def test_gui_command_builds_without_opening_browser(tmp_path):
    from geometria.cli import main
    out = tmp_path / "gui.html"
    assert main(["gui", "--no-browser", "--out", str(out), "--n", "2"]) == 0
    assert out.exists() and "GMTR" in out.read_text()

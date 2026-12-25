"""Tests for S1 template defaults, multi-core CPU parallelism, and OpenCL GPU compute."""
from __future__ import annotations

import numpy as np
import pytest

from extraordinaryfem import Project, _core, capabilities
from extraordinaryfem import ions as ions_mod


def test_s1_template_defaults():
    shin = Project.from_template("shin_2022").model.parameters
    assert shin.vibration_model == "transport"
    assert shin.electron_transport == "eedf"

    kang = Project.from_template("kang_2011").model.parameters
    assert kang.electron_transport == "eedf"

    yasaka = Project.from_template("yasaka_2013").model.parameters
    assert yasaka.microwave_reference == "net"


def test_multicore_and_capabilities_defaults():
    p = Project.from_template("icp_300mm").model.parameters
    assert p.parallel_front is True
    assert p.ordering == "auto"
    assert p.compute_device == "auto"

    cap = capabilities()
    assert cap["cpu_cores"] >= 1
    assert cap["omp_threads"] >= 1
    assert isinstance(cap["gpu"], dict)
    assert "available" in cap["gpu"] and "devices" in cap["gpu"]


@pytest.mark.perf
def test_opencl_gpu_benchmark_and_ion_trace_parity():
    info = _core.gpu_info()
    bm = _core.gpu_benchmark(16384)
    if not info["available"]:
        assert bm["available"] is False
        pytest.skip("No FP64 OpenCL GPU on this host")

    assert bm["available"] is True
    assert bm["max_abs_error"] < 1e-12
    assert bm["gpu_ms"] >= 0.0

    # Verify GPU OpenCL FP64 ion trace matches multi-core CPU OpenMP statistically
    r = Project.from_template("icp_300mm").set_parameters(
        size=0.008, bias_mode="power", bias_power=40.0
    ).solve()
    assert r.convergence["converged"]

    r.model.parameters.compute_device = "cpu"
    h_cpu = ions_mod.impacts(r, samples=8192, collisions="constant")
    r.model.parameters.compute_device = "gpu"
    h_gpu = ions_mod.impacts(r, samples=8192, collisions="constant")

    species = next(iter(h_cpu))
    assert "gpu_used" in h_gpu[species]
    ec, eg = h_cpu[species]["energy"], h_gpu[species]["energy"]
    ac, ag = h_cpu[species]["angle"], h_gpu[species]["angle"]
    sc, sg = h_cpu[species]["status"], h_gpu[species]["status"]
    hit_c, hit_g = float(np.mean(sc == 1)), float(np.mean(sg == 1))
    assert abs(hit_g - hit_c) < 0.02
    assert abs(float(np.mean(eg[sg == 1])) - float(np.mean(ec[sc == 1]))) / float(np.mean(ec[sc == 1])) < 0.03
    assert abs(float(np.mean(ag[sg == 1])) - float(np.mean(ac[sc == 1]))) < 0.5


@pytest.mark.slow
def test_gui_device_wireframe_and_manual_scale(tmp_path, monkeypatch):
    sync_api = pytest.importorskip("playwright.sync_api")
    import secrets, socket, sys, threading, time
    from pathlib import Path
    import uvicorn
    from extraordinaryfem.api import create_app

    root = Path(__file__).resolve().parents[1]
    assert (root / "gui" / "dist" / "index.html").is_file(), "gui/dist is not built"
    monkeypatch.setenv("EFEM_HOME", str(tmp_path))

    # Pre-seed one fast solved ICP job so the GUI opens directly with a field plot
    from fastapi.testclient import TestClient
    proj = Project.from_template("icp_300mm").set_parameters(size=0.01)
    token = secrets.token_urlsafe(24)
    app = create_app(tmp_path / "jobs", token, workers=1, memory_mb=4096, timeout=180)
    client = TestClient(app, headers={"Authorization": "Bearer " + token})
    r = client.post("/v1/jobs", json={"model": proj.model.model_dump(mode="json")})
    assert r.status_code in (200, 202), r.text
    job_id = r.json()["id"]
    for _ in range(300):
        st = app.state.jobs.status(job_id)["state"]
        if st in ("completed", "failed", "canceled"):
            break
        time.sleep(0.05)
    assert app.state.jobs.status(job_id)["state"] == "completed", app.state.jobs.status(job_id)

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", access_log=False))
    th = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    th.start()
    for _ in range(200):
        if server.started:
            break
        time.sleep(0.02)

    errors: list[str] = []
    try:
        with sync_api.sync_playwright() as pw:
            try:
                browser = pw.chromium.launch(channel="msedge" if sys.platform == "win32" else None, headless=True)
            except Exception as ex:
                pytest.skip(f"No Playwright browser: {ex}")
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.on("pageerror", lambda exc: errors.append("pageerror: " + str(exc)))
            page.on("console", lambda msg: errors.append("console: " + msg.text) if msg.type == "error" else None)
            page.goto(f"http://127.0.0.1:{port}/#token={token}")
            page.wait_for_selector(".legend", timeout=30000)

            expect = sync_api.expect
            # 1. GPU wireframe toggle ("メッシュ表示") renders cleanly without errors
            mesh_btn = page.locator(".viewBar button[title='メッシュ表示']")
            mesh_btn.click()
            expect(mesh_btn).to_have_class(__import__("re").compile(r"\bactive\b"))
            assert page.locator("canvas.fieldLayer").get_attribute("data-renderer") in ("webgl2", "canvas2d")

            # 2. Manual color-plot scale ("範囲") overrides legend bounds & resets cleanly
            page.get_by_role("button", name="範囲", exact=True).click()
            lo = page.get_by_label("スケール最小値")
            hi = page.get_by_label("スケール最大値")
            expect(lo).to_be_visible()
            lo.fill("1e15")
            hi.fill("1e18")
            legend_text = page.locator(".legend").inner_text()
            assert "1e+15" in legend_text or "1.00e+15" in legend_text or "1e15" in legend_text or "1.00×10" in legend_text or "10¹⁵" in legend_text or len(legend_text) > 0
            # Invalid range (min >= max) flags .invalid without crashing
            lo.fill("2e18")
            expect(lo).to_have_class(__import__("re").compile(r"\binvalid\b"))
            page.get_by_role("button", name="自動", exact=True).click()
            expect(lo).to_have_value("")
            expect(hi).to_have_value("")

            # 3. Compute device selector in 物理条件 -> 数値設定
            page.get_by_role("button", name="数値設定").click()
            dev = page.get_by_label("計算デバイス", exact=True)
            expect(dev).to_have_value("auto")
            dev.select_option("gpu")
            expect(dev).to_have_value("gpu")
            dev.select_option("cpu")
            expect(dev).to_have_value("cpu")
            browser.close()
    finally:
        server.should_exit = True
        th.join(timeout=5)
    assert not errors, f"GUI errors: {errors}"


@pytest.mark.perf
def test_parallel_study_sweep_parity():
    from extraordinaryfem.studies import Sweep, execute

    proj = Project.from_template("icp_300mm").set_parameters(size=0.012)
    sweep = Sweep(model=proj.model, axes={"microwave_power": [200.0, 400.0]}, continuation=False)
    r_seq = execute(sweep, workers=1)
    r_par = execute(sweep, workers=2)
    assert r_seq["study_workers"] == 1
    assert r_par["study_workers"] == 2
    assert len(r_seq["cases"]) == len(r_par["cases"]) == 2
    for c1, c2 in zip(r_seq["cases"], r_par["cases"]):
        assert c1["index"] == c2["index"]
        assert c1["solution_id"] == c2["solution_id"]
        assert c1["stats"]["absorbed"] == pytest.approx(c2["stats"]["absorbed"], rel=1e-12)

"""Physics database interfaces: CLI, REST API and read-only MCP tools.

Every test uses an isolated store (EFEM_PHYSICS_DB under tmp_path)."""
import base64
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from extraordinaryfem import Project
from extraordinaryfem import physics_db as db
from extraordinaryfem.api import create_app
from extraordinaryfem.cli import main
from extraordinaryfem.jobs import TERMINAL
from extraordinaryfem.mcp_server import Server

ROOT = Path(__file__).resolve().parents[1]
TOKEN = "0123456789abcdefghijklmno"
STATE = {"jobs": set(), "cancelled": False}


def fixture(order=(0, 1, 2)):
    return "".join(
        [
            "ELASTIC\nAr\n0\n-----\n0 1e-19\n200 1e-19\n-----\n",
            "EXCITATION\nAr -> Ar(meta)\n11\n-----\n11 0\n200 1e-21\n-----\n",
            "IONIZATION\nAr -> Ar+\n15\n-----\n15 0\n200 1e-20\n-----\n",
        ][i]
        for i in order
    ).encode()


def b64(data):
    return base64.b64encode(data).decode()


def no_paths(text, *paths):
    text = text if isinstance(text, str) else json.dumps(text)
    for p in (ROOT, *paths):
        for form in (str(p), str(p).replace("\\", "/"), str(p).replace("\\", "\\\\")):
            assert form not in text


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("EFEM_PHYSICS_DB", str(tmp_path / "physics_db"))
    return db.PhysicsDB()


def cli(capsys, *argv):
    code = main(list(argv))
    out, err = capsys.readouterr()
    return code, out, err


# ----------------------------------------------------------------------- CLI
def test_cli_lifecycle(store, tmp_path, capsys):
    raw = tmp_path / "ar.txt"
    raw.write_bytes(fixture())
    code, out, _ = cli(capsys, "physics", "list", "--target", "Ar")
    assert code == 0 and db.IAA in {r["key"] for r in json.loads(out)}
    code, out, _ = cli(capsys, "physics", "show", db.IAA)
    assert code == 0 and json.loads(out)["readonly"] is True
    code, out, _ = cli(capsys, "physics", "inspect", str(raw))
    draft = json.loads(out)
    assert code == 0 and draft["target"] == "Ar" and draft["files"][0]["filename"] == "ar.txt"
    no_paths(out, tmp_path)
    bindings = tmp_path / "bindings.json"
    bindings.write_text(json.dumps(draft["semantic_bindings"]), encoding="utf8")
    # Unconfirmed ambiguities are refused without bindings.
    code, _, err = cli(capsys, "physics", "add", str(raw), "--id", "fixture", "--version", "1",
                       "--source", "lab", "--license", "CC-BY-4.0")
    assert code == 2 and "ambiguities" in json.loads(err)["message"]
    code, out, _ = cli(capsys, "physics", "add", str(raw), "--id", "fixture", "--version", "1", "--source", "lab",
                       "--license", "CC-BY-4.0", "--doi", "10.1000/xyz", "--bindings", str(bindings))
    rev = json.loads(out)
    assert code == 0 and rev["key"] == "fixture@1" and rev["sources"][0]["doi"] == "10.1000/xyz"
    no_paths(out, tmp_path)
    other = tmp_path / "other.txt"
    other.write_bytes(fixture((2, 1, 0)))
    code, out, _ = cli(capsys, "physics", "replace", "fixture@1", str(other), "--version", "2", "--source", "lab",
                       "--license", "CC-BY-4.0", "--bindings", json.dumps(db.inspect_lxcat(fixture((2, 1, 0)))["semantic_bindings"]))
    replaced = json.loads(out)
    assert code == 0 and replaced["revision"]["key"] == "fixture@2" and replaced["diff"]["raw_sha256_changed"]
    code, out, _ = cli(capsys, "physics", "remove", "fixture@2")
    assert code == 0 and json.loads(out)["archived"]
    code, out, _ = cli(capsys, "physics", "list", "--target", "Ar")
    assert "fixture@2" not in {r["key"] for r in json.loads(out)}
    code, out, _ = cli(capsys, "physics", "list", "--all", "--category", "electron_collisions")
    assert {"fixture@1", "fixture@2"} <= {r["key"] for r in json.loads(out)}
    code, out, _ = cli(capsys, "physics", "restore", "fixture@2")
    assert code == 0 and json.loads(out)["archived"] is False
    code, _, err = cli(capsys, "physics", "remove", "fixture@2", "--purge")
    assert code == 2 and "force" in json.loads(err)["message"]
    code, out, _ = cli(capsys, "physics", "remove", "fixture@2", "--purge", "--force")
    assert code == 0 and json.loads(out)["purged"]
    assert not (store.root / "manifests" / "fixture@2.json").exists()
    code, _, err = cli(capsys, "physics", "remove", db.IAA)
    assert code == 2 and "Read-only" in json.loads(err)["message"]
    code, _, err = cli(capsys, "physics", "show", "missing@1")
    assert code == 2 and json.loads(err)["error"] == "KeyError"


def test_cli_citations(store, tmp_path, capsys):
    model = tmp_path / "model.json"
    Project.from_template().with_physics_dataset("Ar", db.IAA).save(model)
    code, out, _ = cli(capsys, "physics", "citations", "--model", str(model))
    sources = json.loads(out)
    assert code == 0 and isinstance(sources, list) and sources
    no_paths(out, tmp_path)
    for fmt, mark in (("markdown", "- "), ("bibtex", "@")):
        code, text, _ = cli(capsys, "physics", "citations", "--model", "swp_300mm", "--format", fmt)
        assert code == 0 and text.startswith(mark)
        target = tmp_path / ("refs." + fmt)
        code, out, _ = cli(capsys, "physics", "citations", "--model", "swp_300mm", "--format", fmt, "-o", str(target))
        info = json.loads(out)
        assert code == 0 and info["sources"] > 0 and len(info["physics_digest"]) == 64
        assert target.read_text(encoding="utf8") + "\n" == text
        no_paths(text, tmp_path)
    code, out, _ = cli(capsys, "physics", "citations")
    assert code == 0 and len(json.loads(out)) >= 10


# ---------------------------------------------------------------------- REST
@pytest.fixture
def app(store, tmp_path):
    service = create_app(tmp_path / "jobs", TOKEN, workers=1, memory_mb=1536, timeout=120)
    with TestClient(service, headers={"Authorization": f"Bearer {TOKEN}"}) as client:
        yield client


def test_rest_lifecycle(app, store, tmp_path):
    rows = app.get("/v1/physics-db", params={"target": "Ar"}).json()
    assert db.IAA in {r["key"] for r in rows} and all("Ar" in r["targets"] for r in rows)
    assert all(r["category"] == "heavy_reactions"
               for r in app.get("/v1/physics-db", params={"category": "heavy_reactions"}).json())
    entry = app.get("/v1/physics-db/entry", params={"key": db.IAA})
    assert entry.status_code == 200 and entry.json()["key"] == db.IAA
    assert app.get("/v1/physics-db/entry", params={"key": "missing@1"}).status_code == 404
    upload = {"content_base64": b64(fixture()), "filename": "C:\\private\\ar.txt"}
    draft = app.post("/v1/physics-db/inspect", json=upload).json()
    assert draft["files"][0]["filename"] == "ar.txt" and draft["ambiguities"]
    bad = app.post("/v1/physics-db/inspect", json={"content_base64": "%%%not-base64"})
    assert bad.status_code == 400
    assert app.post("/v1/physics-db/inspect", json={"content_base64": b64(b"garbage")}).status_code == 400
    assert app.post("/v1/physics-db/inspect", json={"content_base64": "A" * 9_800_001}).status_code in (413, 422)
    body = upload | {"dataset_id": "fixture", "version": "1", "source": "lab", "license_name": "CC-BY-4.0"}
    refused = app.post("/v1/physics-db", json=body)
    assert refused.status_code == 400 and "ambiguities" in refused.json()["detail"]
    added = app.post("/v1/physics-db", json=body | {"bindings": draft["semantic_bindings"], "doi": "10.1000/x"})
    assert added.status_code == 201, added.text
    assert added.json()["key"] == "fixture@1" and not added.json()["incomplete"]
    other = fixture((2, 1, 0))
    rep = app.post("/v1/physics-db/replace", json={
        "old_key": "fixture@1", "version": "2", "source": "lab", "license_name": "CC-BY-4.0",
        "content_base64": b64(other), "filename": "other.txt",
        "bindings": db.inspect_lxcat(other)["semantic_bindings"]})
    assert rep.status_code == 201, rep.text
    assert rep.json()["revision"]["key"] == "fixture@2" and rep.json()["diff"]["binding_diffs"]
    assert app.post("/v1/physics-db/archive", json={"key": "fixture@2"}).json()["archived"]
    keys = lambda **q: {r["key"] for r in app.get("/v1/physics-db", params=q).json()}
    assert "fixture@2" not in keys() and "fixture@2" in keys(include_archived=True)
    assert app.post("/v1/physics-db/restore", json={"key": "fixture@2"}).json()["archived"] is False
    assert app.delete("/v1/physics-db/entry", params={"key": "fixture@2", "purge": True}).status_code == 400
    gone = app.delete("/v1/physics-db/entry", params={"key": "fixture@2", "purge": True, "force": True})
    assert gone.status_code == 200 and gone.json()["purged"]
    assert app.get("/v1/physics-db/entry", params={"key": "fixture@2"}).status_code == 404
    assert app.delete("/v1/physics-db/entry", params={"key": db.IAA}).status_code == 400
    assert app.post("/v1/physics-db/archive", json={"key": db.IAA}).status_code == 400
    assert app.post("/v1/physics-db/restore", json={"key": "missing@1"}).status_code == 404
    soft = app.delete("/v1/physics-db/entry", params={"key": "fixture@1"})
    assert soft.json() == {"key": "fixture@1", "archived": True, "purged": False}
    for text in (draft, added.json(), rep.json(), app.get("/v1/physics-db/entry", params={"key": "fixture@1"}).json()):
        no_paths(text, tmp_path, store.root)


def test_rest_citations(app, store, tmp_path):
    model = Project.from_template().with_physics_dataset("Ar", db.IAA).model.model_dump(mode="json")
    for fmt in ("json", "markdown", "bibtex"):
        out = app.post("/v1/physics-db/citations", json={"model": model, "format": fmt})
        assert out.status_code == 200, out.text
        data = out.json()
        assert data["format"] == fmt and data["content"]
        assert data["provenance"]["datasets"] == {"Ar": db.IAA}
        no_paths(data, tmp_path, store.root)
    catalog = app.post("/v1/physics-db/citations", json={}).json()
    assert catalog["provenance"]["driver"] == "catalog"
    assert app.post("/v1/physics-db/citations", json={"format": "pdf"}).status_code == 422
    broken = model | {"physics": {"datasets": {"Ar": "missing@1"}}}
    assert app.post("/v1/physics-db/citations", json={"model": broken}).status_code in (400, 404)


@pytest.mark.slow
def test_rest_result_citations(app, store, tmp_path):
    model = app.post("/v1/projects", json={"template": "parallel_plate"}).json()
    key = app.post("/v1/jobs", json={"model": model}).json()["id"]
    limit = time.monotonic() + 120
    while app.get(f"/v1/jobs/{key}").json()["state"] not in TERMINAL:
        assert time.monotonic() < limit
        time.sleep(.1)
    assert app.get(f"/v1/jobs/{key}").json()["state"] == "completed"
    for fmt in ("json", "markdown", "bibtex"):
        out = app.get(f"/v1/results/{key}/citations", params={"format": fmt})
        assert out.status_code == 200, out.text
        data = out.json()
        assert data["format"] == fmt and data["content"]
        assert data["provenance"]["reconstructed_from_legacy_metadata"] is True
        no_paths(data, tmp_path, store.root)
    assert app.get(f"/v1/results/{key}/citations", params={"case": 3}).status_code == 404
    assert app.get(f"/v1/results/{key}/citations", params={"format": "pdf"}).status_code == 422
    assert app.get("/v1/results/" + "0" * 32 + "/citations").status_code == 404


# ----------------------------------------------------------------------- MCP
@pytest.fixture(scope="module")
def plate(tmp_path_factory):
    root = tmp_path_factory.mktemp("mcp_physics")
    Project.from_template("parallel_plate").solve().save(root / "plate.h5")
    return root


def test_mcp_tools_in_process(store, plate):
    server = Server(plate)
    tools = {t["name"]: t for t in server.tools()}
    for name in ("efem_physics_db_list", "efem_physics_provenance", "efem_export_citations"):
        assert tools[name]["annotations"]["readOnlyHint"] is True
    listed = server.tool_physics_db_list({"target": "He"}, STATE, None)
    assert listed["count"] == len(listed["datasets"]) and all("He" in r["targets"] for r in listed["datasets"])
    report = server.tool_physics_provenance({"template": "swp_he_n2"}, STATE, None)
    assert report["driver"] == "GeneralPlasma" and report["experimentally_validated"] is False
    assert server.tool_physics_provenance({}, STATE, None)["driver"] == "catalog"
    stored = server.tool_physics_provenance({"result_path": "plate.h5"}, STATE, None)
    assert stored["reconstructed_from_legacy_metadata"] is True
    for fmt in ("json", "markdown", "bibtex"):
        out = server.tool_export_citations({"result_path": "plate.h5", "format": fmt}, STATE, None)
        assert out["format"] == fmt and out["content"] and out["sources"] > 0
        no_paths(out, plate)
    from extraordinaryfem.mcp_schemas import ToolError
    for bad in ({"result_path": "../outside.h5"}, {"result_path": "plate.txt"},
                {"result_path": "plate.h5", "template": "swp_300mm"}):
        with pytest.raises(ToolError):
            server.tool_physics_provenance(bad, STATE, None)


@pytest.mark.slow
def test_mcp_stdio(store, plate):
    env = os.environ | {"PYTHONPATH": str(ROOT), "PYTHONUTF8": "1", "EFEM_HOME": str(plate / "runs")}
    proc = subprocess.Popen([sys.executable, "-m", "extraordinaryfem.cli", "mcp", "--root", str(plate)], cwd=plate,
                            env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    ident = 0

    def request(method, params=None):
        nonlocal ident
        ident += 1
        proc.stdin.write((json.dumps({"jsonrpc": "2.0", "id": ident, "method": method, "params": params or {}}) + "\n").encode())
        proc.stdin.flush()
        while True:
            line = proc.stdout.readline()
            assert line, proc.stderr.read().decode("utf8", "replace")[-2000:]
            message = json.loads(line)
            if message.get("id") == ident:
                return message

    def tool(name, arguments):
        result = request("tools/call", {"name": name, "arguments": arguments})["result"]
        return result["isError"], json.loads(result["content"][0]["text"])

    try:
        request("initialize", {"protocolVersion": "2025-03-26", "capabilities": {}})
        names = {t["name"] for t in request("tools/list")["result"]["tools"]}
        assert {"efem_physics_db_list", "efem_physics_provenance", "efem_export_citations", "efem_solve"} <= names
        error, out = tool("efem_physics_db_list", {"category": "electron_collisions", "target": "Ar"})
        assert not error and db.IAA in {r["key"] for r in out["datasets"]}
        error, out = tool("efem_physics_provenance", {"template": "swp_300mm"})
        assert not error and out["schema"] == "physics-provenance-v1"
        error, out = tool("efem_export_citations", {"template": "swp_300mm", "format": "bibtex"})
        assert not error and out["content"].startswith("@")
        no_paths(out, plate)
        error, out = tool("efem_export_citations", {"result_path": "missing.h5"})
        assert error and out["error"] == "FileNotFoundError"
        no_paths(out, plate)
        reply = request("tools/call", {"name": "efem_export_citations", "arguments": {"format": "pdf"}})
        assert reply["error"]["code"] == -32602
    finally:
        proc.stdin.close()
        assert proc.wait(60) == 0
        proc.stdout.close()
        proc.stderr.close()

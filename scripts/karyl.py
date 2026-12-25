"""Pack the working tree on Anemone and run the unpacked snapshot on Karyl."""

import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
import traceback
import zipfile
from pathlib import Path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def source(name):
    path = Path(name)
    if (
        not path.parts
        or path.is_absolute()
        or ".." in path.parts
        or ":" in name
        or path.parts[0].lower() in {".git", ".runtime", ".tools", ".cache", "runs", "build"}
        or not path.resolve().is_relative_to(Path.cwd())
        or path.is_symlink()
    ):
        raise ValueError(name)
    return path


CORE = "extraordinaryfem/_core.pyd"


def pack(outfile, deploy=False):
    tracked = subprocess.check_output(["git", "ls-files", "-z", "--cached"]).decode().split("\0")
    # Include new source files, never arbitrary untracked files such as credentials.
    new = subprocess.check_output(
        [
            "git",
            "ls-files",
            "-z",
            "--others",
            "--exclude-standard",
            "--",
            "core",
            "extraordinaryfem",
            "tests",
            "scripts",
            "gui/src",
        ]
    )
    extra = [
        p
        for p in new.decode().split("\0")
        if Path(p).suffix in {".py", ".cpp", ".h", ".hpp", ".inl", ".ts", ".tsx", ".css", ".mjs"}
    ]
    with zipfile.ZipFile(outfile, "w", zipfile.ZIP_DEFLATED, compresslevel=2) as archive:
        if deploy:
            dry_run = subprocess.check_output([str(Path(".runtime/Scripts/ninja.exe")), "-C", "build", "-n"])
            if b"no work to do" not in dry_run:
                raise RuntimeError("Rebuild the local core before deploying")
            archive.write(source(CORE), CORE)
        for name in sorted(set(tracked + extra) - {""}):
            path = source(name)
            if path.is_file():
                archive.write(path, name)
            elif path.exists():
                raise ValueError(name)


def sync(archive):
    manifest = Path(".cache/efem-snapshot.json")
    old = json.loads(manifest.read_text()) if manifest.exists() else {}
    current = {}
    updates = []
    for name in sorted((set(archive.namelist()) | old.keys()) - {CORE}):
        path = source(name)
        existing = digest(path.read_bytes()) if path.exists() else None
        if name in archive.NameToInfo:
            current[name] = digest(archive.read(name))
        if existing == current.get(name):
            continue
        if existing is not None and existing != old.get(name):
            raise RuntimeError(f"Remote changes at {name}, refusing to overwrite")
        updates.append(name)
    for name in updates:
        path = source(name)
        if name in current:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(archive.read(name))
        else:
            path.unlink()
    manifest.write_text(json.dumps(current))
    if CORE in archive.namelist():
        target = source(CORE)
        temp = target.with_suffix(".pyd.tmp")
        temp.write_bytes(archive.read(CORE))
        temp.replace(target)
        print("Deployed Anemone core", digest(target.read_bytes()))
    print(f"{len(current)} files, {len(updates)} changed", flush=True)


def run(task, folder, args):
    root = Path.cwd()
    cache = root / ".cache"
    tools = root / ".tools"
    os.environ.update(
        PATH=os.pathsep.join(
            [
                str(tools / "node-v24.18.0-win-x64"),
                str(tools / "mingw64/bin"),
                str(root / ".runtime/Scripts"),
                os.environ["PATH"],
            ]
        ),
        PYTHONUTF8="1",
        PYTHONNOUSERSITE="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="2",
        TEMP=str(cache / "tmp"),
        TMP=str(cache / "tmp"),
        MPLCONFIGDIR=str(cache / "mpl"),
        UV_CACHE_DIR=str(cache / "uv"),
        UV_PYTHON_INSTALL_DIR=str(tools / "python"),
        npm_config_cache=str(cache / "npm"),
    )

    def call(*cmd):
        print(">", *cmd, flush=True)
        subprocess.run(cmd, check=True)

    py = sys.executable
    if task == "deploy":
        call(py, "-c", "from extraordinaryfem import _core; print(_core.__file__)")
    elif task == "check":
        call(
            py,
            "-c",
            "import psutil; from numpy._core._multiarray_umath import __cpu_features__ as f; "
            "print('CPU %',psutil.cpu_percent(1),'free GiB',psutil.virtual_memory().available//2**30,"
            "'AVX2',f['AVX2'],'FMA3',f['FMA3'])",
        )
    elif task == "install":
        call("uv", "pip", "install", "--python", py, "-r", "requirements.lock")
        call(str(tools / "node-v24.18.0-win-x64/npm.cmd"), "ci", "--prefix", "gui", "--no-audit", "--no-fund")
        call(str(tools / "node-v24.18.0-win-x64/npm.cmd"), "run", "build", "--prefix", "gui")
    elif task == "build":
        call(py, "scripts/build.py", "-j", "2", *args)
    elif task == "test":
        call(py, "-m", "pytest", "-q", *args)
    elif task == "solve":
        call(py, "-m", "extraordinaryfem", "solve", *(args or ["swp_300mm"]), "-o", str(folder / "result.h5"))
    elif task == "gui":
        call(py, "scripts/test_gui.py", *args)


def worker(folder, checksum, count):
    import msvcrt

    print(socket.gethostname(), sys.version, flush=True)
    with open(".cache/efem.lock", "a+b") as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        bundle = folder / "src.zip"
        with bundle.open("wb") as out:
            for i in range(count):
                out.write((folder / str(i)).read_bytes())
        if digest(bundle.read_bytes()) != checksum:
            raise ValueError("Snapshot checksum mismatch")
        with zipfile.ZipFile(bundle) as archive:
            sync(archive)
        for i in range(count):
            (folder / str(i)).unlink()
        bundle.unlink()
        task, *args = json.loads((folder / "task.json").read_text(encoding="utf-8"))
        run(task, folder, args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack")
    parser.add_argument("--deploy", action="store_true")
    parser.add_argument("--worker", nargs=3)
    opts = parser.parse_args()
    if opts.pack:
        pack(opts.pack, opts.deploy)
    elif opts.worker:
        job, sha, chunks = opts.worker
        folder = Path("runs") / job
        try:
            worker(folder, sha, int(chunks))
            code = 0
        except Exception as exc:  # noqa: BLE001 - always return a status to the waiting client
            traceback.print_exc()
            code = getattr(exc, "returncode", 1)
        sys.stdout.flush()
        sys.stderr.flush()
        (folder / "status.tmp").write_text(str(code))
        (folder / "status.tmp").replace(folder / "status.txt")
        sys.exit(code)

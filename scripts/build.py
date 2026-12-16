"""Project-local Windows toolchain. Never modifies machine-level settings."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT/".tools"
CACHE = ROOT/".cache"
SOURCES = [["winlibs.zip","https://github.com/brechtsanders/winlibs_mingw/releases/download/16.2.0posix-23.1.3-14.0.0-ucrt-r3/winlibs-x86_64-posix-seh-gcc-16.2.0-mingw-w64ucrt-14.0.0-r3.zip","3c69305081e4a647144339a936244fcf7d3d9e558319e1ad7be2cd2886d4b6a1","mingw64"],
    ["eigen.tar.gz","https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz","8586084F71F9BDE545EE7FA6D00288B264A2B7AC3607B974E54D13E7162C1C72","eigen-3.4.0"],
    ["amgcl.tar.gz","https://codeload.github.com/ddemidov/amgcl/tar.gz/refs/tags/1.4.4","02FD5418E14D669422F65FC739CE72BF9516CED2D8942574D4B8CAA05DDA9D8C","amgcl-1.4.4"],
    ["mfem.tar.gz","https://codeload.github.com/mfem/mfem/tar.gz/refs/tags/v4.8","65472F732D273832C64B2C39460649DD862DF674222C71BFA82CF2DA76705052","mfem-4.8"]]
def run(*args):
    exe=shutil.which(args[0])
    if not exe: raise SystemExit(f"Missing executable {args[0]}")
    print(">",*args,flush=True)
    subprocess.run([exe,*map(str,args[1:])],check=True,cwd=ROOT)

def source(name,url,digest,folder):
    if (TOOLS/folder).is_dir():return
    file=CACHE/name
    def valid():
        if not file.is_file():return False
        with file.open('rb') as f:
            return hashlib.file_digest(f,'sha256').hexdigest()==digest.lower()
    if not valid():
        run("curl.exe","-fsSL","--retry","3",url,"-o",file)
    if not valid():raise SystemExit(f"SHA256 mismatch in {name}")
    run("tar.exe","-xf",file,"-C",TOOLS)
    if not (TOOLS/folder).is_dir():raise RuntimeError(f"Missing path after extraction: {folder}")

def host_avx2():
    # NumPy's dispatcher checks CPU and OS vector-state support. An older
    # runtime without this information should still build the portable core.
    try:
        from numpy._core._multiarray_umath import __cpu_features__ as features
    except ImportError:
        return False
    return bool(features.get("AVX2") and features.get("FMA3"))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--setup",action="store_true")
    parser.add_argument("--skip-mfem",action="store_true")
    parser.add_argument("--skip-gui",action="store_true")
    parser.add_argument("--avx2",action=argparse.BooleanOptionalAction,default=None,
                        help="Default: detect local AVX2/FMA support. Use --no-avx2 for portable builds.")
    parser.add_argument("-j","--jobs",type=int,default=min(6,os.cpu_count() or 2))
    parser.add_argument("--test",action="store_true")
    args=parser.parse_args()
    if args.avx2 is None:args.avx2=host_avx2()
    os.chdir(ROOT)
    if not 1<=args.jobs<=128:raise SystemExit("Invalid job count")
    TOOLS.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    os.environ["PATH"]=os.pathsep.join([str(ROOT/".runtime/Scripts"),str(TOOLS/"mingw64/bin"),os.environ["PATH"]])
    os.environ.setdefault("OMP_NUM_THREADS","4")
    os.environ["OPENBLAS_NUM_THREADS"]="1"
    cfg=["-G","Ninja","-DCMAKE_BUILD_TYPE=Release"]
    if args.setup:
        for entry in SOURCES:
            if not args.skip_mfem or not entry[0].startswith("mfem"):source(*entry)
        if not args.skip_mfem:
            run("cmake","-S",TOOLS/"mfem-4.8","-B",TOOLS/"mfem-build",*cfg,
                "-DMFEM_USE_EXCEPTIONS=ON","-DMFEM_USE_OPENMP=ON","-DMFEM_ENABLE_TESTING=OFF",
                "-DMFEM_ENABLE_EXAMPLES=OFF","-DMFEM_ENABLE_MINIAPPS=OFF",
                f"-DCMAKE_INSTALL_PREFIX={(TOOLS/'mfem').as_posix()}")
            run("cmake","--build",TOOLS/"mfem-build","--parallel",args.jobs,"--target","install")
        if not args.skip_gui:
            run("npm.cmd","ci","--prefix","gui","--cache",".cache/npm","--no-audit","--no-fund")
    run("cmake","-S",".","-B","build",*cfg,
        "-DEFEM_MFEM="+("OFF" if args.skip_mfem else "ON"),
        "-DEFEM_AVX2="+("ON" if args.avx2 else "OFF"),
        f"-DPython_EXECUTABLE={Path(sys.executable).as_posix()}")
    run("cmake","--build","build","--parallel",args.jobs)
    if not args.skip_gui:run("npm.cmd","run","build","--prefix","gui")
    if args.test:run(sys.executable,"-m","pytest","-q")

if __name__=="__main__":
    try:main()
    except subprocess.CalledProcessError as err:raise SystemExit(err.returncode) from err

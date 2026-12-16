# Requires uv, Node.js with npm, curl and tar. No administrator rights required.
param([switch]$SkipGui, [switch]$SkipMfem, [int]$Jobs=6)
. "$PSScriptRoot\environment.ps1"
Push-Location $root
try {
    New-Item -ItemType Directory -Force .cache,.tools | Out-Null
    function Get-EfemSource ($name, $url, $digest, $folder) {
        if (Test-Path ".tools\$folder") { return }
        $file = ".cache\$name"
        if (!(Test-Path $file) -or (Get-FileHash $file).Hash -ne $digest) {
            curl.exe -fsSL --retry 3 "$url" -o $file
            Assert-EfemExit
        }
        if ((Get-FileHash $file).Hash -ne $digest) { throw "Hash mismatch for $name" }
        tar.exe -xf $file -C .tools
        Assert-EfemExit
    }
    Get-EfemSource 'winlibs.zip' 'https://github.com/brechtsanders/winlibs_mingw/releases/download/16.2.0posix-23.1.3-14.0.0-ucrt-r3/winlibs-x86_64-posix-seh-gcc-16.2.0-mingw-w64ucrt-14.0.0-r3.zip' '3c69305081e4a647144339a936244fcf7d3d9e558319e1ad7be2cd2886d4b6a1' 'mingw64'
    Get-EfemSource 'eigen.tar.gz' 'https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz' '8586084F71F9BDE545EE7FA6D00288B264A2B7AC3607B974E54D13E7162C1C72' 'eigen-3.4.0'
    Get-EfemSource 'amgcl.tar.gz' 'https://codeload.github.com/ddemidov/amgcl/tar.gz/refs/tags/1.4.4' '02FD5418E14D669422F65FC739CE72BF9516CED2D8942574D4B8CAA05DDA9D8C' 'amgcl-1.4.4'
    if (!(Test-Path '.runtime\Scripts\python.exe')) {
        uv venv --managed-python --python 3.12 .runtime
        Assert-EfemExit
    }
    uv pip install --python .runtime/Scripts/python.exe -r requirements.lock
    Assert-EfemExit
    if (!$SkipMfem) {
        Get-EfemSource 'mfem.tar.gz' 'https://codeload.github.com/mfem/mfem/tar.gz/refs/tags/v4.8' '65472F732D273832C64B2C39460649DD862DF674222C71BFA82CF2DA76705052' 'mfem-4.8'
        cmake -S .tools/mfem-4.8 -B .tools/mfem-build -G Ninja -DCMAKE_BUILD_TYPE=Release -DMFEM_USE_EXCEPTIONS=ON -DMFEM_USE_OPENMP=ON -DMFEM_ENABLE_TESTING=OFF -DMFEM_ENABLE_EXAMPLES=OFF -DMFEM_ENABLE_MINIAPPS=OFF "-DCMAKE_INSTALL_PREFIX=$root/.tools/mfem"
        Assert-EfemExit
        cmake --build .tools/mfem-build --parallel $Jobs --target install
        Assert-EfemExit
    }
    if (!$SkipGui) {
        npm.cmd ci --prefix gui --cache .cache/npm --no-audit --no-fund
        Assert-EfemExit
    }
    & "$PSScriptRoot\build.ps1" -SkipMfem:$SkipMfem -SkipGui:$SkipGui -Jobs $Jobs
} finally { Pop-Location }

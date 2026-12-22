# Dot-source from PowerShell to use only the project-local toolchain.
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$env:UV_CACHE_DIR = "$root\.cache\uv"
$env:UV_PYTHON_INSTALL_DIR = "$root\.tools\python"
$env:Path = "$root\.runtime\Scripts;$root\.tools\mingw64\bin;$env:Path"
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:OPENBLAS_NUM_THREADS = '1'
# Leave OMP_NUM_THREADS unset by default so extraordinaryfem auto-scales to physical cores (up to 32).
[Console]::OutputEncoding = [Text.UTF8Encoding]::new()
function Assert-EfemExit {
    if ($LASTEXITCODE -ne 0) { throw "Command failed ($LASTEXITCODE)" }
}

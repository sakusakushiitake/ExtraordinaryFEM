param([switch]$SkipGui,[switch]$SkipMfem,[int]$Jobs=5)
. "$PSScriptRoot\environment.ps1"
Push-Location $root
try {
    $mfem = if ($SkipMfem) { 'OFF' } else { 'ON' }
    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release "-DEFEM_MFEM=$mfem" "-DPython_EXECUTABLE=$root/.runtime/Scripts/python.exe"
    Assert-EfemExit
    cmake --build build --parallel $Jobs
    Assert-EfemExit
    if (!$SkipGui) {
        npm.cmd run build --prefix gui
        Assert-EfemExit
    }
} finally { Pop-Location }

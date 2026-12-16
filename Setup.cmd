@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "UV_CACHE_DIR=%CD%\.cache\uv"
set "UV_PYTHON_INSTALL_DIR=%CD%\.tools\python"
where uv.exe >nul 2>&1
if errorlevel 1 (
  echo Please install uv and Node.js first. See README.md.
  exit /b 1
)
if not exist ".runtime\Scripts\python.exe" (
  uv.exe venv --managed-python --python 3.12 .runtime
  if errorlevel 1 exit /b 1
)
uv.exe pip install --python .runtime\Scripts\python.exe -r requirements.lock
if errorlevel 1 exit /b 1
call Build.cmd --setup %*
exit /b %errorlevel%

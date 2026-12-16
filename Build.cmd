@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
if not exist ".runtime\Scripts\python.exe" (
  echo Please run Setup.cmd first.
  exit /b 1
)
".runtime\Scripts\python.exe" scripts\build.py %*
exit /b %errorlevel%

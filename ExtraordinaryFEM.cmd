@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set OPENBLAS_NUM_THREADS=1
if not exist ".runtime\Scripts\python.exe" goto missing
if not exist "extraordinaryfem\_core.pyd" goto missing
if not exist "gui\dist\index.html" goto missing
".runtime\Scripts\python.exe" -m extraordinaryfem gui %*
if errorlevel 1 pause
exit /b
:missing
echo Run Setup.cmd first to build ExtraordinaryFEM.
pause
exit /b 1

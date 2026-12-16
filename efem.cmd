@echo off
setlocal
set "PYTHONPATH=%~dp0;%PYTHONPATH%"
set "PYTHONUTF8=1"
set "OPENBLAS_NUM_THREADS=1"
"%~dp0.runtime\Scripts\python.exe" -m extraordinaryfem %*
exit /b %ERRORLEVEL%

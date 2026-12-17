@echo off
rem One-click Release performance benchmark for QwenZImage.NET.
rem Double-click this file, or run it from a terminal. Results go to
rem artifacts\performance-benchmark\latest (report.md, report.json, PNGs, run.log).
setlocal
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run-performance-benchmark.ps1" %*
set "RC=%ERRORLEVEL%"
echo.
echo Benchmark finished with exit code %RC%.
pause
exit /b %RC%

@echo off
if defined LINGKAN_PYTHON goto ready
if exist ".venv\Scripts\python.exe" set "LINGKAN_PYTHON=%CD%\.venv\Scripts\python.exe"
if defined LINGKAN_PYTHON goto ready
if exist "本机环境.cmd" call "本机环境.cmd"
:ready
if defined LINGKAN_PYTHON exit /b 0
where py >nul 2>&1
if not errorlevel 1 exit /b 0
where python >nul 2>&1
if not errorlevel 1 set "LINGKAN_PYTHON=python"
exit /b 0

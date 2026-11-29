@echo off
chcp 65001 >nul
setlocal EnableExtensions
cd /d "%~dp0"

rem ---------- locate Python ----------
set "PY="
where py >nul 2>nul
if not errorlevel 1 set "PY=py -3"

if not defined PY (
  where python >nul 2>nul
  if not errorlevel 1 set "PY=python"
)

if not defined PY (
  echo.
  echo   Python 3.10+ was not found.
  echo.
  echo   Install Python from https://www.python.org/downloads/
  echo   Tick "Add python.exe to PATH" during installation.
  echo.
  pause
  exit /b 1
)

rem ---------- open existing instance if healthy ----------
%PY% -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8770/api/health', timeout=1)" >nul 2>nul
if not errorlevel 1 (
  echo SentiScope is already running. Opening http://127.0.0.1:8770 ...
  start "" "http://127.0.0.1:8770"
  exit /b 0
)

echo Starting SentiScope ...
echo Project: %CD%
echo Press Ctrl+C to stop.
echo.
%PY% server.py --open %*

if errorlevel 1 (
  echo.
  echo Failed to start. See the error above.
  pause
)
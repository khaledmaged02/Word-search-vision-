@echo off
setlocal
cd /d "%~dp0"
set "PYTHON=python"
if exist "E:\annaconda\python.exe" set "PYTHON=E:\annaconda\python.exe"
"%PYTHON%" -B -m ar_wordsearch.t1_input.experiment
if errorlevel 1 (
  echo.
  echo Check the message above. For a live preview, close Windows Camera first.
  pause
  exit /b 1
)
start "" "results\t1\comparison.png"
pause

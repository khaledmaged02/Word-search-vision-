@echo off
setlocal
cd /d "%~dp0"
set "PYTHON=python"
if exist "E:\annaconda\python.exe" set "PYTHON=E:\annaconda\python.exe"
"%PYTHON%" -B -m ar_wordsearch --photo example\scene.png --words words.txt --output solution.png
if errorlevel 1 (
  echo.
  echo Please check the Python environment and project files.
  pause
  exit /b 1
)
start "" "solution.png"

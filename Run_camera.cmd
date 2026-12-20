@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0"
set "PYTHON=python"
if exist "E:\annaconda\python.exe" set "PYTHON=E:\annaconda\python.exe"
set "WORDS=words.txt"
if not "%~1"=="" set "WORDS=%~f1"
echo Using the word list "%WORDS%"
"%PYTHON%" -B -m ar_wordsearch --source 0 --words "%WORDS%"
if errorlevel 1 (
  echo.
  echo If the camera cannot open, test Windows Camera, then close it before retrying.
  pause
  exit /b 1
)

@echo off
setlocal DisableDelayedExpansion
set "PYTHONIOENCODING=utf-8"
cd /d "%~dp0"
set "PYTHON=python"
if exist "E:\annaconda\python.exe" set "PYTHON=E:\annaconda\python.exe"
if not "%~1"=="" goto photo
echo Show the entire black border of the sample puzzle.
echo R freezes and solves. S saves the original. P resumes. Q ends the test.
"%PYTHON%" -B -m ar_wordsearch.t1_input.check_photos --capture
goto done
:photo
"%PYTHON%" -B -m ar_wordsearch.t1_input.check_photos --photo "%~f1"
:done
set "STATUS=%ERRORLEVEL%"
pause
exit /b %STATUS%

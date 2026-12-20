@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0"
set "PYTHONIOENCODING=utf-8"
set "PYTHON=python"
if exist "E:\annaconda\python.exe" set "PYTHON=E:\annaconda\python.exe"
if /I "%~1"=="check" goto check
echo T1 - Auto-select words for the four bundled puzzles only.
echo Practice 8x8, example_1 10x10, example_2 12x12, example_16 16x16. You can switch sheets.
echo R solves. T tracks live. P resumes. S saves the current frame. Q scores saved photos.
"%PYTHON%" -B -m ar_wordsearch.t1_input.check_photos --capture --samples
set "STATUS=%ERRORLEVEL%"
pause
exit /b %STATUS%
:check
call :score example\paper.png
if errorlevel 1 exit /b 1
call :score validation\examples\example_1.png
if errorlevel 1 exit /b 1
call :score validation\examples\example_2.jpg
if errorlevel 1 exit /b 1
call :score validation\examples\example_16.png
exit /b %ERRORLEVEL%
:score
"%PYTHON%" -B -m ar_wordsearch.t1_input.check_photos --samples --photo "%~1"
exit /b %ERRORLEVEL%

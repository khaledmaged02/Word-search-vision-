@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0"
set "PYTHONIOENCODING=utf-8"
set "OPENBLAS_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"
set "OMP_NUM_THREADS=1"
set "APP_PYTHON=python"
if exist "E:\annaconda\python.exe" set "APP_PYTHON=E:\annaconda\python.exe"
if exist ".venv\Scripts\python.exe" set "APP_PYTHON=.venv\Scripts\python.exe"
if not "%~1"=="" goto supplied

:menu
echo.
echo AR Word Search
echo 1. Live camera - four sample sheets (8, 10, 12, 16)
echo 2. Live camera - custom words.txt
echo 3. Solve the bundled photo
echo 4. Text demo
echo 5. Check the latest saved session
echo 6. Preprocessing experiment
echo 7. Check the four sample images
echo 8. Diagnostics and benchmarks
echo 9. Unit tests
echo G. Print all four grids
echo H. Arabic guide, custom grid editor and code map
echo 0. Exit
choice /c 123456789GH0 /n /m "Select an option: "
if errorlevel 12 exit /b 0
if errorlevel 11 goto guide
if errorlevel 10 goto grids
if errorlevel 9 goto tests
if errorlevel 8 goto diagnostics
if errorlevel 7 goto check
if errorlevel 6 goto experiment
if errorlevel 5 goto photos
if errorlevel 4 goto demo
if errorlevel 3 goto photo
if errorlevel 2 goto camera
if errorlevel 1 goto examples
exit /b 1

:guide
start "" "Guide.html"
goto menu
:grids
start "" "Grids.pdf"
goto menu
:supplied
if /I "%~x1"==".txt" goto custom
"%APP_PYTHON%" -B -m ar_wordsearch.t1_input.check_photos --samples --photo "%~f1"
set "STATUS=%ERRORLEVEL%"
if not "%STATUS%"=="0" pause
exit /b %STATUS%

:custom
"%APP_PYTHON%" -B -m ar_wordsearch --source 0 --words "%~f1"
set "STATUS=%ERRORLEVEL%"
if not "%STATUS%"=="0" pause
exit /b %STATUS%

:examples
"%APP_PYTHON%" -B -m ar_wordsearch.t1_input.check_photos --capture --samples
goto menu
:camera
"%APP_PYTHON%" -B -m ar_wordsearch --source 0 --words words.txt
goto menu
:photo
"%APP_PYTHON%" -B -m ar_wordsearch --photo example\scene.png --words words.txt --output solution.png
if not errorlevel 1 start "" "solution.png"
goto menu
:demo
"%APP_PYTHON%" -B -m ar_wordsearch --demo --words words.txt
goto menu
:photos
"%APP_PYTHON%" -B -m ar_wordsearch.t1_input.check_photos --samples --latest
goto menu
:experiment
"%APP_PYTHON%" -B -m ar_wordsearch.t1_input.experiment
if not errorlevel 1 start "" "results\t1\comparison.png"
goto menu
:check
for %%F in (example\paper.png validation\examples\example_1.png validation\examples\example_2.jpg validation\examples\example_16.png) do "%APP_PYTHON%" -B -m ar_wordsearch.t1_input.check_photos --samples --photo "%%F"
goto menu
:diagnostics
echo.
echo 1. Capture the local sample
echo 2. Preview the sample pipeline
echo 3. Debug live camera with words.txt
echo 4. Run original session and 720p benchmarks
echo 5. Benchmark 16x16 detection, motion and occlusion
echo 6. Check bends, shadows and finger occlusion
echo 0. Back
choice /c 1234560 /n /m "Select a diagnostic: "
if errorlevel 7 goto menu
if errorlevel 6 goto realistic
if errorlevel 5 goto dense
if errorlevel 4 goto benchmark
if errorlevel 3 goto debug
if errorlevel 2 goto sample
if errorlevel 1 goto local
exit /b 1
:local
"%APP_PYTHON%" -B -m ar_wordsearch.t1_input.check_photos --capture
goto menu
:sample
"%APP_PYTHON%" -B -m ar_wordsearch --sample --words words.txt
goto menu
:debug
"%APP_PYTHON%" -B -m ar_wordsearch --source 0 --words words.txt --debug
goto menu
:benchmark
"%APP_PYTHON%" -B validation\final_checks.py --out results\local\original
goto menu
:dense
"%APP_PYTHON%" -B validation\live16.py
goto menu
:realistic
"%APP_PYTHON%" -B validation\realistic_checks.py
goto menu
:tests
"%APP_PYTHON%" -B -m unittest discover -s tests -q
goto menu

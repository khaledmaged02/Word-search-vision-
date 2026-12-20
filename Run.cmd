@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0"

:menu
echo.
echo AR Word Search
echo 1. Live camera - bundled puzzles
echo 2. Live camera - words.txt
echo 3. Solve the bundled photo
echo 4. Run the synthetic demo
echo 5. Check saved photos - bundled puzzles
echo 6. Run preprocessing comparison
echo 7. Check the four bundled puzzle images
echo 8. Camera diagnostic modes
echo 9. Run unit tests
echo 0. Exit
choice /c 1234567890 /n /m "Select an option: "
if errorlevel 10 exit /b 0
if errorlevel 9 goto tests
if errorlevel 8 goto diagnostics
if errorlevel 7 (call Run_T1_examples.cmd check & goto menu)
if errorlevel 6 (call Run_experiment.cmd & goto menu)
if errorlevel 5 (call Check_photos.cmd --samples & goto menu)
if errorlevel 4 (call Run_demo.cmd & goto menu)
if errorlevel 3 (call Run_photo.cmd & goto menu)
if errorlevel 2 (call Run_camera.cmd & goto menu)
if errorlevel 1 (call Run_T1_examples.cmd & goto menu)
exit /b 1

:diagnostics
echo.
echo 1. Capture the local sample
echo 2. Run the sample pipeline
echo 3. Live camera with debug output
echo 0. Back
choice /c 1230 /n /m "Select a diagnostic: "
if errorlevel 4 goto menu
if errorlevel 3 (call Run_T1.cmd & goto menu)
if errorlevel 2 (call Run_T1_sample.cmd & goto menu)
if errorlevel 1 (call Run_T1_local.cmd & goto menu)
exit /b 1

:tests
set "PYTHON=python"
if exist "E:\annaconda\python.exe" set "PYTHON=E:\annaconda\python.exe"
"%PYTHON%" -B -m unittest discover -s tests -q
if errorlevel 1 echo Tests failed. See the output above.
goto menu

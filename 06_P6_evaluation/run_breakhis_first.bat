@echo off
REM PUJM-Research 2026: start the BreakHis part of P5 + P6 while PCam is still downloading.
REM Runs alongside get_data_and_run.bat. It waits for the BreakHis download, extracts it,
REM prepares BreakHis (P5) and runs extraction, evaluation and robustness for BreakHis (P6).
REM While it runs, breakhis_job.lock exists; run_p6.bat waits for it and then skips the finished parts.
REM Progress: 06_P6_evaluation\run_log_breakhis.txt
setlocal enableextensions
title PUJM BreakHis evaluation - keep this window open
cd /d "%~dp0"
set "LOG=%~dp0run_log_breakhis.txt"
set "LOCK=%~dp0breakhis_job.lock"
echo running> "%LOCK%"
echo [%date% %time%] run_breakhis_first: start, %NUMBER_OF_PROCESSORS% logical processors >> "%LOG%"

set "CONDA_BAT="
for %%P in ("%USERPROFILE%\anaconda3" "%USERPROFILE%\Anaconda3" "%LOCALAPPDATA%\anaconda3" "C:\ProgramData\anaconda3" "C:\ProgramData\Anaconda3" "%USERPROFILE%\miniconda3" "C:\ProgramData\miniconda3" "D:\anaconda3") do (
  if not defined CONDA_BAT if exist "%%~P\Scripts\activate.bat" set "CONDA_BAT=%%~P\Scripts\activate.bat"
)
if defined CONDA_BAT call "%CONDA_BAT%"
cd /d "%~dp0"
python -c "import sys; print('  python', sys.version.split()[0])" >> "%LOG%" 2>&1 || goto :err

:waitdl
if not exist "..\data\BreaKHis_v1.tar.gz.ok" (
  timeout /t 60 /nobreak >nul
  goto :waitdl
)
echo [%date% %time%] BreakHis download complete >> "%LOG%"

if not exist "..\data\BreaKHis_v1.extracted" (
  echo [%date% %time%] extracting BreakHis >> "%LOG%"
  if not exist "..\data\BreaKHis_v1" mkdir "..\data\BreaKHis_v1"
  tar -xzf "..\data\BreaKHis_v1.tar.gz" -C "..\data\BreaKHis_v1" >> "%LOG%" 2>&1 || goto :err
  echo done> "..\data\BreaKHis_v1.extracted"
)

python -m pip install -q -r requirements.txt >> "%LOG%" 2>&1 || goto :err

cd ..\05_P5_data
if not exist "outputs\breakhis_stain_per_fold.csv" (
  echo [%date% %time%] P5 BreakHis preparation >> "%LOG%"
  python p5_prepare.py --data ..\data --only breakhis >> "%LOG%" 2>&1 || goto :err
)

cd /d "%~dp0"
echo [%date% %time%] P6 BreakHis: extraction, evaluation, robustness >> "%LOG%"
python p6_run.py all --dataset breakhis --data ..\data >> "%LOG%" 2>&1 || goto :err
if not exist "outputs\breakhis\robust_results.csv" goto :err

echo [%date% %time%] run_breakhis_first: finished >> "%LOG%"
del "%LOCK%" 2>nul
echo BreakHis part finished. The PCam part runs from get_data_and_run.bat. You can close this window.
pause
goto :eof

:err
echo [%date% %time%] run_breakhis_first: stopped with an error >> "%LOG%"
del "%LOCK%" 2>nul
echo Stopped with an error. See 06_P6_evaluation\run_log_breakhis.txt
pause
exit /b 1

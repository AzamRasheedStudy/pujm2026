@echo off
REM PUJM-Research 2026: run the PCam part of P5 + P6 now, on the processors the BreakHis
REM evaluation leaves free (3 extraction workers), instead of waiting for BreakHis to finish.
REM Progress: 06_P6_evaluation\run_log_pcam.txt
setlocal enableextensions
title PUJM PCam preparation and evaluation - keep this window open
cd /d "%~dp0"
set "LOG=%~dp0run_log_pcam.txt"
echo [%date% %time%] run_pcam_now: start >> "%LOG%"

set "CONDA_BAT="
for %%P in ("%USERPROFILE%\anaconda3" "%USERPROFILE%\Anaconda3" "%LOCALAPPDATA%\anaconda3" "C:\ProgramData\anaconda3" "C:\ProgramData\Anaconda3" "%USERPROFILE%\miniconda3" "C:\ProgramData\miniconda3" "D:\anaconda3") do (
  if not defined CONDA_BAT if exist "%%~P\Scripts\activate.bat" set "CONDA_BAT=%%~P\Scripts\activate.bat"
)
if defined CONDA_BAT call "%CONDA_BAT%"
cd /d "%~dp0"

cd ..\05_P5_data
if not exist "outputs\pcam_stain_per_slide.csv" (
  echo [%date% %time%] P5 PCam preparation >> "%LOG%"
  python p5_prepare.py --data ..\data --only pcam >> "%LOG%" 2>&1 || goto :err
)
cd /d "%~dp0"
echo [%date% %time%] P6 PCam feature extraction >> "%LOG%"
python p6_run.py extract --dataset pcam --data ..\data --jobs 3 >> "%LOG%" 2>&1 || goto :err
echo [%date% %time%] P6 PCam evaluation >> "%LOG%"
python p6_run.py evaluate --dataset pcam --data ..\data >> "%LOG%" 2>&1 || goto :err
echo [%date% %time%] run_pcam_now: finished >> "%LOG%"
echo PCam part finished. You can close this window.
pause
goto :eof

:err
echo [%date% %time%] run_pcam_now: stopped with an error >> "%LOG%"
echo Stopped with an error. See 06_P6_evaluation\run_log_pcam.txt
pause
exit /b 1

@echo off
REM PUJM-Research 2026: download BreakHis and PCam, then run P5 + P6 (run_p6.bat).
REM Double-click to start. Safe to stop and start again: finished downloads are skipped,
REM unfinished ones resume, and feature extraction resumes from its last chunk.
REM Progress is written to 06_P6_evaluation\run_log.txt.
setlocal enableextensions
title PUJM P5+P6 run - keep this window open
cd /d "%~dp0"
set "LOG=%~dp006_P6_evaluation\run_log.txt"
echo [%date% %time%] get_data_and_run: start on %COMPUTERNAME%, %NUMBER_OF_PROCESSORS% logical processors >> "%LOG%"

REM ---------- 1. Python (Anaconda / Miniconda) ----------
set "CONDA_BAT="
for %%P in ("%USERPROFILE%\anaconda3" "%USERPROFILE%\Anaconda3" "%LOCALAPPDATA%\anaconda3" "%LOCALAPPDATA%\Continuum\anaconda3" "C:\ProgramData\anaconda3" "C:\ProgramData\Anaconda3" "%USERPROFILE%\miniconda3" "C:\ProgramData\miniconda3" "C:\anaconda3" "D:\anaconda3" "D:\Anaconda3") do (
  if not defined CONDA_BAT if exist "%%~P\Scripts\activate.bat" set "CONDA_BAT=%%~P\Scripts\activate.bat"
)
if defined CONDA_BAT (
  echo   using %CONDA_BAT% >> "%LOG%"
  call "%CONDA_BAT%"
)
python -c "import sys; print('  python', sys.version.split()[0], sys.executable)" >> "%LOG%" 2>&1 || (
  echo   Python was not found. Install Anaconda or start this file from an Anaconda Prompt. >> "%LOG%"
  goto :err
)

REM ---------- 2. Downloads (about 12 GB) ----------
if not exist data\pcam mkdir data\pcam
call :get "http://www.inf.ufpr.br/vri/databases/BreaKHis_v1.tar.gz" "data\BreaKHis_v1.tar.gz" || goto :err
set "Z=https://zenodo.org/records/2546921/files"
for %%S in (valid test train) do (
  call :get "%Z%/camelyonpatch_level_2_split_%%S_meta.csv?download=1" "data\pcam\camelyonpatch_level_2_split_%%S_meta.csv" || goto :err
  call :get "%Z%/camelyonpatch_level_2_split_%%S_y.h5.gz?download=1" "data\pcam\camelyonpatch_level_2_split_%%S_y.h5.gz" || goto :err
  call :get "%Z%/camelyonpatch_level_2_split_%%S_x.h5.gz?download=1" "data\pcam\camelyonpatch_level_2_split_%%S_x.h5.gz" || goto :err
)

REM ---------- 3. Extract BreakHis ----------
if not exist "data\BreaKHis_v1.extracted" (
  echo [%date% %time%] extracting BreakHis >> "%LOG%"
  if not exist data\BreaKHis_v1 mkdir data\BreaKHis_v1
  tar -xzf data\BreaKHis_v1.tar.gz -C data\BreaKHis_v1 >> "%LOG%" 2>&1 || goto :err
  echo done> "data\BreaKHis_v1.extracted"
)
echo [%date% %time%] data ready >> "%LOG%"

REM ---------- 4. P5 preparation + P6 evaluation ----------
call "%~dp006_P6_evaluation\run_p6.bat" || goto :err
cd /d "%~dp0"
echo [%date% %time%] get_data_and_run: all finished >> "%LOG%"
echo All finished. You can close this window.
pause
goto :eof

:get
REM %1 = URL, %2 = output file. A .ok marker records a finished download.
if exist "%~2.ok" exit /b 0
echo [%date% %time%] downloading %~nx2 >> "%LOG%"
for /l %%i in (1,1,20) do (
  curl.exe -L --fail -C - --retry 5 --retry-delay 15 --connect-timeout 60 -o "%~2" "%~1" && (
    echo ok> "%~2.ok"
    echo [%date% %time%]   finished %~nx2 >> "%LOG%"
    exit /b 0
  )
  echo [%date% %time%]   attempt %%i failed for %~nx2, retrying in 60 s >> "%LOG%"
  timeout /t 60 /nobreak >nul
)
echo [%date% %time%]   could not download %~nx2 >> "%LOG%"
exit /b 1

:err
echo [%date% %time%] get_data_and_run: stopped with an error >> "%LOG%"
echo Stopped with an error. See 06_P6_evaluation\run_log.txt
pause
exit /b 1

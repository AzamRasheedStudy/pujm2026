@echo off
REM PUJM-Research 2026: one-click P5 + P6 run (Windows, Anaconda Prompt).
REM Needs ..\data\BreaKHis_v1 and ..\data\pcam (see ..\05_P5_data\DOWNLOAD.md).
REM Safe to stop and restart: feature extraction resumes from the last finished chunk.
REM If run_breakhis_first.bat is running (breakhis_job.lock exists), this waits for it and
REM then skips the BreakHis parts it finished.

cd /d %~dp0
echo [%date% %time%] start >> run_log.txt
python -m pip install -q -r requirements.txt || goto :err

set /a WAITED=0
:waitbh
if exist breakhis_job.lock if %WAITED% lss 720 (
  if %WAITED%==0 echo [%date% %time%] waiting for run_breakhis_first.bat to finish >> run_log.txt
  timeout /t 60 /nobreak >nul
  set /a WAITED+=1
  goto :waitbh
)

cd ..\05_P5_data
if not exist outputs\breakhis_stain_per_fold.csv (
  python p5_prepare.py --data ..\data --only breakhis >> ..\06_P6_evaluation\run_log.txt 2>&1 || goto :err
)
if not exist outputs\pcam_stain_per_slide.csv (
  python p5_prepare.py --data ..\data --only pcam >> ..\06_P6_evaluation\run_log.txt 2>&1 || goto :err
)

cd ..\06_P6_evaluation
if not exist outputs\breakhis\robust_results.csv (
  python p6_run.py all --dataset breakhis --data ..\data >> run_log.txt 2>&1 || goto :err
)
python p6_run.py all --dataset pcam --data ..\data >> run_log.txt 2>&1 || goto :err
python p6_run.py report >> run_log.txt 2>&1 || goto :err
echo [%date% %time%] finished >> run_log.txt
echo Finished. Results: outputs\P6_results.xlsx and outputs\figures
goto :eof

:err
echo [%date% %time%] stopped with an error; see run_log.txt >> run_log.txt
echo Stopped with an error. See run_log.txt
exit /b 1

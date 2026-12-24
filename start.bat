@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
if not defined AIRLINELAB_GPU set "AIRLINELAB_GPU=max"
set "MODE="
if /I "%~1"=="icl-quick" set "MODE=icl-quick"
if /I "%~1"=="icl-pilot" set "MODE=icl-pilot"
if /I "%~1"=="icl-full" set "MODE=icl-full"
if /I "%~1"=="icl-medium" set "MODE=icl-medium"
if /I "%~1"=="icl-repeat" set "MODE=icl-repeat"
if /I "%~1"=="extend-20" set "MODE=extend-20"
if /I "%~1"=="extend-30" set "MODE=extend-30"
if /I "%~1"=="extend-40" set "MODE=extend-40"
if defined MODE goto ready
if /I "%~1"=="check-all" (
 set "MODE=check-all"
 echo AirlineLab 0.6.0 - Model Check: Qwen, Gemma.
 goto ready
)
if /I "%~1"=="pilot-all" (
 set "MODE=pilot-all"
 echo AirlineLab 0.6.0 - Pilot: Qwen, Gemma. Switching models automatically.
 goto ready
)
echo.
echo  AirlineLab 0.6.0   /   Twitter US Airline Sentiment
echo.
echo  1   Speed test - LM Studio, 30 messages + 3 warm-ups
echo  2   Baseline - no LM Studio, 3 runs, 100 to 500 labels
echo  3   Legacy Pilot - LM Studio, 1 run, 100 to 200 labels
echo  4   Legacy Full - LM Studio, 3 runs, 100 to 500 labels
echo  5   Model check - 35 fixed prompts + 2 warm-ups, both tasks
echo.
echo  6   LLM vs ML - quick check (3 shots)
echo  7   LLM vs ML - pilot (3, 6, 12 shots)
echo  8   LLM vs ML - full (200 test messages per task)
echo  9   LLM vs ML - medium (100 validation messages per task)
echo  R   Repeat medium with 3 seeds (44, 45, 46)
choice /C 123456789R /N /M "Choose 1-9 or R: "
if errorlevel 255 goto fail
if errorlevel 10 (set "MODE=icl-repeat") else if errorlevel 9 (set "MODE=icl-medium") else if errorlevel 8 (set "MODE=icl-full") else if errorlevel 7 (set "MODE=icl-pilot") else if errorlevel 6 (set "MODE=icl-quick") else if errorlevel 5 (set "MODE=check") else if errorlevel 4 (set "MODE=full") else if errorlevel 3 (set "MODE=pilot") else if errorlevel 2 (set "MODE=base") else if errorlevel 1 (set "MODE=speed")
if not defined MODE goto fail
:ready
set "PYCMD="
py -3.12 -V >nul 2>&1 && set "PYCMD=py -3.12"
if not defined PYCMD (
 py -3.11 -V >nul 2>&1 && set "PYCMD=py -3.11"
)
if not defined PYCMD (
 python -c "import sys; assert sys.version_info[:2] in [(3,11),(3,12)]" >nul 2>&1 && set "PYCMD=python"
)
if not defined PYCMD (
 echo Install Python 3.12 x64 from python.org with the py launcher.
 goto fail
)
if "%MODE%"=="speed" (
 %PYCMD% lab.py speed
 if errorlevel 1 goto fail
 goto done
)
if not exist ".venv\Scripts\python.exe" (
 %PYCMD% -m venv .venv
 if errorlevel 1 goto fail
)
set "VENV=.venv\Scripts\python.exe"
"%VENV%" -c "import sklearn,numpy,scipy,matplotlib; assert sklearn.__version__=='1.8.0' and numpy.__version__=='2.3.5' and scipy.__version__=='1.17.0'" >nul 2>&1
if errorlevel 1 (
 "%VENV%" -m pip install --only-binary=:all: -r requirements.txt
 if errorlevel 1 goto fail
)
"%VENV%" lab.py %MODE%
if errorlevel 1 goto fail
:done
pause
exit /b 0
:fail
echo Check README.txt and the error above.
pause
exit /b 1

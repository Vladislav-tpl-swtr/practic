@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set "PYTHONUTF8=1"
set "MODE=%~1"
if defined MODE goto setup
echo AirlineLab main3 - Практика без LLM
echo 1. Анализ данных
echo 2. Сравнение моделей
echo 3. Активное обучение
echo 4. Гибрид и вклад компонентов
echo 5. Все эксперименты практики
echo 6. Обновить последний отчёт
echo 7. Быстрая проверка
echo 8. Сравнение датасетов
choice /C 12345678 /N /M "Выберите режим: "
if errorlevel 255 goto fail
if errorlevel 8 (set "MODE=datasets") else if errorlevel 7 (set "MODE=smoke") else if errorlevel 6 (set "MODE=report") else if errorlevel 5 (set "MODE=all") else if errorlevel 4 (set "MODE=hybrid") else if errorlevel 3 (set "MODE=active") else if errorlevel 2 (set "MODE=models") else if errorlevel 1 (set "MODE=data")
if not defined MODE exit /b 1
:setup
set "VENV=.venv-main3\Scripts\python.exe"
if exist "%VENV%" goto deps
set "PY=python"
py -3.11 -V >nul 2>&1 && set "PY=py -3.11"
py -3.12 -V >nul 2>&1 && set "PY=py -3.12"
%PY% -c "import sys; assert sys.version_info[:2] in [(3,11),(3,12)]" || goto fail
%PY% -m venv .venv-main3 || goto fail
:deps
"%VENV%" -c "import sklearn,xgboost,scipy,numpy; assert sklearn.__version__=='1.8.0' and xgboost.__version__=='3.1.3' and numpy.__version__=='2.3.5' and scipy.__version__=='1.17.0'" >nul 2>&1
if errorlevel 1 (
 "%VENV%" -m pip install --only-binary=:all: -r requirements.txt
 if errorlevel 1 goto fail
)
if /I "%MODE%"=="datasets" (
 "%VENV%" -u compare_datasets.py
) else (
 "%VENV%" -u practice.py "%MODE%"
)
if errorlevel 1 goto fail
pause
exit /b 0
:fail
echo Ошибка запуска. Проверьте Python 3.12 x64 и сообщение выше.
pause
exit /b 1

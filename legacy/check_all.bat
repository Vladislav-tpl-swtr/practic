@echo off
setlocal
cd /d "%~dp0"
call start.bat check-all
exit /b %errorlevel%

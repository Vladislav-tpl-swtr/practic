@echo off
setlocal
cd /d "%~dp0"
call start.bat pilot-all
exit /b %errorlevel%

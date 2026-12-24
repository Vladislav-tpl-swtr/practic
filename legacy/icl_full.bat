@echo off
setlocal
cd /d "%~dp0"
call start.bat icl-full
exit /b %errorlevel%

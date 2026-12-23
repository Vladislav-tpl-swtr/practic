@echo off
setlocal
cd /d "%~dp0"
call start.bat icl-medium
exit /b %errorlevel%

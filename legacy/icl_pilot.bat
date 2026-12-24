@echo off
setlocal
cd /d "%~dp0"
call start.bat icl-pilot
exit /b %errorlevel%

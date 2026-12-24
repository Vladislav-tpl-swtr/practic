@echo off
setlocal
cd /d "%~dp0"
call start.bat icl-repeat
exit /b %errorlevel%

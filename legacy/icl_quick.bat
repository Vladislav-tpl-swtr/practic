@echo off
setlocal
cd /d "%~dp0"
call start.bat icl-quick
exit /b %errorlevel%

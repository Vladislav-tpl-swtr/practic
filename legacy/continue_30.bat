@echo off
setlocal
cd /d "%~dp0"
call start.bat extend-30
exit /b %errorlevel%

@echo off
setlocal
cd /d "%~dp0"
call start.bat extend-40
exit /b %errorlevel%

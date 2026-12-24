@echo off
setlocal
cd /d "%~dp0"
call start.bat extend-20
exit /b %errorlevel%

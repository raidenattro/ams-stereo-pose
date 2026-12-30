@echo off
setlocal
cd /d "%~dp0.."
python.exe -m desktop.app --launch %*
if errorlevel 1 pause
endlocal

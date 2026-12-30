@echo off
setlocal
cd /d "%~dp0"
curl.exe --noproxy "*" -fsS -m 2 http://127.0.0.1:19188/ >nul 2>nul
if errorlevel 1 start "AMS preview" "%~dp0preview.cmd"
curl.exe --noproxy "*" -fsS -m 2 http://127.0.0.1:19189/ >nul 2>nul
if errorlevel 1 (
    start "AMS Calibration" /min python.exe "%~dp0stereo.py"
    timeout /t 3 /nobreak >nul
)
start "" http://127.0.0.1:19189/
endlocal

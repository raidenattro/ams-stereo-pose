@echo off
setlocal
cd /d "%~dp0"
curl.exe --noproxy "*" -fsS -m 2 http://127.0.0.1:19188/ >nul 2>nul
if errorlevel 1 start "AMS preview" "%~dp0preview.cmd"
curl.exe --noproxy "*" -fsS -m 2 http://127.0.0.1:19191/ >nul 2>nul
if errorlevel 1 (
    start "AMS V2" /min python.exe "%~dp0calib_v2.py"
    timeout /t 3 /nobreak >nul
)
start "" http://127.0.0.1:19191/
endlocal

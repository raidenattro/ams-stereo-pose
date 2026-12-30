@echo off
setlocal
cd /d "%~dp0"
curl.exe --noproxy "*" -fsS -m 2 http://127.0.0.1:19188/ >nul 2>nul
if errorlevel 1 start "AMS preview" "%~dp0preview.cmd"
curl.exe --noproxy "*" -fsS -m 2 http://127.0.0.1:19190/ >nul 2>nul
if errorlevel 1 (
    if not exist "range-data\*\frozen.json" (
        dir /s /b "range-data\frozen.json" >nul 2>nul
        if errorlevel 1 (
            echo Run python range_geometry.py first with the board removed.
            pause
            exit /b 1
        )
    )
    start "AMS Range" /min python.exe "%~dp0range_lab.py"
    timeout /t 3 /nobreak >nul
)
start "" http://127.0.0.1:19190/
endlocal

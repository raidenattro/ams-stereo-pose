@echo off
setlocal
title AMS Stereo Pose
curl.exe --noproxy "*" --max-time 2 -fsS http://127.0.0.1:19188/ >nul 2>nul
if not errorlevel 1 (
    start "" "http://127.0.0.1:19188/"
    exit /b 0
)
rem Use the original known_hosts entry for verification, but resolve the live Ethernet scope.
if not defined AMS_BOX_IPV6 if exist "%~dp0box.local.txt" set /p "AMS_BOX_IPV6="<"%~dp0box.local.txt"
powershell.exe -NoProfile -Command "if ($env:AMS_BOX_IPV6 -notmatch '^fe80:[0-9a-f:]+$') {exit 1}"
if errorlevel 1 (
    echo Set AMS_BOX_IPV6 or write the link-local IPv6 address without scope to desktop\box.local.txt.
    pause
    exit /b 1
)
set "box=%AMS_BOX_IPV6%%%"
set "idx="
for /f %%I in ('powershell.exe -NoProfile -Command "foreach ($nic in (Get-NetAdapter -Physical)) { if ($nic.InterfaceType -eq 6 -and $nic.Status -eq 'Up') { $nic.ifIndex } }"') do (
    ping.exe -6 -n 2 -w 900 %box%%%I >nul && set "idx=%%I"
)
if not defined idx (
    echo Cannot reach the AI box. Check the Ethernet cable and power.
    pause
    exit /b 1
)
echo After login, keep this window open and visit http://127.0.0.1:19188/
ssh.exe -F NUL -t -o HostKeyAlias=%box%22 -o StrictHostKeyChecking=yes -o ConnectTimeout=6 -o ExitOnForwardFailure=yes -o ServerAliveInterval=20 -L 127.0.0.1:19188:127.0.0.1:19188 linaro@%box%%idx% "bash ~/workspace/ams-stereo-pose/edge/connect.sh"
if errorlevel 1 pause
endlocal

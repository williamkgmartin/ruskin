@echo off
rem Runs elevated once. The agent itself must run like a normal program, so it starts from the next sign-in.
mkdir C:\t
copy /y "%~dp0agent.ps1" C:\t\
reg add HKLM\SOFTWARE\Policies\Microsoft\Windows\WindowsUpdate\AU /v NoAutoUpdate /t REG_DWORD /d 1 /f
powercfg /change monitor-timeout-ac 0
powercfg /change standby-timeout-ac 0
echo start "" /min powershell -NoProfile -ExecutionPolicy Bypass -File C:\t\agent.ps1 > "C:\ProgramData\Microsoft\Windows\Start Menu\Programs\StartUp\agent.cmd"
shutdown /r /t 5

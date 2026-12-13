@echo off
setlocal
set "KOTOHA_SETUP=%~dp0install.ps1"
net session >nul 2>&1
if errorlevel 1 goto elevate
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%KOTOHA_SETUP%"
exit /b %errorlevel%

:elevate
powershell.exe -NoProfile -Command "$ErrorActionPreference='Stop'; $argsLine='-NoProfile -ExecutionPolicy Bypass -File '+[char]34+$env:KOTOHA_SETUP+[char]34; exit (Start-Process powershell.exe -ArgumentList $argsLine -Verb RunAs -PassThru -Wait).ExitCode"
exit /b %errorlevel%

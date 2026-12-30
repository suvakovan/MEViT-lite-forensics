@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0installer\windows\build_installer.ps1" %*
exit /b %ERRORLEVEL%

@echo off
cd /d "%~dp0"
where python >nul 2>nul
if errorlevel 1 (py start.py) else (python start.py)
pause

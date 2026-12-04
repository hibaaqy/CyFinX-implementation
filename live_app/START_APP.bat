@echo off
cd /d "%~dp0"
where py >nul 2>&1
if %errorlevel%==0 (
  py -3 app\web_server.py
) else (
  python app\web_server.py
)
if errorlevel 1 pause

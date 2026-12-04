@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run setup.bat first.
    pause
    exit /b 1
)
rem Results are also saved to logs\report.md. The logs folder is not uploaded to GitHub.
if not exist logs mkdir logs
".venv\Scripts\python.exe" report.py --out logs\report.md %*
if errorlevel 1 (
    echo.
    echo No face DB yet? Register a face with run.bat first,
    echo or try: report.bat --db team-test\faces.sqlite3
    pause
    exit /b 1
)
echo.
echo Saved: logs\report.md
pause

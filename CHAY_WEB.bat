@echo off
chcp 65001 >nul
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" app\main.py %*
) else (
    python app\main.py %*
)

if errorlevel 1 (
    echo.
    echo [LOI] Khong khoi chay duoc ung dung Web DA-14.
    echo Neu day la may moi, hay cai thu vien bang lenh:
    echo     pip install -r requirements.txt
    echo.
    pause
)

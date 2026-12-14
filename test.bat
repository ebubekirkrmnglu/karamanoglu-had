@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo [HATA] Once install.bat calistirin.
  pause
  exit /b 1
)
call ".venv\Scripts\activate.bat"
set QT_QPA_PLATFORM=offscreen
set CFD_VIEWER=matplotlib
python -m pytest -q tests
echo.
echo Cikis kodu: %errorlevel%
pause

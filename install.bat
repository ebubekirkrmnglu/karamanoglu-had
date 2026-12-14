@echo off
setlocal
cd /d "%~dp0"
echo ==== CFD Platform kurulum ====
set PYCMD=
where py >nul 2>nul && set PYCMD=py -3
if "%PYCMD%"=="" (where python >nul 2>nul && set PYCMD=python)
if "%PYCMD%"=="" (
  echo [HATA] Python bulunamadi. https://www.python.org/downloads/ adresinden Python 3.10-3.12 kurun
  echo        ve kurulumda "Add python.exe to PATH" secenegini isaretleyin.
  pause
  exit /b 1
)
%PYCMD% --version
if not exist ".venv\Scripts\python.exe" (
  echo Sanal ortam olusturuluyor...
  %PYCMD% -m venv .venv
  if errorlevel 1 ( echo [HATA] venv olusturulamadi. & pause & exit /b 1 )
)
call ".venv\Scripts\activate.bat"
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
if errorlevel 1 (
  echo [HATA] Bagimliliklar kurulamadi. Internet baglantinizi ve Python surumunu ^(3.10-3.12 onerilir^) kontrol edin.
  pause
  exit /b 1
)
echo.
echo Kurulum tamam. Calistirmak icin Baslat.bat dosyasina cift tiklayin.
pause

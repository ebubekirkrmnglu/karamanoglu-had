@echo off
setlocal EnableExtensions
title CFD Platform - EBUBEKIR KARAMANOGLU
rem ===================================================================
rem  CFD Platform - TEK TIKLA BASLAT
rem  Ilk calistirmada Python sanal ortamini kurar (internet gerekir,
rem  birkac dakika surer), sonra uygulamayi acar. Sonraki acilislar hizlidir.
rem ===================================================================
cd /d "%~dp0"

rem --- RAR icinden calistirma kontrolu (en sik hata) -----------------
set "HERE=%~dp0"
set "INARC="
if not "%HERE:Rar$=%"=="%HERE%" set "INARC=1"
if not "%HERE:\Temp\=%"=="%HERE%" set "INARC=1"
if defined INARC (
  echo [HATA] Uygulama RAR arsivinin icinden calistiriliyor.
  echo        Once arsivi bir klasore cikarin ^(sag tik ^> "Buraya ayikla"^),
  echo        sonra cikan klasordeki Baslat.bat dosyasina cift tiklayin.
  echo.
  pause
  exit /b 1
)

if not exist logs mkdir logs

rem --- Sanal ortam saglam mi? --------------------------------------
set "VPY=.venv\Scripts\python.exe"
if exist "%VPY%" (
  "%VPY%" -c "import PySide6, numpy, scipy, matplotlib, meshio, psutil" >nul 2>nul
  if errorlevel 1 (
    echo Sanal ortam eksik veya bozuk, yeniden kuruluyor...
    rmdir /s /q .venv
  )
)

if not exist "%VPY%" (
  call :install
  if errorlevel 1 goto :fail_install
)

rem --- Uygulamayi ac -------------------------------------------------
echo CFD Platform aciliyor...
"%VPY%" main.py %* 2> "logs\son_hata.txt"
if errorlevel 1 (
  echo.
  echo [HATA] Uygulama hata ile kapandi. Hata ciktisi:
  echo -------------------------------------------------------------
  type "logs\son_hata.txt"
  echo -------------------------------------------------------------
  echo Bu metin logs\son_hata.txt dosyasinda. Ayrintili log:
  echo %USERPROFILE%\.cfdplatform\logs\cfdplatform.log
  echo Bu iki dosyayi gonderirseniz sorunu bulabilirim.
  echo.
  pause
  exit /b 1
)
exit /b 0

rem ===================================================================
:install
echo ==== Ilk kurulum ====
set "PYCMD="
rem Uyumlu Python surumunu sec (3.12 > 3.11 > 3.10 > 3.13)
for %%V in (3.12 3.11 3.10 3.13) do (
  if not defined PYCMD (
    py -%%V -c "import sys" >nul 2>nul && set "PYCMD=py -%%V"
  )
)
if not defined PYCMD (
  python -c "import sys; sys.exit(0 if (3,10)<=sys.version_info[:2]<=(3,13) else 1)" >nul 2>nul && set "PYCMD=python"
)
if not defined PYCMD (
  echo [HATA] Uygun Python bulunamadi ^(3.10 - 3.13 gerekli^).
  echo        https://www.python.org/downloads/ adresinden Python 3.12 kurun ve
  echo        kurulumda "Add python.exe to PATH" kutusunu isaretleyin.
  echo        Sonra Baslat.bat dosyasina tekrar cift tiklayin.
  exit /b 1
)
echo Kullanilan Python:
%PYCMD% --version
echo Sanal ortam olusturuluyor...
%PYCMD% -m venv .venv
if errorlevel 1 exit /b 1
"%VPY%" -m pip install --upgrade pip
echo Paketler kuruluyor ^(PySide6, numpy, scipy, pyvista ...^). Bu birkac dakika surebilir...
"%VPY%" -m pip install -r requirements.txt > "logs\kurulum.txt" 2>&1
if errorlevel 1 (
  type "logs\kurulum.txt" | more
  rmdir /s /q .venv
  exit /b 1
)
echo Kurulum tamam.
exit /b 0

:fail_install
echo.
echo [HATA] Kurulum tamamlanamadi. Internet baglantisini kontrol edin.
echo        Kurulum ciktisi: logs\kurulum.txt
echo.
pause
exit /b 1

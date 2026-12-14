@echo off
rem Arayuzsuz calistirma (cok buyuk mesh'ler icin): GUI mesh'i yuklemez/gostermez, C++ cekirdek .su2 mesh dosyasini kendisi okur.
rem Kullanim:  run_solver.bat  case.cfdcase.json  cikti_klasoru  [cekirdek_sayisi]
rem Case dosyasini GUI'de KUCUK bir mesh ile (ayni patch isimleri ve ayni sira!) hazirlayin, sonra json icindeki "mesh" > "path" alanini buyuk .su2 dosyasina cevirin.
cd /d "%~dp0"
if "%~2"=="" ( echo Kullanim: run_solver.bat case.cfdcase.json cikti_klasoru & exit /b 1 )
if not exist ".venv\Scripts\python.exe" ( echo [HATA] Once install.bat calistirin. & exit /b 1 )
call ".venv\Scripts\activate.bat"
set PYTHONUTF8=1
python -m cfd.solver.run --case "%~1" --out "%~2" --engine cpp
echo Cikis kodu: %errorlevel%

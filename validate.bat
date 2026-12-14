@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" ( echo [HATA] Once install.bat calistirin. & pause & exit /b 1 )
call ".venv\Scripts\activate.bat"
echo Dogrulama benchmarklari calisiyor (birkac dakika surer)...
python -m cfd.validation.run_all
echo Spalart-Allmaras dogrulamasi (duz levha + NACA 0012, C++ motoru; 10-20 dakika)...
python -m cfd.validation.run_all --sa
echo k-epsilon / k-omega / SST dogrulamasi (duz levha + NACA 0012; 1-2 saat)...
python -m cfd.validation.run_all --rans
echo.
echo Sonuclar: docs\VALIDATION_RESULTS.md, docs\VALIDATION_RESULTS_SA.md, docs\VALIDATION_RESULTS_RANS.md
pause

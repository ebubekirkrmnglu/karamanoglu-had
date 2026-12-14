@echo off
rem Visual Studio build (open "x64 Native Tools Command Prompt for VS" first).  NOT tested by the author - please report problems.
cd /d "%~dp0"
if not exist ..\bin mkdir ..\bin
cl /nologo /EHsc /O2 /std:c++17 /openmp /DNDEBUG src\main.cpp /Fe:..\bin\cfdsolve.exe psapi.lib
if errorlevel 1 ( echo [HATA] derleme basarisiz & exit /b 1 )
echo Tamam: ..\bin\cfdsolve.exe

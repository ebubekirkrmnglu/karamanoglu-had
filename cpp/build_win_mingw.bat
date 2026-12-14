@echo off
rem MSYS2/MinGW-w64 (UCRT64 or MINGW64 shell tools in PATH, posix thread model).
cd /d "%~dp0"
if not exist ..\bin mkdir ..\bin
g++ -O3 -std=c++17 -fopenmp -DNDEBUG -static -static-libgcc -static-libstdc++ -o ..\bin\cfdsolve.exe src\main.cpp -lpsapi
if errorlevel 1 ( echo [HATA] derleme basarisiz & exit /b 1 )
echo Tamam: ..\bin\cfdsolve.exe

@echo off
rem PyInstaller ile tek klasorlu EXE uretir (dist\CFDPlatform\CFDPlatform.exe)
cd /d "%~dp0\.."
if not exist ".venv\Scripts\python.exe" ( echo Once install.bat calistirin. & pause & exit /b 1 )
call ".venv\Scripts\activate.bat"
python -m pip install -r requirements-build.txt
pyinstaller --noconfirm --clean --name CFDPlatform --windowed ^
  --collect-all pyvista --collect-all pyvistaqt --collect-all vtkmodules --collect-submodules meshio --collect-submodules cfd ^
  --hidden-import numba --hidden-import h5py ^
  --add-binary "bin\cfdsolve.exe;bin" ^
  main.py
echo.
echo Bitti: dist\CFDPlatform\CFDPlatform.exe
echo NOT: EXE paketi bu projede Windows uzerinde test EDILMEMISTIR; sorun olursa run_cfd.bat kullanin.
pause

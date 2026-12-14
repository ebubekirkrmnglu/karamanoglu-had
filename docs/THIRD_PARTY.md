# Üçüncü taraf bileşenler

Hiçbiri bu depoya kopyalanmamıştır; `pip` ile kurulur. Lisanslar ilgili projelerin kendi sitelerinde geçerlidir.

| Paket | Kullanım | Lisans (genel bilgi) |
|---|---|---|
| NumPy, SciPy | sayısal hesap, seyrek matrisler | BSD-3 |
| Numba | JIT (Aşama 2+) | BSD-2 |
| PySide6 (Qt for Python) | GUI | LGPLv3 / ticari |
| PyVista, pyvistaqt, VTK | 3B görselleştirme | MIT / BSD-3 |
| meshio | Gmsh/VTK okuma-yazma | MIT |
| h5py | CGNS (HDF5) okuma | BSD-3 |
| Matplotlib | grafik, 2B yedek görüntüleyici | PSF/BSD tarzı |
| psutil | kaynak algılama | BSD-3 |
| PyInstaller (opsiyonel) | EXE paketleme | GPLv2 + bootloader istisnası |

PySide6 LGPL gereği: dinamik bağlantı kullanılır, Qt kütüphaneleri değiştirilmemiştir. Dağıtımdan önce güncel lisans
metinlerini doğrulayın. Bu yazılım OpenFOAM, SU2 veya ANSYS kodu içermez.

## C++ çekirdek (`cpp/`)
Harici kütüphane kullanmaz (yalnızca C++17 standart kütüphanesi ve OpenMP). `bin/cfdsolve.exe` mingw-w64 (GCC 13, posix thread modeli) ile
**statik** bağlanmıştır: libstdc++/libgcc/libgomp/winpthreads çalışma zamanı kütüphaneleri GCC Runtime Library Exception (GPLv3 + istisna) ve
winpthreads (MIT/ZPL) lisanslarıyla gömülüdür. Dağıtımdan önce güncel lisans metinlerini doğrulayın.

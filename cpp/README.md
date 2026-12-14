# C++ solver core (`cfdsolve`)

Header-only C++17, OpenMP, no external libraries. Reads `mesh.bin` + `case.txt` written by `cfd/solver/cpp_backend.py`.

Status (v0.5): incompressible SIMPLE/SIMPLEC, laminar (2-D validated, 3-D experimental) and Spalart-Allmaras (2-D validated against NASA TMR
flat plate and NACA 0012, 3-D experimental); farfield BC; Venkatakrishnan-limited linear upwind; wall forces / surface output.
k-epsilon / SST, compressible flow, MPI: planned.

Prebuilt: `../bin/cfdsolve.exe` (Windows x64, static, cross-compiled with mingw-w64 and run under Wine only - **not run on a real Windows machine by the author**)
and `../bin/cfdsolve` (Linux x64). Rebuild:
- Windows MSYS2/MinGW: `build_win_mingw.bat`      - Windows Visual Studio: `build_win_msvc.bat` (untested)
- Linux/macOS: `./build_linux.sh` or `cmake -S . -B build && cmake --build build`

Files: `src/mesh.hpp` (mesh + CSR pattern) | `src/linalg.hpp` (SpMV, BiCGStab, aggregation-AMG + PCG) | `src/incompressible.hpp` (SIMPLE, SA, forces) |
`src/walldist.hpp` (exact wall distance, k-d tree) | `src/vtu.hpp` (VTU writer, base64) | `src/su2mesh.hpp` (direct SU2 reader) |
`src/settings.hpp` | `src/main.cpp` (protocol: @INFO/@ITER/@DONE/@ERROR on stdout; run/pause/stop via the --control file).
Outputs: fields.bin (+ nuTilde, mu_t, wall_distance), surface.csv (wall faces: p, tau_w, d_n, y+), result.vtu, cpp_restart.bin.
Run by hand: `cfdsolve --data DIR --out DIR [--threads N] [--restart cpp_restart.bin]`.

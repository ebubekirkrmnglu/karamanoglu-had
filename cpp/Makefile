# Linux/macOS quick build:  make          (needs g++ with OpenMP)
# Windows cross build:      make win      (needs mingw-w64 posix toolchain)
CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -fopenmp -Wall -Wextra -DNDEBUG
SRC = src/main.cpp $(wildcard src/*.hpp) $(wildcard src/*.inc)

../bin/cfdsolve: $(SRC)
	@mkdir -p ../bin
	$(CXX) $(CXXFLAGS) -o $@ src/main.cpp

win: $(SRC)
	@mkdir -p ../bin
	x86_64-w64-mingw32-g++-posix -O3 -std=c++17 -fopenmp -DNDEBUG -static -static-libgcc -static-libstdc++ -o ../bin/cfdsolve.exe src/main.cpp -lpsapi

clean:
	rm -f ../bin/cfdsolve ../bin/cfdsolve.exe

CXX ?= g++
NVCC ?= nvcc
CPPFLAGS ?=
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -Wpedantic
OMPFLAGS ?= -fopenmp
NVCCFLAGS ?= -O3 -std=c++17
LDLIBS ?= -lfftw3 -lsqlite3

.PHONY: all cpu cuda test test-cuda clean
all: cpu
cpu: bin/pp pp
cuda: bin/pp-cuda pp-cuda

bin build:
	mkdir -p $@

bin/pp: src/genealogy.cpp src/genealogy.h src/evolution.h src/main.cpp src/neighborhood.h src/simulation.h src/gpu_pacing.h src/experiment.cpp src/experiment.h MBF/landscape_modif.cpp MBF/landscape.h | bin
	python3 tools/archive_binary.py $@
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(OMPFLAGS) src/main.cpp src/experiment.cpp src/genealogy.cpp MBF/landscape_modif.cpp -o $@ $(LDLIBS)

pp: bin/pp
	ln -sfn bin/pp $@

build/main.cuda.o: src/evolution.h src/genealogy.h src/main.cpp src/neighborhood.h src/simulation.h src/gpu_pacing.h src/experiment.h MBF/landscape.h | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(OMPFLAGS) -DPP_CUDA -c src/main.cpp -o $@

build/cuda_backend.o: src/evolution.h src/genealogy.h src/cuda_backend.cu src/simulation.h src/gpu_pacing.h | build
	$(NVCC) $(CPPFLAGS) $(NVCCFLAGS) -DPP_CUDA -c src/cuda_backend.cu -o $@

build/experiment.o: src/genealogy.h src/evolution.h src/experiment.cpp src/experiment.h src/simulation.h | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c src/experiment.cpp -o $@

build/landscape.o: MBF/landscape_modif.cpp MBF/landscape.h | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c MBF/landscape_modif.cpp -o $@

build/genealogy.o: src/genealogy.cpp src/genealogy.h src/evolution.h src/simulation.h | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c src/genealogy.cpp -o $@

bin/pp-cuda: build/genealogy.o build/main.cuda.o build/cuda_backend.o build/experiment.o build/landscape.o | bin
	python3 tools/archive_binary.py $@
	$(NVCC) $(NVCCFLAGS) -Xcompiler=$(OMPFLAGS) $^ -o $@ $(LDLIBS)

pp-cuda: bin/pp-cuda
	ln -sfn bin/pp-cuda $@

build/engine-test: tests/engine.cpp src/neighborhood.h src/simulation.h src/gpu_pacing.h | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -Isrc tests/engine.cpp -o $@

test: cpu build/engine-test
	./build/engine-test
	PYTHONDONTWRITEBYTECODE=1 python3 tests/integration.py ./bin/pp
	PYTHONDONTWRITEBYTECODE=1 python3 tests/generated_terrain.py ./bin/pp
	PYTHONDONTWRITEBYTECODE=1 python3 tests/native_batch.py ./bin/pp
	PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -p 'test_*.py' -v

test-cuda: cuda
	PYTHONDONTWRITEBYTECODE=1 python3 tests/evolution_cuda.py ./bin/pp-cuda
	PYTHONDONTWRITEBYTECODE=1 python3 tests/radial_cuda.py ./bin/pp-cuda
	PYTHONDONTWRITEBYTECODE=1 python3 tests/integration.py ./bin/pp-cuda --cuda
	PYTHONDONTWRITEBYTECODE=1 python3 tests/generated_terrain.py ./bin/pp-cuda
	PYTHONDONTWRITEBYTECODE=1 python3 tests/native_batch.py ./bin/pp-cuda --cuda

# Preserve datasets, experiments and executable versions needed for replay.
clean:
	rm -rf build

CXXFLAGS ?= -O3 -march=native -ffp-contract=fast -fno-math-errno
OUT = ../../build
INPUTS = operator.cpp gpu.hpp spectrum.hpp $(wildcard ../../facets/*.hpp ../../surface/*.hpp)
all: $(OUT)/pfft.so $(OUT)/pfftf.so
$(OUT)/pfft.so: $(INPUTS)
	mkdir -p $(OUT)
	$(CXX) $(CXXFLAGS) -std=c++17 -Wall -Wextra -fopenmp -fPIC -shared $< -lfftw3_threads -lfftw3 -o $@
$(OUT)/pfftf.so: $(INPUTS)
	mkdir -p $(OUT)
	$(CXX) $(CXXFLAGS) -std=c++17 -Wall -Wextra -fopenmp -fPIC -shared -DSINGLE $< -lfftw3f_threads -lfftw3f -o $@

.PHONY: all check
check: all
	OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 check.py

CUDA_HOME ?= /usr/local/cuda
NVCC ?= nvcc
ARCH ?= native
.PHONY: cuda check-cuda
cuda: $(OUT)/pfft_cuda.so
$(OUT)/pfft_cuda.o: gpu.cu gpu.hpp direct.cuh near.cuh fold.cuh bricks.hpp
	mkdir -p $(OUT)
	$(NVCC) -std=c++17 -arch=$(ARCH) -O3 -Xcompiler=-fPIC -c $< -o $@
$(OUT)/pfft_cuda.so: $(INPUTS) $(OUT)/pfft_cuda.o $(OUT)/pfft_rad.o
	$(CXX) $(CXXFLAGS) -std=c++17 -Wall -Wextra -fopenmp -fPIC -shared -DSINGLE -DUSE_GPU -DPRISM_CUDA -I$(CUDA_HOME)/include operator.cpp $(OUT)/pfft_cuda.o $(OUT)/pfft_rad.o -lfftw3f_threads -lfftw3f -L$(CUDA_HOME)/lib64 -lcufft -lcudart -o $@
check-cuda: all cuda
	OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 check.py --cuda
$(OUT)/pfft_rad.o: ../../surface/radiation.cu $(wildcard ../../surface/*.hpp) ../../facets/directions.hpp
	mkdir -p $(OUT)
	$(NVCC) -std=c++17 -arch=$(ARCH) -O3 -DPRISM_CUDA -Xcompiler=-fPIC,-fopenmp -c $< -o $@

.PHONY: check-bricks
$(OUT)/reference_fft.o: gpu.cu gpu.hpp direct.cuh near.cuh fold.cuh bricks.hpp
	mkdir -p $(OUT)
	$(NVCC) -std=c++17 -arch=$(ARCH) -O3 -Dcreate_gpu=create_dense -c $< -o $@
check-bricks: $(OUT)/reference_fft.o
	$(MAKE) -C ../.. build/brick_fft.o ARCH=$(ARCH)
	$(CXX) -std=c++17 -O3 check_bricks.cpp $< $(OUT)/brick_fft.o -L$(CUDA_HOME)/lib64 -lcufft -lcudart -o $(OUT)/check_bricks
	$(OUT)/check_bricks

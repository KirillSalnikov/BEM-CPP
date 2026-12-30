CXX ?= g++
FC = gfortran
CXXFLAGS ?= -O3 -march=native -ffp-contract=fast -fno-math-errno -fno-trapping-math
FFLAGS ?= -O3 -march=native
# All LAPACK/BLAS calls use LP64 (32-bit indices).
ifeq ($(origin BLAS),undefined)
BLAS := $(shell pkg-config --libs openblas 2>/dev/null)
ifeq ($(strip $(BLAS)),)
ifneq ($(wildcard $(CONDA_PREFIX)/lib/libopenblas.so),)
BLAS := -L$(CONDA_PREFIX)/lib -Wl,-rpath,$(CONDA_PREFIX)/lib -lopenblas
else
BLAS := -llapack -lblas
endif
endif
endif
BUILD ?= build
MSTM := vendor/iitm/mstm
SO3 := $(MSTM)/so3_recurrences.f90 $(MSTM)/so3_average.f90 vendor/iitm/compact_so3.f90
.PHONY: all
all: cpu
$(BUILD):
	mkdir -p $@
$(BUILD)/prism: surface/main.cpp $(wildcard surface/*.hpp) $(BUILD)/angular.o | $(BUILD)
	$(CXX) $(CXXFLAGS) -std=c++17 -fopenmp -Wall -Wextra $< $(BUILD)/angular.o $(BLAS) -o $@
$(BUILD)/compact_so3: $(SO3) | $(BUILD)
	$(FC) $(FFLAGS) -fopenmp -cpp -DIITM_BLAS_SO3 -ffree-line-length-none -J$(BUILD) $^ $(BLAS) -o $@

NVCC ?= nvcc
ARCH ?= native
NVCC_ARCH ?= -arch=$(ARCH)
CUDA_HOME ?= /usr/local/cuda
CUDA_CPPFLAGS ?= -I$(CUDA_HOME)/include
CUDA_LIBS ?= -L$(CUDA_HOME)/lib64 -lcusolver -lcublas -lcudart
.PHONY: cuda
cuda: $(BUILD)/prism_cuda $(BUILD)/compact_so3
$(BUILD)/assembly.o: surface/assembly.cu surface/illumination.hpp surface/waves.hpp surface/flat.hpp surface/weights.hpp surface/geometry.hpp | $(BUILD)
	$(NVCC) -O3 -std=c++17 $(NVCC_ARCH) -c $< -o $@
$(BUILD)/quarters.o: surface/quarters.cu surface/illumination.hpp surface/waves.hpp surface/flat.hpp surface/weights.hpp surface/geometry.hpp | $(BUILD)
	$(NVCC) -O3 -std=c++17 $(NVCC_ARCH) -c $< -o $@
CUDA_OBJS := $(BUILD)/assembly.o $(BUILD)/angular_cuda.o $(BUILD)/packing.o $(BUILD)/quarters.o $(BUILD)/product.o
$(BUILD)/product.o: surface/product.cu surface/product.hpp surface/weights.hpp surface/geometry.hpp surface/cuda.hpp surface/flat.hpp | $(BUILD)
	$(NVCC) -O3 -std=c++17 $(NVCC_ARCH) -DPRISM_CUDA -Xcompiler=-fopenmp -c $< -o $@
$(BUILD)/check_product_cuda: tests/check_product.cpp $(BUILD)/product.o | $(BUILD)
	$(CXX) $(CXXFLAGS) -std=c++17 -fopenmp -Wall -Wextra -DPRISM_CUDA $(CUDA_CPPFLAGS) $^ $(BLAS) $(CUDA_LIBS) -o $@
$(BUILD)/tensor_projection.o: tests/tensor_projection.cu $(wildcard surface/*.hpp) | $(BUILD)
	$(NVCC) -O3 -std=c++17 $(NVCC_ARCH) -DPRISM_CUDA -Xcompiler=-fopenmp -c $< -o $@
$(BUILD)/tensor_projection: $(BUILD)/tensor_projection.o $(BUILD)/assembly.o | $(BUILD)
	$(CXX) $(CXXFLAGS) -std=c++17 -fopenmp $^ $(BLAS) $(CUDA_LIBS) -o $@
$(BUILD)/prism_cuda: surface/main.cpp $(wildcard surface/*.hpp) $(CUDA_OBJS) | $(BUILD)
	$(CXX) $(CXXFLAGS) -std=c++17 -fopenmp -Wall -Wextra -DPRISM_CUDA $(CUDA_CPPFLAGS) $< $(CUDA_OBJS) $(BLAS) $(CUDA_LIBS) -o $@
$(BUILD)/packing.o: surface/packing.cu $(wildcard surface/*.hpp) | $(BUILD)
	$(NVCC) -O3 -std=c++17 $(NVCC_ARCH) -DPRISM_CUDA -c $< -o $@

$(BUILD)/check_tiles: tests/check_tiles.cpp facets/near_index.hpp $(wildcard surface/*.hpp) | $(BUILD)
	$(CXX) $(CXXFLAGS) -std=c++17 -fopenmp -Wall -Wextra $< -o $@
$(BUILD)/check_exact: tests/check_tiles.cpp facets/near_index.hpp $(wildcard surface/*.hpp) | $(BUILD)
	$(CXX) $(CXXFLAGS) -ffp-contract=off -DPRISM_CHECK_EXACT -std=c++17 -fopenmp -Wall -Wextra $< -o $@
$(BUILD)/check_dense_panel: tests/check_dense_panel.f90 $(filter-out vendor/iitm/compact_so3.f90,$(SO3)) | $(BUILD)
	mkdir -p $(BUILD)/check_so3_mod
	$(FC) $(FFLAGS) -ffp-contract=off -fopenmp -cpp -DIITM_BLAS_SO3 -ffree-line-length-none -J$(BUILD)/check_so3_mod $(filter-out vendor/iitm/compact_so3.f90,$(SO3)) $< $(BLAS) -o $@
.PHONY: check check-gpu check-exact check-column-gpu
check-exact: $(BUILD)/check_exact $(BUILD)/check_dense_panel
	$(BUILD)/check_exact
	OPENBLAS_NUM_THREADS=1 $(BUILD)/check_dense_panel
check: cpu $(BUILD)/check_tiles $(BUILD)/attribution
	$(BUILD)/check_tiles
	OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m pytest -q tests --ignore=tests/test_gpu.py
check-gpu: cpu cuda $(BUILD)/check_product_cuda $(BUILD)/check_tensor_cuda
	$(BUILD)/check_product_cuda
	$(BUILD)/check_tensor_cuda
	OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 BEM_TEST_CUDA=1 python3 -m pytest -q -s tests/test_gpu.py

$(BUILD)/angular.o: surface/angular.cpp surface/angular.hpp surface/waves.hpp surface/geometry.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -std=c++17 -fopenmp -Wall -Wextra -c $< -o $@
$(BUILD)/attribution: surface/attribution.cpp surface/column_tag.hpp surface/angular.hpp surface/waves.hpp surface/geometry.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -std=c++17 -fopenmp -Wall -Wextra $< $(BLAS) -o $@
$(BUILD)/angular_cuda.o: surface/angular.cpp $(wildcard surface/*.hpp) | $(BUILD)
	$(NVCC) -O3 -std=c++17 $(NVCC_ARCH) -DPRISM_CUDA --extended-lambda -Xcompiler=-fopenmp -x cu -c $< -o $@
$(BUILD)/post: surface/post.cpp $(BUILD)/angular.o $(wildcard surface/*.hpp) | $(BUILD)
	$(CXX) $(CXXFLAGS) -std=c++17 -fopenmp -Wall -Wextra $< $(BUILD)/angular.o $(BLAS) -o $@
$(BUILD)/post_cuda: surface/post.cpp $(BUILD)/angular_cuda.o $(BUILD)/packing.o $(wildcard surface/*.hpp) | $(BUILD)
	$(CXX) $(CXXFLAGS) -std=c++17 -fopenmp -Wall -Wextra -DPRISM_CUDA $(CUDA_CPPFLAGS) $< $(BUILD)/angular_cuda.o $(BUILD)/packing.o $(BLAS) $(CUDA_LIBS) -o $@

$(BUILD)/backscatter: surface/backscatter.cu $(wildcard surface/*.hpp) | $(BUILD)
	$(CXX) $(CXXFLAGS) -std=c++17 -fopenmp -Wall -Wextra -x c++ $< -x none $(BLAS) -o $@
$(BUILD)/backscatter_cuda.o: surface/backscatter.cu $(wildcard surface/*.hpp) | $(BUILD)
	$(NVCC) -O3 -std=c++17 $(NVCC_ARCH) -DPRISM_CUDA -Xcompiler=-fopenmp -c $< -o $@
$(BUILD)/backscatter_cuda: $(BUILD)/backscatter_cuda.o $(BUILD)/assembly.o $(BUILD)/product.o | $(BUILD)
	$(CXX) $(CXXFLAGS) -std=c++17 -fopenmp $^ $(BLAS) $(CUDA_LIBS) -o $@

$(BUILD)/fixed: surface/fixed.cpp facets/directions.hpp $(wildcard surface/*.hpp) | $(BUILD)
	$(CXX) $(CXXFLAGS) -std=c++17 -fopenmp -Wall -Wextra $< $(BLAS) -o $@
$(BUILD)/radiation.o: surface/radiation.cu facets/directions.hpp $(wildcard surface/*.hpp) | $(BUILD)
	$(NVCC) -O3 -std=c++17 $(NVCC_ARCH) -DPRISM_CUDA -Xcompiler=-fopenmp -c $< -o $@
$(BUILD)/panel_radiation.o: surface/panel_radiation.cu facets/directions.hpp $(wildcard surface/*.hpp) | $(BUILD)
	$(NVCC) -O3 -std=c++17 $(NVCC_ARCH) -DPRISM_CUDA -Xcompiler=-fopenmp -c $< -o $@
$(BUILD)/stream_traces.o: surface/stream_traces.cu $(wildcard surface/*.hpp) | $(BUILD)
	$(NVCC) -O3 -std=c++17 $(NVCC_ARCH) -DPRISM_CUDA -Xcompiler=-fopenmp -c $< -o $@
$(BUILD)/fixed_cuda: surface/fixed.cpp facets/directions.hpp $(wildcard surface/*.hpp) $(BUILD)/assembly.o $(BUILD)/product.o $(BUILD)/quarters.o $(BUILD)/radiation.o $(BUILD)/panel_radiation.o $(BUILD)/stream_traces.o | $(BUILD)
	$(CXX) $(CXXFLAGS) -std=c++17 -fopenmp -Wall -Wextra -DPRISM_CUDA $(CUDA_CPPFLAGS) $< $(BUILD)/assembly.o $(BUILD)/product.o $(BUILD)/quarters.o $(BUILD)/radiation.o $(BUILD)/panel_radiation.o $(BUILD)/stream_traces.o $(BLAS) $(CUDA_LIBS) -lcufft -o $@

# Unified v2 builds. CUDA adds a GPU factorization and projection backend.
.PHONY: cpu
cpu: $(BUILD)/prism $(BUILD)/compact_so3 $(BUILD)/fixed $(BUILD)/backscatter $(BUILD)/post $(BUILD)/facets $(BUILD)/far
cuda: cpu $(BUILD)/fixed_cuda $(BUILD)/backscatter_cuda $(BUILD)/post_cuda $(BUILD)/facets_cuda $(BUILD)/facets_mlfma
$(BUILD)/far: surface/far.cpp surface/waves.hpp surface/geometry.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -std=c++17 -fopenmp -Wall -Wextra $< -o $@
FACETS := facets/solve.cpp $(wildcard facets/*.hpp) $(wildcard surface/*.hpp)
$(BUILD)/facets: $(FACETS) | $(BUILD)
	$(CXX) $(CXXFLAGS) -std=c++17 -fopenmp -Wall -Wextra $< $(BLAS) -o $@
$(BUILD)/triangles.o: facets/device.cu $(wildcard facets/*.cuh) $(wildcard facets/*.hpp) $(wildcard surface/*.hpp) | $(BUILD)
	$(NVCC) -O3 -std=c++17 $(NVCC_ARCH) -DPRISM_CUDA -Xcompiler=-fopenmp -c $< -o $@
$(BUILD)/check_tensor_cuda: tests/check_tensor.cpp facets/tensor_lu.hpp $(wildcard surface/*.hpp) $(BUILD)/fast_update.o $(BUILD)/triangles.o | $(BUILD)
	$(CXX) $(CXXFLAGS) -std=c++17 -fopenmp -Wall -Wextra -DPRISM_CUDA $(CUDA_CPPFLAGS) $< $(BUILD)/fast_update.o $(BUILD)/triangles.o $(BLAS) $(CUDA_LIBS) -o $@
$(BUILD)/fast_update.o: facets/fast_update.cu | $(BUILD)
	$(NVCC) -O3 -std=c++17 $(NVCC_ARCH) -c $< -o $@
$(BUILD)/facets_cuda: $(FACETS) $(BUILD)/assembly.o $(BUILD)/radiation.o $(BUILD)/triangles.o $(BUILD)/fast_update.o | $(BUILD)
	$(CXX) $(CXXFLAGS) -std=c++17 -fopenmp -Wall -Wextra -DPRISM_CUDA $(CUDA_CPPFLAGS) $< $(BUILD)/assembly.o $(BUILD)/radiation.o $(BUILD)/triangles.o $(BUILD)/fast_update.o $(BLAS) $(CUDA_LIBS) -o $@

# Optional hybrid Krylov binary. Regular CUDA builds have no FFTW dependency.
PFFT := experiments/pfft
$(BUILD)/triangles_pfft.o: facets/device.cu $(wildcard facets/*.cuh facets/*.hpp surface/*.hpp $(PFFT)/*.hpp) | $(BUILD)
	$(NVCC) -O3 -std=c++17 $(NVCC_ARCH) -DPRISM_CUDA -DPRISM_PFFT -Xcompiler=-fopenmp -c $< -o $@
$(BUILD)/native_fft.o: $(PFFT)/gpu.cu $(wildcard $(PFFT)/*.cuh $(PFFT)/*.hpp) | $(BUILD)
	$(NVCC) -O3 -std=c++17 $(NVCC_ARCH) -c $< -o $@
$(BUILD)/check_pencils: tests/check_pencils.cpp $(BUILD)/native_fft.o | $(BUILD)
	$(CXX) $(CXXFLAGS) -std=c++17 -Wall -Wextra $^ $(CUDA_LIBS) -lcufft -o $@
check-column-gpu: $(BUILD)/column_fft $(BUILD)/check_pencils $(BUILD)/check_product_cuda cpu
	$(BUILD)/check_pencils
	$(BUILD)/check_product_cuda
	OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 BEM_TEST_CUDA=1 python3 -m pytest -q tests/test_gpu.py -k 'fixed_column_krylov or column_krylov_refuses'
$(BUILD)/facets_pfft: $(FACETS) $(PFFT)/native.cpp $(BUILD)/assembly.o $(BUILD)/radiation.o $(BUILD)/triangles_pfft.o $(BUILD)/fast_update.o $(BUILD)/native_fft.o | $(BUILD)
	$(CXX) $(CXXFLAGS) -std=c++17 -fopenmp -Wall -Wextra -DPRISM_CUDA -DPRISM_PFFT $(CUDA_CPPFLAGS) $< $(PFFT)/native.cpp $(filter %.o,$^) $(BLAS) $(CUDA_LIBS) -lcufft -lfftw3f_threads -lfftw3f -o $@

$(BUILD)/brick_fft.o: $(PFFT)/gpu.cu $(wildcard $(PFFT)/*.cuh $(PFFT)/*.hpp) | $(BUILD)
	$(NVCC) -DPRISM_MULTILEVEL -O3 -std=c++17 $(NVCC_ARCH) -c $< -o $@
$(BUILD)/facets_bricks: $(FACETS) $(PFFT)/native.cpp $(BUILD)/assembly.o $(BUILD)/radiation.o $(BUILD)/triangles_pfft.o $(BUILD)/fast_update.o $(BUILD)/brick_fft.o | $(BUILD)
	$(CXX) -DPRISM_MULTILEVEL $(CXXFLAGS) -std=c++17 -fopenmp -Wall -Wextra -DPRISM_CUDA -DPRISM_PFFT $(CUDA_CPPFLAGS) $< $(PFFT)/native.cpp $(filter %.o,$^) $(BLAS) $(CUDA_LIBS) -lcufft -lfftw3f_threads -lfftw3f -o $@

$(BUILD)/triangles_ml.o: facets/device.cu $(wildcard facets/*.cuh facets/*.hpp surface/*.hpp experiments/mlfma/*.hpp experiments/mlfma/*.cuh) | $(BUILD)
	$(NVCC) -O3 -std=c++17 $(NVCC_ARCH) -DPRISM_CUDA -DPRISM_MLFMA -Xcompiler=-fopenmp -c $< -o $@
$(BUILD)/facets_mlfma: $(FACETS) $(BUILD)/assembly.o $(BUILD)/radiation.o $(BUILD)/triangles_ml.o $(BUILD)/fast_update.o | $(BUILD)
	$(CXX) $(CXXFLAGS) -std=c++17 -fopenmp -Wall -Wextra -DPRISM_CUDA -DPRISM_MLFMA $(CUDA_CPPFLAGS) $< $(filter %.o,$^) $(BLAS) $(CUDA_LIBS) -o $@

# Optional pFFT on the same product quadrature as the D6h direct solver.
$(BUILD)/column_fft.o: surface/column_fft.cu $(wildcard surface/column*.cuh surface/*.hpp facets/*.hpp facets/*.cuh $(PFFT)/*.hpp) | $(BUILD)
	$(NVCC) -O3 -std=c++17 $(NVCC_ARCH) -DPRISM_CUDA -DPRISM_PFFT -Xcompiler=-fopenmp -c $< -o $@
$(BUILD)/column_fft: $(BUILD)/column_fft.o $(PFFT)/native.cpp $(BUILD)/product.o $(BUILD)/native_fft.o $(BUILD)/radiation.o | $(BUILD)
	$(CXX) $(CXXFLAGS) -std=c++17 -fopenmp -Wall -Wextra -DPRISM_CUDA -DPRISM_PFFT $(CUDA_CPPFLAGS) $^ $(BLAS) $(CUDA_LIBS) -lcufft -lfftw3f_threads -lfftw3f -o $@

# Muller solver at ka=80 and ref=7

The measured case is the SciIce hexagonal column with height / width across flats 1.6495721976846451, refractive index 1.3116 and vacuum wavelength 0.532 µm. The calculation uses 4,552,704 complex surface unknowns, L=137, C6 rotation and reflection sectors, a current residual tolerance of 2×10⁻⁶ and analytical orientation averaging.

## GPU measurements and time estimates

Four packets on the RTX 3090 Ti took 515.00, 452.15, 343.61 and 380.23 seconds after 650.84 seconds of worker setup. All 28 independent reference columns passed. The largest relative column error was 6.76×10⁻⁵. These measurements precede the new CPU checker kernels. [Packet measurements](gpu_baseline.json)

With the same CPU replay inputs, storage changes and the new angular transfer, vector M2L and tangential leaf kernels reduced the average time of a complete FP64 check from 35.60 to 13.00 seconds with a 14 GiB memory limit, and from 30.19 to 12.08 seconds with a 20 GiB limit. Each run passed two smooth and two random requests, covering two distinct input vectors. The largest relative error over the complete native output was 1.45×10⁻¹². The measurements include both socket transfers. [14 GiB replay](../ka80_tangent_leaves_20261130/pressure14.json) · [20 GiB replay](../ka80_tangent_leaves_20261130/pressure20.json)

Applying these CPU savings to the observed check counts gives **6.58–6.89 days from the first column** with prepared geometry, or **6.15–6.44 days from the existing checkpoint**. These projections assume uninterrupted GPU access. Simultaneous GPU solving can change CPU timing. [Model and assumptions](../ka80_tangent_leaves_20261130/report.json)

## Building and checking the kernels

Build the worker with the CUDA configuration described in the main README. The optional native incident-field packet library is built with `make bin/libtmatrix_packet.so`. For this case the worker supports two host-memory settings:

- `BEM_TMATRIX_PACK_HOST_CORRECTION=1` stores repeated FP64 coefficient triples once. The 132,028,224 entries on this grid used 8,058 unique triples and saved 6.15 GiB. [Bitwise validation](../ka80_native_packed_20261130/host.json)
- `BEM_SECTOR_RELEASE_CHECK_BASIS=1` releases the Arnoldi basis after updating the solution and recycle space and before checking the residual.

The standalone CPU kernels can be built and their analytic leaf maps checked from the repository root on the tested AVX-512F/FMA host:

```bash
mkdir -p build/ka80
g++ -O3 -std=c++17 -march=native -fcx-limited-range -fopenmp -shared -fPIC \
    benchmarks/ka80_angular_transfer_20261130/angular_transfer.cpp -o build/ka80/angular.so
g++ -O3 -std=c++17 -march=native -fcx-limited-range -fopenmp -shared -fPIC \
    benchmarks/ka80_m2l_20261130/m2l.cpp -o build/ka80/m2l.so
g++ -O3 -std=c++17 -march=native -fcx-limited-range -fopenmp -shared -fPIC \
    benchmarks/ka80_tangent_leaves_20261130/leaf.cpp -o build/ka80/leaf.so
python3 benchmarks/ka80_tangent_leaves_20261130/check_maps.py build/ka80/leaf.so
```

The optional checker service uses NumPy, SciPy with LP64 OpenBLAS, and threadpoolctl. A full replay also requires the prepared native geometry, near-field correction dictionary, face stencils, octrees and reference vectors for this case. Large binary inputs are stored separately. With those inputs available, set `BEM_CPU_ANGULAR_LIBRARY`, `BEM_CPU_M2L_LIBRARY` and `BEM_CPU_TANGENT_LIBRARY` to the corresponding absolute library paths. The service accepts the socket, direct near-field executable, leaf tree and far tree as arguments. The worker connects through `BEM_TMATRIX_FULL_STRICT_SOCKET` and audits the result against its native operator at startup. [Service entry point](../ka80_tangent_leaves_20261130/tangent_service.py) · [Full replay driver](../ka80_native_packed_20261130/pressure.py)

# Muller solver at ka=80 and ref=7

The measured case is the SciIce hexagonal column with height / width across flats 1.6495721976846451, refractive index 1.3116 and vacuum wavelength 0.532 µm. The calculation uses 4,552,704 complex surface unknowns, L=137, C6 rotation and reflection sectors, a current residual tolerance of 2×10⁻⁶ and analytical orientation averaging.

## Earlier GPU measurements and time estimates

For the newer resident FFT measurements, see [the matched packet comparison](#matched-packet-comparison).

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

## Keeping the compressed operator on the GPU

The following settings apply to the BDM1 prism with the prepared FFT assets and the full reference checker. These options are disabled by default. The default streamed operator remains useful when the complete set of coefficients would exceed the available device memory.

| Environment setting | Effect | Conditions |
|---|---|---|
| `BEM_TMATRIX_FFT_KEEP_DEVICE=1` | Compare the independent CPU FP64 operator with the native GPU FMM on the full physical vector, release the native FMM workspace, then upload the packed local correction and immutable FFT panels. | Host sector GMRES, compressed FFT service, full external CPU checker. The worker refuses incompatible modes. The full reference checker must remain available until the worker exits. |
| `BEM_SECTOR_DGKS_PANEL32=1` | Project onto groups of at most 32 basis vectors, keeping the working segment in cache. Repeat the projection when the squared norm falls by at least half. | Sector width ≥ 1024 and at least two previous columns. Small sectors use the original loop. This changes rounding order. |
| `BEM_TMATRIX_ORBIT_PACKET=1` | Evaluate the two sets of 12 signed orbit images together. Reuse each stored integer coefficient for both sets and apply the row scale in FP64. | Full D6h FFT symmetry, restricted local inverse with 16-bit rows. The worker checks both actions at startup and stops if their relative difference exceeds 2×10⁻¹². |
| `BEM_TMATRIX_GPU_ORBIT_ROWS=1` | Apply the short-row inverse to 24 signed orbit images with FP32 cuBLAS and combine the orbit and circulant terms in FP64. | Resident FFT on the matched prism. Only the inner Krylov directions use this path. |
| `BEM_ORBIT_CUDA_TILE=192` | Expand at most 192 blocks at once from 16-bit integers. | Requires the GPU orbit option. Zero expands all blocks. The build checks that at least 1,500 MiB will remain free. |
| `BEM_TMATRIX_FFT_TENSOR=tf32` | Use Triton compensated TF32 products for batches of 6 or 12 right sides. `split` uses two scaled FP16 terms with FP32 accumulation. | Requires compute capability 8.0 or newer, resident direct factor panels and `BEM_TMATRIX_FFT_WIDE_PANELS=both` or `factors`. The default is `none`. |

For the measured rank plan, set `BEM_TMATRIX_FFT_PINNED_BUDGET_MIB=12288` for staging and `BEM_TMATRIX_FFT_WIDE_PANELS=both` for direct products with 6 or 12 right sides. Keep transfer codecs off. Adjacent frequency batches merge only when their tensor shapes, data types and interpolation paths agree. A smaller rank plan or a different geometry needs a fresh accuracy audit. The worker records the flags in the manifest. Use a separate output directory and the audited migration path when switching an existing calculation.

### Reference measurements on the RTX 3090 Ti and Ryzen 9 7950X

The original streamed implementation transferred 7,091,149,560 coefficient bytes per application. On two mixed-sector vectors it took 419 and 435 ms. Keeping the same coefficients resident and using the wide panels took 198 ms on each vector with zero repeated coefficient transfers. The relative change in the action was at most 1.63×10⁻⁷. The complete CPU FP64 action agreed with the native reference on the startup vector to 2.97×10⁻¹³.

### Matched packet comparison

[Measured control records](resident_controls.json) give worker time for the same two independent phase-coded packets. Each covers 12 spherical columns. Time includes both codes, residual checks and radiation. It excludes the one-time setup and driver work between packets.

| First column | Original streaming | Resident FFT | Resident FFT with GPU orbit rows and TF32 products |
|---:|---:|---:|---:|
| 29 | 773.81 s | 519.43 s | 351.20 s |
| 4691 | 712.50 s | 480.65 s | 324.33 s |
| Total | 1,486.31 s | 1,000.08 s | 675.53 s |

The last configuration reduced the combined worker time by 54.5% (2.20×) relative to streaming and by 32.5% (1.48×) relative to the intermediate configuration. Both resident runs used 32-column projection. The last run also used paired CPU orbit evaluation, `BEM_SECTOR_ARNOLDI_FP32=1` and `BEM_ORBIT_CUDA_TILE=192`. These measurements describe the combined changes. The two independent packets were processed separately, so they do not measure the effect of overlapping solver lanes.

On these two packets the largest relative column error for the last configuration was 1.034×10⁻⁵. The largest strict residual on the **coded right sides** was 1.006×10⁻⁶ against the requested 2×10⁻⁶. The compressed operator had a relative action error of 1.085×10⁻⁴ on the startup probe. The precision of the complete CPU operator is checked separately. Neither test establishes convergence in mesh size or multipole order.

On the full startup vector the host preconditioner took 159.8 ms, paired host evaluation took 123.0 ms and the GPU path took 31.9 ms. The GPU path allocated 1.77 GiB and differed from the host reference by 3.34×10⁻⁷ in relative norm. The compressed operator averaged 179.4 ms over 10,093 calls.

### Overlap, storage and restart

For two production packets in flight, use the following settings **in addition to** the prepared resident configuration above.

```bash
export BEM_TMATRIX_HYBRID=1 BEM_TMATRIX_CPU_STRICT=0
export BEM_CIRCULANT_CPU_FFT=0 BEM_CPU_GPU_THREADS=12 BEM_CPU_SOLVER_THREADS=12
```

`BEM_TMATRIX_CPU_STRICT=0` disables the duplicate in-process checker. The separate complete CPU checker at `BEM_TMATRIX_FULL_STRICT_SOCKET` is mandatory. The server verifies its output against the native operator before releasing the native FMM workspace. Both lanes share one GPU owner and serialize transactions on the CPU socket. Keep the recycle budget fixed and lane merging disabled. Verify `external_full_strict`, `paired_external_fft` and `hybrid_batch_capacity` in `operator_metadata.json`.

In the 84-packet production sample, excluding the initial pair, the mean elapsed time between pair completions divided by two was 93.1 seconds per packet. The packets used different numbers of iterations and reused a Krylov subspace. This rate applies to the measured part of the expansion. Summing per-lane solve times would count overlapping work twice.

* Pass `--no-kernel` to `scripts/build_fmm_tmatrix.py` to omit `kernel.npy` when using MSTM or `--no-average`. The default still writes both matrices. The reference SO(3) backend requires the kernel. At `L=137` this saves 21.61 GiB. Keep space for the column checkpoints, `tmatrix.npy` and any temporary averaging files.
* During a solve, create `pause_at_checkpoint` in its output directory. Both submitted packets finish and the driver closes the worker. Check `progress.json` for `state=partial` or `complete`. To resume, remove the marker and repeat the same command with the same operator and output directory.
* A changed binary or solver configuration requires a separate directory and validated migration proof. The independent coded audits are repeated when solver settings change. Keep the old checkpoint until validation succeeds.

Run `make host-symmetry-check` for the CPU paths and `make cuda-orbit-check ARCH=-arch=sm_86` for the GPU comparison on the RTX 3090 Ti. Use `python3 -m pytest -q tests/test_device_panels.py tests/test_spectral_tensor_panels.py tests/test_bounded_spectral_storage.py` for coefficient storage and arithmetic. Use `tests/test_tmatrix_c6.py` and `tests/test_tmatrix_final_assembly.py` for restart and assembly checks.

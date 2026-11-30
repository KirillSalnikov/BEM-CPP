# Changelog

All notable changes to BEM-CPP are documented in this file. The project uses
Semantic Versioning while its public interfaces are stabilizing.

## [1.1.0] - 2026-11-30

- Integrate the GPU Müller worker and CPU Dirac solver with the audited Green kernels and RTX 50 build support from main.
- Publish a three-formulation user manual, a formula-to-source index and hardware recommendations based on matched workloads.
- Report ka80/ref7 packet timings and CPU FP64 checker measurements separately from the projected full T runtime.

- Add `bem solve`, `wizard`, `methods` and `continue`: common physical inputs,
  fixed ZYZ orientation, saved T and analytic SO(3), audited automatic/explicit
  symmetries, transparent initial ref/L selection and process-tree RAM limits.
- Add the experimental CPU Dirac solver, SIMD/batched strict audits, symmetry
  caches, exact-near/FMM sector action and bounded global P1 correction.
- Remove a full correction-matrix copy in sparse projection; map T/kernel
  storage to disk and convert conventions in bounded column tiles.
- Document measured ka20/ka40 tradeoffs and unsupported combinations; no
  universal 1% certificate or large complete-T speedup is inferred from probes.

- Fix CPU-only build recipes that omitted the existing CUDA-header fallback;
  host tests now compile with the repository stubs when CUDA is absent.
- Require SciPy 1.15+ for the T-matrix spherical harmonics; reject the legacy
  near-pole-inaccurate fallback and pin the validated numerical CI environment.
- Make the size-series pilot test independent of free CI disk space while
  retaining an explicit low-disk refusal check.

## [1.0.0] - 2026-11-01

### T matrices and multisize workflow

- Make complete vector T matrices, analytic SO(3) orientation averaging and
  independently validated local size models the main documented workflow.
- Add guarded T-order selection, continuation policies, Taylor/Padé/Loewner
  experiments and reciprocity-based order-extension utilities.
- Extend C6/mirror-aware sector GMRES, recycling, face FFT and circulant
  preconditioners, optional CPU/GPU FP64 overlap, AVX512 host actions and
  checkpoint migration controls. New experimental paths remain opt-in.
- Include experimental host FFT/FMM batching, mapped spectral operations,
  coarse/Ritz initial currents, planar symbols and D6h model actions with
  their correctness tests. Their availability is not a production speed claim.

### Research manual and evidence

- Replace the main manual with a Russian T-matrix/multisize guide and retain
  the previous fixed-orientation guide as an archive.
- Publish portable summaries, provenance hashes, Mueller CSV data and figures
  for size/order convergence, six particle shapes, mesh sensitivity,
  interpolation holdouts, tolerance studies, reciprocal extension and
  coherent/incoherent MBS-fast comparisons at ka=40.
- Report the complete 8448-column ka=40 result. The recorded 10.43 hours is
  the final resumed segment after importing 2412 columns, not cold total time.
- Distinguish the validated ka=10..12 multisize family (aspect 1) from the
  ka=40 column (aspect 10/7), and truncation errors from surface errors.
- Provide reproducible summary-figure and Markdown-to-PDF generators.

### Validation scope

- Execute every registered native host check and add host FFT/Taylor/OSRC/D6h
  checks to CI. Make preparation tests independent of machine load while
  retaining an explicit insufficient-memory refusal test.

- Release artifacts include the checks actually performed and their provenance.
  Pending full GPU experiments are not described as completed validation.
- No universal 1% certificate, ka=100 completion, or equal-accuracy speedup
  over ADDA is claimed. Several tested acceleration variants were slower;
  these negative results remain documented.

## [0.1.0-alpha.6] - 2026-08-07

### Added

- added a reproducible ten-case BEM/ADDA benchmark with three wall-time
  repetitions, independently recalculated residuals, adjacent-grid controls,
  common angular output, and sphere checks against Mie theory;
- added mixed-operator iterative refinement: FP32 L2P Krylov corrections are
  accepted only after an FP64 FMM restart-residual check;
- added content-addressed near-correction and MBJ caches shared across output
  directories, including OBJ-content hashing and atomic concurrent writes;
- documented all ten before/after BEM timings without selection: median cold
  speedup is `1.620x`, maximum is `2.321x`, while ADDA remains faster in every
  declared case;
- replaced the three-case `physical-fast` gate with a universal fixed-
  orientation `fast` profile: automatic mesh selection, optional pFFT warm
  start, an exact residual ladder, two independent Mueller-stability gates,
  atomic final-result publication, and an automatic `1e-5` standard fallback;
- keep FMM/pFFT operators, MBJ factors, and Krylov solutions resident across
  the adaptive residual ladder, and evaluate both fixed-orientation far fields
  in one OpenMP-parallel element traversal;
- added opt-in harmonic-Ritz deflation for right-MBJ GMRES, persistent
  operator-validated `U,C=A*U` bases, and GCRO-like projection across
  polarizations and incident orientations;
- added a reproducible 185-case convergence and resource study, its Russian
  article, resource profiler, resumable runner, analysis tools, and generated
  figures;
- added a controlled 768-sample orientation-average benchmark. Rank-32
  deflation reduced 3,161 iterations to 2,258 and complete time from 179.52 s
  to 129.40 s (`1.387x`) while changing the complete Mueller matrix by
  `3.63e-7` in relative Frobenius norm.

### Fixed

- record prism side count and aspect ratio in both setup-only and final Muller
  result files so that non-unit-aspect calculations are self-describing;
- verify reconstructed prism polarizations with the final FMM operator and
  remove stale speedups based on stored, non-comparable ADDA timings;
- count quadratic P2 edge-midpoint nodes when selecting automatic surface
  refinement and compare differing angular grids on the coarser native grid.

### Validation

- all native and Python host audits pass, including physical Mueller checks,
  release metadata, command-line documentation freshness, and the synthetic
  harmonic-Ritz subspace test;
- the orientation benchmark reached a maximum true residual of `1.997e-6`;
  the reported deflation time includes basis construction and all projection
  applications;
- no equal-accuracy BEM speedup over ADDA is claimed by this release.

## [0.1.0-alpha.5] - 2026-08-03

### Fixed

- removed cross-program acceleration claims that compared BEM and ADDA runs
  with different residual criteria;
- documented that equal-accuracy ADDA acceleration remains unproven until
  both final residuals are independently recalculated and both discretizations
  pass convergence checks;
- added a documentation regression check that rejects the withdrawn headline
  ratios from the primary README and manual.

## [0.1.0-alpha.4] - 2026-08-03

### Fixed

- the release metadata audit now works both in a Git checkout and in the
  published source archive, which intentionally has no `.git` directory.

### Validation

- the complete host audit passes directly from the packaged source archive.

## [0.1.0-alpha.3] - 2026-08-03

### Added

- CUDA-independent compatibility headers for the host-only audit on clean
  GitHub Actions runners;
- an automated freshness check that keeps the release number, primary entry
  point, documented options, and reference-data link synchronized.

### Changed

- the PDF manual now consistently identifies BEM-CPP, uses the current
  `./bem` launcher and quality profiles, and distinguishes historical V100
  measurements from the RTX 3090 Ti release environment;
- current orientation-averaging documentation now describes adaptive nested
  beta/gamma refinement, exact prism symmetry reuse, per-orientation restart,
  and one operator setup per schedule.

### Validation

- the complete host audit passes with no CUDA toolkit installed;
- the full CUDA audit and physical Mie gate pass on the release machine.

## [0.1.0-alpha.2] - 2026-08-03

### Added

- adaptive two-stage planning for large fixed-orientation sphere, cube, and
  prism calculations, with the hierarchy derived from mesh refinement and
  electrical density;
- atomic `execution_state.json` pipeline status and checkpoint disk-space
  estimates;
- GPU far-field projection for the experimental host-assembled banded FMM.

### Changed

- resource admission now checks currently free VRAM, profile-specific safety
  margins, and temporary disk space required by atomic checkpoints;
- orientation plans explicitly record that one prepared operator is reused
  and that restart granularity is one completed base orientation;
- `bem resume` preserves sequential-current memory policies from the original
  two-stage plan.

### Validation

- banded-pFFT orientation averaging passed residual and Mueller checks at
  `ka=20` and `ka=60`, but was slower than paired GPU-GMRES and therefore was
  not enabled by default;
- the complete host and CUDA release audit passes on the release machine;
- the mixed-precision `ka=1`, `m=1.3` sphere reaches a maximum true residual
  of `7.705e-6`, a solid-angle-weighted `M11` relative L2 error of `3.2276%`
  against Mie theory, and a `4.3028%` main normalized Mueller error.

## [0.1.0-alpha.1] - 2026-07-31

### Added

- second-kind Muller solver with smooth P2 and H(div)-BDM1 surface bases;
- GPU FMM, pFFT-FGMRES, and Morton block-Jacobi preconditioning;
- mixed-precision RTX 3090 Ti build with FP64 Krylov convergence checks;
- two-polarization GPU solve and orientation averaging;
- atomic solver and orientation checkpoints plus reusable operator caches;
- angular spectral reconstruction for large alpha grids;
- `bem` launcher with automatic mesh selection, quality profiles, memory
  checks, restart, and result validation;
- adaptive FP64 pFFT acceleration for normal-size strict runs and a safer
  minimum quick mesh selected from cross-profile Mueller comparisons;
- profile-aware adaptive orientation averaging with nested angular levels,
  per-orientation persistence, convergence validation, and explicit fixed-grid
  compatibility;
- command-line overrides for profile solver/numerical controls and documented
  size-dependent automatic surface refinement;
- command-line help, version reporting, and automatic output directories;
- host and CUDA regression tests and release metadata.

### Known limitations

- the optimized mixed-precision target is tuned and validated primarily on
  NVIDIA Ampere `sm_86` hardware;
- publication-grade sharp-edge calculations still require mesh convergence
  and comparison with an independent edge-capable solver;
- optional four-field FMM and strict mixed iterative refinement remain
  experimental and disabled by default;
- historical large benchmarks require separately retained `runs/` artifacts.

[0.1.0-alpha.1]: https://github.com/KirillSalnikov/BEM-CPP/releases/tag/v0.1.0-alpha.1
[0.1.0-alpha.2]: https://github.com/KirillSalnikov/BEM-CPP/releases/tag/v0.1.0-alpha.2
[0.1.0-alpha.3]: https://github.com/KirillSalnikov/BEM-CPP/releases/tag/v0.1.0-alpha.3
[0.1.0-alpha.4]: https://github.com/KirillSalnikov/BEM-CPP/releases/tag/v0.1.0-alpha.4
[0.1.0-alpha.5]: https://github.com/KirillSalnikov/BEM-CPP/releases/tag/v0.1.0-alpha.5
[0.1.0-alpha.6]: https://github.com/KirillSalnikov/BEM-CPP/releases/tag/v0.1.0-alpha.6

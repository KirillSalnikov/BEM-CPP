// Experimental smooth-split precorrected FFT for the mapped Muller operator.
// Coordinates are in units of 1/k0. No material unknowns on the auxiliary grid.
#include "../../facets/patches.hpp"
#include <fftw3.h>
#include <memory>
#include "gpu.hpp"
#ifdef USE_GPU
#include "../../facets/directions.hpp"
#endif
using namespace prism;
using namespace prism::facets;
namespace {
#ifdef SINGLE
using Real = float;
#define FFT(x) fftwf_##x
#else
using Real = double;
#define FFT(x) fftw_##x
#endif
using F = std::complex<Real>;
using Tensor = std::array<F, 12>;
using Field = std::array<F, 6>;
struct Entry {
    int j;
    Tensor a;
};
struct GridPoint {
    int o[3];
};
#include "spectrum.hpp"
struct Pfft {
    Products g;
    int m[3], w, n;
    size_t space, oct;
    double h, cut;
    std::vector<GridPoint> origins;
    std::vector<Real> weights;
    std::vector<Tensor> kernel;
    std::vector<F> work;
    std::vector<std::vector<Entry>> local;
    int block;
    int columns;
    size_t stride;
    std::vector<F> slab;
    std::vector<Field> fields;
    std::unique_ptr<DeviceFFT> gpu;
    Plan forward, back, plane_forward, plane_back;
    Pfft(const std::vector<V> &v, const char *path, Z index, int q, double reach, const int *dims,
         int order, double step, double radius, const int *first, const double *coeff, int threads,
         int width, int cols, size_t budget)
        : g(v, path, index, q, reach), w(order), n(g.points.size()), h(step), cut(radius),
          origins(n), weights(coeff, coeff + size_t(3 * n) * w), local(n), block(width),
          columns(cols) {
        (void)budget;
        space = oct = 1;
        for (int i = 0; i < 3; i++) {
            m[i] = dims[i];
            space *= 2 * m[i];
            oct *= m[i] + 1;
            for (int j = 0; j < n; j++) {
                int a = first[3 * j + i];
                if (a < 0 || a + w > m[i])
                    throw std::runtime_error("grid bound");
                origins[j].o[i] = a;
            }
        }
        if (!FFT(init_threads)())
            throw std::runtime_error("FFTW threads");
        FFT(plan_with_nthreads)(1);
        Spectrum{g.material,m,space,oct,h,cut,kernel}.build_kernel();
        FFT(plan_with_nthreads)(threads);
        stride = block ? space / 4 : space;
#ifdef USE_GPU
        if (!block)
            throw std::runtime_error("CUDA requires a positive block size");
        build_local();
        fields.resize(n * columns);
        gpu.reset(
            create_gpu(m, block, n, w, origins.data(), weights.data(), kernel.data(), columns));
        std::vector<Tensor>().swap(kernel);
        if (columns == 2) {
            std::vector<size_t> rows(n + 1);
            for (int i = 0; i < n; ++i)
                rows[i + 1] = rows[i] + local[i].size();
            gpu->allocate_near(rows.data(), budget);
            const size_t chunk = 1 << 17;
            std::vector<int> idx(chunk);
            std::vector<F> packed(chunk * 12);
            size_t first = 0, used = 0;
            for (auto &row : local) {
                for (auto &entry : row) {
                    size_t length = std::min(chunk, rows.back() - first);
                    idx[used] = entry.j;
                    for (int k = 0; k < 12; k++)
                        packed[k * length + used] = entry.a[k];
                    if (++used == length) {
                        gpu->upload_near(first, length, idx.data(), packed.data());
                        first += length;
                        used = 0;
                    }
                }
                std::vector<Entry>().swap(row);
            }
        }
#else
        work.resize(6 * stride);
        int d[3] = {2 * m[0], 2 * m[1], 2 * m[2]};
        auto p = reinterpret_cast<FFT(complex) *>(work.data());
        auto plan = [&](int sign) {
            if (block) {
                int yz = m[1] * m[2];
                return FFT(plan_many_dft)(1, d, yz, p, nullptr, yz, 1, p, nullptr, yz, 1, sign,
                                          FFTW_ESTIMATE);
            }
            return FFT(plan_many_dft)(3, d, 6, p, nullptr, 1, int(space), p, nullptr, 1, int(space),
                                      sign, FFTW_ESTIMATE);
        };
        forward.p = plan(FFTW_FORWARD);
        back.p = plan(FFTW_BACKWARD);
        if (block) {
            int plane = d[1] * d[2];
            slab.resize(size_t(6) * block * plane);
            auto t = reinterpret_cast<FFT(complex) *>(slab.data());
            auto make_plane = [&](int sign) {
                return FFT(plan_many_dft)(2, d + 1, 6 * block, t, nullptr, 1, plane, t, nullptr, 1,
                                          plane, sign, FFTW_ESTIMATE);
            };
            plane_forward.p = make_plane(FFTW_FORWARD);
            plane_back.p = make_plane(FFTW_BACKWARD);
        }
        build_local();
#endif
    }
    // Near block = original product integration (or the point rule)
    // minus the smooth, free-space contribution sent to the FFT.
    void build_local() { build_rows(g, cut, local, false); }
    static size_t build_rows(Products &g, double cut, std::vector<std::vector<Entry>> &local,
                             bool count_only) {
        size_t count = 0;
        int n = g.points.size();
#pragma omp parallel for schedule(dynamic, 8) reduction(+ : count)
        for (int i = 0; i < n; i++) {
            auto &row = local[i];
            auto &p = g.points[i];
            std::vector<Kernels<Z>> tmp;
            for (const auto &tri : g.triangles) {
                if (length(p.r - tri.a) > tri.longest + std::max(cut, g.reach))
                    continue;
                bool self = i >= tri.first && i < tri.first + tri.count;
                V x = tri.f.local(p.r - tri.a);
                if (self)
                    x.z = 0;
                V foot = self ? x : tri.closest(x);
                const double dist = (x - foot).norm2();
                bool near = self || dist < sq(g.reach);
                if (!near && dist >= sq(cut))
                    continue;
                Orientation axes(p.f, tri.f);
                if (count_only && near) {
                    count += tri.count;
                    continue;
                }
                if (near) {
                    tmp.assign(tri.count, {});
                    if (self)
                        tri.near_weights<false, true>(x, foot, axes, g.material, g.margin,
                                                      tmp.data());
                    else
                        tri.near_weights<false, false>(x, foot, axes, g.material, g.margin,
                                                       tmp.data());
                }
                for (int j = tri.first; j < tri.first + tri.count; j++) {
                    const auto &s = g.points[j];
                    V d = tri.f.local(p.r - s.r);
                    double r = length(d);
                    if (!near && r >= cut)
                        continue;
                    if (count_only) {
                        count++;
                        continue;
                    }
                    Kernels<Z> a{};
                    if (i != j)
                        g.material.kernel(a.data(), axes, d,
                                          s.area * ((near ? 0. : 1.) - split(r, cut)), false);
                    Entry b;
                    b.j = j;
                    for (int l = 0; l < 12; l++)
                        b.a[l] = F(a[l] + (near ? tmp[j - tri.first][l] : Z{}));
                    row.push_back(b);
                }
            }
            row.shrink_to_fit();
        }
        return count;
    }
    template <class Scalar = F> static std::array<Scalar, 6> expand(const Point &p, const Z *u) {
        std::array<Scalar, 6> f;
        const double a[] = {p.f.a.x, p.f.a.y, p.f.a.z}, b[] = {p.f.b.x, p.f.b.y, p.f.b.z};
        for (int k = 0; k < 6; k++)
            f[k] = Scalar(p.area * (a[k % 3] * u[2 * (k / 3)] + b[k % 3] * u[2 * (k / 3) + 1]));
        return f;
    }
    template <bool gather> void transfer(int i, Field &f) {
        auto a = weights.data() + 3 * i * w;
        auto o = origins[i].o;
        for (int x = 0; x < w; x++)
            for (int y = 0; y < w; y++) {
                const Real c = a[x] * a[w + y];
                int pad = block ? 1 : 2;
                size_t s = (size_t(x + o[0]) * pad * m[1] + y + o[1]) * pad * m[2] + o[2];
                for (int k = 0; k < 6; k++) {
                    F *p = work.data() + k * stride + s;
                    if constexpr (gather) {
                        F t{};
                        for (int z = 0; z < w; z++)
                            t += p[z] * a[2 * w + z];
                        f[k] += t * c;
                    } else {
                        const F t = f[k] * c;
                        for (int z = 0; z < w; z++)
                            p[z] += t * a[2 * w + z];
                    }
                }
            }
    }
    void multiply(F *data, size_t pitch, int start, int count) {
#pragma omp parallel for
        for (int x = start; x < start + count; x++)
            for (int y = 0; y < 2 * m[1]; y++)
                for (int z = 0; z < 2 * m[2]; z++) {
                    size_t pos = (size_t(x - start) * 2 * m[1] + y) * 2 * m[2] + z;
                    int ix = std::min(x, 2 * m[0] - x), iy = std::min(y, 2 * m[1] - y),
                        iz = std::min(z, 2 * m[2] - z);
                    Tensor t = kernel[(size_t(ix) * (m[1] + 1) + iy) * (m[2] + 1) + iz];
                    int mask = (x > m[0]) + 2 * (y > m[1]) + 4 * (z > m[2]);
                    for (int k = 0; k < 12; k++)
                        if (__builtin_parity(mask & Spectrum::parity_mask(k)))
                            t[k] = -t[k];
                    Field f;
                    for (int k = 0; k < 6; k++)
                        f[k] = data[pos + k * pitch];
                    for (int k = 0; k < 6; k++) {
                        int p = k % 3, j = (p + 1) % 3, l = (p + 2) % 3;
                        int a = k - p, b = 3 - a;
                        F curl = t[a + j] * f[a + l] - t[a + l] * f[a + j];
                        F dyad = t[6 + p] * f[b + p] + t[9 + l] * f[b + j] + t[9 + j] * f[b + l];
                        data[pos + k * pitch] = -curl + F(0, k < 3 ? -1 : 1) * dyad;
                    }
                }
    }
    // FFT in x first. Each x frequency then has an independent 2D
    // convolution. The discarded y,z padding cannot affect the inverse x FFT.
    void blocked() {
        size_t pitch = slab.size() / 6;
        auto transform = [&](Plan &plan) {
            if (!plan.p)
                throw std::runtime_error("FFTW x plan");
            for (int k = 0; k < 6; k++) {
                auto p = reinterpret_cast<FFT(complex) *>(work.data() + k * stride);
                FFT(execute_dft)(plan.p, p, p);
            }
        };
        transform(forward);
        for (int start = 0; start < 2 * m[0]; start += block) {
            int count = std::min(block, 2 * m[0] - start);
            auto copy = [&](bool restore) {
#pragma omp parallel for collapse(2)
                for (int k = 0; k < 6; k++)
                    for (int x = 0; x < count; x++) {
                        for (int y = 0; y < m[1]; y++) {
                            F *a = work.data() + k * stride + (size_t(start + x) * m[1] + y) * m[2];
                            F *b = slab.data() + k * pitch + (size_t(x) * 2 * m[1] + y) * 2 * m[2];
                            if (restore)
                                std::copy_n(b, m[2], a);
                            else
                                std::copy_n(a, m[2], b);
                        }
                    }
            };
            std::fill(slab.begin(), slab.end(), F{});
            copy(false);
            plane_forward.run();
            multiply(slab.data(), pitch, start, count);
            plane_back.run();
            copy(true);
        }
        transform(back);
    }
    void apply(const Z *src, Z *dst, int direct) {
        std::vector<std::array<Z, 6>> exact;
        if (columns == 2) {
            if (!gpu || (direct != 0 && direct != 1))
                throw std::runtime_error("invalid paired application");
            gpu->near(src, dst);
        }
        if (direct == 1 && gpu) {
            exact.resize(n * columns);
            std::vector<std::array<double, 3>> coords(n);
#pragma omp parallel for
            for (int i = 0; i < n; i++) {
                auto &p = g.points[i];
                coords[i] = {p.r.x, p.r.y, p.r.z};
                for (int k = i; k < n * columns; k += n)
                    exact[k] = expand<Z>(p, src + 4 * k);
            }
            gpu->direct(coords.data(), exact.data(), g.material.m.real(), g.material.m.imag(), cut);
        } else if (!direct && gpu) {
#pragma omp parallel for
            for (int i = 0; i < n * columns; i++)
                fields[i] = expand(g.points[i % n], src + 4 * i);
            gpu->apply(fields.data());
        } else if (!direct) {
            std::fill(work.begin(), work.end(), F{});
            for (int i = 0; i < n; i++) {
                auto f = expand(g.points[i], src + 4 * i);
                transfer<false>(i, f);
            }
            if (block)
                blocked();
            else {
                forward.run();
                multiply(work.data(), space, 0, 2 * m[0]);
                back.run();
            }
        }
#pragma omp parallel for schedule(dynamic, 64)
        for (int i = 0; i < n * columns; i++) {
            const auto &p = g.points[i % n];
            auto out = dst + 4 * i;
            for (int k = 0; k < 4; k++)
                out[k] = (columns == 2 ? out[k] : Z{}) +
                         src[4 * i + k] * (k < 2 ? Z(1) : .5 * (1. + g.material.eps));
            auto add = [&](const auto &a, int j) {
                for (int u = 0; u < 2; u++)
                    for (int v = 0; v < 2; v++) {
                        const int k = 2 * u + v;
                        auto s = src + 4 * j + v;
                        out[u] -= Z(a[k]) * s[0] + I * Z(a[8 + k]) * s[2];
                        out[u + 2] += I * Z(a[8 + k]) * s[0] - Z(a[4 + k]) * s[2];
                    }
            };
            if (direct && exact.empty()) {
                for (int j = 0; j < n; j++)
                    if (i != j) {
                        const auto &q = g.points[j];
                        auto d = q.f.local(p.r - q.r);
                        Kernels<Z> a;
                        g.material.kernel(a.data(), Orientation(p.f, q.f), d,
                                          q.area * split(length(d), cut), false);
                        add(a, j);
                    }
            } else {
                std::array<Z, 6> f{};
                Field approx{};
                if (!exact.empty())
                    f = exact[i];
                else {
                    if (gpu)
                        approx = fields[i];
                    else
                        transfer<true>(i, approx);
                    std::copy(approx.begin(), approx.end(), f.begin());
                }
                for (int k = 0; k < 6; k += 3) {
                    auto dot = [&](V a) {
                        return a.x * Z(f[k]) + a.y * Z(f[k + 1]) + a.z * Z(f[k + 2]);
                    };
                    out[2 * (k / 3)] -= dot(p.f.b);
                    out[2 * (k / 3) + 1] += dot(p.f.a);
                }
            }
            if (columns == 1)
                for (const auto &b : local[i])
                    add(b.a, b.j);
        }
    }
};
thread_local std::string err;
template <class Fn> int guarded(Fn fn) {
    try {
        fn();
        return 0;
    } catch (std::exception &e) {
        err = e.what();
        return -1;
    }
}
std::vector<V> vertices(const double *v, int n) {
    std::vector<V> a;
    for (int i = 0; i < n; i++)
        a.push_back({v[3 * i], v[3 * i + 1], v[3 * i + 2]});
    return a;
}
} // namespace
extern "C" const char *failure() { return err.c_str(); }
extern "C" int sites(const double *v, int nv, const char *file, int n, double *out) {
    return guarded([&] {
        Products g(vertices(v, nv), file, Z(1.465), 4, 2.);
        if (int(g.points.size()) != n)
            throw std::runtime_error("point count");
        for (auto &p : g.points) {
            for (auto a : {p.r, p.f.a, p.f.b}) {
                *out++ = a.x;
                *out++ = a.y;
                *out++ = a.z;
            }
            *out++ = p.area;
        }
    });
}
extern "C" int initialize_v2(Pfft **op, const double *v, int nv, const char *file,
                             const double *index, int q, double reach, const int *dims, int w,
                             double step, double cut, const int *first, const double *weight,
                             int threads, int block, int cols, size_t budget, double *bytes) {
    return guarded([&] {
        if (cols != 1 && cols != 2)
            throw std::invalid_argument("invalid column count");
        omp_set_num_threads(threads);
        auto p =
            std::make_unique<Pfft>(vertices(v, nv), file, Z(index[0], index[1]), q, reach, dims, w,
                                   step, cut, first, weight, threads, block, cols, budget);
        bytes[2] = p->gpu ? p->gpu->bytes() : 0;
        bytes[0] =
            (p->work.size() + p->slab.size()) * sizeof(F) + p->kernel.size() * sizeof(Tensor);
        bytes[1] = 0;
        for (const auto &r : p->local)
            bytes[1] += r.capacity() * sizeof(Entry);
        *op = p.release();
    });
}
extern "C" int apply(Pfft *p, const Z *x, Z *y, int direct) {
    return guarded([&] { p->apply(x, y, direct); });
}
extern "C" int verify(Pfft *p, const Z *x, Z *y, int count) {
    return guarded([&] {
// Independent, unmodified product quadrature on uniformly spaced rows.
#pragma omp parallel for schedule(dynamic)
        for (int i = 0; i < count; i++) {
            Matrix<Z> a(4, 4 * p->n);
            for (int j = 0; j < int(p->g.triangles.size()); j++)
                p->g.rows(j, a, i, 1, p->n, count);
            for (int k = 0; k < 4; k++) {
                Z t{};
                for (int j = 0; j < 4 * p->n; j++)
                    t += a(k, j) * x[j];
                y[4 * i + k] = t;
            }
        }
    });
}
extern "C" void release(Pfft *p) { delete p; }

#ifdef USE_GPU
extern "C" int radiate(Pfft *p, const char *path, int ray, const void *current, double wavelength,
                       double *out, size_t *peak) {
    return guarded([&] {
        directions::Grid grid(path);
        std::vector<directions::Position> pts;
        pts.reserve(p->n);
        for (auto &q : p->g.points)
            pts.push_back({q.r, q.f.a, q.f.b, q.area});
        std::vector<directions::Mueller> table(grid.bins());
        *peak = directions::device_radiation_ray(grid, pts, current, wavelength, ray, table);
        for (auto &t : table)
            for (double x : t)
                *out++ = x;
    });
}
#endif

extern "C" int near_count(const double *v, int nv, const char *file, double cut, double reach,
                          int threads, size_t *count) {
    return guarded([&] {
        omp_set_num_threads(threads);
        Products g(vertices(v, nv), file, Z(1.465), 4, reach);
        std::vector<std::vector<Entry>> rows(g.points.size());
        *count = Pfft::build_rows(g, cut, rows, true);
    });
}

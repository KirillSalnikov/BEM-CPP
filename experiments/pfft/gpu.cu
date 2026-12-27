#include "gpu.hpp"
#include "bricks.hpp"
#include <cmath>
#include <cuda_runtime.h>
#include <cufft.h>
#include <algorithm>
#include <stdexcept>
#include <string>

namespace {
using C = float2;
void check(cudaError_t s) {
    if (s != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(s));
}
void check(cufftResult s) {
    if (s != CUFFT_SUCCESS)
        throw std::runtime_error("cuFFT status " + std::to_string(s));
}
struct Buffer {
    void *p = nullptr;
    ~Buffer() {
        if (p)
            cudaFree(p);
    }
    void alloc(size_t bytes, const void *src = nullptr) {
        if (!bytes)
            return;
        check(cudaMalloc(&p, bytes));
        if (src)
            check(cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice));
    }
    C *data() { return static_cast<C *>(p); }
};
struct Transform {
    cufftHandle h = 0;
    size_t scratch = 0;
    ~Transform() {
        if (h)
            cufftDestroy(h);
    }
    void plan(int rank, int *d, int stride, int dist, int batch) {
        check(cufftCreate(&h));
        check(cufftSetAutoAllocation(h, 0));
        check(cufftMakePlanMany(h, rank, d, d, stride, dist, d, stride, dist, CUFFT_C2C, batch,
                                &scratch));
    }
    void run(C *v, int sign) { check(cufftExecC2C(h, v, v, sign)); }
};
__device__ C operator+(C a, C b) { return {a.x + b.x, a.y + b.y}; }
__device__ C operator-(C a, C b) { return {a.x - b.x, a.y - b.y}; }
__device__ C operator*(C a, C b) { return {a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x}; }
__device__ C operator*(C a, float b) { return {a.x * b, a.y * b}; }

// One thread block per surface node. Gather uses warp partial sums.
template <bool gather, int channels>
__global__ void transfer(C *grid, C *field, const int3 *origin, const float *weight, int w, int my,
                         int mz, size_t pitch, const int *directory=nullptr) {
    int i = blockIdx.x, lane = threadIdx.x;
    int3 o = origin[i];
    auto a = weight + size_t(i) * 3 * w;
    C sum[channels] = {};
    for (int t = lane; t < w * w * w; t += blockDim.x) {
        int x = t / (w * w), y = t / w % w, z = t % w;
        float c = a[x] * a[w + y] * a[2 * w + z];
#ifdef PRISM_MULTILEVEL
        int a0=x+o.x, a1=y+o.y, a2=z+o.z;
        int cell=((a0/4)*((my+3)/4)+a1/4)*((mz+3)/4)+a2/4;
        size_t j=directory[cell]+16*(a0%4)+4*(a1%4)+a2%4;
#else
        size_t j = (size_t(x + o.x) * my + y + o.y) * mz + z + o.z;
#endif
#pragma unroll
        for (int k = 0; k < channels; k++) {
            C &p = grid[j + k * pitch];
            if constexpr (gather)
                sum[k] = sum[k] + p * c;
            else {
                C f = field[6 * (i + gridDim.x * (k / 6)) + k % 6] * c;
                atomicAdd(&p.x, f.x);
                atomicAdd(&p.y, f.y);
            }
        }
    }
    if constexpr (gather) {
        __shared__ C partial[channels][8];
#pragma unroll
        for (int k = 0; k < channels; k++) {
            C f = sum[k];
            for (int s = 16; s; s /= 2) {
                f.x += __shfl_down_sync(0xffffffff, f.x, s);
                f.y += __shfl_down_sync(0xffffffff, f.y, s);
            }
            if (!(lane % 32))
                partial[k][lane / 32] = f;
        }
        __syncthreads();
        if (lane < channels) {
            C f = {};
            for (int k = 0; k < 8; k++)
                f = f + partial[lane][k];
            field[6 * (i + gridDim.x * (lane / 6)) + lane % 6] = f;
        }
    }
}
__device__ __forceinline__ void load_symbol(C* t, const C* kernel, int x, int y, int z,
                                             int mx, int my, int mz) {
    int mask = (x > mx) + 2 * (y > my) + 4 * (z > mz);
    size_t j = (size_t(min(x, 2 * mx - x)) * (my + 1) + min(y, 2 * my - y)) * (mz + 1) +
               min(z, 2 * mz - z);
#pragma unroll
    for (int k = 0; k < 12; k++) {
        int parity = k < 6 ? 1 << (k % 3) : k < 9 ? 0 : 7 ^ (1 << (k % 3));
        t[k] = kernel[12 * j + k] * ((__popc(mask & parity) & 1) ? -1.f : 1.f);
    }
}

__device__ __forceinline__ void spectral_product(const C* t, C* f) {
    C out[6];
#pragma unroll
    for (int k = 0; k < 6; k++) {
        int p = k % 3, u = (p + 1) % 3, v = (p + 2) % 3, a = k - p, b = 3 - a;
        C curl = t[a + u] * f[a + v] - t[a + v] * f[a + u];
        C dyad = t[6 + p] * f[b + p] + t[9 + v] * f[b + u] + t[9 + u] * f[b + v];
        out[k] = C{0, k < 3 ? -1.f : 1.f} * dyad - curl;
    }
#pragma unroll
    for (int k = 0; k < 6; k++)
        f[k] = out[k];
}
#ifndef PRISM_MULTILEVEL
#include "pencils.cuh"
#endif
template <int cols>
__global__ void product(C *tile, const C *kernel, int mx, int my, int mz, int start, int valid,
                        int pitch) {
    int pos = blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= valid)
        return;
    int x = start + pos / (4 * my * mz), y = pos / (2 * mz) % (2 * my), z = pos % (2 * mz);
#ifdef PRISM_MULTILEVEL
    x=start+(x-start)*(mx/2);
#endif
    C t[12], f[6];
    load_symbol(t,kernel,x,y,z,mx,my,mz);
#pragma unroll
    for (int pol = 0; pol < cols; pol++) {
        C *base = tile + size_t(pol) * 6 * pitch;
#pragma unroll
        for (int k = 0; k < 6; k++)
            f[k] = base[pos + size_t(k) * pitch];
        spectral_product(t,f);
#pragma unroll
        for (int k = 0; k < 6; k++)
            base[pos + size_t(k) * pitch] = f[k];
    }
}
template <bool restore, int channels>
__global__ void copy_planes(C *tile, C *grid, int start, int count, int my, int mz, size_t pitch,
                            int slab) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count * my * mz)
        return;
    int x = i / (my * mz), y = i / mz % my, z = i % mz;
    size_t a = size_t(start) * my * mz + i, b = (size_t(x) * 2 * my + y) * 2 * mz + z;
    for (int k = 0; k < channels; k++) {
        if constexpr (restore)
            grid[a + k * pitch] = tile[b + size_t(k) * slab];
        else
            tile[b + size_t(k) * slab] = grid[a + k * pitch];
    }
}
#include "scatter.cuh"
#include "fold.cuh"
#include "direct.cuh"
#include "near.cuh"
template <int cols> struct GPU : DeviceFFT {
    static constexpr int channels = 6 * cols;
    Buffer rows, indices, values, near_in, near_out;
    size_t entries = 0;
    void allocate_near(const size_t *offset, size_t budget) override {
        entries = offset[n];
        size_t bytes = (n + 1) * sizeof(size_t) + entries * (sizeof(int) + 12 * sizeof(C)) +
                       16 * n * sizeof(D);
        size_t avail, capacity;
        check(cudaMemGetInfo(&avail, &capacity));
        if (total + bytes > budget || bytes + (512ULL << 20) > avail)
            throw std::runtime_error("insufficient GPU memory for near interactions");
        rows.alloc((n + 1) * sizeof(size_t), offset);
        indices.alloc(entries * sizeof(int));
        values.alloc(12 * entries * sizeof(C));
        near_in.alloc(8 * n * sizeof(D));
        near_out.alloc(8 * n * sizeof(D));
        total += bytes;
    }
    void upload_near(size_t first, size_t length, const int *idx, const void *coeff) override {
        check(cudaMemcpy((int *)indices.p + first, idx, length * sizeof(int),
                         cudaMemcpyHostToDevice));
        check(cudaMemcpy2D(values.data() + first, entries * sizeof(C), coeff, length * sizeof(C),
                           length * sizeof(C), 12, cudaMemcpyHostToDevice));
    }
    void near(const void *src, void *dst) override {
        check(cudaMemcpy(near_in.p, src, 8 * n * sizeof(D), cudaMemcpyHostToDevice));
        near_apply<<<(n + 3) / 4, 128>>>(n, entries, (size_t *)rows.p, (int *)indices.p,
                                         values.data(), (D *)near_in.p, (D *)near_out.p);
        check(cudaGetLastError());
        check(cudaMemcpy(dst, near_out.p, 8 * n * sizeof(D), cudaMemcpyDeviceToHost));
    }

    Buffer xyz, source, result;
    int mx, my, mz, block, n, w, slab;
    size_t pitch, total;
    Buffer grid, tile, kernel, field, origin, weight, scratch;
    Buffer directory, phase, output;
    Buffer scatter_begin,scatter_ids;
    int cubes=0;
    Transform axis, plane;
#ifndef PRISM_MULTILEVEL
    Buffer last_roots, middle_roots;
    pencils::Execute line=nullptr;
    pencils::Middle middle=nullptr;
    int fused_axes() const override { return int(line!=nullptr)+int(middle!=nullptr); }
#endif
    GPU(const int *m, int width, int nodes, int order, const void *o, const void *a, const void *k, bool grouped=false, bool fast=true)
        : mx(m[0]), my(m[1]), mz(m[2]), block(width), n(nodes), w(order), slab(block * 4 * my * mz),
          pitch(size_t(2 * mx) * my * mz) {
        int dims[] = {2 * mx, 2 * my, 2 * mz};
#ifdef PRISM_MULTILEVEL
        if(mx%4 || block!=4)throw std::runtime_error("invalid brick FFT extent");
        Bricks bricks(m,n,w,static_cast<const int*>(o));
        pitch=bricks.cells;
        std::vector<C> roots(size_t(mx/2)*mx);
        for(int q=0;q<mx/2;q++)for(int x=0;x<mx;x++){
            double theta=-3.141592653589793*q*x/mx;
            roots[q*mx+x]={float(std::cos(theta)),float(std::sin(theta))};
        }
#else
        axis.plan(1, dims, my * mz, 1, my * mz);
        if (fast && grouped && my <= 65535 / (2 * cols))
            line = pencils::select(2 * mz).last;
        if (line) {
            slab /= 2;
            auto roots = [](Buffer& target,int length) {
                std::vector<C> data(2 * length);
                for (int i = 0; i < 2 * length; i++) {
                    const double theta = -3.141592653589793 * i / length;
                    data[i] = {float(std::cos(theta)), float(std::sin(theta))};
                }
                target.alloc(data.size() * sizeof(C), data.data());
            };
            roots(last_roots, mz);
            middle = pencils::select(2 * my).middle;
            if (middle) roots(middle_roots, my);
            else plane.plan(1, dims + 1, mz * block * channels, 1, mz * block * channels);
        } else
#endif
        {
            plane.plan(2, dims + 1, 1, 4 * my * mz, channels * block);
        }
        size_t tmp = std::max(axis.scratch, plane.scratch);
        size_t kb = size_t(12) * (mx + 1) * (my + 1) * (mz + 1) * sizeof(C);
        size_t wb = size_t(n) * 3 * w * sizeof(float);
        total = kb + wb + tmp + sizeof(int3) * n + channels * sizeof(C) * (pitch + slab + n);
#ifdef PRISM_MULTILEVEL
        total += pitch*channels*sizeof(C)+bricks.offset.size()*sizeof(int)+roots.size()*sizeof(C);
#endif
        if (fused_axes()) total+=2*(mz+(fused_axes()==2?my:0))*sizeof(C);
        ScatterList lists;
#ifndef PRISM_MULTILEVEL
        if(grouped) {
            lists.build(m,n,w,static_cast<const int*>(o));
            total+=(lists.begin.size()+lists.ids.size())*sizeof(int);
            cubes=int(lists.begin.size()-1);
        }
#endif
        // The native D6h solver has a separate direct residual kernel.
        // Reserve the host-interface FP64 pair buffers only on demand there.
        if (!grouped) total += direct_bytes();
        size_t avail, capacity;
        check(cudaMemGetInfo(&avail, &capacity));
        if (total + 512ULL * 1024 * 1024 > avail)
            throw std::runtime_error("insufficient free GPU memory");
        scratch.alloc(tmp);
        if(cubes) {
            scatter_begin.alloc(lists.begin.size()*sizeof(int),lists.begin.data());
            scatter_ids.alloc(lists.ids.size()*sizeof(int),lists.ids.data());
        }
#ifdef PRISM_MULTILEVEL
        directory.alloc(bricks.offset.size()*sizeof(int),bricks.offset.data());
        phase.alloc(roots.size()*sizeof(C),roots.data());
        output.alloc(pitch*channels*sizeof(C));
#else
        check(cufftSetWorkArea(axis.h, scratch.p));
#endif
        if (plane.h) check(cufftSetWorkArea(plane.h, scratch.p));
        kernel.alloc(kb, k);
        origin.alloc(n * sizeof(int3), o);
        weight.alloc(wb, a);
        if (!grouped) allocate_direct();
        field.alloc(n * channels * sizeof(C));
        grid.alloc(pitch * channels * sizeof(C));
        tile.alloc(size_t(slab) * channels * sizeof(C));
    }
    size_t bytes() const override { return total; }
    size_t direct_bytes() const {
        return size_t(n) * (sizeof(double3) + 2 * channels * sizeof(D));
    }
    void allocate_direct() {
        if (!xyz.p) xyz.alloc(n * sizeof(double3));
        if (!source.p) source.alloc(size_t(n) * channels * sizeof(D));
        if (!result.p) result.alloc(size_t(n) * channels * sizeof(D));
    }
    void direct(const void *points, void *fields, double mr, double mi, double cut) override {
        if (!result.p) {
            allocate_direct();
            total += direct_bytes();
        }
        check(cudaMemcpy(xyz.p, points, n * sizeof(double3), cudaMemcpyHostToDevice));
        check(cudaMemcpy(source.p, fields, n * channels * sizeof(D), cudaMemcpyHostToDevice));
        pairs<cols><<<(n + 3) / 4, 128>>>(n, (double3 *)xyz.p, (D *)source.p, (D *)result.p,
                                          D{mr, mi}, cut);
        check(cudaGetLastError());
        check(cudaMemcpy(fields, result.p, n * channels * sizeof(D), cudaMemcpyDeviceToHost));
    }
    void apply(void *fields) override {
        check(cudaMemcpy(field.p, fields, n * channels * sizeof(C), cudaMemcpyHostToDevice));
        convolve();
        check(cudaMemcpy(fields, field.p, n * channels * sizeof(C), cudaMemcpyDeviceToHost));
    }
    void *device_fields() override { return field.p; }
    void *temporary_grid(size_t bytes) override {
        return bytes <= pitch * channels * sizeof(C) ? grid.p : nullptr;
    }
    void convolve() override {
        check(cudaMemset(grid.p, 0, pitch * channels * sizeof(C)));
        if(cubes) {
            scatter_grid<cols><<<cubes,64>>>(grid.data(),field.data(),(int3*)origin.p,(float*)weight.p,
                n,w,mx,my,mz,pitch,(int*)scatter_begin.p,(int*)scatter_ids.p);
        } else transfer<false, channels><<<n, 256>>>(grid.data(), field.data(), (int3 *)origin.p,
                                              (float *)weight.p, w, my, mz, pitch, (int*)directory.p);
        check(cudaGetLastError());
#ifdef PRISM_MULTILEVEL
        const dim3 blocks((my*mz+127)/128,channels);
        for(int q=0;q<mx/2;q++){
            check(cudaMemset(tile.p,0,size_t(slab)*channels*sizeof(C)));
            fold<false><<<blocks,128>>>((int*)directory.p,phase.data(),grid.data(),tile.data(),
                                        mx,my,mz,pitch,q);
            check(cudaGetLastError());
            plane.run(tile.data(),CUFFT_FORWARD);
            product<cols><<<(slab+255)/256,256>>>(tile.data(),kernel.data(),mx,my,mz,q,slab,slab);
            check(cudaGetLastError());
            plane.run(tile.data(),CUFFT_INVERSE);
            fold<true><<<blocks,128>>>((int*)directory.p,phase.data(),output.data(),tile.data(),
                                       mx,my,mz,pitch,q);
            check(cudaGetLastError());
        }
        transfer<true,channels><<<n,256>>>(output.data(),field.data(),(int3*)origin.p,
                                           (float*)weight.p,w,my,mz,pitch,(int*)directory.p);
#else
        for (int k = 0; k < channels; k++)
            axis.run(grid.data() + k * pitch, CUFFT_FORWARD);
        for (int start = 0; start < 2 * mx; start += block) {
            int count = std::min(block, 2 * mx - start);
            int compact = count * my * mz;
            if (line) {
                auto transfer = [&](bool inverse) {
                    if (middle) {
                        middle(inverse, tile.data(), grid.data(), middle_roots.data(), start,
                               block, count, mz, pitch, cols);
                    } else if (inverse) {
                        plane.run(tile.data(), CUFFT_INVERSE);
                        pencils::halfcopy<true,channels><<<(compact+255)/256,256>>>(
                            tile.data(), grid.data(), start, block, count, my, mz, pitch);
                    } else {
                        pencils::halfcopy<false,channels><<<(compact+255)/256,256>>>(
                            tile.data(), grid.data(), start, block, count, my, mz, pitch);
                        plane.run(tile.data(), CUFFT_FORWARD);
                    }
                    check(cudaGetLastError());
                };
                transfer(false);
                line(tile.data(), kernel.data(), last_roots.data(), mx, my, block, start, count, cols);
                check(cudaGetLastError());
                transfer(true);
                continue;
            }
            check(cudaMemset(tile.p, 0, size_t(slab) * channels * sizeof(C)));
            copy_planes<false, channels><<<(compact + 255) / 256, 256>>>(
                tile.data(), grid.data(), start, count, my, mz, pitch, slab);
            check(cudaGetLastError());
            plane.run(tile.data(), CUFFT_FORWARD);
            product<cols><<<(4 * compact + 255) / 256, 256>>>(tile.data(), kernel.data(), mx, my,
                                                              mz, start, 4 * compact, slab);
            check(cudaGetLastError());
            plane.run(tile.data(), CUFFT_INVERSE);
            copy_planes<true, channels><<<(compact + 255) / 256, 256>>>(
                tile.data(), grid.data(), start, count, my, mz, pitch, slab);
            check(cudaGetLastError());
        }
        for (int k = 0; k < channels; k++)
            axis.run(grid.data() + k * pitch, CUFFT_INVERSE);
        if(cubes) {
            check(cudaMemset(field.p,0,n*channels*sizeof(C)));
            gather_grid<cols><<<cubes,128>>>(grid.data(),field.data(),(int3*)origin.p,(float*)weight.p,
                n,w,mx,my,mz,pitch,(int*)scatter_begin.p,(int*)scatter_ids.p);
        } else transfer<true, channels><<<n, 256>>>(grid.data(), field.data(), (int3 *)origin.p,
                                             (float *)weight.p, w, my, mz, pitch, (int*)directory.p);
#endif
        check(cudaGetLastError());
    }
};
} // namespace
DeviceFFT *create_gpu(const int *m, int block, int n, int w, const void *origins,
                      const void *weights, const void *kernel, int columns, bool grouped, bool fast) {
    if (columns == 2)
        return new GPU<2>(m, block, n, w, origins, weights, kernel, grouped, fast);
    return new GPU<1>(m, block, n, w, origins, weights, kernel, grouped, fast);
}

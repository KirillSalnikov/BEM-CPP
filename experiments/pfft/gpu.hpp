#pragma once
#include <cstddef>
struct DeviceFFT {
    virtual ~DeviceFFT() = default;
    virtual void *device_fields() = 0;
    virtual void convolve() = 0;
    virtual void apply(void *fields) = 0;
    virtual void direct(const void *xyz, void *fields, double mr, double mi, double cut) = 0;
    virtual void allocate_near(const size_t *rows, size_t budget) = 0;
    virtual void upload_near(size_t first, size_t length, const int *cols, const void *coeff) = 0;
    virtual void near(const void *src, void *dst) = 0;
    virtual size_t bytes() const = 0;
    virtual int fused_axes() const { return 0; }
    // Scratch valid only between calls to convolve(), on its CUDA stream.
    // May be smaller than the requested workspace or absent.
    virtual void *temporary_grid(size_t) { return nullptr; }
};
DeviceFFT *create_gpu(const int *m, int block, int n, int w, const void *origins,
                      const void *weights, const void *kernel, int columns, bool grouped=false, bool fast=true);

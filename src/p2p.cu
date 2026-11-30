#include "fmm.h"
#include "gpu_select.h"
#include "p2p_radial_factors.h"
#include "p2p_radial_table.h"
#include "p2p_radial_anchor.h"
#include "p2p_double_single.cuh"
#include "p2p_compensated.cuh"
#include <cuda_runtime.h>
#include <cstdio>
#include <atomic>

// ============================================================
// P2P near-field CUDA kernels (CSR format)
// ============================================================

// P2P scalar potential: phi_i = sum_j G(r_i, r_j) * q_j
// G = exp(ikR) / (4*pi*R)
// Each thread handles one target, loops over CSR source neighbors.
__global__ void p2p_potential_kernel(
    const double* __restrict__ tgt_xyz,   // (Nt*3)
    const double* __restrict__ src_xyz,   // (Ns*3)
    const double* __restrict__ q_re,      // (Ns)
    const double* __restrict__ q_im,      // (Ns)
    const int*    __restrict__ offsets,    // (Nt+1)
    const int*    __restrict__ src_idx,   // (nnz)
    double k_re, double k_im,
    double* __restrict__ out_re,          // (Nt)
    double* __restrict__ out_im,          // (Nt)
    int Nt)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= Nt) return;

    double tx = tgt_xyz[tid * 3];
    double ty = tgt_xyz[tid * 3 + 1];
    double tz = tgt_xyz[tid * 3 + 2];

    double acc_re = 0.0, acc_im = 0.0;
    const double inv4pi = 0.07957747154594767;

    int jstart = offsets[tid];
    int jend   = offsets[tid + 1];

    for (int j = jstart; j < jend; j++) {
        int sid = src_idx[j];
        double dx = tx - src_xyz[sid * 3];
        double dy = ty - src_xyz[sid * 3 + 1];
        double dz = tz - src_xyz[sid * 3 + 2];
        double R = sqrt(dx*dx + dy*dy + dz*dz);
        if (R < 1e-12) continue;

        double inv_R = 1.0 / R;
        double eR = exp(-k_im * R);
        double phase = k_re * R;
        double G_re = eR * cos(phase) * inv4pi * inv_R;
        double G_im = eR * sin(phase) * inv4pi * inv_R;

        double qr = q_re[sid];
        double qi = q_im[sid];
        acc_re += G_re * qr - G_im * qi;
        acc_im += G_re * qi + G_im * qr;
    }

    out_re[tid] += acc_re;
    out_im[tid] += acc_im;
}

// P2P gradient: (grad_phi)_i = sum_j nabla_G(r_i, r_j) * q_j
// nabla_G = G * (ik - 1/R) / R * (r_i - r_j)
__global__ void p2p_gradient_kernel(
    const double* __restrict__ tgt_xyz,
    const double* __restrict__ src_xyz,
    const double* __restrict__ q_re,
    const double* __restrict__ q_im,
    const int*    __restrict__ offsets,
    const int*    __restrict__ src_idx,
    double k_re, double k_im,
    double* __restrict__ gx_re, double* __restrict__ gx_im,
    double* __restrict__ gy_re, double* __restrict__ gy_im,
    double* __restrict__ gz_re, double* __restrict__ gz_im,
    int Nt)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= Nt) return;

    double tx = tgt_xyz[tid * 3];
    double ty = tgt_xyz[tid * 3 + 1];
    double tz = tgt_xyz[tid * 3 + 2];

    double ax_re = 0.0, ax_im = 0.0;
    double ay_re = 0.0, ay_im = 0.0;
    double az_re = 0.0, az_im = 0.0;

    const double inv4pi = 0.07957747154594767;

    int jstart = offsets[tid];
    int jend   = offsets[tid + 1];

    for (int j = jstart; j < jend; j++) {
        int sid = src_idx[j];
        double dx = tx - src_xyz[sid * 3];
        double dy = ty - src_xyz[sid * 3 + 1];
        double dz = tz - src_xyz[sid * 3 + 2];
        double R = sqrt(dx*dx + dy*dy + dz*dz);
        if (R < 1e-12) continue;

        double inv_R = 1.0 / R;
        double eR = exp(-k_im * R);
        double phase = k_re * R;
        double cp = cos(phase), sp = sin(phase);
        double G_re = eR * cp * inv4pi * inv_R;
        double G_im = eR * sp * inv4pi * inv_R;

        // factor = (ik - 1/R) / R  where ik = -k_im + i*k_re
        double fac_re = (-k_im - inv_R) * inv_R;
        double fac_im = k_re * inv_R;

        // gradG_scalar = G * factor
        double gG_re = G_re * fac_re - G_im * fac_im;
        double gG_im = G_re * fac_im + G_im * fac_re;

        double qr = q_re[sid];
        double qi = q_im[sid];
        double gq_re = gG_re * qr - gG_im * qi;
        double gq_im = gG_re * qi + gG_im * qr;

        ax_re += gq_re * dx; ax_im += gq_im * dx;
        ay_re += gq_re * dy; ay_im += gq_im * dy;
        az_re += gq_re * dz; az_im += gq_im * dz;
    }

    gx_re[tid] += ax_re; gx_im[tid] += ax_im;
    gy_re[tid] += ay_re; gy_im[tid] += ay_im;
    gz_re[tid] += az_re; gz_im[tid] += az_im;
}

// Host wrappers
void launch_p2p_potential(
    const double* d_tgt, const double* d_src,
    const double* d_q_re, const double* d_q_im,
    const int* d_offsets, const int* d_indices,
    double k_re, double k_im,
    double* d_out_re, double* d_out_im,
    int Nt)
{
    int block = 256;
    int grid = (Nt + block - 1) / block;
    p2p_potential_kernel<<<grid, block>>>(
        d_tgt, d_src, d_q_re, d_q_im,
        d_offsets, d_indices,
        k_re, k_im, d_out_re, d_out_im, Nt);
}

__global__ void p2p_potential_batch2_kernel(
    const double* __restrict__ tgt_xyz,
    const double* __restrict__ src_xyz,
    const double* __restrict__ q1_re,
    const double* __restrict__ q1_im,
    const double* __restrict__ q2_re,
    const double* __restrict__ q2_im,
    const int*    __restrict__ offsets,
    const int*    __restrict__ src_idx,
    double k_re, double k_im,
    double* __restrict__ out1_re,
    double* __restrict__ out1_im,
    double* __restrict__ out2_re,
    double* __restrict__ out2_im,
    int Nt)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= Nt) return;

    double tx = tgt_xyz[tid * 3];
    double ty = tgt_xyz[tid * 3 + 1];
    double tz = tgt_xyz[tid * 3 + 2];

    double a1_re = 0.0, a1_im = 0.0;
    double a2_re = 0.0, a2_im = 0.0;
    const double inv4pi = 0.07957747154594767;

    int jstart = offsets[tid];
    int jend   = offsets[tid + 1];

    for (int j = jstart; j < jend; j++) {
        int sid = src_idx[j];
        double dx = tx - src_xyz[sid * 3];
        double dy = ty - src_xyz[sid * 3 + 1];
        double dz = tz - src_xyz[sid * 3 + 2];
        double R = sqrt(dx*dx + dy*dy + dz*dz);
        if (R < 1e-12) continue;

        double inv_R = 1.0 / R;
        double eR = exp(-k_im * R);
        double phase = k_re * R;
        double G_re = eR * cos(phase) * inv4pi * inv_R;
        double G_im = eR * sin(phase) * inv4pi * inv_R;

        double q1r = q1_re[sid], q1i = q1_im[sid];
        double q2r = q2_re[sid], q2i = q2_im[sid];
        a1_re += G_re * q1r - G_im * q1i;
        a1_im += G_re * q1i + G_im * q1r;
        a2_re += G_re * q2r - G_im * q2i;
        a2_im += G_re * q2i + G_im * q2r;
    }

    out1_re[tid] += a1_re; out1_im[tid] += a1_im;
    out2_re[tid] += a2_re; out2_im[tid] += a2_im;
}

void launch_p2p_potential_batch2(
    const double* d_tgt, const double* d_src,
    const double* d_q1_re, const double* d_q1_im,
    const double* d_q2_re, const double* d_q2_im,
    const int* d_offsets, const int* d_indices,
    double k_re, double k_im,
    double* d_out1_re, double* d_out1_im,
    double* d_out2_re, double* d_out2_im,
    int Nt)
{
    int block = 256;
    int grid = (Nt + block - 1) / block;
    p2p_potential_batch2_kernel<<<grid, block>>>(
        d_tgt, d_src, d_q1_re, d_q1_im, d_q2_re, d_q2_im,
        d_offsets, d_indices, k_re, k_im,
        d_out1_re, d_out1_im, d_out2_re, d_out2_im, Nt);
}

__global__ void p2p_potential_batch4_kernel(
    const double* __restrict__ tgt_xyz, const double* __restrict__ src_xyz,
    const double* __restrict__ q1_re, const double* __restrict__ q1_im,
    const double* __restrict__ q2_re, const double* __restrict__ q2_im,
    const double* __restrict__ q3_re, const double* __restrict__ q3_im,
    const double* __restrict__ q4_re, const double* __restrict__ q4_im,
    const int* __restrict__ offsets, const int* __restrict__ src_idx,
    double k_re, double k_im,
    double* __restrict__ out1_re, double* __restrict__ out1_im,
    double* __restrict__ out2_re, double* __restrict__ out2_im,
    double* __restrict__ out3_re, double* __restrict__ out3_im,
    double* __restrict__ out4_re, double* __restrict__ out4_im,
    int Nt)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= Nt) return;
    double tx = tgt_xyz[tid*3], ty = tgt_xyz[tid*3+1], tz = tgt_xyz[tid*3+2];
    double a1r=0,a1i=0,a2r=0,a2i=0,a3r=0,a3i=0,a4r=0,a4i=0;
    const double inv4pi = 0.07957747154594767;
    for (int j = offsets[tid]; j < offsets[tid + 1]; j++) {
        int sid = src_idx[j];
        double dx = tx - src_xyz[sid*3], dy = ty - src_xyz[sid*3+1], dz = tz - src_xyz[sid*3+2];
        double R = sqrt(dx*dx + dy*dy + dz*dz);
        if (R < 1e-12) continue;
        double inv_R = 1.0 / R;
        double eR = exp(-k_im * R);
        double phase = k_re * R;
        double G_re = eR * cos(phase) * inv4pi * inv_R;
        double G_im = eR * sin(phase) * inv4pi * inv_R;
#define ACC_POT(QR, QI, AR, AI) do { double qr=(QR), qi=(QI); AR += G_re*qr - G_im*qi; AI += G_re*qi + G_im*qr; } while (0)
        ACC_POT(q1_re[sid], q1_im[sid], a1r, a1i);
        ACC_POT(q2_re[sid], q2_im[sid], a2r, a2i);
        ACC_POT(q3_re[sid], q3_im[sid], a3r, a3i);
        ACC_POT(q4_re[sid], q4_im[sid], a4r, a4i);
#undef ACC_POT
    }
    out1_re[tid] += a1r; out1_im[tid] += a1i;
    out2_re[tid] += a2r; out2_im[tid] += a2i;
    out3_re[tid] += a3r; out3_im[tid] += a3i;
    out4_re[tid] += a4r; out4_im[tid] += a4i;
}

void launch_p2p_potential_batch4(
    const double* d_tgt, const double* d_src,
    const double* d_q1_re, const double* d_q1_im,
    const double* d_q2_re, const double* d_q2_im,
    const double* d_q3_re, const double* d_q3_im,
    const double* d_q4_re, const double* d_q4_im,
    const int* d_offsets, const int* d_indices,
    double k_re, double k_im,
    double* d_out1_re, double* d_out1_im,
    double* d_out2_re, double* d_out2_im,
    double* d_out3_re, double* d_out3_im,
    double* d_out4_re, double* d_out4_im,
    int Nt)
{
    int block = 256;
    int grid = (Nt + block - 1) / block;
    p2p_potential_batch4_kernel<<<grid, block>>>(
        d_tgt, d_src,
        d_q1_re, d_q1_im, d_q2_re, d_q2_im, d_q3_re, d_q3_im, d_q4_re, d_q4_im,
        d_offsets, d_indices, k_re, k_im,
        d_out1_re, d_out1_im, d_out2_re, d_out2_im,
        d_out3_re, d_out3_im, d_out4_re, d_out4_im, Nt);
}

void launch_p2p_gradient(
    const double* d_tgt, const double* d_src,
    const double* d_q_re, const double* d_q_im,
    const int* d_offsets, const int* d_indices,
    double k_re, double k_im,
    double* d_gx_re, double* d_gx_im,
    double* d_gy_re, double* d_gy_im,
    double* d_gz_re, double* d_gz_im,
    int Nt)
{
    int block = 256;
    int grid = (Nt + block - 1) / block;
    p2p_gradient_kernel<<<grid, block>>>(
        d_tgt, d_src, d_q_re, d_q_im,
        d_offsets, d_indices,
        k_re, k_im,
        d_gx_re, d_gx_im, d_gy_re, d_gy_im, d_gz_re, d_gz_im,
        Nt);
}

// P2P combined potential + gradient in a single pass.
// Computes both phi_i = sum_j G * q_j  and  grad_phi_i = sum_j nabla_G * q_j
// avoiding redundant distance/Green's function evaluations.
__global__ void p2p_pot_grad_kernel(
    int Nt,
    const double* __restrict__ tgt_xyz,
    const double* __restrict__ src_xyz,
    const double* __restrict__ q_re,
    const double* __restrict__ q_im,
    const int*    __restrict__ offsets,
    const int*    __restrict__ src_idx,
    double k_re, double k_im,
    double* __restrict__ pot_re,
    double* __restrict__ pot_im,
    double* __restrict__ gx_re, double* __restrict__ gx_im,
    double* __restrict__ gy_re, double* __restrict__ gy_im,
    double* __restrict__ gz_re, double* __restrict__ gz_im)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= Nt) return;

    double tx = tgt_xyz[tid * 3];
    double ty = tgt_xyz[tid * 3 + 1];
    double tz = tgt_xyz[tid * 3 + 2];

    double p_re = 0.0, p_im = 0.0;
    double ax_re = 0.0, ax_im = 0.0;
    double ay_re = 0.0, ay_im = 0.0;
    double az_re = 0.0, az_im = 0.0;

    const double inv4pi = 0.07957747154594767;

    int jstart = offsets[tid];
    int jend   = offsets[tid + 1];

    for (int j = jstart; j < jend; j++) {
        int sid = src_idx[j];
        double dx = tx - src_xyz[sid * 3];
        double dy = ty - src_xyz[sid * 3 + 1];
        double dz = tz - src_xyz[sid * 3 + 2];
        double R = sqrt(dx*dx + dy*dy + dz*dz);
        if (R < 1e-12) continue;

        double inv_R = 1.0 / R;
        double eR = exp(-k_im * R);
        double phase = k_re * R;
        double cp = cos(phase), sp = sin(phase);
        double G_re = eR * cp * inv4pi * inv_R;
        double G_im = eR * sp * inv4pi * inv_R;

        double qr = q_re[sid];
        double qi = q_im[sid];

        // Potential: q * G
        p_re += G_re * qr - G_im * qi;
        p_im += G_re * qi + G_im * qr;

        // Gradient: q * nabla_G, where nabla_G = G * (ik - 1/R) / R * d
        double fac_re = (-k_im - inv_R) * inv_R;
        double fac_im = k_re * inv_R;

        double gG_re = G_re * fac_re - G_im * fac_im;
        double gG_im = G_re * fac_im + G_im * fac_re;

        double gq_re = gG_re * qr - gG_im * qi;
        double gq_im = gG_re * qi + gG_im * qr;

        ax_re += gq_re * dx; ax_im += gq_im * dx;
        ay_re += gq_re * dy; ay_im += gq_im * dy;
        az_re += gq_re * dz; az_im += gq_im * dz;
    }

    pot_re[tid] += p_re; pot_im[tid] += p_im;
    gx_re[tid] += ax_re; gx_im[tid] += ax_im;
    gy_re[tid] += ay_re; gy_im[tid] += ay_im;
    gz_re[tid] += az_re; gz_im[tid] += az_im;
}

void launch_p2p_pot_grad(
    int Nt,
    const double* d_tgt, const double* d_src,
    const double* d_q_re, const double* d_q_im,
    const int* d_offsets, const int* d_indices,
    double k_re, double k_im,
    double* d_pot_re, double* d_pot_im,
    double* d_gx_re, double* d_gx_im,
    double* d_gy_re, double* d_gy_im,
    double* d_gz_re, double* d_gz_im)
{
    int block = 256;
    int grid = (Nt + block - 1) / block;
    p2p_pot_grad_kernel<<<grid, block>>>(
        Nt, d_tgt, d_src, d_q_re, d_q_im,
        d_offsets, d_indices,
        k_re, k_im,
        d_pot_re, d_pot_im,
        d_gx_re, d_gx_im, d_gy_re, d_gy_im, d_gz_re, d_gz_im);
}

__global__ void p2p_pot_grad_batch2_kernel(
    int Nt,
    const double* __restrict__ tgt_xyz,
    const double* __restrict__ src_xyz,
    const double* __restrict__ q1_re,
    const double* __restrict__ q1_im,
    const double* __restrict__ q2_re,
    const double* __restrict__ q2_im,
    const int*    __restrict__ offsets,
    const int*    __restrict__ src_idx,
    double k_re, double k_im,
    double* __restrict__ pot1_re,
    double* __restrict__ pot1_im,
    double* __restrict__ gx1_re, double* __restrict__ gx1_im,
    double* __restrict__ gy1_re, double* __restrict__ gy1_im,
    double* __restrict__ gz1_re, double* __restrict__ gz1_im,
    double* __restrict__ pot2_re,
    double* __restrict__ pot2_im,
    double* __restrict__ gx2_re, double* __restrict__ gx2_im,
    double* __restrict__ gy2_re, double* __restrict__ gy2_im,
    double* __restrict__ gz2_re, double* __restrict__ gz2_im)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= Nt) return;

    double tx = tgt_xyz[tid * 3];
    double ty = tgt_xyz[tid * 3 + 1];
    double tz = tgt_xyz[tid * 3 + 2];

    double p1_re = 0.0, p1_im = 0.0, p2_re = 0.0, p2_im = 0.0;
    double ax1_re = 0.0, ax1_im = 0.0, ay1_re = 0.0, ay1_im = 0.0, az1_re = 0.0, az1_im = 0.0;
    double ax2_re = 0.0, ax2_im = 0.0, ay2_re = 0.0, ay2_im = 0.0, az2_re = 0.0, az2_im = 0.0;
    const double inv4pi = 0.07957747154594767;

    int jstart = offsets[tid];
    int jend   = offsets[tid + 1];

    for (int j = jstart; j < jend; j++) {
        int sid = src_idx[j];
        double dx = tx - src_xyz[sid * 3];
        double dy = ty - src_xyz[sid * 3 + 1];
        double dz = tz - src_xyz[sid * 3 + 2];
        double R = sqrt(dx*dx + dy*dy + dz*dz);
        if (R < 1e-12) continue;

        double inv_R = 1.0 / R;
        double eR = exp(-k_im * R);
        double phase = k_re * R;
        double cp = cos(phase), sp = sin(phase);
        double G_re = eR * cp * inv4pi * inv_R;
        double G_im = eR * sp * inv4pi * inv_R;

        double q1r = q1_re[sid], q1i = q1_im[sid];
        double q2r = q2_re[sid], q2i = q2_im[sid];

        p1_re += G_re * q1r - G_im * q1i;
        p1_im += G_re * q1i + G_im * q1r;
        p2_re += G_re * q2r - G_im * q2i;
        p2_im += G_re * q2i + G_im * q2r;

        double fac_re = (-k_im - inv_R) * inv_R;
        double fac_im = k_re * inv_R;
        double gG_re = G_re * fac_re - G_im * fac_im;
        double gG_im = G_re * fac_im + G_im * fac_re;

        double gq1_re = gG_re * q1r - gG_im * q1i;
        double gq1_im = gG_re * q1i + gG_im * q1r;
        double gq2_re = gG_re * q2r - gG_im * q2i;
        double gq2_im = gG_re * q2i + gG_im * q2r;

        ax1_re += gq1_re * dx; ax1_im += gq1_im * dx;
        ay1_re += gq1_re * dy; ay1_im += gq1_im * dy;
        az1_re += gq1_re * dz; az1_im += gq1_im * dz;
        ax2_re += gq2_re * dx; ax2_im += gq2_im * dx;
        ay2_re += gq2_re * dy; ay2_im += gq2_im * dy;
        az2_re += gq2_re * dz; az2_im += gq2_im * dz;
    }

    pot1_re[tid] += p1_re; pot1_im[tid] += p1_im;
    gx1_re[tid] += ax1_re; gx1_im[tid] += ax1_im;
    gy1_re[tid] += ay1_re; gy1_im[tid] += ay1_im;
    gz1_re[tid] += az1_re; gz1_im[tid] += az1_im;

    pot2_re[tid] += p2_re; pot2_im[tid] += p2_im;
    gx2_re[tid] += ax2_re; gx2_im[tid] += ax2_im;
    gy2_re[tid] += ay2_re; gy2_im[tid] += ay2_im;
    gz2_re[tid] += az2_re; gz2_im[tid] += az2_im;
}

void launch_p2p_pot_grad_batch2(
    int Nt,
    const double* d_tgt, const double* d_src,
    const double* d_q1_re, const double* d_q1_im,
    const double* d_q2_re, const double* d_q2_im,
    const int* d_offsets, const int* d_indices,
    double k_re, double k_im,
    double* d_pot1_re, double* d_pot1_im,
    double* d_gx1_re, double* d_gx1_im,
    double* d_gy1_re, double* d_gy1_im,
    double* d_gz1_re, double* d_gz1_im,
    double* d_pot2_re, double* d_pot2_im,
    double* d_gx2_re, double* d_gx2_im,
    double* d_gy2_re, double* d_gy2_im,
    double* d_gz2_re, double* d_gz2_im)
{
    int block = 256;
    int grid = (Nt + block - 1) / block;
    p2p_pot_grad_batch2_kernel<<<grid, block>>>(
        Nt, d_tgt, d_src, d_q1_re, d_q1_im, d_q2_re, d_q2_im,
        d_offsets, d_indices, k_re, k_im,
        d_pot1_re, d_pot1_im,
        d_gx1_re, d_gx1_im, d_gy1_re, d_gy1_im, d_gz1_re, d_gz1_im,
        d_pot2_re, d_pot2_im,
        d_gx2_re, d_gx2_im, d_gy2_re, d_gy2_im, d_gz2_re, d_gz2_im);
}

__global__ void p2p_pot_grad_batch4_kernel(
    int Nt,
    const double* __restrict__ tgt_xyz, const double* __restrict__ src_xyz,
    const double* __restrict__ q1_re, const double* __restrict__ q1_im,
    const double* __restrict__ q2_re, const double* __restrict__ q2_im,
    const double* __restrict__ q3_re, const double* __restrict__ q3_im,
    const double* __restrict__ q4_re, const double* __restrict__ q4_im,
    const int* __restrict__ offsets, const int* __restrict__ src_idx,
    double k_re, double k_im,
    double* __restrict__ p1_re, double* __restrict__ p1_im,
    double* __restrict__ gx1_re, double* __restrict__ gx1_im,
    double* __restrict__ gy1_re, double* __restrict__ gy1_im,
    double* __restrict__ gz1_re, double* __restrict__ gz1_im,
    double* __restrict__ p2_re, double* __restrict__ p2_im,
    double* __restrict__ gx2_re, double* __restrict__ gx2_im,
    double* __restrict__ gy2_re, double* __restrict__ gy2_im,
    double* __restrict__ gz2_re, double* __restrict__ gz2_im,
    double* __restrict__ p3_re, double* __restrict__ p3_im,
    double* __restrict__ gx3_re, double* __restrict__ gx3_im,
    double* __restrict__ gy3_re, double* __restrict__ gy3_im,
    double* __restrict__ gz3_re, double* __restrict__ gz3_im,
    double* __restrict__ p4_re, double* __restrict__ p4_im,
    double* __restrict__ gx4_re, double* __restrict__ gx4_im,
    double* __restrict__ gy4_re, double* __restrict__ gy4_im,
    double* __restrict__ gz4_re, double* __restrict__ gz4_im)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= Nt) return;
    double tx = tgt_xyz[tid*3], ty = tgt_xyz[tid*3+1], tz = tgt_xyz[tid*3+2];
    double p1r=0,p1i=0,p2r=0,p2i=0,p3r=0,p3i=0,p4r=0,p4i=0;
    double ax1r=0,ax1i=0,ay1r=0,ay1i=0,az1r=0,az1i=0;
    double ax2r=0,ax2i=0,ay2r=0,ay2i=0,az2r=0,az2i=0;
    double ax3r=0,ax3i=0,ay3r=0,ay3i=0,az3r=0,az3i=0;
    double ax4r=0,ax4i=0,ay4r=0,ay4i=0,az4r=0,az4i=0;
    const double inv4pi = 0.07957747154594767;
    for (int j = offsets[tid]; j < offsets[tid + 1]; j++) {
        int sid = src_idx[j];
        double dx = tx - src_xyz[sid*3], dy = ty - src_xyz[sid*3+1], dz = tz - src_xyz[sid*3+2];
        double R = sqrt(dx*dx + dy*dy + dz*dz);
        if (R < 1e-12) continue;
        double inv_R = 1.0 / R;
        double eR = exp(-k_im * R);
        double phase = k_re * R;
        double cp = cos(phase), sp = sin(phase);
        double G_re = eR * cp * inv4pi * inv_R;
        double G_im = eR * sp * inv4pi * inv_R;
        double fac_re = (-k_im - inv_R) * inv_R;
        double fac_im = k_re * inv_R;
        double gG_re = G_re * fac_re - G_im * fac_im;
        double gG_im = G_re * fac_im + G_im * fac_re;
#define ACC_PG(QR, QI, PR, PI, AXR, AXI, AYR, AYI, AZR, AZI) \
        do { \
            double qr=(QR), qi=(QI); \
            PR += G_re*qr - G_im*qi; PI += G_re*qi + G_im*qr; \
            double gr = gG_re*qr - gG_im*qi; \
            double gi = gG_re*qi + gG_im*qr; \
            AXR += gr*dx; AXI += gi*dx; AYR += gr*dy; AYI += gi*dy; AZR += gr*dz; AZI += gi*dz; \
        } while (0)
        ACC_PG(q1_re[sid], q1_im[sid], p1r, p1i, ax1r, ax1i, ay1r, ay1i, az1r, az1i);
        ACC_PG(q2_re[sid], q2_im[sid], p2r, p2i, ax2r, ax2i, ay2r, ay2i, az2r, az2i);
        ACC_PG(q3_re[sid], q3_im[sid], p3r, p3i, ax3r, ax3i, ay3r, ay3i, az3r, az3i);
        ACC_PG(q4_re[sid], q4_im[sid], p4r, p4i, ax4r, ax4i, ay4r, ay4i, az4r, az4i);
#undef ACC_PG
    }
#define STORE_PG(PR, PI, GXR, GXI, GYR, GYI, GZR, GZI, PVR, PVI, AXR, AXI, AYR, AYI, AZR, AZI) \
    do { PR[tid] += PVR; PI[tid] += PVI; GXR[tid] += AXR; GXI[tid] += AXI; GYR[tid] += AYR; GYI[tid] += AYI; GZR[tid] += AZR; GZI[tid] += AZI; } while (0)
    STORE_PG(p1_re,p1_im,gx1_re,gx1_im,gy1_re,gy1_im,gz1_re,gz1_im,p1r,p1i,ax1r,ax1i,ay1r,ay1i,az1r,az1i);
    STORE_PG(p2_re,p2_im,gx2_re,gx2_im,gy2_re,gy2_im,gz2_re,gz2_im,p2r,p2i,ax2r,ax2i,ay2r,ay2i,az2r,az2i);
    STORE_PG(p3_re,p3_im,gx3_re,gx3_im,gy3_re,gy3_im,gz3_re,gz3_im,p3r,p3i,ax3r,ax3i,ay3r,ay3i,az3r,az3i);
    STORE_PG(p4_re,p4_im,gx4_re,gx4_im,gy4_re,gy4_im,gz4_re,gz4_im,p4r,p4i,ax4r,ax4i,ay4r,ay4i,az4r,az4i);
#undef STORE_PG
}

void launch_p2p_pot_grad_batch4(
    int Nt,
    const double* d_tgt, const double* d_src,
    const double* d_q1_re, const double* d_q1_im,
    const double* d_q2_re, const double* d_q2_im,
    const double* d_q3_re, const double* d_q3_im,
    const double* d_q4_re, const double* d_q4_im,
    const int* d_offsets, const int* d_indices,
    double k_re, double k_im,
    double* d_pot1_re, double* d_pot1_im,
    double* d_gx1_re, double* d_gx1_im,
    double* d_gy1_re, double* d_gy1_im,
    double* d_gz1_re, double* d_gz1_im,
    double* d_pot2_re, double* d_pot2_im,
    double* d_gx2_re, double* d_gx2_im,
    double* d_gy2_re, double* d_gy2_im,
    double* d_gz2_re, double* d_gz2_im,
    double* d_pot3_re, double* d_pot3_im,
    double* d_gx3_re, double* d_gx3_im,
    double* d_gy3_re, double* d_gy3_im,
    double* d_gz3_re, double* d_gz3_im,
    double* d_pot4_re, double* d_pot4_im,
    double* d_gx4_re, double* d_gx4_im,
    double* d_gy4_re, double* d_gy4_im,
    double* d_gz4_re, double* d_gz4_im)
{
    int block = 256;
    int grid = (Nt + block - 1) / block;
    p2p_pot_grad_batch4_kernel<<<grid, block>>>(
        Nt, d_tgt, d_src,
        d_q1_re, d_q1_im, d_q2_re, d_q2_im, d_q3_re, d_q3_im, d_q4_re, d_q4_im,
        d_offsets, d_indices, k_re, k_im,
        d_pot1_re, d_pot1_im, d_gx1_re, d_gx1_im, d_gy1_re, d_gy1_im, d_gz1_re, d_gz1_im,
        d_pot2_re, d_pot2_im, d_gx2_re, d_gx2_im, d_gy2_re, d_gy2_im, d_gz2_re, d_gz2_im,
        d_pot3_re, d_pot3_im, d_gx3_re, d_gx3_im, d_gy3_re, d_gy3_im, d_gz3_re, d_gz3_im,
        d_pot4_re, d_pot4_im, d_gx4_re, d_gx4_im, d_gy4_re, d_gy4_im, d_gz4_re, d_gz4_im);
}

template <int BATCH, bool NEED_GRAD>
__global__ void p2p_leaf_kernel(
    const double* __restrict__ tgt_xyz,
    const double* __restrict__ src_xyz,
    const double* __restrict__ q1_re, const double* __restrict__ q1_im,
    const double* __restrict__ q2_re, const double* __restrict__ q2_im,
    const int* __restrict__ tgt_offsets,
    const int* __restrict__ tgt_ids,
    const int* __restrict__ src_offsets,
    const int* __restrict__ src_ids,
    const int* __restrict__ near_offsets,
    const int* __restrict__ near_leaf_ids,
    int n_leaves, double k_re, double k_im,
    double* __restrict__ pot1_re, double* __restrict__ pot1_im,
    double* __restrict__ gx1_re, double* __restrict__ gx1_im,
    double* __restrict__ gy1_re, double* __restrict__ gy1_im,
    double* __restrict__ gz1_re, double* __restrict__ gz1_im,
    double* __restrict__ pot2_re, double* __restrict__ pot2_im,
    double* __restrict__ gx2_re, double* __restrict__ gx2_im,
    double* __restrict__ gy2_re, double* __restrict__ gy2_im,
    double* __restrict__ gz2_re, double* __restrict__ gz2_im)
{
    int leaf = blockIdx.x;
    if (leaf >= n_leaves) return;

    int t0 = tgt_offsets[leaf];
    int t1 = tgt_offsets[leaf + 1];
    for (int ti = t0 + threadIdx.x; ti < t1; ti += blockDim.x) {
        int tid = tgt_ids[ti];
        double tx = tgt_xyz[tid * 3];
        double ty = tgt_xyz[tid * 3 + 1];
        double tz = tgt_xyz[tid * 3 + 2];

        double p1r = 0.0, p1i = 0.0, p2r = 0.0, p2i = 0.0;
        double ax1r = 0.0, ax1i = 0.0, ay1r = 0.0, ay1i = 0.0, az1r = 0.0, az1i = 0.0;
        double ax2r = 0.0, ax2i = 0.0, ay2r = 0.0, ay2i = 0.0, az2r = 0.0, az2i = 0.0;
        const double inv4pi = 0.07957747154594767;

        int n0 = near_offsets[leaf];
        int n1 = near_offsets[leaf + 1];
        for (int pass = -1; pass < n1 - n0; pass++) {
            int src_leaf = (pass < 0) ? leaf : near_leaf_ids[n0 + pass];
            int s0 = src_offsets[src_leaf];
            int s1 = src_offsets[src_leaf + 1];
            for (int si = s0; si < s1; si++) {
                int sid = src_ids[si];
                double dx = tx - src_xyz[sid * 3];
                double dy = ty - src_xyz[sid * 3 + 1];
                double dz = tz - src_xyz[sid * 3 + 2];
                double R = sqrt(dx*dx + dy*dy + dz*dz);
                if (R < 1e-12) continue;

                double inv_R = 1.0 / R;
                double eR = exp(-k_im * R);
                double phase = k_re * R;
                double cp = cos(phase), sp = sin(phase);
                double G_re = eR * cp * inv4pi * inv_R;
                double G_im = eR * sp * inv4pi * inv_R;

                double q1r = q1_re[sid], q1i = q1_im[sid];
                p1r += G_re * q1r - G_im * q1i;
                p1i += G_re * q1i + G_im * q1r;

                double gG_re = 0.0, gG_im = 0.0;
                if (NEED_GRAD) {
                    double fac_re = (-k_im - inv_R) * inv_R;
                    double fac_im = k_re * inv_R;
                    gG_re = G_re * fac_re - G_im * fac_im;
                    gG_im = G_re * fac_im + G_im * fac_re;
                    double gq_re = gG_re * q1r - gG_im * q1i;
                    double gq_im = gG_re * q1i + gG_im * q1r;
                    ax1r += gq_re * dx; ax1i += gq_im * dx;
                    ay1r += gq_re * dy; ay1i += gq_im * dy;
                    az1r += gq_re * dz; az1i += gq_im * dz;
                }

                if (BATCH >= 2) {
                    double q2r = q2_re[sid], q2i = q2_im[sid];
                    p2r += G_re * q2r - G_im * q2i;
                    p2i += G_re * q2i + G_im * q2r;
                    if (NEED_GRAD) {
                        double gq_re = gG_re * q2r - gG_im * q2i;
                        double gq_im = gG_re * q2i + gG_im * q2r;
                        ax2r += gq_re * dx; ax2i += gq_im * dx;
                        ay2r += gq_re * dy; ay2i += gq_im * dy;
                        az2r += gq_re * dz; az2i += gq_im * dz;
                    }
                }
            }
        }

        if (pot1_re) { pot1_re[tid] += p1r; pot1_im[tid] += p1i; }
        if (NEED_GRAD) {
            gx1_re[tid] += ax1r; gx1_im[tid] += ax1i;
            gy1_re[tid] += ay1r; gy1_im[tid] += ay1i;
            gz1_re[tid] += az1r; gz1_im[tid] += az1i;
        }
        if (BATCH >= 2) {
            if (pot2_re) { pot2_re[tid] += p2r; pot2_im[tid] += p2i; }
            if (NEED_GRAD) {
                gx2_re[tid] += ax2r; gx2_im[tid] += ax2i;
                gy2_re[tid] += ay2r; gy2_im[tid] += ay2i;
                gz2_re[tid] += az2r; gz2_im[tid] += az2i;
            }
        }
    }
}

void launch_p2p_potential_leaf(
    const double* d_tgt, const double* d_src,
    const double* d_q_re, const double* d_q_im,
    const int* d_tgt_offsets, const int* d_tgt_ids,
    const int* d_src_offsets, const int* d_src_ids,
    const int* d_near_offsets, const int* d_near_leaf_ids,
    int n_leaves, double k_re, double k_im,
    double* d_out_re, double* d_out_im)
{
    p2p_leaf_kernel<1, false><<<n_leaves, 128>>>(
        d_tgt, d_src, d_q_re, d_q_im, nullptr, nullptr,
        d_tgt_offsets, d_tgt_ids, d_src_offsets, d_src_ids,
        d_near_offsets, d_near_leaf_ids, n_leaves, k_re, k_im,
        d_out_re, d_out_im, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
}

void launch_p2p_potential_batch2_leaf(
    const double* d_tgt, const double* d_src,
    const double* d_q1_re, const double* d_q1_im,
    const double* d_q2_re, const double* d_q2_im,
    const int* d_tgt_offsets, const int* d_tgt_ids,
    const int* d_src_offsets, const int* d_src_ids,
    const int* d_near_offsets, const int* d_near_leaf_ids,
    int n_leaves, double k_re, double k_im,
    double* d_out1_re, double* d_out1_im,
    double* d_out2_re, double* d_out2_im)
{
    p2p_leaf_kernel<2, false><<<n_leaves, 128>>>(
        d_tgt, d_src, d_q1_re, d_q1_im, d_q2_re, d_q2_im,
        d_tgt_offsets, d_tgt_ids, d_src_offsets, d_src_ids,
        d_near_offsets, d_near_leaf_ids, n_leaves, k_re, k_im,
        d_out1_re, d_out1_im, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        d_out2_re, d_out2_im, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
}

template <bool NEED_GRAD>
__global__ void p2p_leaf_batch4_kernel(
    const double* __restrict__ tgt_xyz,
    const double* __restrict__ src_xyz,
    const double* __restrict__ q1_re, const double* __restrict__ q1_im,
    const double* __restrict__ q2_re, const double* __restrict__ q2_im,
    const double* __restrict__ q3_re, const double* __restrict__ q3_im,
    const double* __restrict__ q4_re, const double* __restrict__ q4_im,
    const int* __restrict__ tgt_offsets,
    const int* __restrict__ tgt_ids,
    const int* __restrict__ src_offsets,
    const int* __restrict__ src_ids,
    const int* __restrict__ near_offsets,
    const int* __restrict__ near_leaf_ids,
    int n_leaves, double k_re, double k_im,
    double* __restrict__ pot1_re, double* __restrict__ pot1_im,
    double* __restrict__ gx1_re, double* __restrict__ gx1_im,
    double* __restrict__ gy1_re, double* __restrict__ gy1_im,
    double* __restrict__ gz1_re, double* __restrict__ gz1_im,
    double* __restrict__ pot2_re, double* __restrict__ pot2_im,
    double* __restrict__ gx2_re, double* __restrict__ gx2_im,
    double* __restrict__ gy2_re, double* __restrict__ gy2_im,
    double* __restrict__ gz2_re, double* __restrict__ gz2_im,
    double* __restrict__ pot3_re, double* __restrict__ pot3_im,
    double* __restrict__ gx3_re, double* __restrict__ gx3_im,
    double* __restrict__ gy3_re, double* __restrict__ gy3_im,
    double* __restrict__ gz3_re, double* __restrict__ gz3_im,
    double* __restrict__ pot4_re, double* __restrict__ pot4_im,
    double* __restrict__ gx4_re, double* __restrict__ gx4_im,
    double* __restrict__ gy4_re, double* __restrict__ gy4_im,
    double* __restrict__ gz4_re, double* __restrict__ gz4_im)
{
    int leaf = blockIdx.x;
    if (leaf >= n_leaves) return;

    int t0 = tgt_offsets[leaf];
    int t1 = tgt_offsets[leaf + 1];
    for (int ti = t0 + threadIdx.x; ti < t1; ti += blockDim.x) {
        int tid = tgt_ids[ti];
        double tx = tgt_xyz[tid * 3];
        double ty = tgt_xyz[tid * 3 + 1];
        double tz = tgt_xyz[tid * 3 + 2];

        double p1r = 0.0, p1i = 0.0, p2r = 0.0, p2i = 0.0;
        double p3r = 0.0, p3i = 0.0, p4r = 0.0, p4i = 0.0;
        double ax1r = 0.0, ax1i = 0.0, ay1r = 0.0, ay1i = 0.0, az1r = 0.0, az1i = 0.0;
        double ax2r = 0.0, ax2i = 0.0, ay2r = 0.0, ay2i = 0.0, az2r = 0.0, az2i = 0.0;
        double ax3r = 0.0, ax3i = 0.0, ay3r = 0.0, ay3i = 0.0, az3r = 0.0, az3i = 0.0;
        double ax4r = 0.0, ax4i = 0.0, ay4r = 0.0, ay4i = 0.0, az4r = 0.0, az4i = 0.0;
        const double inv4pi = 0.07957747154594767;

        int n0 = near_offsets[leaf];
        int n1 = near_offsets[leaf + 1];
        for (int pass = -1; pass < n1 - n0; pass++) {
            int src_leaf = (pass < 0) ? leaf : near_leaf_ids[n0 + pass];
            int s0 = src_offsets[src_leaf];
            int s1 = src_offsets[src_leaf + 1];
            for (int si = s0; si < s1; si++) {
                int sid = src_ids[si];
                double dx = tx - src_xyz[sid * 3];
                double dy = ty - src_xyz[sid * 3 + 1];
                double dz = tz - src_xyz[sid * 3 + 2];
                double R = sqrt(dx*dx + dy*dy + dz*dz);
                if (R < 1e-12) continue;

                double inv_R = 1.0 / R;
                double eR = exp(-k_im * R);
                double phase = k_re * R;
                double cp = cos(phase), sp = sin(phase);
                double G_re = eR * cp * inv4pi * inv_R;
                double G_im = eR * sp * inv4pi * inv_R;
                double gG_re = 0.0, gG_im = 0.0;
                if (NEED_GRAD) {
                    double fac_re = (-k_im - inv_R) * inv_R;
                    double fac_im = k_re * inv_R;
                    gG_re = G_re * fac_re - G_im * fac_im;
                    gG_im = G_re * fac_im + G_im * fac_re;
                }
#define ACC4(QR, QI, PR, PI, AXR, AXI, AYR, AYI, AZR, AZI) \
                do { \
                    double qr = (QR), qi = (QI); \
                    PR += G_re * qr - G_im * qi; \
                    PI += G_re * qi + G_im * qr; \
                    if (NEED_GRAD) { \
                        double gr = gG_re * qr - gG_im * qi; \
                        double gi = gG_re * qi + gG_im * qr; \
                        AXR += gr * dx; AXI += gi * dx; \
                        AYR += gr * dy; AYI += gi * dy; \
                        AZR += gr * dz; AZI += gi * dz; \
                    } \
                } while (0)
                ACC4(q1_re[sid], q1_im[sid], p1r, p1i, ax1r, ax1i, ay1r, ay1i, az1r, az1i);
                ACC4(q2_re[sid], q2_im[sid], p2r, p2i, ax2r, ax2i, ay2r, ay2i, az2r, az2i);
                ACC4(q3_re[sid], q3_im[sid], p3r, p3i, ax3r, ax3i, ay3r, ay3i, az3r, az3i);
                ACC4(q4_re[sid], q4_im[sid], p4r, p4i, ax4r, ax4i, ay4r, ay4i, az4r, az4i);
#undef ACC4
            }
        }

#define STORE4(PR, PI, GXR, GXI, GYR, GYI, GZR, GZI, PV_R, PV_I, AXR, AXI, AYR, AYI, AZR, AZI) \
        do { \
            if (PR) { PR[tid] += PV_R; PI[tid] += PV_I; } \
            if (NEED_GRAD) { \
                GXR[tid] += AXR; GXI[tid] += AXI; \
                GYR[tid] += AYR; GYI[tid] += AYI; \
                GZR[tid] += AZR; GZI[tid] += AZI; \
            } \
        } while (0)
        STORE4(pot1_re, pot1_im, gx1_re, gx1_im, gy1_re, gy1_im, gz1_re, gz1_im,
               p1r, p1i, ax1r, ax1i, ay1r, ay1i, az1r, az1i);
        STORE4(pot2_re, pot2_im, gx2_re, gx2_im, gy2_re, gy2_im, gz2_re, gz2_im,
               p2r, p2i, ax2r, ax2i, ay2r, ay2i, az2r, az2i);
        STORE4(pot3_re, pot3_im, gx3_re, gx3_im, gy3_re, gy3_im, gz3_re, gz3_im,
               p3r, p3i, ax3r, ax3i, ay3r, ay3i, az3r, az3i);
        STORE4(pot4_re, pot4_im, gx4_re, gx4_im, gy4_re, gy4_im, gz4_re, gz4_im,
               p4r, p4i, ax4r, ax4i, ay4r, ay4i, az4r, az4i);
#undef STORE4
    }
}

void launch_p2p_potential_batch4_leaf(
    const double* d_tgt, const double* d_src,
    const double* d_q1_re, const double* d_q1_im,
    const double* d_q2_re, const double* d_q2_im,
    const double* d_q3_re, const double* d_q3_im,
    const double* d_q4_re, const double* d_q4_im,
    const int* d_tgt_offsets, const int* d_tgt_ids,
    const int* d_src_offsets, const int* d_src_ids,
    const int* d_near_offsets, const int* d_near_leaf_ids,
    int n_leaves, double k_re, double k_im,
    double* d_out1_re, double* d_out1_im,
    double* d_out2_re, double* d_out2_im,
    double* d_out3_re, double* d_out3_im,
    double* d_out4_re, double* d_out4_im)
{
    p2p_leaf_batch4_kernel<false><<<n_leaves, 128>>>(
        d_tgt, d_src,
        d_q1_re, d_q1_im, d_q2_re, d_q2_im, d_q3_re, d_q3_im, d_q4_re, d_q4_im,
        d_tgt_offsets, d_tgt_ids, d_src_offsets, d_src_ids,
        d_near_offsets, d_near_leaf_ids, n_leaves, k_re, k_im,
        d_out1_re, d_out1_im, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        d_out2_re, d_out2_im, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        d_out3_re, d_out3_im, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        d_out4_re, d_out4_im, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
}

void launch_p2p_gradient_leaf(
    const double* d_tgt, const double* d_src,
    const double* d_q_re, const double* d_q_im,
    const int* d_tgt_offsets, const int* d_tgt_ids,
    const int* d_src_offsets, const int* d_src_ids,
    const int* d_near_offsets, const int* d_near_leaf_ids,
    int n_leaves, double k_re, double k_im,
    double* d_gx_re, double* d_gx_im,
    double* d_gy_re, double* d_gy_im,
    double* d_gz_re, double* d_gz_im)
{
    p2p_leaf_kernel<1, true><<<n_leaves, 128>>>(
        d_tgt, d_src, d_q_re, d_q_im, nullptr, nullptr,
        d_tgt_offsets, d_tgt_ids, d_src_offsets, d_src_ids,
        d_near_offsets, d_near_leaf_ids, n_leaves, k_re, k_im,
        nullptr, nullptr, d_gx_re, d_gx_im, d_gy_re, d_gy_im, d_gz_re, d_gz_im,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
}

__global__ void p2p_hessian_leaf_kernel(
    const double* __restrict__ tgt_xyz,
    const double* __restrict__ src_xyz,
    const double* __restrict__ q_re,
    const double* __restrict__ q_im,
    const int* __restrict__ tgt_offsets,
    const int* __restrict__ tgt_ids,
    const int* __restrict__ src_offsets,
    const int* __restrict__ src_ids,
    const int* __restrict__ near_offsets,
    const int* __restrict__ near_leaf_ids,
    int n_leaves, double k_re, double k_im,
    double* __restrict__ hess_re,
    double* __restrict__ hess_im)
{
    const int leaf = blockIdx.x;
    if (leaf >= n_leaves) return;
    const double inv4pi = 0.07957747154594767;
    const double k2_re = k_re * k_re - k_im * k_im;
    const double k2_im = 2.0 * k_re * k_im;

    for (int ti = tgt_offsets[leaf] + threadIdx.x;
         ti < tgt_offsets[leaf + 1]; ti += blockDim.x) {
        const int tid = tgt_ids[ti];
        const double tx = tgt_xyz[3 * tid];
        const double ty = tgt_xyz[3 * tid + 1];
        const double tz = tgt_xyz[3 * tid + 2];
        double acc_re[6] = {0, 0, 0, 0, 0, 0};
        double acc_im[6] = {0, 0, 0, 0, 0, 0};

        const int near_begin = near_offsets[leaf];
        const int near_end = near_offsets[leaf + 1];
        for (int pass = -1; pass < near_end - near_begin; pass++) {
            const int source_leaf =
                pass < 0 ? leaf : near_leaf_ids[near_begin + pass];
            for (int si = src_offsets[source_leaf];
                 si < src_offsets[source_leaf + 1]; si++) {
                const int sid = src_ids[si];
                const double dx = tx - src_xyz[3 * sid];
                const double dy = ty - src_xyz[3 * sid + 1];
                const double dz = tz - src_xyz[3 * sid + 2];
                const double radius =
                    sqrt(dx * dx + dy * dy + dz * dz);
                if (radius < 1.0e-12) continue;
                const double inv_r = 1.0 / radius;
                const double inv_r2 = inv_r * inv_r;
                const double attenuation = exp(-k_im * radius);
                const double phase = k_re * radius;
                const double green_re =
                    attenuation * cos(phase) * inv4pi * inv_r;
                const double green_im =
                    attenuation * sin(phase) * inv4pi * inv_r;

                // A = 3/r^2 - 3 i k/r - k^2,
                // B = 1/r^2 - i k/r, and
                // Hess(G) = G [A rhat rhat^T - B I].
                const double a_re =
                    3.0 * inv_r2 + 3.0 * k_im * inv_r - k2_re;
                const double a_im =
                    -3.0 * k_re * inv_r - k2_im;
                const double b_re = inv_r2 + k_im * inv_r;
                const double b_im = -k_re * inv_r;
                const double ga_re =
                    green_re * a_re - green_im * a_im;
                const double ga_im =
                    green_re * a_im + green_im * a_re;
                const double gb_re =
                    green_re * b_re - green_im * b_im;
                const double gb_im =
                    green_re * b_im + green_im * b_re;
                const double unit[3] = {
                    dx * inv_r, dy * inv_r, dz * inv_r
                };
                const double qr = q_re[sid];
                const double qi = q_im[sid];
                const int row[6] = {0, 0, 0, 1, 1, 2};
                const int col[6] = {0, 1, 2, 1, 2, 2};
                for (int component = 0; component < 6; component++) {
                    double hr =
                        ga_re * unit[row[component]] * unit[col[component]];
                    double hi =
                        ga_im * unit[row[component]] * unit[col[component]];
                    if (row[component] == col[component]) {
                        hr -= gb_re;
                        hi -= gb_im;
                    }
                    acc_re[component] += hr * qr - hi * qi;
                    acc_im[component] += hr * qi + hi * qr;
                }
            }
        }
        for (int component = 0; component < 6; component++) {
            hess_re[6 * tid + component] += acc_re[component];
            hess_im[6 * tid + component] += acc_im[component];
        }
    }
}

__device__ inline float p2p_inverse_sqrt(float value)
{
    return rsqrtf(value);
}

__device__ inline double p2p_inverse_sqrt(double value)
{
    return 1.0 / sqrt(value);
}

__device__ inline float p2p_attenuation(float value)
{
    return expf(value);
}

__device__ inline double p2p_attenuation(double value)
{
    return exp(value);
}

__device__ inline void p2p_sine_cosine(
    float value, float* sine, float* cosine)
{
    sincosf(value, sine, cosine);
}

__device__ inline void p2p_sine_cosine(
    double value, double* sine, double* cosine)
{
    sincos(value, sine, cosine);
}

template <bool FastTrig>
__device__ inline void p2p_pair_sine_cosine(
    float value, float* sine, float* cosine)
{
    if (FastTrig)
        __sincosf(value, sine, cosine);
    else
        sincosf(value, sine, cosine);
}

template <bool FastTrig>
__device__ inline void p2p_pair_sine_cosine(
    double value, double* sine, double* cosine)
{
    sincos(value, sine, cosine);
}

#include "p2p_scalar3.cuh"

template <typename ComputeReal>
__global__ void p2p_grad_hessian_batch3_leaf_kernel(
    const double* __restrict__ tgt_xyz,
    const double* __restrict__ src_xyz,
    const double* __restrict__ q1_re,
    const double* __restrict__ q1_im,
    const double* __restrict__ q2_re,
    const double* __restrict__ q2_im,
    const double* __restrict__ q3_re,
    const double* __restrict__ q3_im,
    const int* __restrict__ tgt_offsets,
    const int* __restrict__ tgt_ids,
    const int* __restrict__ src_offsets,
    const int* __restrict__ src_ids,
    const int* __restrict__ near_offsets,
    const int* __restrict__ near_leaf_ids,
    int n_leaves, double k_re, double k_im,
    double* __restrict__ gx1_re,
    double* __restrict__ gx1_im,
    double* __restrict__ gy1_re,
    double* __restrict__ gy1_im,
    double* __restrict__ gz1_re,
    double* __restrict__ gz1_im,
    double* __restrict__ gx2_re,
    double* __restrict__ gx2_im,
    double* __restrict__ gy2_re,
    double* __restrict__ gy2_im,
    double* __restrict__ gz2_re,
    double* __restrict__ gz2_im,
    double* __restrict__ gx3_re,
    double* __restrict__ gx3_im,
    double* __restrict__ gy3_re,
    double* __restrict__ gy3_im,
    double* __restrict__ gz3_re,
    double* __restrict__ gz3_im,
    double* __restrict__ hess1_re,
    double* __restrict__ hess1_im,
    double* __restrict__ hess2_re,
    double* __restrict__ hess2_im,
    double* __restrict__ hess3_re,
    double* __restrict__ hess3_im)
{
    const int leaf = blockIdx.x;
    if (leaf >= n_leaves) return;
    const ComputeReal real_k = static_cast<ComputeReal>(k_re);
    const ComputeReal imaginary_k = static_cast<ComputeReal>(k_im);
    const ComputeReal inv4pi =
        static_cast<ComputeReal>(0.07957747154594767);
    const ComputeReal k2_re =
        real_k * real_k - imaginary_k * imaginary_k;
    const ComputeReal k2_im =
        static_cast<ComputeReal>(2.0) * real_k * imaginary_k;
    const int row[6] = {0, 0, 0, 1, 1, 2};
    const int col[6] = {0, 1, 2, 1, 2, 2};

    for (int ti = tgt_offsets[leaf] + threadIdx.x;
        ti < tgt_offsets[leaf + 1]; ti += blockDim.x) {
        const int tid = tgt_ids[ti];
        const ComputeReal tx =
            static_cast<ComputeReal>(tgt_xyz[3 * tid]);
        const ComputeReal ty =
            static_cast<ComputeReal>(tgt_xyz[3 * tid + 1]);
        const ComputeReal tz =
            static_cast<ComputeReal>(tgt_xyz[3 * tid + 2]);
        ComputeReal acc1_re[6] = {0, 0, 0, 0, 0, 0};
        ComputeReal acc1_im[6] = {0, 0, 0, 0, 0, 0};
        ComputeReal acc2_re[6] = {0, 0, 0, 0, 0, 0};
        ComputeReal acc2_im[6] = {0, 0, 0, 0, 0, 0};
        ComputeReal acc3_re[6] = {0, 0, 0, 0, 0, 0};
        ComputeReal acc3_im[6] = {0, 0, 0, 0, 0, 0};
        ComputeReal grad1_re[3] = {0, 0, 0};
        ComputeReal grad1_im[3] = {0, 0, 0};
        ComputeReal grad2_re[3] = {0, 0, 0};
        ComputeReal grad2_im[3] = {0, 0, 0};
        ComputeReal grad3_re[3] = {0, 0, 0};
        ComputeReal grad3_im[3] = {0, 0, 0};

        const int near_begin = near_offsets[leaf];
        const int near_end = near_offsets[leaf + 1];
        for (int pass = -1; pass < near_end - near_begin; pass++) {
            const int source_leaf =
                pass < 0 ? leaf : near_leaf_ids[near_begin + pass];
            for (int si = src_offsets[source_leaf];
                si < src_offsets[source_leaf + 1]; si++) {
                const int sid = src_ids[si];
                const ComputeReal dx = tx -
                    static_cast<ComputeReal>(src_xyz[3 * sid]);
                const ComputeReal dy = ty -
                    static_cast<ComputeReal>(src_xyz[3 * sid + 1]);
                const ComputeReal dz = tz -
                    static_cast<ComputeReal>(src_xyz[3 * sid + 2]);
                const ComputeReal radius_squared =
                    dx * dx + dy * dy + dz * dz;
                if (radius_squared <
                    static_cast<ComputeReal>(1.0e-24))
                    continue;
                const ComputeReal inv_r =
                    p2p_inverse_sqrt(radius_squared);
                const ComputeReal radius = radius_squared * inv_r;
                const ComputeReal inv_r2 = inv_r * inv_r;
                const ComputeReal attenuation =
                    imaginary_k == static_cast<ComputeReal>(0)
                        ? static_cast<ComputeReal>(1)
                        : p2p_attenuation(-imaginary_k * radius);
                const ComputeReal phase = real_k * radius;
                ComputeReal sine = 0;
                ComputeReal cosine = 0;
                p2p_sine_cosine(phase, &sine, &cosine);
                const ComputeReal green_re =
                    attenuation * cosine * inv4pi * inv_r;
                const ComputeReal green_im =
                    attenuation * sine * inv4pi * inv_r;
                const ComputeReal gradient_factor_re =
                    (-imaginary_k - inv_r) * inv_r;
                const ComputeReal gradient_factor_im = real_k * inv_r;
                const ComputeReal gradient_green_re =
                    green_re * gradient_factor_re -
                    green_im * gradient_factor_im;
                const ComputeReal gradient_green_im =
                    green_re * gradient_factor_im +
                    green_im * gradient_factor_re;
                const ComputeReal a_re =
                    static_cast<ComputeReal>(3.0) * inv_r2 +
                    static_cast<ComputeReal>(3.0) *
                        imaginary_k * inv_r - k2_re;
                const ComputeReal a_im =
                    -static_cast<ComputeReal>(3.0) *
                        real_k * inv_r - k2_im;
                const ComputeReal b_re =
                    inv_r2 + imaginary_k * inv_r;
                const ComputeReal b_im = -real_k * inv_r;
                const ComputeReal ga_re =
                    green_re * a_re - green_im * a_im;
                const ComputeReal ga_im =
                    green_re * a_im + green_im * a_re;
                const ComputeReal gb_re =
                    green_re * b_re - green_im * b_im;
                const ComputeReal gb_im =
                    green_re * b_im + green_im * b_re;
                const ComputeReal unit[3] = {
                    dx * inv_r, dy * inv_r, dz * inv_r
                };
                const ComputeReal qr[3] = {
                    static_cast<ComputeReal>(q1_re[sid]),
                    static_cast<ComputeReal>(q2_re[sid]),
                    static_cast<ComputeReal>(q3_re[sid])
                };
                const ComputeReal qi[3] = {
                    static_cast<ComputeReal>(q1_im[sid]),
                    static_cast<ComputeReal>(q2_im[sid]),
                    static_cast<ComputeReal>(q3_im[sid])
                };
                const ComputeReal displacement[3] = {dx, dy, dz};
                for (int axis = 0; axis < 3; axis++) {
#define ACCUMULATE_GRADIENT(GRAD_RE, GRAD_IM, INDEX) \
                    do { \
                        const ComputeReal value_re = \
                            gradient_green_re * qr[INDEX] - \
                            gradient_green_im * qi[INDEX]; \
                        const ComputeReal value_im = \
                            gradient_green_re * qi[INDEX] + \
                            gradient_green_im * qr[INDEX]; \
                        (GRAD_RE)[axis] += value_re * displacement[axis]; \
                        (GRAD_IM)[axis] += value_im * displacement[axis]; \
                    } while (0)
                    ACCUMULATE_GRADIENT(grad1_re, grad1_im, 0);
                    ACCUMULATE_GRADIENT(grad2_re, grad2_im, 1);
                    ACCUMULATE_GRADIENT(grad3_re, grad3_im, 2);
#undef ACCUMULATE_GRADIENT
                }
                for (int component = 0; component < 6; component++) {
                    ComputeReal hr =
                        ga_re * unit[row[component]] * unit[col[component]];
                    ComputeReal hi =
                        ga_im * unit[row[component]] * unit[col[component]];
                    if (row[component] == col[component]) {
                        hr -= gb_re;
                        hi -= gb_im;
                    }
#define ACCUMULATE_HESSIAN(ACC_RE, ACC_IM, INDEX) \
                    do { \
                        (ACC_RE)[component] += hr * qr[INDEX] - hi * qi[INDEX]; \
                        (ACC_IM)[component] += hr * qi[INDEX] + hi * qr[INDEX]; \
                    } while (0)
                    ACCUMULATE_HESSIAN(acc1_re, acc1_im, 0);
                    ACCUMULATE_HESSIAN(acc2_re, acc2_im, 1);
                    ACCUMULATE_HESSIAN(acc3_re, acc3_im, 2);
#undef ACCUMULATE_HESSIAN
                }
            }
        }
        for (int component = 0; component < 6; component++) {
            const int offset = 6 * tid + component;
            hess1_re[offset] += acc1_re[component];
            hess1_im[offset] += acc1_im[component];
            hess2_re[offset] += acc2_re[component];
            hess2_im[offset] += acc2_im[component];
            hess3_re[offset] += acc3_re[component];
            hess3_im[offset] += acc3_im[component];
        }
        gx1_re[tid] += grad1_re[0]; gx1_im[tid] += grad1_im[0];
        gy1_re[tid] += grad1_re[1]; gy1_im[tid] += grad1_im[1];
        gz1_re[tid] += grad1_re[2]; gz1_im[tid] += grad1_im[2];
        gx2_re[tid] += grad2_re[0]; gx2_im[tid] += grad2_im[0];
        gy2_re[tid] += grad2_re[1]; gy2_im[tid] += grad2_im[1];
        gz2_re[tid] += grad2_re[2]; gz2_im[tid] += grad2_im[2];
        gx3_re[tid] += grad3_re[0]; gx3_im[tid] += grad3_im[0];
        gy3_re[tid] += grad3_re[1]; gy3_im[tid] += grad3_im[1];
        gz3_re[tid] += grad3_re[2]; gz3_im[tid] += grad3_im[2];
    }
}

template <typename ComputeReal>
__device__ __forceinline__ void accumulate_vector_values(
    ComputeReal dx,
    ComputeReal dy,
    ComputeReal dz,
    const ComputeReal unit[3],
    ComputeReal gradient_green_re,
    ComputeReal gradient_green_im,
    ComputeReal ga_re,
    ComputeReal ga_im,
    ComputeReal gb_re,
    ComputeReal gb_im,
    const ComputeReal qr[3],
    const ComputeReal qi[3],
    ComputeReal curl_acc_re[3],
    ComputeReal curl_acc_im[3],
    ComputeReal action_acc_re[3],
    ComputeReal action_acc_im[3])
{
    ComputeReal gradient_q_re[3];
    ComputeReal gradient_q_im[3];
#pragma unroll
    for (int source = 0; source < 3; source++) {
        gradient_q_re[source] =
            gradient_green_re * qr[source] -
            gradient_green_im * qi[source];
        gradient_q_im[source] =
            gradient_green_re * qi[source] +
            gradient_green_im * qr[source];
    }
    curl_acc_re[0] +=
        dy * gradient_q_re[0] - dx * gradient_q_re[1];
    curl_acc_im[0] +=
        dy * gradient_q_im[0] - dx * gradient_q_im[1];
    curl_acc_re[1] +=
        dz * gradient_q_re[0] - dx * gradient_q_re[2];
    curl_acc_im[1] +=
        dz * gradient_q_im[0] - dx * gradient_q_im[2];
    curl_acc_re[2] +=
        dz * gradient_q_re[1] - dy * gradient_q_re[2];
    curl_acc_im[2] +=
        dz * gradient_q_im[1] - dy * gradient_q_im[2];

    ComputeReal dot_q_re = 0;
    ComputeReal dot_q_im = 0;
#pragma unroll
    for (int source = 0; source < 3; source++) {
        dot_q_re += unit[source] * qr[source];
        dot_q_im += unit[source] * qi[source];
    }
    const ComputeReal isotropic_re =
        static_cast<ComputeReal>(2.0) * gb_re - ga_re;
    const ComputeReal isotropic_im =
        static_cast<ComputeReal>(2.0) * gb_im - ga_im;
    const ComputeReal radial_re =
        ga_re * dot_q_re - ga_im * dot_q_im;
    const ComputeReal radial_im =
        ga_re * dot_q_im + ga_im * dot_q_re;
#pragma unroll
    for (int component = 0; component < 3; component++) {
        action_acc_re[component] +=
            unit[component] * radial_re +
            isotropic_re * qr[component] -
            isotropic_im * qi[component];
        action_acc_im[component] +=
            unit[component] * radial_im +
            isotropic_re * qi[component] +
            isotropic_im * qr[component];
    }
}

// Fuse compensated products and sums before normalization. This preserves
// the two-component result while avoiding a normalization after every product.
__device__ __forceinline__ void cp_vector_action(
    P2PCompensated dx,P2PCompensated dy,P2PCompensated dz,
    const P2PCompensated unit[3],P2PCompensated gr,P2PCompensated gi,
    P2PCompensated ga_re,P2PCompensated ga_im,P2PCompensated ir,P2PCompensated ii,
    const P2PCompensated qr[3],const P2PCompensated qi[3],
    P2PCompensated cr[3],P2PCompensated ci[3],P2PCompensated ar[3],P2PCompensated ai[3]) {
    P2PCompensated gqr[3],gqi[3];
#pragma unroll
    for(int j=0;j<3;++j) {
        gqr[j]=cp_fma(gr,qr[j],-gi*qi[j]);
        gqi[j]=cp_fma(gr,qi[j],gi*qr[j]);
    }
    cr[0]=cp_fma(dy,gqr[0],cp_fma_raw(-dx,gqr[1],cr[0]));
    ci[0]=cp_fma(dy,gqi[0],cp_fma_raw(-dx,gqi[1],ci[0]));
    cr[1]=cp_fma(dz,gqr[0],cp_fma_raw(-dx,gqr[2],cr[1]));
    ci[1]=cp_fma(dz,gqi[0],cp_fma_raw(-dx,gqi[2],ci[1]));
    cr[2]=cp_fma(dz,gqr[1],cp_fma_raw(-dy,gqr[2],cr[2]));
    ci[2]=cp_fma(dz,gqi[1],cp_fma_raw(-dy,gqi[2],ci[2]));
    P2PCompensated dr(0),di(0);
#pragma unroll
    for(int j=0;j<3;++j) {dr=cp_fma(unit[j],qr[j],dr);di=cp_fma(unit[j],qi[j],di);}
    const auto rr=cp_fma(ga_re,dr,-ga_im*di),ri=cp_fma(ga_re,di,ga_im*dr);
#pragma unroll
    for(int j=0;j<3;++j) {
        ar[j]=cp_fma(unit[j],rr,cp_fma_raw(ir,qr[j],cp_fma_raw(-ii,qi[j],ar[j])));
        ai[j]=cp_fma(unit[j],ri,cp_fma_raw(ir,qi[j],cp_fma_raw(ii,qr[j],ai[j])));
    }
}

template <>
__device__ __forceinline__ void accumulate_vector_values<P2PCompensated>(
    P2PCompensated dx,P2PCompensated dy,P2PCompensated dz,
    const P2PCompensated unit[3],P2PCompensated gr,P2PCompensated gi,
    P2PCompensated ga_re,P2PCompensated ga_im,P2PCompensated gb_re,P2PCompensated gb_im,
    const P2PCompensated qr[3],const P2PCompensated qi[3],
    P2PCompensated cr[3],P2PCompensated ci[3],P2PCompensated ar[3],P2PCompensated ai[3]) {
    const auto ir=cp_fma(P2PCompensated(2),gb_re,-ga_re);
    const auto ii=cp_fma(P2PCompensated(2),gb_im,-ga_im);
    cp_vector_action(dx,dy,dz,unit,gr,gi,ga_re,ga_im,ir,ii,qr,qi,cr,ci,ar,ai);
}

struct P2PDirectRadial {
    template<class R>
    __device__ __forceinline__ bool apply(R,R,R,const R*,const R*,R*,R*,R*,R*) const {return false;}
};
__device__ __forceinline__ bool table_coefficients(const bem_p2p_table::Cell* cells,
        double s,double k2,P2PCompensated (&a)[6]) {
    double v[6];if(!bem_p2p_table::evaluate(cells,s,k2,v))return false;
#pragma unroll
    for(int i=0;i<6;++i)a[i]=P2PCompensated(v[i]);
    return true;
}
__device__ __forceinline__ bool table_coefficients(const bem_p2p_table::PackedCell* cells,
        double s,double k2,P2PCompensated (&a)[6]) {
    bem_p2p_table::Pair v[6];if(!bem_p2p_table::evaluate(cells,s,k2,v))return false;
#pragma unroll
    for(int i=0;i<6;++i)a[i]=P2PCompensated::parts(v[i].hi,v[i].lo);
    return true;
}
template<class Cell> struct P2PTabulatedRadial {
    const Cell* cells;
    double k2;
    __device__ __forceinline__ bool apply(P2PCompensated dx,P2PCompensated dy,P2PCompensated dz,
            const P2PCompensated* qr,const P2PCompensated* qi,P2PCompensated* cr,P2PCompensated* ci,
            P2PCompensated* ar,P2PCompensated* ai) const {
        const double x=double(dx),y=double(dy),z=double(dz);
        P2PCompensated a[6];
        if(!table_coefficients(cells,x*x+y*y+z*z,k2,a))return false;
        const P2PCompensated d[3]={dx,dy,dz};
        cp_vector_action(dx,dy,dz,d,a[0],a[1],a[2],a[3],a[4],a[5],qr,qi,cr,ci,ar,ai);
        return true;
    }
};

template <typename ComputeReal, typename ChargeReal>
__device__ __forceinline__ void accumulate_vector_source_action(
    ComputeReal dx,
    ComputeReal dy,
    ComputeReal dz,
    const ComputeReal unit[3],
    ComputeReal gradient_green_re,
    ComputeReal gradient_green_im,
    ComputeReal ga_re,
    ComputeReal ga_im,
    ComputeReal gb_re,
    ComputeReal gb_im,
    const ChargeReal* __restrict__ qx_re,
    const ChargeReal* __restrict__ qx_im,
    const ChargeReal* __restrict__ qy_re,
    const ChargeReal* __restrict__ qy_im,
    const ChargeReal* __restrict__ qz_re,
    const ChargeReal* __restrict__ qz_im,
    int sid,
    ComputeReal curl_acc_re[3],
    ComputeReal curl_acc_im[3],
    ComputeReal action_acc_re[3],
    ComputeReal action_acc_im[3])
{
    const ComputeReal qr[3] = {
        static_cast<ComputeReal>(qx_re[sid]),
        static_cast<ComputeReal>(qy_re[sid]),
        static_cast<ComputeReal>(qz_re[sid])
    };
    const ComputeReal qi[3] = {
        static_cast<ComputeReal>(qx_im[sid]),
        static_cast<ComputeReal>(qy_im[sid]),
        static_cast<ComputeReal>(qz_im[sid])
    };
    accumulate_vector_values(
        dx, dy, dz, unit,
        gradient_green_re, gradient_green_im,
        ga_re, ga_im, gb_re, gb_im,
        qr, qi,
        curl_acc_re, curl_acc_im,
        action_acc_re, action_acc_im);
}

template <typename ComputeReal, bool RealWaveNumber = false, bool FactorRadial = false>
__global__ void p2p_vector_actions_batch3_leaf_kernel(
    const double* __restrict__ tgt_xyz,
    const double* __restrict__ src_xyz,
    const double* __restrict__ qx_re,
    const double* __restrict__ qx_im,
    const double* __restrict__ qy_re,
    const double* __restrict__ qy_im,
    const double* __restrict__ qz_re,
    const double* __restrict__ qz_im,
    const int* __restrict__ tgt_offsets,
    const int* __restrict__ tgt_ids,
    const int* __restrict__ src_offsets,
    const int* __restrict__ src_ids,
    const int* __restrict__ near_offsets,
    const int* __restrict__ near_leaf_ids,
    const int* __restrict__ near_source_offsets,
    const int* __restrict__ near_source_ids,
    int n_leaves, int leaf_split, double k_re, double k_im,
    double* __restrict__ curl_re,
    double* __restrict__ curl_im,
    double* __restrict__ hessian_action_re,
    double* __restrict__ hessian_action_im)
{
    const int leaf = blockIdx.x / leaf_split;
    const int leaf_part = blockIdx.x - leaf * leaf_split;
    if (leaf >= n_leaves)
        return;
    const ComputeReal real_k = static_cast<ComputeReal>(k_re);
    const ComputeReal imaginary_k = RealWaveNumber
        ? static_cast<ComputeReal>(0) : static_cast<ComputeReal>(k_im);
    const ComputeReal inv4pi =
        static_cast<ComputeReal>(0.07957747154594767);
    const ComputeReal k2_re =
        real_k * real_k - imaginary_k * imaginary_k;
    const ComputeReal k2_im =
        static_cast<ComputeReal>(2.0) * real_k * imaginary_k;

    for (int ti = tgt_offsets[leaf] + threadIdx.x;
         ti < tgt_offsets[leaf + 1]; ti += blockDim.x) {
        const int tid = tgt_ids[ti];
        const ComputeReal tx =
            static_cast<ComputeReal>(tgt_xyz[3 * tid]);
        const ComputeReal ty =
            static_cast<ComputeReal>(tgt_xyz[3 * tid + 1]);
        const ComputeReal tz =
            static_cast<ComputeReal>(tgt_xyz[3 * tid + 2]);
        ComputeReal curl_acc_re[3] = {0, 0, 0};
        ComputeReal curl_acc_im[3] = {0, 0, 0};
        ComputeReal action_acc_re[3] = {0, 0, 0};
        ComputeReal action_acc_im[3] = {0, 0, 0};

        const bool flat_sources =
            near_source_offsets != nullptr &&
            near_source_ids != nullptr;
        const int near_begin = near_offsets[leaf];
        const int near_end = near_offsets[leaf + 1];
        const int pass_count = 1 + near_end - near_begin;
        int pass_index = leaf_part;
        int source_index = 0;
        int source_end = 0;
        const int* selected_source_ids = src_ids;
        if (flat_sources) {
            const int flat_begin = near_source_offsets[leaf];
            const int flat_count =
                near_source_offsets[leaf + 1] - flat_begin;
            source_index = flat_begin +
                static_cast<int>(
                    static_cast<long long>(flat_count) *
                    leaf_part / leaf_split);
            source_end = flat_begin +
                static_cast<int>(
                    static_cast<long long>(flat_count) *
                    (leaf_part + 1) / leaf_split);
            selected_source_ids = near_source_ids;
        } else if (pass_index < pass_count) {
            const int source_leaf =
                pass_index == 0
                    ? leaf
                    : near_leaf_ids[near_begin + pass_index - 1];
            source_index = src_offsets[source_leaf];
            source_end = src_offsets[source_leaf + 1];
        }
        while (true) {
            if (source_index >= source_end) {
                if (flat_sources)
                    break;
                pass_index += leaf_split;
                if (pass_index >= pass_count)
                    break;
                const int source_leaf =
                    pass_index == 0
                        ? leaf
                        : near_leaf_ids[
                            near_begin + pass_index - 1];
                source_index = src_offsets[source_leaf];
                source_end = src_offsets[source_leaf + 1];
                continue;
            }
                const int sid =
                    selected_source_ids[source_index++];
                const ComputeReal dx = tx -
                    static_cast<ComputeReal>(src_xyz[3 * sid]);
                const ComputeReal dy = ty -
                    static_cast<ComputeReal>(src_xyz[3 * sid + 1]);
                const ComputeReal dz = tz -
                    static_cast<ComputeReal>(src_xyz[3 * sid + 2]);
                const ComputeReal radius_squared =
                    dx * dx + dy * dy + dz * dz;
                if (radius_squared <
                    static_cast<ComputeReal>(1.0e-24))
                    continue;
                const ComputeReal inv_r =
                    p2p_inverse_sqrt(radius_squared);
                const ComputeReal radius = radius_squared * inv_r;
                const ComputeReal inv_r2 = inv_r * inv_r;
                const ComputeReal attenuation =
                    imaginary_k == static_cast<ComputeReal>(0)
                        ? static_cast<ComputeReal>(1)
                        : p2p_attenuation(-imaginary_k * radius);
                const ComputeReal phase = real_k * radius;
                ComputeReal sine = 0;
                ComputeReal cosine = 0;
                p2p_sine_cosine(phase, &sine, &cosine);
                const ComputeReal green_re =
                    attenuation * cosine * inv4pi * inv_r;
                const ComputeReal green_im =
                    attenuation * sine * inv4pi * inv_r;
                const ComputeReal gradient_factor_re =
                    (-imaginary_k - inv_r) * inv_r;
                const ComputeReal gradient_factor_im = real_k * inv_r;
                const ComputeReal gradient_green_re =
                    green_re * gradient_factor_re -
                    green_im * gradient_factor_im;
                const ComputeReal gradient_green_im =
                    green_re * gradient_factor_im +
                    green_im * gradient_factor_re;
                ComputeReal ga_re, ga_im, gb_re, gb_im;
                if (FactorRadial) {
                    static_assert(!FactorRadial ||
                        (RealWaveNumber && sizeof(ComputeReal)==sizeof(double)),
                        "factored radial coefficients require strict real-k FP64");
                    bem_p2p::radial_from_gradient_real(
                        gradient_green_re, gradient_green_im, green_re, green_im,
                        k2_re, ga_re, ga_im, gb_re, gb_im);
                } else {
                    const ComputeReal a_re =
                        static_cast<ComputeReal>(3.0) * inv_r2 +
                        static_cast<ComputeReal>(3.0) *
                            imaginary_k * inv_r - k2_re;
                    const ComputeReal a_im =
                        -static_cast<ComputeReal>(3.0) *
                            real_k * inv_r - k2_im;
                    const ComputeReal b_re =
                        inv_r2 + imaginary_k * inv_r;
                    const ComputeReal b_im = -real_k * inv_r;
                    ga_re =
                        green_re * a_re - green_im * a_im;
                    ga_im =
                        green_re * a_im + green_im * a_re;
                    gb_re =
                        green_re * b_re - green_im * b_im;
                    gb_im =
                        green_re * b_im + green_im * b_re;
                }
                const ComputeReal unit[3] = {
                    dx * inv_r, dy * inv_r, dz * inv_r
                };
                accumulate_vector_source_action(
                    dx, dy, dz, unit,
                    gradient_green_re, gradient_green_im,
                    ga_re, ga_im, gb_re, gb_im,
                    qx_re, qx_im, qy_re, qy_im, qz_re, qz_im,
                    sid,
                    curl_acc_re, curl_acc_im,
                    action_acc_re, action_acc_im);
        }
        for (int component = 0; component < 3; component++) {
            const int offset = 3 * tid + component;
            if (leaf_split == 1) {
                curl_re[offset] += curl_acc_re[component];
                curl_im[offset] += curl_acc_im[component];
                hessian_action_re[offset] +=
                    action_acc_re[component];
                hessian_action_im[offset] +=
                    action_acc_im[component];
            } else {
                atomicAdd(
                    curl_re + offset,
                    static_cast<double>(curl_acc_re[component]));
                atomicAdd(
                    curl_im + offset,
                    static_cast<double>(curl_acc_im[component]));
                atomicAdd(
                    hessian_action_re + offset,
                    static_cast<double>(action_acc_re[component]));
                atomicAdd(
                    hessian_action_im + offset,
                    static_cast<double>(action_acc_im[component]));
            }
        }
    }
}

// Shared source tile, using the established arithmetic by default. The
// optional real-wave mixed variant may select fast FP32 trigonometry;
// strict FP64 actions never select that variant.
template <typename ComputeReal, bool FastTrig = false, bool FactorRadial = false>
__device__ __forceinline__ void p2p_shared_source_action(
    ComputeReal dx, ComputeReal dy, ComputeReal dz,
    ComputeReal real_k, ComputeReal imaginary_k, ComputeReal inv4pi,
    ComputeReal k2_re, ComputeReal k2_im,
    const ComputeReal qr[3], const ComputeReal qi[3],
    ComputeReal curl_acc_re[3], ComputeReal curl_acc_im[3],
    ComputeReal action_acc_re[3], ComputeReal action_acc_im[3]) {
    const ComputeReal radius_squared =
        dx * dx + dy * dy + dz * dz;
    if (radius_squared <
        static_cast<ComputeReal>(1.0e-24))
        return;
    const ComputeReal inv_r =
        p2p_inverse_sqrt(radius_squared);
    const ComputeReal radius = radius_squared * inv_r;
    const ComputeReal inv_r2 = inv_r * inv_r;
    const ComputeReal attenuation =
        imaginary_k == static_cast<ComputeReal>(0)
            ? static_cast<ComputeReal>(1)
            : p2p_attenuation(-imaginary_k * radius);
    const ComputeReal phase = real_k * radius;
    ComputeReal sine = 0;
    ComputeReal cosine = 0;
    p2p_pair_sine_cosine<FastTrig>(phase, &sine, &cosine);
    const ComputeReal green_re =
        attenuation * cosine * inv4pi * inv_r;
    const ComputeReal green_im =
        attenuation * sine * inv4pi * inv_r;
    const ComputeReal gradient_factor_re =
        (-imaginary_k - inv_r) * inv_r;
    const ComputeReal gradient_factor_im = real_k * inv_r;
    const ComputeReal gradient_green_re =
        green_re * gradient_factor_re -
        green_im * gradient_factor_im;
    const ComputeReal gradient_green_im =
        green_re * gradient_factor_im +
        green_im * gradient_factor_re;
    ComputeReal ga_re,ga_im,gb_re,gb_im;
    if(FactorRadial) {
        // For real k, bG=-gradG and aG=-3*gradG-k^2*G. Reuse the
        // accurate gradient; do not recompute the same complex products.
        bem_p2p::radial_from_gradient_real(gradient_green_re,gradient_green_im,
            green_re,green_im,k2_re,ga_re,ga_im,gb_re,gb_im);
    } else {
    const ComputeReal a_re =
        static_cast<ComputeReal>(3.0) * inv_r2 +
        static_cast<ComputeReal>(3.0) *
            imaginary_k * inv_r - k2_re;
    const ComputeReal a_im =
        -static_cast<ComputeReal>(3.0) *
            real_k * inv_r - k2_im;
    const ComputeReal b_re =
        inv_r2 + imaginary_k * inv_r;
    const ComputeReal b_im = -real_k * inv_r;
    ga_re =
        green_re * a_re - green_im * a_im;
    ga_im =
        green_re * a_im + green_im * a_re;
    gb_re =
        green_re * b_re - green_im * b_im;
    gb_im =
        green_re * b_im + green_im * b_re;
    }
    const ComputeReal unit[3] = {
        dx * inv_r, dy * inv_r, dz * inv_r
    };
    accumulate_vector_values(
        dx, dy, dz, unit,
        gradient_green_re, gradient_green_im,
        ga_re, ga_im, gb_re, gb_im,
        qr, qi,
        curl_acc_re, curl_acc_im,
        action_acc_re, action_acc_im);
}

struct P2PTableBuffer {
    void* table=nullptr;
    int pools=0;
    explicit P2PTableBuffer(const std::vector<bem_p2p_table::AnchorCell>& cells) {
        upload(cells.data(),cells.size()*sizeof(cells[0]));
    }
    P2PTableBuffer(const std::vector<bem_p2p_table::Cell>& full,bool packed) {
        std::vector<bem_p2p_table::PackedCell> split;
        if(packed)split=bem_p2p_table::pack(full);
        const void* host=packed?static_cast<const void*>(split.data()):full.data();
        const size_t bytes=packed?split.size()*sizeof(split[0]):full.size()*sizeof(full[0]);
        upload(host,bytes);
    }
    void upload(const void* host,size_t bytes) {
        cudaStream_t stream=0;
        // Legacy CUDA devices can use the synchronous allocation path.
        int device=0;
        CUDA_CHECK(cudaGetDevice(&device));
#if CUDART_VERSION >= 11020
        CUDA_CHECK(cudaDeviceGetAttribute(&pools,cudaDevAttrMemoryPoolsSupported,device));
        if(pools){CUDA_CHECK(cudaMallocAsync(&table,bytes,stream));}
        else
#endif
        {CUDA_CHECK(cudaMalloc(&table,bytes));}
        CUDA_CHECK(cudaMemcpyAsync(table,host,bytes,cudaMemcpyHostToDevice,stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    void release() {
        cudaStream_t stream=0;
#if CUDART_VERSION >= 11020
        if(pools){CUDA_CHECK(cudaFreeAsync(table,stream));}
        else
#endif
        {CUDA_CHECK(cudaFree(table));}
    }
};

#include "p2p_two_media.cuh"

void launch_p2p_two_media_leaf(
    const double* targets,const double* sources,
    const double* qxr,const double* qxi,const double* qyr,const double* qyi,const double* qzr,const double* qzi,
    const int* target_offsets,const int* target_ids,const int* near_offsets,const int* near_ids,int leaves,
    double ker,double kei,double kir,double kii,double cer,double cei,double cir,double cii,
    double* cr,double* ci,double* ar,double* ai,int precision,int threads,int split) {
    if(leaves<0||!targets||!sources||!qxr||!qxi||!qyr||!qyi||!qzr||!qzi||!target_offsets||!target_ids||!near_offsets||!near_ids||!cr||!ci||!ar||!ai)
        throw std::invalid_argument("two-medium P2P dimensions/buffers");
    if(precision<0||precision>3||(threads!=64&&threads!=128&&threads!=256)||split<1||split>128||(split&(split-1)))
        throw std::invalid_argument("two-medium P2P precision/launch parameters");
    if(leaves==0)return;
#define LAUNCH_TWO_MEDIA(TYPE,RADIAL,VALUE) p2p_two_media_shared_kernel<TYPE,RADIAL><<<leaves*split,threads>>>(targets,sources,qxr,qxi,qyr,qyi,qzr,qzi, \
    target_offsets,target_ids,near_offsets,near_ids,leaves,split,ker,kei,kir,kii,cer,cei,cir,cii,cr,ci,ar,ai,VALUE)
    if(precision==3) {
        if(kei!=0 || kii!=0 || cei!=0 || cii!=0 || !(ker>0 && ker<=128 && kir>0 && kir<=128))
            throw std::invalid_argument("intermediate joint radial action requires supported real material");
        P2PTableBuffer buffer(bem_p2p_table::anchor_table(bem_p2p_table::make_coefficients(ker,cer,true,kir,cir)));
        using R=bem_p2p_table::AnchorAction;
        R radial={static_cast<const bem_p2p_table::AnchorCell*>(buffer.table),std::max(ker*ker,kir*kir)};
        static std::atomic<bool> logged(false);
        if(!logged.exchange(true,std::memory_order_relaxed))
            std::fprintf(stderr,"  [P2P host media] intermediate FP32 joint radial table selected\n");
        LAUNCH_TWO_MEDIA(double,R,radial);
        buffer.release();
    } else if(precision==2 && kei==0 && kii==0 && cei==0 && cii==0 &&
       ker>0 && ker<=128 && kir>0 && kir<=128 && bem_env_flag_enabled("BEM_FMM_P2P_RADIAL_TABLE")) {
        const bool packed=std::strcmp(std::getenv("BEM_FMM_P2P_RADIAL_TABLE"),"packed")==0;
        static std::atomic<bool> logged_full(false),logged_packed(false);
        if(!(packed?logged_packed:logged_full).exchange(true,std::memory_order_relaxed))
            std::fprintf(stderr,"  [P2P host media] %s joint radial table selected\n",packed?"packed":"FP64");
        P2PTableBuffer buffer(bem_p2p_table::make_coefficients(ker,cer,true,kir,cir),packed);
        const double k2=std::max(ker*ker,kir*kir);
        if(packed){
            using R=P2PTabulatedRadial<bem_p2p_table::PackedCell>;
            const R radial={static_cast<const bem_p2p_table::PackedCell*>(buffer.table),k2};
            LAUNCH_TWO_MEDIA(P2PCompensated,R,radial);
        }else{
            using R=P2PTabulatedRadial<bem_p2p_table::Cell>;
            const R radial={static_cast<const bem_p2p_table::Cell*>(buffer.table),k2};
            LAUNCH_TWO_MEDIA(P2PCompensated,R,radial);
        }
        buffer.release();
    }else if(precision==2){LAUNCH_TWO_MEDIA(P2PCompensated,P2PDirectRadial,P2PDirectRadial{});}
    else if(precision==1){LAUNCH_TWO_MEDIA(P2PDoubleSingle,P2PDirectRadial,P2PDirectRadial{});}
    else {LAUNCH_TWO_MEDIA(double,P2PDirectRadial,P2PDirectRadial{});}
#undef LAUNCH_TWO_MEDIA
    CUDA_CHECK(cudaGetLastError());
}

template <typename Real, int Tile = 128, bool RealWaveNumber = false, bool FastTrig = false,
          bool LocalCoordinates = false, bool FactorRadial = false, class Radial = P2PDirectRadial>
__global__ void p2p_vector_actions_shared_sources(
    const double* __restrict__ tgt_xyz, const double* __restrict__ src_xyz,
    const double* __restrict__ qx_re, const double* __restrict__ qx_im,
    const double* __restrict__ qy_re, const double* __restrict__ qy_im,
    const double* __restrict__ qz_re, const double* __restrict__ qz_im,
    const int* __restrict__ tgt_offsets, const int* __restrict__ tgt_ids,
    const int* __restrict__ near_source_offsets, const int* __restrict__ near_source_ids,
    int n_leaves, int leaf_split, double k_re, double k_im,
    double* __restrict__ curl_re, double* __restrict__ curl_im,
    double* __restrict__ action_re, double* __restrict__ action_im, Radial radial = {}) {
    const int leaf=blockIdx.x/leaf_split, part=blockIdx.x%leaf_split;
    if(leaf>=n_leaves)return;
    if(tgt_offsets[leaf]==tgt_offsets[leaf+1])return;
    // Subtract a common nearby origin BEFORE rounding coordinates to FP32.
    // Only point loads use FP64 subtraction; all pair arithmetic stays FP32.
    // Global rounding loses relative accuracy for close points on fine meshes.
    const int origin_id=LocalCoordinates?tgt_ids[tgt_offsets[leaf]]:0;
    const double ox=LocalCoordinates?tgt_xyz[3*origin_id]:0.;
    const double oy=LocalCoordinates?tgt_xyz[3*origin_id+1]:0.;
    const double oz=LocalCoordinates?tgt_xyz[3*origin_id+2]:0.;
    __shared__ Real source[9][Tile];
    const Real kr=Real(k_re),ki=RealWaveNumber?Real(0):Real(k_im),inv4pi=Real(0.07957747154594767);
    const Real k2r=kr*kr-ki*ki,k2i=Real(2)*kr*ki;
    const int flat_begin=near_source_offsets[leaf];
    const int flat_count=near_source_offsets[leaf+1]-flat_begin;
    const int begin=flat_begin+int(static_cast<long long>(flat_count)*part/leaf_split);
    const int end=flat_begin+int(static_cast<long long>(flat_count)*(part+1)/leaf_split);
    // All threads enter each tile, including lanes beyond the target count.
    // This keeps block barriers uniform for partial and multi-tile leaves.
    for(int target_base=tgt_offsets[leaf];target_base<tgt_offsets[leaf+1];target_base+=blockDim.x) {
        const bool active=target_base+threadIdx.x<tgt_offsets[leaf+1];
        const int tid=active?tgt_ids[target_base+threadIdx.x]:0;
        const Real tx=active?Real(LocalCoordinates?tgt_xyz[3*tid]-ox:tgt_xyz[3*tid]):Real(0);
        const Real ty=active?Real(LocalCoordinates?tgt_xyz[3*tid+1]-oy:tgt_xyz[3*tid+1]):Real(0);
        const Real tz=active?Real(LocalCoordinates?tgt_xyz[3*tid+2]-oz:tgt_xyz[3*tid+2]):Real(0);
        Real cr[3]={0,0,0},ci[3]={0,0,0},ar[3]={0,0,0},ai[3]={0,0,0};
        for(int base=begin;base<end;base+=Tile) {
            const int count=min(Tile,end-base);
            for(int j=threadIdx.x;j<count;j+=blockDim.x) {
                const int sid=near_source_ids[base+j];
                source[0][j]=Real(LocalCoordinates?src_xyz[3*sid]-ox:src_xyz[3*sid]);
                source[1][j]=Real(LocalCoordinates?src_xyz[3*sid+1]-oy:src_xyz[3*sid+1]);
                source[2][j]=Real(LocalCoordinates?src_xyz[3*sid+2]-oz:src_xyz[3*sid+2]);
                source[3][j]=Real(qx_re[sid]); source[4][j]=Real(qx_im[sid]);
                source[5][j]=Real(qy_re[sid]); source[6][j]=Real(qy_im[sid]);
                source[7][j]=Real(qz_re[sid]); source[8][j]=Real(qz_im[sid]);
            }
            __syncthreads();
            if(active) for(int j=0;j<count;++j) {
                const Real qr[3]={source[3][j],source[5][j],source[7][j]};
                const Real qi[3]={source[4][j],source[6][j],source[8][j]};
                const Real dx=tx-source[0][j],dy=ty-source[1][j],dz=tz-source[2][j];
                if(radial.apply(dx,dy,dz,qr,qi,cr,ci,ar,ai))continue;
                p2p_shared_source_action<Real,FastTrig,FactorRadial>(dx,dy,dz,
                                        kr,ki,inv4pi,k2r,k2i,qr,qi,cr,ci,ar,ai);
            }
            __syncthreads();
        }
        if(active) for(int d=0;d<3;++d) {
            const int dst=3*tid+d;
            if(leaf_split==1) {
                curl_re[dst]+=double(cr[d]); curl_im[dst]+=double(ci[d]);
                action_re[dst]+=double(ar[d]); action_im[dst]+=double(ai[d]);
            } else {
                atomicAdd(curl_re+dst,double(cr[d])); atomicAdd(curl_im+dst,double(ci[d]));
                atomicAdd(action_re+dst,double(ar[d])); atomicAdd(action_im+dst,double(ai[d]));
            }
        }
    }
}

template <
    typename ComputeReal,
    typename CoordinateReal,
    typename ChargeReal,
    bool RealWaveNumber,
    bool FastTrig,
    bool FactorRadial = false>
__global__ void p2p_vector_actions_pair_batch3_leaf_kernel(
    const CoordinateReal* __restrict__ tgt_xyz,
    const CoordinateReal* __restrict__ src_xyz,
    const ChargeReal* __restrict__ first_x_re,
    const ChargeReal* __restrict__ first_x_im,
    const ChargeReal* __restrict__ first_y_re,
    const ChargeReal* __restrict__ first_y_im,
    const ChargeReal* __restrict__ first_z_re,
    const ChargeReal* __restrict__ first_z_im,
    const ChargeReal* __restrict__ second_x_re,
    const ChargeReal* __restrict__ second_x_im,
    const ChargeReal* __restrict__ second_y_re,
    const ChargeReal* __restrict__ second_y_im,
    const ChargeReal* __restrict__ second_z_re,
    const ChargeReal* __restrict__ second_z_im,
    const int* __restrict__ tgt_offsets,
    const int* __restrict__ tgt_ids,
    const int* __restrict__ src_offsets,
    const int* __restrict__ src_ids,
    const int* __restrict__ near_offsets,
    const int* __restrict__ near_leaf_ids,
    const int* __restrict__ near_source_offsets,
    const int* __restrict__ near_source_ids,
    int n_leaves, int leaf_split, double k_re, double k_im,
    double* __restrict__ first_curl_re,
    double* __restrict__ first_curl_im,
    double* __restrict__ first_hessian_action_re,
    double* __restrict__ first_hessian_action_im,
    double* __restrict__ second_curl_re,
    double* __restrict__ second_curl_im,
    double* __restrict__ second_hessian_action_re,
    double* __restrict__ second_hessian_action_im)
{
    const int leaf = blockIdx.x / leaf_split;
    const int leaf_part = blockIdx.x - leaf * leaf_split;
    if (leaf >= n_leaves)
        return;
    const ComputeReal real_k = static_cast<ComputeReal>(k_re);
    // Leave existing mixed instantiations unchanged; specialize only the
    // new strict real-wave path.
    const ComputeReal imaginary_k = RealWaveNumber && sizeof(ComputeReal)==sizeof(double)
        ? static_cast<ComputeReal>(0) : static_cast<ComputeReal>(k_im);
    const ComputeReal inv4pi =
        static_cast<ComputeReal>(0.07957747154594767);
    const ComputeReal k2_re =
        real_k * real_k - imaginary_k * imaginary_k;
    const ComputeReal k2_im =
        static_cast<ComputeReal>(2.0) * real_k * imaginary_k;

    for (int ti = tgt_offsets[leaf] + threadIdx.x;
         ti < tgt_offsets[leaf + 1]; ti += blockDim.x) {
        const int tid = tgt_ids[ti];
        const ComputeReal tx =
            static_cast<ComputeReal>(tgt_xyz[3 * tid]);
        const ComputeReal ty =
            static_cast<ComputeReal>(tgt_xyz[3 * tid + 1]);
        const ComputeReal tz =
            static_cast<ComputeReal>(tgt_xyz[3 * tid + 2]);
        ComputeReal first_curl_acc_re[3] = {0, 0, 0};
        ComputeReal first_curl_acc_im[3] = {0, 0, 0};
        ComputeReal first_action_acc_re[3] = {0, 0, 0};
        ComputeReal first_action_acc_im[3] = {0, 0, 0};
        ComputeReal second_curl_acc_re[3] = {0, 0, 0};
        ComputeReal second_curl_acc_im[3] = {0, 0, 0};
        ComputeReal second_action_acc_re[3] = {0, 0, 0};
        ComputeReal second_action_acc_im[3] = {0, 0, 0};

        const bool flat_sources =
            near_source_offsets != nullptr &&
            near_source_ids != nullptr;
        const int near_begin = near_offsets[leaf];
        const int near_end = near_offsets[leaf + 1];
        const int pass_count = 1 + near_end - near_begin;
        int pass_index = leaf_part;
        int source_index = 0;
        int source_end = 0;
        const int* selected_source_ids = src_ids;
        if (flat_sources) {
            const int flat_begin = near_source_offsets[leaf];
            const int flat_count =
                near_source_offsets[leaf + 1] - flat_begin;
            source_index = flat_begin +
                static_cast<int>(
                    static_cast<long long>(flat_count) *
                    leaf_part / leaf_split);
            source_end = flat_begin +
                static_cast<int>(
                    static_cast<long long>(flat_count) *
                    (leaf_part + 1) / leaf_split);
            selected_source_ids = near_source_ids;
        } else if (pass_index < pass_count) {
            const int source_leaf =
                pass_index == 0
                    ? leaf
                    : near_leaf_ids[near_begin + pass_index - 1];
            source_index = src_offsets[source_leaf];
            source_end = src_offsets[source_leaf + 1];
        }
        while (true) {
            if (source_index >= source_end) {
                if (flat_sources)
                    break;
                pass_index += leaf_split;
                if (pass_index >= pass_count)
                    break;
                const int source_leaf =
                    pass_index == 0
                        ? leaf
                        : near_leaf_ids[
                            near_begin + pass_index - 1];
                source_index = src_offsets[source_leaf];
                source_end = src_offsets[source_leaf + 1];
                continue;
            }
                const int sid =
                    selected_source_ids[source_index++];
                const ComputeReal dx = tx -
                    static_cast<ComputeReal>(src_xyz[3 * sid]);
                const ComputeReal dy = ty -
                    static_cast<ComputeReal>(src_xyz[3 * sid + 1]);
                const ComputeReal dz = tz -
                    static_cast<ComputeReal>(src_xyz[3 * sid + 2]);
                const ComputeReal radius_squared =
                    dx * dx + dy * dy + dz * dz;
                if (radius_squared <
                    static_cast<ComputeReal>(1.0e-24))
                    continue;
                const ComputeReal inv_r =
                    p2p_inverse_sqrt(radius_squared);
                const ComputeReal radius = radius_squared * inv_r;
                const ComputeReal inv_r2 = inv_r * inv_r;
                const ComputeReal attenuation = RealWaveNumber
                    ? static_cast<ComputeReal>(1)
                    : p2p_attenuation(-imaginary_k * radius);
                const ComputeReal phase = real_k * radius;
                ComputeReal sine = 0;
                ComputeReal cosine = 0;
                p2p_pair_sine_cosine<FastTrig>(
                    phase, &sine, &cosine);
                const ComputeReal green_re =
                    attenuation * cosine * inv4pi * inv_r;
                const ComputeReal green_im =
                    attenuation * sine * inv4pi * inv_r;
                const ComputeReal gradient_factor_re = RealWaveNumber
                    ? -inv_r2
                    : (-imaginary_k - inv_r) * inv_r;
                const ComputeReal gradient_factor_im = real_k * inv_r;
                const ComputeReal gradient_green_re =
                    green_re * gradient_factor_re -
                    green_im * gradient_factor_im;
                const ComputeReal gradient_green_im =
                    green_re * gradient_factor_im +
                    green_im * gradient_factor_re;
                ComputeReal ga_re, ga_im, gb_re, gb_im;
                if (FactorRadial) {
                    static_assert(!FactorRadial ||
                        (RealWaveNumber && sizeof(ComputeReal)==sizeof(double)),
                        "factored radial coefficients require strict real-k FP64");
                    bem_p2p::radial_from_gradient_real(
                        gradient_green_re, gradient_green_im, green_re, green_im,
                        k2_re, ga_re, ga_im, gb_re, gb_im);
                } else {
                    const ComputeReal a_re = RealWaveNumber
                        ? static_cast<ComputeReal>(3.0) * inv_r2 - k2_re
                        : static_cast<ComputeReal>(3.0) * inv_r2 +
                            static_cast<ComputeReal>(3.0) *
                                imaginary_k * inv_r - k2_re;
                    const ComputeReal a_im =
                        -static_cast<ComputeReal>(3.0) *
                            real_k * inv_r - k2_im;
                    const ComputeReal b_re = RealWaveNumber
                        ? inv_r2
                        : inv_r2 + imaginary_k * inv_r;
                    const ComputeReal b_im = -real_k * inv_r;
                    ga_re =
                        green_re * a_re - green_im * a_im;
                    ga_im =
                        green_re * a_im + green_im * a_re;
                    gb_re =
                        green_re * b_re - green_im * b_im;
                    gb_im =
                        green_re * b_im + green_im * b_re;
                }
                const ComputeReal unit[3] = {
                    dx * inv_r, dy * inv_r, dz * inv_r
                };
                accumulate_vector_source_action(
                    dx, dy, dz, unit,
                    gradient_green_re, gradient_green_im,
                    ga_re, ga_im, gb_re, gb_im,
                    first_x_re, first_x_im,
                    first_y_re, first_y_im,
                    first_z_re, first_z_im,
                    sid,
                    first_curl_acc_re, first_curl_acc_im,
                    first_action_acc_re, first_action_acc_im);
                accumulate_vector_source_action(
                    dx, dy, dz, unit,
                    gradient_green_re, gradient_green_im,
                    ga_re, ga_im, gb_re, gb_im,
                    second_x_re, second_x_im,
                    second_y_re, second_y_im,
                    second_z_re, second_z_im,
                    sid,
                    second_curl_acc_re, second_curl_acc_im,
                    second_action_acc_re, second_action_acc_im);
        }
        for (int component = 0; component < 3; component++) {
            const int offset = 3 * tid + component;
            if (leaf_split == 1) {
                first_curl_re[offset] += first_curl_acc_re[component];
                first_curl_im[offset] += first_curl_acc_im[component];
                first_hessian_action_re[offset] +=
                    first_action_acc_re[component];
                first_hessian_action_im[offset] +=
                    first_action_acc_im[component];
                second_curl_re[offset] += second_curl_acc_re[component];
                second_curl_im[offset] += second_curl_acc_im[component];
                second_hessian_action_re[offset] +=
                    second_action_acc_re[component];
                second_hessian_action_im[offset] +=
                    second_action_acc_im[component];
            } else {
                atomicAdd(
                    first_curl_re + offset,
                    static_cast<double>(first_curl_acc_re[component]));
                atomicAdd(
                    first_curl_im + offset,
                    static_cast<double>(first_curl_acc_im[component]));
                atomicAdd(
                    first_hessian_action_re + offset,
                    static_cast<double>(first_action_acc_re[component]));
                atomicAdd(
                    first_hessian_action_im + offset,
                    static_cast<double>(first_action_acc_im[component]));
                atomicAdd(
                    second_curl_re + offset,
                    static_cast<double>(second_curl_acc_re[component]));
                atomicAdd(
                    second_curl_im + offset,
                    static_cast<double>(second_curl_acc_im[component]));
                atomicAdd(
                    second_hessian_action_re + offset,
                    static_cast<double>(second_action_acc_re[component]));
                atomicAdd(
                    second_hessian_action_im + offset,
                    static_cast<double>(second_action_acc_im[component]));
            }
        }
    }
}

void launch_p2p_hessian_leaf(
    const double* d_tgt, const double* d_src,
    const double* d_q_re, const double* d_q_im,
    const int* d_tgt_offsets, const int* d_tgt_ids,
    const int* d_src_offsets, const int* d_src_ids,
    const int* d_near_offsets, const int* d_near_leaf_ids,
    int n_leaves, double k_re, double k_im,
    double* d_hess_re, double* d_hess_im)
{
    p2p_hessian_leaf_kernel<<<n_leaves, 128>>>(
        d_tgt, d_src, d_q_re, d_q_im,
        d_tgt_offsets, d_tgt_ids, d_src_offsets, d_src_ids,
        d_near_offsets, d_near_leaf_ids,
        n_leaves, k_re, k_im, d_hess_re, d_hess_im);
}

void launch_p2p_grad_hessian_batch3_leaf(
    const double* d_tgt, const double* d_src,
    const double* d_q1_re, const double* d_q1_im,
    const double* d_q2_re, const double* d_q2_im,
    const double* d_q3_re, const double* d_q3_im,
    const int* d_tgt_offsets, const int* d_tgt_ids,
    const int* d_src_offsets, const int* d_src_ids,
    const int* d_near_offsets, const int* d_near_leaf_ids,
    int n_leaves, double k_re, double k_im,
    double* d_gx1_re, double* d_gx1_im,
    double* d_gy1_re, double* d_gy1_im,
    double* d_gz1_re, double* d_gz1_im,
    double* d_gx2_re, double* d_gx2_im,
    double* d_gy2_re, double* d_gy2_im,
    double* d_gz2_re, double* d_gz2_im,
    double* d_gx3_re, double* d_gx3_im,
    double* d_gy3_re, double* d_gy3_im,
    double* d_gz3_re, double* d_gz3_im,
    double* d_hess1_re, double* d_hess1_im,
    double* d_hess2_re, double* d_hess2_im,
    double* d_hess3_re, double* d_hess3_im,
    bool fp32_compute)
{
    if (fp32_compute) {
        p2p_grad_hessian_batch3_leaf_kernel<float><<<n_leaves, 128>>>(
            d_tgt, d_src,
            d_q1_re, d_q1_im,
            d_q2_re, d_q2_im,
            d_q3_re, d_q3_im,
            d_tgt_offsets, d_tgt_ids, d_src_offsets, d_src_ids,
            d_near_offsets, d_near_leaf_ids,
            n_leaves, k_re, k_im,
            d_gx1_re, d_gx1_im,
            d_gy1_re, d_gy1_im,
            d_gz1_re, d_gz1_im,
            d_gx2_re, d_gx2_im,
            d_gy2_re, d_gy2_im,
            d_gz2_re, d_gz2_im,
            d_gx3_re, d_gx3_im,
            d_gy3_re, d_gy3_im,
            d_gz3_re, d_gz3_im,
            d_hess1_re, d_hess1_im,
            d_hess2_re, d_hess2_im,
            d_hess3_re, d_hess3_im);
        return;
    }
    p2p_grad_hessian_batch3_leaf_kernel<double><<<n_leaves, 128>>>(
        d_tgt, d_src,
        d_q1_re, d_q1_im,
        d_q2_re, d_q2_im,
        d_q3_re, d_q3_im,
        d_tgt_offsets, d_tgt_ids, d_src_offsets, d_src_ids,
        d_near_offsets, d_near_leaf_ids,
        n_leaves, k_re, k_im,
        d_gx1_re, d_gx1_im,
        d_gy1_re, d_gy1_im,
        d_gz1_re, d_gz1_im,
        d_gx2_re, d_gx2_im,
        d_gy2_re, d_gy2_im,
        d_gz2_re, d_gz2_im,
        d_gx3_re, d_gx3_im,
        d_gy3_re, d_gy3_im,
        d_gz3_re, d_gz3_im,
        d_hess1_re, d_hess1_im,
        d_hess2_re, d_hess2_im,
        d_hess3_re, d_hess3_im);
}

void launch_p2p_vector_actions_batch3_leaf(
    const double* d_tgt, const double* d_src,
    const double* d_qx_re, const double* d_qx_im,
    const double* d_qy_re, const double* d_qy_im,
    const double* d_qz_re, const double* d_qz_im,
    const int* d_tgt_offsets, const int* d_tgt_ids,
    const int* d_src_offsets, const int* d_src_ids,
    const int* d_near_offsets, const int* d_near_leaf_ids,
    const int* d_near_source_offsets,
    const int* d_near_source_ids,
    int n_leaves, double k_re, double k_im,
    double* d_curl_re, double* d_curl_im,
    double* d_hessian_action_re, double* d_hessian_action_im,
    bool fp32_compute)
{
#ifdef BEM_DEFAULT_FMM_NEAR_FP32
    const int default_threads = 512;
#else
    const int default_threads = 128;
#endif
    int threads = bem_env_int(
        "BEM_FMM_P2P_THREADS", default_threads);
    if (threads != 64 && threads != 128 &&
        threads != 256 && threads != 512 && threads != 1024)
        threads = default_threads;
#ifdef BEM_DEFAULT_FMM_NEAR_FP32
    const int default_leaf_split =
        d_near_source_offsets != nullptr ? 32 : 8;
#else
    const int default_leaf_split = 1;
#endif
    int leaf_split = bem_env_int(
        "BEM_FMM_P2P_LEAF_SPLIT", default_leaf_split);
    if (leaf_split != 1 && leaf_split != 2 &&
        leaf_split != 4 && leaf_split != 8 &&
        leaf_split != 16 && leaf_split != 32 &&
        leaf_split != 64 && leaf_split != 128)
        leaf_split = 1;
    // Opt-in accurate near action for FP64-poor GPUs. The far operator and
    // output accumulation retain FP64. Absorbing and non-flat lists fall back
    // to the existing path. Leave the flag off for an independent FP64 oracle.
    if (!fp32_compute && k_im == 0.0 && d_near_source_offsets &&
        d_near_source_ids && bem_env_flag_enabled("BEM_FMM_P2P_DOUBLE_SINGLE")) {
        // DS needs substantially more registers than FP32; a 1024-thread
        // launch can exceed the per-block register budget.
        int ds_threads=bem_env_int("BEM_FMM_P2P_DS_THREADS",threads);
        if(ds_threads!=64 && ds_threads!=128 && ds_threads!=256 && ds_threads!=512 && ds_threads!=1024)
            ds_threads=threads;
        if(ds_threads>256)ds_threads=256;
        int ds_split=bem_env_int("BEM_FMM_P2P_DS_LEAF_SPLIT",leaf_split);
        if(ds_split!=1 && ds_split!=2 && ds_split!=4 && ds_split!=8 && ds_split!=16 && ds_split!=32 && ds_split!=64 && ds_split!=128)
            ds_split=leaf_split;
        static std::atomic<bool> announced(false);
        if (!announced.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr, "  [P2P] double-single near action enabled; FP64 far action retained\n");
        }
#define LAUNCH_DS_SHARED(TYPE,FACTORED) \
        p2p_vector_actions_shared_sources<TYPE,128,true,false,true,FACTORED> \
            <<<n_leaves*ds_split,ds_threads>>>( \
                d_tgt,d_src,d_qx_re,d_qx_im,d_qy_re,d_qy_im,d_qz_re,d_qz_im, \
                d_tgt_offsets,d_tgt_ids,d_near_source_offsets,d_near_source_ids, \
                n_leaves,ds_split,k_re,k_im,d_curl_re,d_curl_im, \
                d_hessian_action_re,d_hessian_action_im)
        if(bem_env_flag_enabled("BEM_FMM_P2P_DS_COMPENSATED")) {
            if(k_re>0. && k_re<=128. && bem_env_flag_enabled("BEM_FMM_P2P_RADIAL_TABLE")) {
                // Stream-local allocation supports simultaneous exterior and interior actions.
                const char* mode=std::getenv("BEM_FMM_P2P_RADIAL_TABLE");
                const bool packed=std::strcmp(mode,"packed")==0;
                static std::atomic<bool> logged_full(false),logged_packed(false);
                if(!(packed?logged_packed:logged_full).exchange(true,std::memory_order_relaxed))
                    std::fprintf(stderr,"  [P2P radial] %s table selected for real k=%.9g\n",
                                 packed?"packed":"FP64",k_re);
                P2PTableBuffer buffer(bem_p2p_table::make(k_re),packed);
                void* table=buffer.table;
                const cudaStream_t stream=0;
#define LAUNCH_RADIAL(CELL) \
                p2p_vector_actions_shared_sources<P2PCompensated,128,true,false,true,true,P2PTabulatedRadial<CELL>> \
                    <<<n_leaves*ds_split,ds_threads,0,stream>>>(d_tgt,d_src,d_qx_re,d_qx_im, \
                       d_qy_re,d_qy_im,d_qz_re,d_qz_im,d_tgt_offsets,d_tgt_ids,d_near_source_offsets, \
                       d_near_source_ids,n_leaves,ds_split,k_re,k_im,d_curl_re,d_curl_im, \
                       d_hessian_action_re,d_hessian_action_im,P2PTabulatedRadial<CELL>{static_cast<const CELL*>(table),k_re*k_re})
                if(packed){LAUNCH_RADIAL(bem_p2p_table::PackedCell);}
                else {LAUNCH_RADIAL(bem_p2p_table::Cell);}
#undef LAUNCH_RADIAL
                buffer.release();
                return;
            }
            if(bem_env_flag_enabled("BEM_FMM_P2P_DS_FACTORED")){LAUNCH_DS_SHARED(P2PCompensated,true);}
            else{LAUNCH_DS_SHARED(P2PCompensated,false);}
        } else {
            if(bem_env_flag_enabled("BEM_FMM_P2P_DS_FACTORED")){LAUNCH_DS_SHARED(P2PDoubleSingle,true);}
            else{LAUNCH_DS_SHARED(P2PDoubleSingle,false);}
        }
#undef LAUNCH_DS_SHARED
        return;
    }
    // Shared tiles improve the bandwidth-limited mixed action. FP64 is
    // arithmetic-limited on consumer GPUs; keep its established kernel.
    if(fp32_compute && d_near_source_offsets && d_near_source_ids &&
       bem_env_flag_enabled("BEM_FMM_P2P_SHARED_SOURCES")) {
        // Real-k specialization removes identically zero absorption terms.
        // The optional intrinsic affects mixed iterations only. Absorbing
        // media and every strict FP64 action retain their original path.
#define LAUNCH_SHARED(REAL_K, FAST_TRIG, LOCAL_COORDINATES) \
        p2p_vector_actions_shared_sources<float,128,REAL_K,FAST_TRIG,LOCAL_COORDINATES> \
            <<<n_leaves*leaf_split,threads>>>( \
                d_tgt,d_src,d_qx_re,d_qx_im,d_qy_re,d_qy_im,d_qz_re,d_qz_im, \
                d_tgt_offsets,d_tgt_ids,d_near_source_offsets,d_near_source_ids, \
                n_leaves,leaf_split,k_re,k_im,d_curl_re,d_curl_im, \
                d_hessian_action_re,d_hessian_action_im)
#define LAUNCH_COORDINATES(REAL_K, FAST_TRIG) \
        if(bem_env_flag_enabled("BEM_FMM_P2P_LOCAL_COORDINATES")) { \
            LAUNCH_SHARED(REAL_K,FAST_TRIG,true); \
        } else { LAUNCH_SHARED(REAL_K,FAST_TRIG,false); }
        if(k_im==0. && bem_env_flag_enabled("BEM_FMM_P2P_SHARED_REAL")) {
            if(bem_env_flag_enabled("BEM_FMM_P2P_SHARED_FAST_TRIG")) {
                LAUNCH_COORDINATES(true,true);
            } else {
                LAUNCH_COORDINATES(true,false);
            }
        } else {
            LAUNCH_COORDINATES(false,false);
        }
#undef LAUNCH_COORDINATES
#undef LAUNCH_SHARED
        return;
    }
    if (fp32_compute) {
        p2p_vector_actions_batch3_leaf_kernel<float>
            <<<n_leaves * leaf_split, threads>>>(
            d_tgt, d_src,
            d_qx_re, d_qx_im,
            d_qy_re, d_qy_im,
            d_qz_re, d_qz_im,
            d_tgt_offsets, d_tgt_ids, d_src_offsets, d_src_ids,
            d_near_offsets, d_near_leaf_ids,
            d_near_source_offsets, d_near_source_ids,
            n_leaves, leaf_split, k_re, k_im,
            d_curl_re, d_curl_im,
            d_hessian_action_re, d_hessian_action_im);
        return;
    }
    // Compile away exactly zero absorption terms, retaining FP64 coordinates,
    // charges, accumulation and the original double-precision trigonometry.
    // The exact k_im guard keeps absorbing media on the established path.
#define LAUNCH_STRICT_SINGLE(REAL_K, FACTOR_RADIAL) \
    p2p_vector_actions_batch3_leaf_kernel<double,REAL_K,FACTOR_RADIAL> \
        <<<n_leaves * leaf_split, threads>>>( \
        d_tgt, d_src, d_qx_re, d_qx_im, d_qy_re, d_qy_im, d_qz_re, d_qz_im, \
        d_tgt_offsets, d_tgt_ids, d_src_offsets, d_src_ids, \
        d_near_offsets, d_near_leaf_ids, d_near_source_offsets, d_near_source_ids, \
        n_leaves, leaf_split, k_re, k_im, d_curl_re, d_curl_im, \
        d_hessian_action_re, d_hessian_action_im)
    if(k_im==0.0 && bem_env_flag_enabled("BEM_FMM_P2P_STRICT_FACTORED")) {
        LAUNCH_STRICT_SINGLE(true,true);
    } else if(k_im==0.0 && bem_env_flag_enabled("BEM_FMM_P2P_STRICT_REAL")) {
        LAUNCH_STRICT_SINGLE(true,false);
    } else {
        LAUNCH_STRICT_SINGLE(false,false);
    }
#undef LAUNCH_STRICT_SINGLE
}

void launch_p2p_vector_actions_pair_batch3_leaf(
    const double* d_tgt, const double* d_src,
    const double* d_first_x_re, const double* d_first_x_im,
    const double* d_first_y_re, const double* d_first_y_im,
    const double* d_first_z_re, const double* d_first_z_im,
    const double* d_second_x_re, const double* d_second_x_im,
    const double* d_second_y_re, const double* d_second_y_im,
    const double* d_second_z_re, const double* d_second_z_im,
    const int* d_tgt_offsets, const int* d_tgt_ids,
    const int* d_src_offsets, const int* d_src_ids,
    const int* d_near_offsets, const int* d_near_leaf_ids,
    const int* d_near_source_offsets,
    const int* d_near_source_ids,
    int n_leaves, double k_re, double k_im,
    double* d_first_curl_re, double* d_first_curl_im,
    double* d_first_hessian_action_re,
    double* d_first_hessian_action_im,
    double* d_second_curl_re, double* d_second_curl_im,
    double* d_second_hessian_action_re,
    double* d_second_hessian_action_im,
    const float* d_tgt_fp32, const float* d_src_fp32,
    const float* d_packed_charges_fp32, int source_count,
    bool fp32_compute)
{
    // Reuse the validated single-current DS kernel for both currents. Pair
    // fusion is a separate optimization; the mode must also work when the
    // caller selects the paired API.
    if (!fp32_compute && k_im == 0.0 && d_near_source_offsets &&
        d_near_source_ids && bem_env_flag_enabled("BEM_FMM_P2P_DOUBLE_SINGLE")) {
        launch_p2p_vector_actions_batch3_leaf(
            d_tgt,d_src,d_first_x_re,d_first_x_im,d_first_y_re,d_first_y_im,
            d_first_z_re,d_first_z_im,d_tgt_offsets,d_tgt_ids,d_src_offsets,
            d_src_ids,d_near_offsets,d_near_leaf_ids,d_near_source_offsets,
            d_near_source_ids,n_leaves,k_re,k_im,d_first_curl_re,d_first_curl_im,
            d_first_hessian_action_re,d_first_hessian_action_im,false);
        launch_p2p_vector_actions_batch3_leaf(
            d_tgt,d_src,d_second_x_re,d_second_x_im,d_second_y_re,d_second_y_im,
            d_second_z_re,d_second_z_im,d_tgt_offsets,d_tgt_ids,d_src_offsets,
            d_src_ids,d_near_offsets,d_near_leaf_ids,d_near_source_offsets,
            d_near_source_ids,n_leaves,k_re,k_im,d_second_curl_re,d_second_curl_im,
            d_second_hessian_action_re,d_second_hessian_action_im,false);
        return;
    }
#ifdef BEM_DEFAULT_FMM_NEAR_FP32
    const int default_threads = 512;
#else
    const int default_threads = 128;
#endif
    int threads = bem_env_int(
        "BEM_FMM_P2P_PAIR_THREADS", default_threads);
    if (threads != 64 && threads != 128 &&
        threads != 256 && threads != 512)
        threads = default_threads;
#ifdef BEM_DEFAULT_FMM_NEAR_FP32
    const int default_leaf_split =
        d_near_source_offsets != nullptr ? 32 : 8;
#else
    const int default_leaf_split = 1;
#endif
    int leaf_split = bem_env_int(
        "BEM_FMM_P2P_LEAF_SPLIT", default_leaf_split);
    if (leaf_split != 1 && leaf_split != 2 &&
        leaf_split != 4 && leaf_split != 8 &&
        leaf_split != 16 && leaf_split != 32 &&
        leaf_split != 64 && leaf_split != 128)
        leaf_split = 1;
#define LAUNCH_PAIR_KERNEL( \
    TYPE, COORD_TYPE, CHARGE_TYPE, REAL_K, FAST_TRIG, FACTOR_RADIAL, TARGETS, SOURCES, \
    FIRST_X_RE, FIRST_X_IM, FIRST_Y_RE, FIRST_Y_IM, \
    FIRST_Z_RE, FIRST_Z_IM, SECOND_X_RE, SECOND_X_IM, \
    SECOND_Y_RE, SECOND_Y_IM, SECOND_Z_RE, SECOND_Z_IM) \
    p2p_vector_actions_pair_batch3_leaf_kernel< \
        TYPE, COORD_TYPE, CHARGE_TYPE, REAL_K, FAST_TRIG, FACTOR_RADIAL> \
        <<<n_leaves * leaf_split, threads>>>( \
            TARGETS, SOURCES, \
            FIRST_X_RE, FIRST_X_IM, \
            FIRST_Y_RE, FIRST_Y_IM, \
            FIRST_Z_RE, FIRST_Z_IM, \
            SECOND_X_RE, SECOND_X_IM, \
            SECOND_Y_RE, SECOND_Y_IM, \
            SECOND_Z_RE, SECOND_Z_IM, \
            d_tgt_offsets, d_tgt_ids, \
            d_src_offsets, d_src_ids, \
            d_near_offsets, d_near_leaf_ids, \
            d_near_source_offsets, d_near_source_ids, \
            n_leaves, leaf_split, k_re, k_im, \
            d_first_curl_re, d_first_curl_im, \
            d_first_hessian_action_re, \
            d_first_hessian_action_im, \
            d_second_curl_re, d_second_curl_im, \
            d_second_hessian_action_re, \
            d_second_hessian_action_im)
    const bool fast_trig =
        fp32_compute &&
        bem_env_flag_enabled("BEM_FMM_P2P_FAST_TRIG", true);
    const bool real_wave_number = k_im == 0.0;
    if (fp32_compute && d_tgt_fp32 != nullptr &&
        d_src_fp32 != nullptr &&
        d_packed_charges_fp32 != nullptr &&
        source_count > 0) {
        if (real_wave_number && fast_trig) {
            LAUNCH_PAIR_KERNEL(
                float, float, float, true, true, false,
                d_tgt_fp32, d_src_fp32,
                d_packed_charges_fp32,
                d_packed_charges_fp32 + source_count,
                d_packed_charges_fp32 + 2 * source_count,
                d_packed_charges_fp32 + 3 * source_count,
                d_packed_charges_fp32 + 4 * source_count,
                d_packed_charges_fp32 + 5 * source_count,
                d_packed_charges_fp32 + 6 * source_count,
                d_packed_charges_fp32 + 7 * source_count,
                d_packed_charges_fp32 + 8 * source_count,
                d_packed_charges_fp32 + 9 * source_count,
                d_packed_charges_fp32 + 10 * source_count,
                d_packed_charges_fp32 + 11 * source_count);
        } else if (real_wave_number) {
            LAUNCH_PAIR_KERNEL(
                float, float, float, true, false, false,
                d_tgt_fp32, d_src_fp32,
                d_packed_charges_fp32,
                d_packed_charges_fp32 + source_count,
                d_packed_charges_fp32 + 2 * source_count,
                d_packed_charges_fp32 + 3 * source_count,
                d_packed_charges_fp32 + 4 * source_count,
                d_packed_charges_fp32 + 5 * source_count,
                d_packed_charges_fp32 + 6 * source_count,
                d_packed_charges_fp32 + 7 * source_count,
                d_packed_charges_fp32 + 8 * source_count,
                d_packed_charges_fp32 + 9 * source_count,
                d_packed_charges_fp32 + 10 * source_count,
                d_packed_charges_fp32 + 11 * source_count);
        } else {
            LAUNCH_PAIR_KERNEL(
                float, float, float, false, false, false,
                d_tgt_fp32, d_src_fp32,
                d_packed_charges_fp32,
                d_packed_charges_fp32 + source_count,
                d_packed_charges_fp32 + 2 * source_count,
                d_packed_charges_fp32 + 3 * source_count,
                d_packed_charges_fp32 + 4 * source_count,
                d_packed_charges_fp32 + 5 * source_count,
                d_packed_charges_fp32 + 6 * source_count,
                d_packed_charges_fp32 + 7 * source_count,
                d_packed_charges_fp32 + 8 * source_count,
                d_packed_charges_fp32 + 9 * source_count,
                d_packed_charges_fp32 + 10 * source_count,
                d_packed_charges_fp32 + 11 * source_count);
        }
    } else if (fp32_compute) {
        LAUNCH_PAIR_KERNEL(
            float, double, double, false, false, false, d_tgt, d_src,
            d_first_x_re, d_first_x_im,
            d_first_y_re, d_first_y_im,
            d_first_z_re, d_first_z_im,
            d_second_x_re, d_second_x_im,
            d_second_y_re, d_second_y_im,
            d_second_z_re, d_second_z_im);
    } else if (real_wave_number &&
               bem_env_flag_enabled("BEM_FMM_P2P_STRICT_FACTORED")) {
        LAUNCH_PAIR_KERNEL(
            double, double, double, true, false, true, d_tgt, d_src,
            d_first_x_re, d_first_x_im,
            d_first_y_re, d_first_y_im,
            d_first_z_re, d_first_z_im,
            d_second_x_re, d_second_x_im,
            d_second_y_re, d_second_y_im,
            d_second_z_re, d_second_z_im);
    } else if (real_wave_number &&
               bem_env_flag_enabled("BEM_FMM_P2P_STRICT_REAL")) {
        LAUNCH_PAIR_KERNEL(
            double, double, double, true, false, false, d_tgt, d_src,
            d_first_x_re, d_first_x_im,
            d_first_y_re, d_first_y_im,
            d_first_z_re, d_first_z_im,
            d_second_x_re, d_second_x_im,
            d_second_y_re, d_second_y_im,
            d_second_z_re, d_second_z_im);
    } else {
        LAUNCH_PAIR_KERNEL(
            double, double, double, false, false, false, d_tgt, d_src,
            d_first_x_re, d_first_x_im,
            d_first_y_re, d_first_y_im,
            d_first_z_re, d_first_z_im,
            d_second_x_re, d_second_x_im,
            d_second_y_re, d_second_y_im,
            d_second_z_re, d_second_z_im);
    }
#undef LAUNCH_PAIR_KERNEL
}

void launch_p2p_pot_grad_batch2_leaf(
    const double* d_tgt, const double* d_src,
    const double* d_q1_re, const double* d_q1_im,
    const double* d_q2_re, const double* d_q2_im,
    const int* d_tgt_offsets, const int* d_tgt_ids,
    const int* d_src_offsets, const int* d_src_ids,
    const int* d_near_offsets, const int* d_near_leaf_ids,
    int n_leaves, double k_re, double k_im,
    double* d_pot1_re, double* d_pot1_im,
    double* d_gx1_re, double* d_gx1_im,
    double* d_gy1_re, double* d_gy1_im,
    double* d_gz1_re, double* d_gz1_im,
    double* d_pot2_re, double* d_pot2_im,
    double* d_gx2_re, double* d_gx2_im,
    double* d_gy2_re, double* d_gy2_im,
    double* d_gz2_re, double* d_gz2_im)
{
    p2p_leaf_kernel<2, true><<<n_leaves, 128>>>(
        d_tgt, d_src, d_q1_re, d_q1_im, d_q2_re, d_q2_im,
        d_tgt_offsets, d_tgt_ids, d_src_offsets, d_src_ids,
        d_near_offsets, d_near_leaf_ids, n_leaves, k_re, k_im,
        d_pot1_re, d_pot1_im, d_gx1_re, d_gx1_im, d_gy1_re, d_gy1_im, d_gz1_re, d_gz1_im,
        d_pot2_re, d_pot2_im, d_gx2_re, d_gx2_im, d_gy2_re, d_gy2_im, d_gz2_re, d_gz2_im);
}

void launch_p2p_pot_grad_batch4_leaf(
    const double* d_tgt, const double* d_src,
    const double* d_q1_re, const double* d_q1_im,
    const double* d_q2_re, const double* d_q2_im,
    const double* d_q3_re, const double* d_q3_im,
    const double* d_q4_re, const double* d_q4_im,
    const int* d_tgt_offsets, const int* d_tgt_ids,
    const int* d_src_offsets, const int* d_src_ids,
    const int* d_near_offsets, const int* d_near_leaf_ids,
    int n_leaves, double k_re, double k_im,
    double* d_pot1_re, double* d_pot1_im,
    double* d_gx1_re, double* d_gx1_im,
    double* d_gy1_re, double* d_gy1_im,
    double* d_gz1_re, double* d_gz1_im,
    double* d_pot2_re, double* d_pot2_im,
    double* d_gx2_re, double* d_gx2_im,
    double* d_gy2_re, double* d_gy2_im,
    double* d_gz2_re, double* d_gz2_im,
    double* d_pot3_re, double* d_pot3_im,
    double* d_gx3_re, double* d_gx3_im,
    double* d_gy3_re, double* d_gy3_im,
    double* d_gz3_re, double* d_gz3_im,
    double* d_pot4_re, double* d_pot4_im,
    double* d_gx4_re, double* d_gx4_im,
    double* d_gy4_re, double* d_gy4_im,
    double* d_gz4_re, double* d_gz4_im)
{
    p2p_leaf_batch4_kernel<true><<<n_leaves, 128>>>(
        d_tgt, d_src,
        d_q1_re, d_q1_im, d_q2_re, d_q2_im, d_q3_re, d_q3_im, d_q4_re, d_q4_im,
        d_tgt_offsets, d_tgt_ids, d_src_offsets, d_src_ids,
        d_near_offsets, d_near_leaf_ids, n_leaves, k_re, k_im,
        d_pot1_re, d_pot1_im, d_gx1_re, d_gx1_im, d_gy1_re, d_gy1_im, d_gz1_re, d_gz1_im,
        d_pot2_re, d_pot2_im, d_gx2_re, d_gx2_im, d_gy2_re, d_gy2_im, d_gz2_re, d_gz2_im,
        d_pot3_re, d_pot3_im, d_gx3_re, d_gx3_im, d_gy3_re, d_gy3_im, d_gz3_re, d_gz3_im,
        d_pot4_re, d_pot4_im, d_gx4_re, d_gx4_im, d_gy4_re, d_gy4_im, d_gz4_re, d_gz4_im);
}

void launch_p2p_pot_grad_leaf(
    const double* d_tgt, const double* d_src,
    const double* d_q_re, const double* d_q_im,
    const int* d_tgt_offsets, const int* d_tgt_ids,
    const int* d_src_offsets, const int* d_src_ids,
    const int* d_near_offsets, const int* d_near_leaf_ids,
    int n_leaves, double k_re, double k_im,
    double* d_pot_re, double* d_pot_im,
    double* d_gx_re, double* d_gx_im,
    double* d_gy_re, double* d_gy_im,
    double* d_gz_re, double* d_gz_im)
{
    p2p_leaf_kernel<1, true><<<n_leaves, 128>>>(
        d_tgt, d_src, d_q_re, d_q_im, nullptr, nullptr,
        d_tgt_offsets, d_tgt_ids, d_src_offsets, d_src_ids,
        d_near_offsets, d_near_leaf_ids, n_leaves, k_re, k_im,
        d_pot_re, d_pot_im, d_gx_re, d_gx_im, d_gy_re, d_gy_im, d_gz_re, d_gz_im,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
}

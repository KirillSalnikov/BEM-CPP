// CSR row offsets, with twelve contiguous complex coefficient planes.
// The warp reads a near interaction once and applies it to both incidences.
__global__ void near_apply(int n, size_t count, const size_t *rows, const int *columns,
                           const C *values, const D *src, D *dst) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (i >= n)
        return;
    D sums[2][4] = {};
    for (size_t j = rows[i] + lane; j < rows[i + 1]; j += 32) {
        const int col = columns[j];
        D f[2][4];
#pragma unroll
        for (int p = 0; p < 2; p++)
            for (int k = 0; k < 4; k++)
                f[p][k] = src[4 * (p * n + col) + k];
#pragma unroll
        for (int k = 0; k < 4; k++) {
            int u = k / 2, v = k % 2;
            C x = values[k * count + j], y = values[(4 + k) * count + j],
              z = values[(8 + k) * count + j];
            D a = {x.x, x.y}, b = {y.x, y.y}, ic = {-z.y, z.x};
#pragma unroll
            for (int p = 0; p < 2; p++) {
                sums[p][u] = sums[p][u] - a * f[p][v] - ic * f[p][2 + v];
                sums[p][u + 2] = sums[p][u + 2] + ic * f[p][v] - b * f[p][2 + v];
            }
        }
    }
#pragma unroll
    for (int p = 0; p < 2; p++)
        for (int k = 0; k < 4; k++) {
            D t = sums[p][k];
            for (int s = 16; s; s /= 2) {
                t.x += __shfl_down_sync(0xffffffff, t.x, s);
                t.y += __shfl_down_sync(0xffffffff, t.y, s);
            }
            if (!lane)
                dst[4 * (p * n + i) + k] = t;
        }
}

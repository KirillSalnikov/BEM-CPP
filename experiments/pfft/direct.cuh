// FP64 pair sum of W K. One warp per target. Inputs include source area.
struct D {
    double x, y;
    __device__ D operator+(D b) const { return {x + b.x, y + b.y}; }
    __device__ D operator-(D b) const { return {x - b.x, y - b.y}; }
    __device__ D operator*(D b) const { return {x * b.x - y * b.y, x * b.y + y * b.x}; }
    __device__ D operator*(double b) const { return {x * b, y * b}; }
};
__device__ double window(double x) {
    if (x >= 1)
        return 1;
    bool mirror = x > .5;
    if (mirror)
        x = 1 - x;
    double f = 1;
#pragma unroll
    for (int k = 7; k >= 1; k--)
        f = 1 + (1 - x) * (7. + k) * f / k;
    x *= x;
    x *= x;
    x *= x;
    return mirror ? 1 - x * f : x * f;
}
template <int columns>
__global__ void pairs(int n, const double3 *xyz, const D *src, D *out, D m, double cut) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (i >= n)
        return;
    const auto p = xyz[i];
    D total[6 * columns] = {};
    for (int j = lane; j < n; j += 32) {
        if (i == j)
            continue;
        auto q = xyz[j];
        double d[3] = {p.x - q.x, p.y - q.y, p.z - q.z};
        double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2], r = sqrt(r2);
        D u, v;
        sincos(r, &u.y, &u.x);
        sincos(r * m.x, &v.y, &v.x);
        v = v * exp(-r * m.y);
        D c0 = D{-1, r} * u, cm = D{-1 - r * m.y, r * m.x} * v, e = m * m;
        double scale = window(r / cut) / (12.56637061435917295385 * r2 * r);
        D c = (c0 - cm) * scale, cc = (c0 - e * cm) * scale;
        D a = (u - e * v) * (scale * r2) + c, b = (a + c * 2.) * (-1. / r2);
#pragma unroll
        for (int pol = 0; pol < columns; pol++) {
            D f[6];
#pragma unroll
            for (int k = 0; k < 6; k++)
                f[k] = src[6 * (pol * n + j) + k];
#pragma unroll
            for (int t = 0; t < 6; t += 3) {
                int s = 3 - t;
                D dot = (f[s] * d[0] + f[s + 1] * d[1] + f[s + 2] * d[2]) * b;
#pragma unroll
                for (int k = 0; k < 3; k++) {
                    int l = (k + 1) % 3, h = (k + 2) % 3;
                    D curl = (f[t + h] * d[l] - f[t + l] * d[h]) * (t ? cc : c);
                    total[6 * pol + t + k] = total[6 * pol + t + k] +
                                             D{0, t ? 1. : -1.} * (a * f[s + k] + dot * d[k]) -
                                             curl;
                }
            }
        }
    }
#pragma unroll
    for (int k = 0; k < 6 * columns; k++) {
        D t = total[k];
        for (int s = 16; s; s /= 2) {
            t.x += __shfl_down_sync(0xffffffff, t.x, s);
            t.y += __shfl_down_sync(0xffffffff, t.y, s);
        }
        if (!lane)
            out[6 * ((k / 6) * n + i) + k % 6] = t;
    }
}

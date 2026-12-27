// Included in the private namespace of the FFTW host implementation.
struct Plan {
    FFT(plan) p = nullptr;
    ~Plan() {
        if (p)
            FFT(destroy_plan)(p);
    }
    void run() {
        if (!p)
            throw std::runtime_error("FFTW plan");
        FFT(execute)(p);
    }
};
// C^7 transition I_x(8,8), stable at either endpoint.
double split(double r, double radius) {
    double x = r / radius;
    if (x >= 1)
        return 1;
    const bool reflect = x > .5;
    if (reflect)
        x = 1. - x;
    const double t = 1. - x;
    double f = 1;
    for (int k = 7; k >= 1; --k)
        f = 1 + t * (7. + k) * f / k;
    const double y = sq(sq(sq(x))) * f;
    return reflect ? 1. - y : y;
}
struct Spectrum {
    const Material &material;
    const int *m;
    size_t space,oct;
    double h,cut;
    std::vector<Tensor>& kernel;
    // Parities of the two vector and six symmetric tensor channels.
    static int parity_mask(int k) {
        if (k < 6)
            return 1 << (k % 3);
        if (k < 9)
            return 0;
        return 7 ^ (1 << (k - 9)); // yz, zx, xy
    }
    void build_kernel() {
        kernel.resize(oct);
        const Z index = material.m, e = material.eps;
#pragma omp parallel for schedule(static)
        for (int x = 0; x < m[0]; x++)
            for (int y = 0; y < m[1]; y++)
                for (int z = 0; z < m[2]; z++) {
                    double d[3] = {h * x, h * y, h * z}, r2 = sq(d[0]) + sq(d[1]) + sq(d[2]);
                    if (!r2)
                        continue;
                    double r = std::sqrt(r2);
                    auto &out = kernel[(size_t(x) * (m[1] + 1) + y) * (m[2] + 1) + z];
                    const Z u = std::exp(I * r), v = std::exp(I * r * index);
                    const Z c0 = (I * r - 1.) * u, cm = (I * r * index - 1.) * v;
                    double scale = split(r, cut) / (4 * pi * r2 * r * space);
                    const Z c = scale * (c0 - cm), cc = scale * (c0 - e * cm);
                    const Z a = scale * r2 * (u - e * v) + c, b = -(a + 2. * c) / r2;
                    for (int i = 0; i < 3; i++) {
                        out[i] = F(c * d[i]);
                        out[i + 3] = F(cc * d[i]);
                        out[i + 6] = F(a + b * sq(d[i]));
                        out[i + 9] = F(b * d[(i + 1) % 3] * d[(i + 2) % 3]);
                    }
                }
        // Real and imaginary parts have the same mirror symmetry. DST-I
        // omits the two zero endpoints. The forward sine factor is -i.
        for (int k = 0; k < 12; k++) {
            const int mask = parity_mask(k);
            int a[3], b[3], dims[3];
            fftw_r2r_kind kinds[3];
            size_t len = 1;
            F factor(1);
            for (int i = 0; i < 3; i++) {
                a[i] = (mask >> i) & 1;
                b[i] = m[i] + 1 - a[i];
                dims[i] = b[i] - a[i];
                len *= dims[i];
                kinds[i] = a[i] ? FFTW_RODFT00 : FFTW_REDFT00;
                if (a[i])
                    factor *= F(0, -1);
            }
            std::vector<Real> tmp(len * 2);
            Plan plan;
            plan.p = FFT(plan_many_r2r)(3, dims, 2, tmp.data(), nullptr, 1, int(len), tmp.data(),
                                        nullptr, 1, int(len), kinds, FFTW_ESTIMATE);
            auto copy = [&](bool restore) {
#pragma omp parallel for
                for (int x = a[0]; x < b[0]; x++)
                    for (int y = a[1]; y < b[1]; y++) {
                        size_t j = (size_t(x - a[0]) * dims[1] + y - a[1]) * dims[2];
                        size_t t = (size_t(x) * (m[1] + 1) + y) * (m[2] + 1) + a[2];
                        for (int z = a[2]; z < b[2]; z++, j++, t++) {
                            F &v = kernel[t][k];
                            if (restore)
                                v = factor * F(tmp[j], tmp[j + len]);
                            else {
                                tmp[j] = v.real();
                                tmp[j + len] = v.imag();
                            }
                        }
                    }
            };
            if (!plan.p)
                throw std::runtime_error("r2r " + std::to_string(k) + " " +
                                         std::to_string(dims[0]) + " " + std::to_string(dims[1]) +
                                         " " + std::to_string(dims[2]));
            copy(false);
            plan.run();
            copy(true);
        }
    }
};

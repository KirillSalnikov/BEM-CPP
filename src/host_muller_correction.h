#ifndef BEM_HOST_MULLER_CORRECTION_H
#define BEM_HOST_MULLER_CORRECTION_H

#include <complex>

namespace bem_host {

// The host Muller matvec only consumes K1*J, K1*M, K2eps*M and K2mu*J.
// Keep each row's original addition order, including its already assembled
// regular-field value, while reading the correction CSR once for both currents.
// Output arrays are distinct from each other and from input.
template<class Entries>
inline void correct_current_pair(
    int dofs, const int* offsets, const Entries& entries,
    const std::complex<double>* input,
    std::complex<double>* k1_j, std::complex<double>* k1_m,
    std::complex<double>* k2e_m, std::complex<double>* k2m_j)
{
#pragma omp parallel for schedule(static)
    for (int row=0;row<dofs;++row) {
        std::complex<double> a=k1_j[row],b=k1_m[row],c=k2e_m[row],d=k2m_j[row];
        for (int index=offsets[row];index<offsets[row+1];++index) {
            const auto& entry=entries[index];
            const std::complex<double> j=input[entry.column],m=input[dofs+entry.column];
            a+=entry.k1*j;
            b+=entry.k1*m;
            c+=entry.k2_epsilon*m;
            d+=entry.k2_mu*j;
        }
        k1_j[row]=a;k1_m[row]=b;k2e_m[row]=c;k2m_j[row]=d;
    }
}

template<class Entries>
inline void correct_single_current(int n, const int* offsets, const Entries& entries,
        const std::complex<double>* x, bool electric, std::complex<double>* k1,
        std::complex<double>* k2) {
#pragma omp parallel for schedule(static)
    for(int row=0;row<n;++row) {
        for(int i=offsets[row];i<offsets[row+1];++i) {
            const auto& e=entries[i];
            const auto current=x[e.column];
            k1[row]+=e.k1*current;
            k2[row]+=(electric?e.k2_mu:e.k2_epsilon)*current;
        }
    }
}

template<class Entries>
inline void add_correction(int n, const int* offsets, const Entries& entries,
        std::complex<double> ik, const std::complex<double>* x, std::complex<double>* output) {
#pragma omp parallel for schedule(static)
    for(int row=0;row<n;++row) {
        std::complex<double> k1_j=0,k1_m=0,k2e_m=0,k2m_j=0;
        for(int i=offsets[row];i<offsets[row+1];++i) {
            const auto& e=entries[i];
            const auto j=x[e.column],m=x[n+e.column];
            k1_j+=e.k1*j;k1_m+=e.k1*m;
            k2e_m+=e.k2_epsilon*m;k2m_j+=e.k2_mu*j;
        }
        output[row]+=ik*k1_j+k2e_m;
        output[n+row]+=k2m_j-ik*k1_m;
    }
}

} // namespace bem_host
#endif

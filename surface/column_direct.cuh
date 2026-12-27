#pragma once
// Direct non-split Green product in 48 columns using the physical D6h orbit.
// All matrices are local to a source strip, discarded after the GEMM.
__global__ void direct_columns(Layout g,int n,int src,int count,int lead,F* matrix) {
    const int i=blockDim.x*blockIdx.x+threadIdx.x;
    const int j=blockDim.y*blockIdx.y+threadIdx.y;
    if(j>=count || i>=lead)return;
    const int k=j+src;
    float d[3],r2,ri,r,w;
    F u,v;
    const auto mat=g.mat;
    // The native panel rule takes over for r < 0.5. Zero those
    // contributions and all padded GEMM rows, including tiny meshes.
    if(i>=n || !split_phase<true>(mat,g.source[i],g.source[i+g.nodes],
            g.source[k],g.source[k+g.nodes],d,r2,ri,r,w,u,v)) {
        #pragma unroll
        for(int p=0;p<16;++p)matrix[i+lead*(p+16*j)]={};
        return;
    }
    const auto c0=F{-1.f,r}*u,cm=F{-1.f,r*mat.m.x}*v;
    const F c=(c0-cm)*w,cc=(c0-cm*mat.eps.x)*w;
    const F a=(u-v*mat.eps.x)*(r2*w)+c;
    const F b=(a+c*2.f)*(-ri*ri);
    const Plane target=g.plane[i],from=g.plane[k];
    #pragma unroll
    for(int col=0;col<2;col++) {
        float f[3],df=0.f;
        #pragma unroll
        for(int p=0;p<3;p++) {
            f[p]=col?from.b[p]:from.a[p];
            df+=d[p]*f[p];
        }
        #pragma unroll
        for(int row=0;row<2;row++) {
            float ed=0.f,ef=0.f,curl=0.f;
            #pragma unroll
            for(int p=0;p<3;p++) {
                const float e=row?target.a[p]:-target.b[p];
                const int l=(p+1)%3,k=(p+2)%3;
                ed+=e*d[p];ef+=e*f[p];
                curl+=e*(d[l]*f[k]-d[k]*f[l]);
            }
            const auto t=(a*ef+b*(ed*df)).times_i();
            F* y=matrix+(i+row*lead)+size_t(4*j+col)*(4*lead);
            y[0]=c*(-curl);y[10*lead]=cc*(-curl);
            y[8*lead]=t*(-1.f);y[2*lead]=t;
        }
    }
}

// For each canonical row apply A to S(q) times a permuted source
// vector. Scatter S(q) times the result back to the physical target.
// No symmetry of the incident field or its polarizations is assumed.
template<bool scatter> __global__ void direct_fields(int n,int src,int count,int lead,const F* in,F* out) {
    const int j=blockIdx.x*blockDim.x+threadIdx.x;
    const int p=blockIdx.y/24,q=blockIdx.y%24;
    if(j>=count)return;
    const int loc=Orbit{n}(q,src+j);
    #pragma unroll
    for(int k=0;k<4;k++) {
        const int from=4*(loc+p*24*n)+k;
        if constexpr(!scatter) out[4*(j+count*int(blockIdx.y))+k]=in[from]*signature(q,k);
        else out[from]=in[j+lead*(k+4*int(blockIdx.y))]*signature(q,k);
    }
}
inline void direct_product(Layout g,const F* x,F* y,F* space,int strip,cublasHandle_t blas) {
    const int n=g.nodes/24,lead=(n+31)/32*32;
    F *c=space,*b=c+4*48*lead,*a=b+4*48*strip;
    const cuComplex one{1.f,0.f},zero{};
    for(int src=0;src<g.nodes;src+=strip) {
        const int count=std::min(strip,g.nodes-src);
        direct_fields<false><<<dim3((count+127)/128,48),128>>>(n,src,count,0,x,b);
        direct_columns<<<dim3(lead/32,(count+3)/4),dim3(32,4)>>>(g,n,src,count,lead,a);
        checked(cublasCgemm3m(blas,CUBLAS_OP_N,CUBLAS_OP_N,4*lead,48,4*count,&one,
                   (cuComplex*)a,4*lead,(cuComplex*)b,4*count,src?&one:&zero,(cuComplex*)c,4*lead),"direct columns");
    }
    direct_fields<true><<<dim3((n+127)/128,48),128>>>(n,0,n,lead,c,y);
}

// Reuse the dead pFFT grid without allocating another array. An
// intermediate GEMM can never certify convergence (see column_sector).
inline bool orbit_product(Layout g,const F* x,F* y,DeviceFFT& fft,cublasHandle_t blas) {
    if(g.mat.m.y!=0.f)return false;
    const int lead=(g.nodes/24+31)/32*32;
    for(int strip=1024;strip>=64;strip/=2) {
        const size_t count=4*48*(lead+strip)+size_t(16)*lead*strip;
        if(auto* work=static_cast<F*>(fft.temporary_grid(count*sizeof(F)))) {
            direct_product(g,x,y,work,strip,blas);
            return true;
        }
    }
    return false;
}

// For N=2*mx=4Q, frequency q+Q*l has phase
// exp(-2pi*i*q*x/N) * exp(-2pi*i*l*(x mod 4)/4).
// Fuse the four-point local FFT with the sparse reduction and its adjoint.
// cuFFT and both stages below are unnormalised, as in the dense path.
template<bool inverse>
__device__ void butterfly(C *v) {
    C a=v[0]+v[2], b=v[0]-v[2], c=v[1]+v[3], d=v[1]-v[3];
    C t=inverse ? C{-d.y,d.x} : C{d.y,-d.x};
    v[0]=a+c; v[1]=b+t; v[2]=a-c; v[3]=b-t;
}

template<bool inverse>
__global__ void fold(const int *directory, const C *phase, C *surface, C *tile,
                     int mx, int my, int mz, int pitch, int q) {
    int yz=blockIdx.x*blockDim.x+threadIdx.x;
    if(yz>=my*mz)return;
    int y=yz/mz,z=yz%mz, k=blockIdx.y;
    int plane=4*my*mz, t=k*4*plane+y*2*mz+z;
    int ny=(my+3)/4,nz=(mz+3)/4;
    int col=(y/4)*nz+z/4, local=4*(y%4)+z%4;
    C f[4]={};
    if constexpr(inverse) {
#pragma unroll
        for(int l=0;l<4;l++) f[l]=tile[t+l*plane];
        butterfly<true>(f);
    }
    for(int x=0;x<mx;x+=4) {
        int base=directory[(x/4)*ny*nz+col];
        if(base<0)continue;
#pragma unroll
        for(int s=0;s<4;s++) {
            C w=phase[q*mx+x+s];
            C &p=surface[size_t(k)*pitch+base+local+16*s];
            if constexpr(inverse) {
                C v=f[s]*C{w.x,-w.y};
                p=q?p+v:v;
            } else f[s]=f[s]+p*w;
        }
    }
    if constexpr(!inverse) {
        butterfly<false>(f);
#pragma unroll
        for(int l=0;l<4;l++)tile[t+l*plane]=f[l];
    }
}

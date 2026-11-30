#pragma once
#include "p2p_radial_table.h"

namespace bem_p2p_table {
// Only for an intermediate residual. The two media are subtracted before
// rounding. FP32 products enter FP64 sums independently for each target.
struct AnchorCell {float a[4][6];};
inline std::vector<AnchorCell> anchor_table(const std::vector<Cell>& exact) {
    std::vector<AnchorCell> out(count);
    for(int i=0;i<count;++i) {
        const double width=std::ldexp(1.,low+(i>>log_bins)-log_bins);
        double scale=1.;
        for(int n=0;n<4;++n){
            for(int c=0;c<6;++c)out[i].a[n][c]=float(exact[i].a[n][c]*scale);
            scale*=width;
        }
    }
    return out;
}
struct AnchorAction {
    const AnchorCell* cells;
    double k2;
#if defined(__CUDACC__)
    __host__ __device__ __forceinline__
#endif
    bool apply(double dx,double dy,double dz,const double* qr,const double* qi,
               double* cr,double* ci,double* ar,double* ai) const {
        const double s=dx*dx+dy*dy+dz*dz;
        uint64_t bits;
#ifdef __CUDA_ARCH__
        bits=__double_as_longlong(s);
#else
        std::memcpy(&bits,&s,8);
#endif
        const uint64_t key=bits>>shift,index=key-first;
        if(index>=count || s*k2>225.)return false;
        const uint64_t center_bits=(key<<shift)+(uint64_t(1)<<(shift-1));
        const uint64_t inv_bits=(uint64_t(2046+log_bins)-(bits>>52))<<52;
        double center,inv_width;
#ifdef __CUDA_ARCH__
        center=__longlong_as_double(center_bits);inv_width=__longlong_as_double(inv_bits);
#else
        std::memcpy(&center,&center_bits,8);std::memcpy(&inv_width,&inv_bits,8);
#endif
        const float t=float((s-center)*inv_width);
        const AnchorCell& cell=cells[index];
        float a[6];
        for(int j=0;j<6;++j)
            a[j]=fmaf(t,fmaf(t,fmaf(t,cell.a[3][j],cell.a[2][j]),cell.a[1][j]),cell.a[0][j]);
        const float d[3]={float(dx),float(dy),float(dz)};
        float re[3],im[3],dot_r=0,dot_i=0;
        for(int j=0;j<3;++j){
            re[j]=float(qr[j]);im[j]=float(qi[j]);
            dot_r=fmaf(d[j],re[j],dot_r);dot_i=fmaf(d[j],im[j],dot_i);
        }
        const float hr=a[2]*dot_r-a[3]*dot_i,hi=a[2]*dot_i+a[3]*dot_r;
        for(int j=0;j<3;++j) {
            const int u=j==2?1:0,v=j==0?1:2;
            const float wr=d[v]*re[u]-d[u]*re[v],wi=d[v]*im[u]-d[u]*im[v];
            cr[j]+=a[0]*wr-a[1]*wi;ci[j]+=a[0]*wi+a[1]*wr;
            ar[j]+=d[j]*hr+(a[4]*re[j]-a[5]*im[j]);
            ai[j]+=d[j]*hi+(a[4]*im[j]+a[5]*re[j]);
        }
        return true;
    }
};
}

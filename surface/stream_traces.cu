// Device implementation of Probes::excite and Probes::accumulate. Both
// use the physical plane wave and its D6h orbit. The expansion over the
// finite group does not introduce a spherical-harmonic truncation.
#include "stream_traces.hpp"
namespace prism {
namespace {
__device__ inline int reflect_sign(int t) {return (t==0 || t==3)?-1:1;}
__global__ void plane_rhs(Slab part,int n,int mirror,OrbitPhase phase,
                          const Probes::Position* sites,const Probes::Source* beams,
                          int count,int first,int columns,float2* rhs) {
    const int u=blockIdx.x*blockDim.x+threadIdx.x;
    const int col=blockIdx.y+blockIdx.z*gridDim.y;
    if(u>=part.count || col>=columns) return;
    const bool paired=first+col>=count;
    const auto beam=beams[(first+col)%count];
    const V h=beam.d.cross(beam.e);
    float2 out[4]={};
    for(int pass=0;pass<(mirror?2:1);++pass) {
        const int side=mirror?pass:(part.side^int(paired));
        const int row=part.first+u+side*n;
        double re[4]={},im[4]={};
        for(int g=0;g<12;++g) {
            const auto& p=sites[2*n*g+row];
            const double s=g<6?1.:-1.;
            const double v[4]={-s*p.b.dot(h),s*p.a.dot(h),p.b.dot(beam.e),-p.a.dot(beam.e)};
            double sn,cs;
            sincos(beam.d.dot(p.r),&sn,&cs);
            const double a=phase.re[g],b=paired?phase.im[g]:-phase.im[g];
            const double wr=(a*cs-b*sn)/12.,wi=(a*sn+b*cs)/12.;
            #pragma unroll
            for(int t=0;t<4;++t) {re[t]+=v[t]*wr;im[t]+=v[t]*wi;}
        }
        #pragma unroll
        for(int t=0;t<4;++t) {
            const double w=mirror?.5*(pass?mirror*reflect_sign(t):1):(paired?reflect_sign(t):1);
            out[t].x+=float(w*re[t]);out[t].y+=float(w*im[t]);
        }
    }
    #pragma unroll
    for(int t=0;t<4;++t) rhs[size_t(col)*part.rows()+4*u+t]=out[t];
}

__global__ void unfold_rhs(int n,int mirror,OrbitPhase p,Slab part,const float2* a,
                           const float2* b,size_t partner,float2* output) {
    const int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=4*part.rows()) return;
    const int row=k%part.rows(),side=k/part.rows()%2,pol=k/(2*part.rows()),g=blockIdx.y;
    const int t=row%4,sign=reflect_sign(t);
    const int j=pol*part.rows()+row;
    const float2 v=(!mirror && side?b:a)[j];
    const double r=p.re[g],s=p.im[g];
    double re=r*v.x-s*v.y,im=r*v.y+s*v.x;
    if(mirror) {
        if(side) {re*=mirror*sign;im*=mirror*sign;}
    } else {
        const float2 q=(side?a:b)[j+partner];
        re+=sign*(r*q.x+s*q.y);im+=sign*(r*q.y-s*q.x);
    }
    if(g>=6 && t>=2) {re=-re;im=-im;}
    auto& z=output[pol*96*n+4*((2*g+side)*n+part.first)+row];
    z.x+=float(re);z.y+=float(im);
}
__global__ void polar_sum(PolarTerms terms,size_t base,int rows,float2* dst) {
    const int row=blockDim.x*blockIdx.x+threadIdx.x;
    const int col=blockIdx.y;
    if(row>=rows) return;
    const size_t index=base+size_t(col)*rows+row;
    double x=0.,y=0.;
    const double* w=col%2 ? terms.azimuthal:terms.polar;
    for(int k=0;k<terms.count;k++) {
        const auto z=reinterpret_cast<const float2*>(terms.inputs[k])[index];
        x+=w[k]*double(z.x);y+=w[k]*double(z.y);
    }
    dst[index]={float(x),float(y)};
}
} // namespace
void launch_polar(const PolarTerms& mix,size_t offset,int rows,int columns,C* dst) {
    polar_sum<<<dim3((rows+255)/256,columns),256>>>(mix,offset,rows,reinterpret_cast<float2*>(dst));
    checked(cudaGetLastError(),"combine polar samples");
}
void launch_incidence(Slab part,int n,int mirror,OrbitPhase phase,
                      const Probes::Position* sites,const Probes::Source* incident,
                      int count,int first,int columns,void* values) {
    const int y=std::min(65535,columns);
    plane_rhs<<<dim3((part.count+127)/128,y,(columns+y-1)/y),128>>>(
        part,n,mirror,phase,sites,incident,count,first,columns,static_cast<float2*>(values));
    checked(cudaGetLastError(),"plane wave orbit");
}
void launch_unfold(int n,int mirror,OrbitPhase phase,Slab part,
                   const C* a,const C* b,size_t partner,void* out) {
    unfold_rhs<<<dim3((4*part.rows()+127)/128,12),128>>>(
        n,mirror,phase,part,reinterpret_cast<const float2*>(a),
        reinterpret_cast<const float2*>(b),partner,static_cast<float2*>(out));
    checked(cudaGetLastError(),"unfold beam currents");
}
} // namespace prism

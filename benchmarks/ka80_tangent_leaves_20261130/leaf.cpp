// Components are ordered by current, then tangential or Cartesian axis.
#include <complex>
#include <cstddef>
using C=std::complex<double>;

extern "C" void pack_source(int points,int leaves,const int* point,const int* slot,const int* owner,
                            const double* frame,const C* charge,C* x){
#pragma omp parallel for schedule(static)
    for(int j=0;j<points;++j){
        const C* q=charge+6LL*point[j];
        C* dst=x+4*(size_t(slot[j])*leaves+owner[j]);
        for(int c=0;c<2;++c)for(int a=0;a<2;++a){
            const double* t=frame+3*a;
            dst[2*c+a]=t[0]*q[3*c]+t[1]*q[3*c+1]+t[2]*q[3*c+2];
        }
    }
}
extern "C" void expand_source(int n,int directions,int stride,const int* leaves,const C* shift,
                              const double* frame,const C* z,C* moments){
#pragma omp parallel for schedule(static)
    for(int i=0;i<n;++i)for(int d=0;d<directions;++d){
        const C w=shift[size_t(d)*stride+i];
        const C* v=z+4*(size_t(d)*n+i);
        for(int c=0;c<2;++c)for(int k=0;k<3;++k)
            moments[(size_t(leaves[i])*6+3*c+k)*directions+d]+=w*(frame[k]*v[2*c]+frame[3+k]*v[2*c+1]);
    }
}
extern "C" void test_directions(int n,int directions,int stride,const int* leaves,const C* shift,
                                const C* mix,const C* local,C* z){
#pragma omp parallel for schedule(static)
    for(int d=0;d<directions;++d)for(int i=0;i<n;++i){
        const C* src=local+size_t(leaves[i])*6*directions+d;
        const C w=std::conj(shift[size_t(d)*stride+i]);
        for(int h=0;h<4;++h){
            const C* row=mix+(size_t(d)*4+h)*6;
            C total=0;
            for(int c=0;c<6;++c)total+=row[c]*src[size_t(c)*directions];
            z[(size_t(d)*n+i)*4+h]=w*total;
        }
    }
}
extern "C" void project_tangent(int nt,int n,int interior,const int* dofs,const double* basis,const double* normal,
                                const C* fields,C* y,const int* face,const double* frames){
    const double sign=interior?-1.:1.;
#pragma omp parallel for schedule(static)
    for(int t=0;t<nt;++t){
        const double* h=normal+3*t;
        const double* frame=frames+6*face[t];
        C sum[2][6]={};
        for(int s=0;s<7;++s){
            size_t p=7LL*t+s;
            for(int j=0;j<6;++j){
                const double* v=basis+3*(6*p+j);
                double a[]={v[1]*h[2]-v[2]*h[1],v[2]*h[0]-v[0]*h[2],v[0]*h[1]-v[1]*h[0]};
                double b0=frame[0]*a[0]+frame[1]*a[1]+frame[2]*a[2];
                double b1=frame[3]*a[0]+frame[4]*a[1]+frame[5]*a[2];
                for(int c=0;c<2;++c)sum[c][j]+=b0*fields[4*p+2*c]+b1*fields[4*p+2*c+1];
            }
        }
        for(int c=0;c<2;++c)for(int j=0;j<6;++j){
            double* dest=reinterpret_cast<double*>(y+c*n+dofs[6*t+j]);
#pragma omp atomic update
            dest[0]+=sign*sum[c][j].real();
#pragma omp atomic update
            dest[1]+=sign*sum[c][j].imag();
        }
    }
}

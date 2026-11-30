#include <complex>
#include <algorithm>
using C=std::complex<double>;
// Direction tiles keep a worker's target and the adjacent source spectra in cache.
extern "C" void m2l(int n,int L,int channels,int tile,const int* ptr,const int* src,const int* index,
                     const C* coefficients,const C* multipoles,C* local){
#pragma omp parallel for collapse(2) schedule(static)
    for(int j0=0;j0<L;j0+=tile)for(int node=0;node<n;++node){
        const int size=std::min(tile,L-j0);
        for(int h=0;h<channels;++h){
            C* y=local+(size_t(node)*channels+h)*L+j0;
            std::fill(y,y+size,C(0));
        }
        for(int t=ptr[node];t<ptr[node+1];++t){
            const C* kernel=coefficients+size_t(index[t])*L+j0;
            for(int h=0;h<channels;++h){
                const C* x=multipoles+(size_t(src[t])*channels+h)*L+j0;
                C* y=local+(size_t(node)*channels+h)*L+j0;
#pragma omp simd
                for(int j=0;j<size;++j)y[j]+=kernel[j]*x[j];
            }
        }
    }
}

extern "C" void correction(int n,double ri,const int* ptr,const int* col,const C* value,
                            const C* x,C* out){
    const C j_k(0,1./80.);
#pragma omp parallel for schedule(static)
    for(int row=0;row<n;++row){
        C a=0,b=0;
        for(int k=ptr[row];k<ptr[row+1];++k){
            C j=x[col[k]],m=x[n+col[k]];
            a+=j_k*value[3LL*k]*j+value[3LL*k+1]*m;
            b+=value[3LL*k+2]*j-j_k*value[3LL*k]*m;
        }
        out[row]=a;out[n+row]=b;
    }
}

// Point and triangle arrays are in the BDM geometry export order.
extern "C" void charges(int nt,int n,const int* dofs,const double* basis,const C* x,C* q){
#pragma omp parallel for schedule(static)
    for(int t=0;t<nt;++t)for(int s=0;s<7;++s){
        C a[6]={};int point=t*7+s;
        for(int j=0;j<6;++j){
            int idx=dofs[t*6+j];
            const double* v=basis+(size_t(point)*6+j)*3;
            for(int h=0;h<3;++h){a[h]+=v[h]*x[idx];a[3+h]+=v[h]*x[n+idx];}
        }
        std::copy(a,a+6,q+size_t(point)*6);
    }
}

extern "C" void project_medium(int nt,int n,int interior,const int* dofs,const double* basis,
                               const double* normal,const C* field,C* y){
    const double we=interior?1.3116*1.3116:1.;
    const C ik(0,1./80.);
#pragma omp parallel for schedule(static)
    for(int t=0;t<nt;++t){
        C a[6]={},b[6]={};const double* h=normal+3*t;
        for(int s=0;s<7;++s){
            size_t i=7LL*t+s;const C* f=field+12*i;
            for(int j=0;j<6;++j){
                const double* v=basis+(6*i+j)*3;
                double u[]={v[1]*h[2]-v[2]*h[1],v[2]*h[0]-v[0]*h[2],v[0]*h[1]-v[1]*h[0]};
                a[j]+=ik*(u[0]*f[3]+u[1]*f[4]+u[2]*f[5])+we*(u[2]*f[6]-u[1]*f[7]+u[0]*f[8]);
                b[j]+=u[2]*f[0]-u[1]*f[1]+u[0]*f[2]-ik*(u[0]*f[9]+u[1]*f[10]+u[2]*f[11]);
            }
        }
        for(int j=0;j<6;++j){
            int i=dofs[6*t+j];double *p=reinterpret_cast<double*>(y+i),*q=reinterpret_cast<double*>(y+n+i);
            double sign=interior?-1.:1.;
#pragma omp atomic update
            p[0]+=sign*a[j].real();
#pragma omp atomic update
            p[1]+=sign*a[j].imag();
#pragma omp atomic update
            q[0]+=sign*b[j].real();
#pragma omp atomic update
            q[1]+=sign*b[j].imag();
        }
    }
}

extern "C" void leaf_derivatives(int n,int L,int stride,double k,const int* leaves,const double* d,
                                 const double* w,const C* shift,const C* local,C* out){
    const C pref=C(0,k)/(16.*3.14159265358979323846*3.14159265358979323846);
#pragma omp parallel for schedule(static)
    for(int j=0;j<L;++j){
        const double* a=d+3*j;
        const double norm=a[0]*a[0]+a[1]*a[1]+a[2]*a[2];
        for(int i=0;i<n;++i){
            C phase=std::conj(shift[size_t(j)*stride+i])*pref*w[j];
            for(int c=0;c<2;++c){
                const C* input=local+(size_t(leaves[i])*6+3*c)*L+j;
                C x=input[0],y=input[L],z=input[2*L],dot=a[0]*x+a[1]*y+a[2]*z;
                C *s=out+(size_t(j)*n+i)*12+6*c,g=phase*C(0,k),b=phase*(-k*k);
                s[0]=g*(a[1]*x-a[0]*y);s[1]=g*(a[2]*x-a[0]*z);s[2]=g*(a[2]*y-a[1]*z);
                s[3]=b*(a[0]*dot-norm*x);s[4]=b*(a[1]*dot-norm*y);s[5]=b*(a[2]*dot-norm*z);
            }
        }
    }
}

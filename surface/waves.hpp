#pragma once
#include "geometry.hpp"

namespace prism {

// Kernel grid.y maps one index to each spherical input. At L=624 even
// the largest D6h sector fits into 65535 columns. A flattened sector
// requires size_t. Angular kernels check 32-bit strides per Fourier band.
constexpr int native_max_degree=624;

template<class T> struct Matrix {
    int nr,nc;
    std::vector<T> data;
    Matrix(int rows,int cols):nr(rows),nc(cols),data(size_t(rows)*cols) {}
    T& operator()(int i,int j) { return data[i+size_t(nr)*j]; }
    const T& operator()(int i,int j) const { return data[i+size_t(nr)*j]; }
    T* col(int j) { return data.data()+size_t(j)*nr; }
    T* raw() { return data.data(); }
};

struct Mode {
    int l,m,p,partner;
    // x reflection swaps +/-m and multiplies the polar field by this sign.
    PRISM_HD int flip() const { return p ? 1 : -1; }
};
struct Basis {
    int L,s,h;
    std::vector<Mode> waves;
    Basis(int L,int s,int h):L(L),s(s),h(h) {
        for(int l=1; l<=L; ++l)
            for(int m=-l; m<=l; ++m)
                if((m%6+6)%6==s) {
                    const int j=int(waves.size());
                    waves.push_back({l,m,(l+m+h)&1,(s==0||s==3) ? j-m/3 : -1});
                }
    }
    std::vector<int> subset(int mirror,int max_m) const {
        std::vector<int> indices;
        for(int j=0;j<int(waves.size());++j) {
            const auto &v=waves[j];
            if (std::abs(v.m)>max_m) continue;
            if (!mirror || v.m>0 || (v.m==0 && v.flip()==mirror)) indices.push_back(j);
        }
        return indices;
    }
};

// Regular vector spherical waves from the Herglotz integral of normalized
// transverse harmonics. We need only the two tangential components.
struct Regular {
    V a,b,n,er,et,ep;
    double phi,r,ct,st;
    int L;
    std::vector<double> bessel,angular;
    std::vector<Z> phases;
    double& leg(int l,int m) { return angular[size_t(l)*(L+1)+m]; }
    double leg(int l,int m) const { return angular[size_t(l)*(L+1)+m]; }
    explicit Regular(int order):L(order),bessel(L+2),angular((L+1)*(L+1),0.),phases(L+1) {}
    void prepare(V x,Frame f,bool diagonal_only=false) {
        a=f.a; b=f.b; n=f.n;
        phi=std::atan2(x.y,x.x);
        r=std::sqrt(x.norm2());
        ct=x.z/r; st=std::hypot(x.x,x.y)/r;
        er=x*(1/r); ep={-std::sin(phi),std::cos(phi),0};
        et=ep.cross(er);
        const int hi=std::max(L+40,int(r)+int(15*std::cbrt(r))+35);
        double prev=0., now=1.;
        for(int l=hi;l>0;--l) {
            const double lower=(2*l+1)*now/r-prev;
            prev=now; now=lower;
            if(l<=L+2) bessel[l-1]=now;
            if(std::abs(now)>1.e160) {
                prev*=1.e-160; now*=1.e-160;
                for(int j=l-1;j<=L+1;++j) bessel[j]*=1.e-160;
            }
        }
        const double j0=std::sin(r)/r,j1=(j0-std::cos(r))/r;
        const double scale=std::abs(j0)>=std::abs(j1) ? j0/bessel[0] : j1/bessel[1];
        for(double& v:bessel) v*=scale;
        phases[0]=1.;
        const Z base(-std::cos(phi),-std::sin(phi));
        leg(0,0)=1.;
        for(int l=1;l<=L;++l) {
            phases[l]=base*phases[l-1];
            leg(l,l)=st*std::sqrt((2.*l-1)/(2*l))*leg(l-1,l-1);
            if(diagonal_only) continue;
            for(int m=0;m<l;++m) {
                double d=(2*l-1)*ct*leg(l-1,m);
                if (m+1<l) d-=std::sqrt(double((l-1)*(l-1)-m*m))*leg(l-2,m);
                leg(l,m)=d/std::sqrt(double(l*l-m*m));
            }
        }
    }
    std::array<Z,4> evaluate(int l,int m,int p) const {
        const int u=std::abs(m);
        const double y=leg(l,u),P=m*y/st;
        const double T=(l*ct*y-std::sqrt(double(l*l-u*u))*leg(l-1,u))/st;
        const double norm=std::sqrt((2.*l+1)/(l*(l+1)));
        const Z z=(m>=0 ? phases[u] : double(parity(u))*std::conj(phases[u]))*norm;
        const double j=bessel[l], g=bessel[l-1]-l*j/r, c=l*(l+1)*j*y/r;
        auto proj=[&](V t,int pol) {
            return pol ? z*Z(g*P*t.dot(ep),-c*t.dot(er)-g*T*t.dot(et))
                       : z*j*Z(P*t.dot(et),T*t.dot(ep));
        };
        return {proj(a,p),proj(b,p),-I*proj(a,1-p),-I*proj(b,1-p)};
    }
};

template<class T>
void illuminations(const Mesh& mesh,const Basis& basis,const std::vector<int>& ids,int mirror,
                   Matrix<T>& rhs, Matrix<T>& obs) {
    #pragma omp parallel
    {
        Regular h(basis.L);
        #pragma omp for schedule(static)
        for(int i=0;i<mesh.n;++i) {
            const auto &site=mesh.points[i];
            h.prepare(site.r,site.axes);
            const double scale=-(mirror ? 24 : 12)*site.weight/(4*pi);
            for(int j=0;j<int(ids.size());++j) {
                const auto &mode=basis.waves[ids[j]];
                auto q=h.evaluate(mode.l,mode.m,mode.p);
                if(mirror && mode.m) {
                    auto y=h.evaluate(mode.l,-mode.m,mode.p);
                    for(int t=0;t<4;++t)
                        q[t]=(q[t]+double(mirror*mode.flip())*y[t])/std::sqrt(2.);
                }
                auto emit=[&](int row,const auto &w) {
                    rhs(row+0,j)=-w[3];
                    rhs(row+1,j)= w[2];
                    rhs(row+2,j)= w[1];
                    rhs(row+3,j)=-w[0];
                    for(int t=0;t<4;++t) obs(j,row+t)=scale*std::conj(w[t]);
                };
                emit(4*i,q);
                if(!mirror) {
                    // Evaluate the reflected node by parity and complex conjugation
                    // of azimuthal harmonics, without a second Bessel recurrence.
                    auto v=h.evaluate(mode.l,-mode.m,mode.p);
                    for(int t=0;t<4;++t) {
                        v[t]*=double(mode.flip()*(t==0 || t==3 ? -1 : 1));
                    }
                    emit(4*(mesh.n+i),v);
                }
            }
        }
    }
}

template<class T>
void expand(const Basis& basis,const std::vector<int>& ids,int mirror,
            const Matrix<T>& partial,Matrix<Z>& result) {
    const auto &v=basis.waves;
    const int n=int(ids.size());
    #pragma omp parallel for schedule(static)
    for(int j=0;j<n;++j) {
        const int b=ids[j];
        const bool right=(mirror && v[b].m!=0);
        const double r=right ? double(mirror*v[b].flip()) : 0.;
        for(int i=0;i<n;++i) {
            const int a=ids[i];
            const bool left=(mirror && v[a].m!=0);
            const double l=left ? double(mirror*v[a].flip()) : 0.;
            const Z value=Z(partial(i,j))*(left && right ? .5 : left || right ? 1/std::sqrt(2.) : 1.);
            result(a,b)+=value;
            if(left) result(v[a].partner,b)+=l*value;
            if(right) result(a,v[b].partner)+=r*value;
            if(left && right) result(v[a].partner,v[b].partner)+=(l*r)*value;
        }
    }
}
} // namespace prism

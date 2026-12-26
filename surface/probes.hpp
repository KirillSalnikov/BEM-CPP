#pragma once
#include "waves.hpp"
#include <fstream>

namespace prism {
// Direct plane waves used to check the spherical-wave projection and surface
// equivalence independently. The stored currents use the actual incident
// fields, never a truncation in spherical harmonics.
struct Probes {
    struct Source { V d,e; };
    struct Position { V r,a,b,n; double weight; };
    std::vector<Source> rays;
    std::vector<Position> cloud;
    Matrix<Z> currents;
    Matrix<C> compact;
    int count,n;
    static V image(V u,int g) {
        if(g>=6) u.z*=-1.;
        return rotate(u,g%6);
    }
    static int flip(int t) { return t==0||t==3 ? -1 : 1; }
    Probes(const Mesh& mesh,int number,bool reduce=false,bool deferred=false):
        currents(mesh.n*96,reduce||deferred?0:2*number),compact(mesh.n*96,reduce&&!deferred?2*number:0),
        count(2*number),n(mesh.n) {
        if(!number) return;
        for(int i=0;i<number;++i) {
            double z=i==0 ? 1 : i==1 ? 0 : (i-1.5)/(number-2);
            double f=i==0 ? 0 : i==1 ? .5*pi : i==2 ? 0. :
                     (pi/6)*std::fmod((i-1)*.618033988749894848,1.);
            double s=std::sqrt(1-z*z);
            V d{std::cos(f)*s,std::sin(f)*s,z};
            V v{-std::sin(f),std::cos(f),0.};
            rays.push_back({d,v.cross(d)});
            rays.push_back({d,v});
        }
        for(int g=0;g<12;++g)
            for(int j=0;j<2*n;++j) {
                const auto &p=mesh.points[j%n];
                const auto f=p.axes;
                V r=p.r;
                if(j>=n) r.x=-r.x;
                cloud.push_back({image(r,g),image(f.a,g),image(f.b,g),image(f.n,g),p.weight});
            }
    }
    int inputs(int mirror) const { return (mirror ? 1 : 2)*count; }
    static Z phase(int g,const Basis& b) {
        const auto v=rotate(ex,g*b.s%6);
        return (g>=6 ? -parity(b.h) : 1.)*Z(v.x,v.y);
    }
    template<class T>
    void excite(Matrix<T>& rhs,int offset,int mirror,const Basis& b) const {
        if(!count) return;
        #pragma omp parallel for schedule(static)
        for(int k=0;k<count;++k) {
            const auto ray=rays[k];
            const V h=ray.d.cross(ray.e);
            for(int j=0;j<2*n;++j) {
                Z base[4]={},partner[4]={};
                for(int g=0;g<12;++g) {
                    const auto &p=cloud[2*n*g+j];
                    const double s=g>=6 ? -1. : 1.;
                    const double v[4]={-s*p.b.dot(h),s*p.a.dot(h),p.b.dot(ray.e),-p.a.dot(ray.e)};
                    const Z field=std::polar(1./12.,ray.d.dot(p.r));
                    const Z u=std::conj(phase(g,b))*field,w=phase(g,b)*field;
                    for(int t=0;t<4;++t) {
                        base[t]+=v[t]*u;
                        partner[t]+=v[t]*w;
                    }
                }
                for(int t=0;t<4;++t) {
                    if(mirror) {
                        int row=4*(j%n)+t;
                        rhs(row,k+offset)+=T(.5*(j>=n ? mirror*flip(t) : 1)*base[t]);
                    } else {
                        rhs(4*j+t,k+offset)=T(base[t]);
                        rhs(4*((j+n)%(2*n))+t,k+offset+count)=T(double(flip(t))*partner[t]);
                    }
                }
            }
        }
    }
    template<class T>
    void collect(const Matrix<T>& rhs,int offset,int mirror,const Basis& b) {
        if(!count) return;
        if(compact.nc) accumulate(compact,rhs,offset,mirror,b);
        else accumulate(currents,rhs,offset,mirror,b);
    }
    template<class Output,class T>
    void accumulate(Matrix<Output>& dest,const Matrix<T>& rhs,int offset,int mirror,const Basis& b) {
        // Extra reverse probes may be contracted inside the sector instead.
        if(dest.nc>count) throw std::logic_error("inconsistent unfolded probe count");
        #pragma omp parallel for schedule(static)
        for(int k=0;k<dest.nc;++k)
            for(int g=0;g<12;++g) {
                const Z w=phase(g,b);
                for(int j=0;j<2*n;++j) for(int t=0;t<4;++t) {
                    Z value;
                    if(mirror) {
                        value=w*double(j>=n ? mirror*flip(t) : 1)*Z(rhs(4*(j%n)+t,k+offset));
                    } else {
                        const int other=(j+n)%(2*n);
                        value=w*Z(rhs(4*j+t,k+offset))+
                              std::conj(w)*double(flip(t))*Z(rhs(4*other+t,k+offset+count));
                    }
                    dest(4*(2*n*g+j)+t,k)+=Output(g>=6 && t>=2 ? -value : value);
                }
            }
    }
    void save(const std::string& path) const {
        if(!count) return;
        if(compact.nc) throw std::logic_error("compact traces require direct angular integration");
        static_assert(sizeof(Position)==13*sizeof(double));
        static_assert(sizeof(Source)==6*sizeof(double));
        std::ofstream out(path+"/traces.bin",std::ios::binary);
        out.exceptions(std::ios::failbit|std::ios::badbit);
        std::uint64_t header[2]={cloud.size(),rays.size()};
        out.write(reinterpret_cast<const char*>(header),sizeof(header));
        out.write(reinterpret_cast<const char*>(rays.data()),rays.size()*sizeof(Source));
        out.write(reinterpret_cast<const char*>(cloud.data()),cloud.size()*sizeof(Position));
        out.write(reinterpret_cast<const char*>(currents.data.data()),currents.data.size()*sizeof(Z));
    }
};
} // namespace prism

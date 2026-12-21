#pragma once
#include "assembly.hpp"
#include <fstream>
#include <iomanip>

// Two deterministic phase combinations of the actual solved spherical
// columns. Never solve a separate compressed system for this diagnostic.
// The reference is evaluated in double using the CPU Fourier assembler
// and freshly integrated near weights. No dense reference matrix is saved.
namespace prism {
struct CodedCurrents {
    int s,h,mirror;
    Matrix<Z> phases,current;
    std::vector<Mode> modes;
    CodedCurrents(const Basis& b,const std::vector<int>& ids,int sign,int n):
        s(b.s),h(b.h),mirror(sign),phases(int(ids.size()),2),current(n,2) {
        uint32_t state=0x9e3779b9u+uint32_t(6*s+3*h+mirror+1);
        for(int id:ids) modes.push_back(b.waves[id]);
        constexpr Z unit[4]={{1,0},{0,1},{-1,0},{0,-1}};
        for(auto& z:phases.data) {
            state^=state<<13;state^=state>>17;state^=state<<5;
            z=unit[state>>30];
        }
    }
    template<class T> void accumulate(const Matrix<T>& solved) {
        #pragma omp parallel for schedule(static)
        for(int i=0;i<current.nr;++i) {
            Z u{},v{};
            for(int j=0;j<phases.nr;++j) {
                u+=phases(j,0)*Z(solved(i,j));v+=phases(j,1)*Z(solved(i,j));
            }
            current(i,0)=u;current(i,1)=v;
        }
    }
    struct Row {
        Z b[2][8]{},u[2][8]{};
    };
    void incident(const Regular& reg,Row& row) const {
        for(int j=0;j<phases.nr;++j) {
            const auto v=modes[j];
            auto p=reg.evaluate(v.l,v.m,v.p),r=reg.evaluate(v.l,-v.m,v.p);
            if(mirror && v.m)
                for(int a=0;a<4;++a) p[a]=(p[a]+double(mirror*v.flip())*r[a])/std::sqrt(2.);
            for(int a=0;a<4;++a) for(int code=0;code<2;++code) {
                row.b[code][a]+=phases(j,code)*double(mirror_sign[a])*p[3-a];
                if(!mirror) row.b[code][4+a]+=phases(j,code)*double(v.flip())*r[3-a];
            }
        }
    }
    void apply_pair(const Pair* primary,const Pair* reflected,int site,int source,int n,double index,bool cap_source,
                    Matrix<Z>& tile,Row& row) const {
        const int rows=mirror?4:8,eta=-parity(h);
        for(int f=0;f<2;++f) {
            const int sx=f?-1:1;
            if(mirror) primary[f].place<false,true>(tile,0,0,sx,eta,mirror,cap_source);
            else {
                primary[f].place<false,false>(tile,0,4*f,sx,eta,0,cap_source);
                reflected[f].place<true,false>(tile,4,4*(1-f),sx,eta,0,cap_source);
            }
        }
        if(site==source)
            for(int i=0;i<rows;++i) tile(i,i)+=i%4<2?1.:.5*(1+index*index);
        for(int k=0;k<rows;++k) {
            const int col=4*(source+(k>=4?n:0))+k%4;
            const Z a=current(col,0),b=current(col,1);
            for(int i=0;i<rows;++i) {
                const auto f=tile(i,k);
                row.u[0][i]+=f*a;row.u[1][i]+=f*b;
            }
        }
    }
};
struct Residual {
    std::vector<CodedCurrents> cases;
    struct Norm {double error=0.,rhs=0.;};
    double verify(const Mesh& mesh,int L,int count,double index,double reach,int margin,
                  const std::string& path) const {
        if(count==0) return 0.;
        if(cases.empty()) throw std::runtime_error("no columns to check");
        const int n=mesh.n,groups=cases.size();
        count=std::min(n,count);
        std::vector<Norm> partial(size_t(count)*groups*2);
        #pragma omp parallel
        {
            Regular reg(L);
            Matrix<Z> tile(8,8);
            std::vector<CodedCurrents::Row> rows(groups);
            std::vector<Image> images;
            #pragma omp for schedule(dynamic)
            for(int test=0;test<count;++test) {
                const int i=int((2LL*test+1)*n/(2*count));
                const auto& target=mesh.points[i];
                reg.prepare(target.r,frame(target.cap));
                images.clear();
                for(int g=0;g<6;++g) {
                    images.emplace_back(target,mesh.patches[0],g,1);
                    for(int sign:{1,-1}) images.emplace_back(target,mesh.patches[1],g,sign);
                }
                for(auto& image:images) image.correct(mesh.patches[image.kind],index,reach,margin);
                for(int z=0;z<groups;++z) {
                    rows[z]={};
                    cases[z].incident(reg,rows[z]);
                }
                for(int j=0;j<n;++j) {
                    const auto& p=mesh.points[j];
                    Pair base[4][2],other[4][2];
                    Samples raw;
                    for(int f=0;f<2;++f) for(int sz:{1,-1}) {
                        const int sx=f?-1:1;
                        raw.evaluate(images,p,mesh.source_id(j,sx,sz),sx,sz,index);
                        auto part=[&](Pair& pair) {return sz==1?pair.top:pair.bottom;};
                        raw.transform<0>(part(base[0][f]),part(other[0][f]));
                        raw.transform<1>(part(base[1][f]),part(other[1][f]));
                        raw.transform<2>(part(base[2][f]),part(other[2][f]));
                        raw.transform<3>(part(base[3][f]),part(other[3][f]));
                    }
                    for(int z=0;z<groups;++z) {
                        const auto& c=cases[z];
                        c.apply_pair(base[c.s],other[c.s],i,j,n,index,p.cap,tile,rows[z]);
                    }
                }
                for(int z=0;z<groups;++z) for(int k=0;k<2;++k) {
                    auto& result=partial[(size_t(test)*groups+z)*2+k];
                    for(int a=0;a<(cases[z].mirror?4:8);++a) {
                        const Z b=rows[z].b[k][a];
                        result.rhs+=std::norm(b);
                        result.error+=std::norm(rows[z].u[k][a]-b);
                    }
                }
            }
        }
        std::ofstream out(path+"/residual.json");
        out.exceptions(std::ios::badbit|std::ios::failbit);
        out<<std::setprecision(16)<<"{\n  \"sites\": "<<count<<", \"total_sites\": "<<n
           <<", \"codes\": 2, \"systems\": [\n";
        double peak=0.;
        for(int z=0;z<groups;++z) {
            const auto& c=cases[z];
            out<<"    {\"sector\":"<<c.s<<", \"parity\":"<<c.h<<", \"mirror\":"<<c.mirror
               <<", \"modes\":"<<c.phases.nr<<", \"relative\":[";
            for(int k=0;k<2;++k) {
                Norm value;
                for(int t=0;t<count;++t) {
                    const auto v=partial[(size_t(t)*groups+z)*2+k];
                    value.rhs+=v.rhs;value.error+=v.error;
                }
                if(!(value.rhs>0 && std::isfinite(value.rhs) && std::isfinite(value.error)))
                    throw std::runtime_error("invalid reference right side or solution");
                const double r=std::sqrt(value.error/value.rhs);
                out<<(k?",":"")<<r;peak=std::max(peak,r);
            }
            out<<"]}"<<(z==groups-1?"\n":",\n");
        }
        out<<"  ], \"max_relative\": "<<peak<<"\n}\n";
        return peak;
    }
};
} // namespace prism

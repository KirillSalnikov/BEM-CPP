#include "../surface/assembly.hpp"
#include "../surface/illumination.hpp"
#include "../surface/packing.hpp"
#include "../surface/solver.hpp"
#include "../surface/staging.hpp"
#include "../surface/source_panels.hpp"
#include <iostream>
#include <limits>

using namespace prism;

// GCC can fuse different operations after inlining a sliced version of
// the same kernel. Check individual entries at working precision and allow
// exact comparisons in the independent non-contracting build.
double wave_rows_gap=0.,source_gap32=0.,source_gap64=0.;
template<class T>
bool same_sample(const ComplexPair<T>& a,const ComplexPair<T>& b,double& peak) {
    double e=std::hypot(double(a.r)-b.r,double(a.i)-b.i)/(1.+std::hypot(double(b.r),double(b.i)));
    peak=std::max(peak,e);
#ifdef PRISM_CHECK_EXACT
    return e==0.;
#else
    return e<=8.*std::numeric_limits<T>::epsilon();
#endif
}

void check_storage() {
    for(size_t bytes:{0UL,73*sizeof(C),400*sizeof(C)}) {
        Staging pool(".",bytes);
        {
            std::vector<C> buffer;
            Saved<C> a(pool,139),b(pool,79);
            for(auto* item:{&a,&b}) {
                for(size_t start=0;start<item->count;start+=23) {
                    item->transfer<true>(start,std::min<size_t>(23,item->count-start),buffer,
                        [&](C* dst,size_t off,size_t n) {
                            for(size_t i=0;i<n;++i) dst[i]=C(start+off+i,item->count);
                        });
                }
                item->transfer<false>(4,item->count-4,buffer,[&](C* src,size_t off,size_t n) {
                    for(size_t i=0;i<n;++i) if(src[i]!=C(4+off+i,item->count))
                        throw std::runtime_error("LU temporary block mismatch");
                });
            }
            if(pool.peak>bytes || pool.peak+pool.disk_peak!=sizeof(C)*(139+79))
                throw std::runtime_error("LU storage sizes");
        }
        if(pool.used||pool.disk) throw std::runtime_error("LU scratch leak");
    }
}
double check_packing(bool project) {
    constexpr int L=17,M=14;
    angular::Coefficients full(L,M,4);
    angular::Coefficients compact(L,M,4,nullptr,true,project),compact2(L,M,4,nullptr,true,project);
    std::vector<float> reduced(full.entries.size());
    Stats stats;
    angular::Moments all;
    double worst=0.,corrected=0.;
    for(int s=0;s<4;++s) for(int h=0;h<2;++h) {
        Basis b(L,s,h);
        const auto n=b.waves.size();
        Matrix<Z> t(n,n);
        std::vector<angular::Moments> columns(n);
        std::vector<angular::Moments> host_columns(n);
        for(int mirror:{-1,0,1}) {
            if(bool(mirror)!=(s==0||s==3)) continue;
            auto ids=b.subset(mirror,M);
            int q=ids.size();
            Matrix<Z> raw(q,q);
            std::vector<ComplexPair<double>> split(q*q);
            std::vector<Mode> modes;
            for(int j=0;j<q;++j) {
                modes.push_back(b.waves[ids[j]]);
                for(int i=0;i<q;++i) {
                    double x=std::cos(j*.73+i*3.+mirror),y=std::sin(j*3.1-i*2.7+h);
                    split[i+q*j]={x,y};
                    raw(i,j)=Z(x,y);
                }
            }
            expand(b,ids,mirror,raw,t);
            angular::pack_host(compact,b,ids,mirror,project,raw,host_columns);
            std::vector<angular::Moments> sub(q);
            for(int j=0;j<q;++j)
                sub[j]=angular::pack_column(reduced.data(),full.layout,modes.data(),mirror,
                                              project,q,split.data(),j,0,1);
            angular::merge(columns,sub,b,ids,mirror);
        }
        stats.include(b,t,project);
        full.add(b,t);
        compact2.add(b,t);
        for(auto c:columns) {
            all.add(c,s==1||s==2?2.:1.);
            worst=std::max(worst,std::abs(c.power+c.trace)/(1+c.power));
            corrected=std::max(corrected,std::abs(c.projected+c.trace)/(1+c.projected));
        }
    }
    auto close=[](double x,double y) {return std::abs(x-y)<1.e-11*(1.+std::abs(y));};
    if(!close(stats.power,all.power)||!close(stats.final_power,all.projected)||
       !close(stats.ext,-all.trace)||!close(stats.recip,all.gap)||
       !close(stats.max_defect,worst)||!close(stats.final_defect,corrected))
        throw std::runtime_error("merged diagnostics differ");
    double delta=0.,norm=0.;
    for(size_t j=0;j<reduced.size();++j) {
        delta+=sq(reduced[j]-full.entries[j]);
        norm+=sq(full.entries[j]);
    }
    if(!(delta<1.e-13*norm)) throw std::runtime_error("in-place packing differs");
    const auto d=full.layout;
    if(compact.entries.size()>=full.entries.size()) throw std::runtime_error("no angular compression");
    std::vector<float> rect(4*d.N*d.N),rect2(rect.size());
    double compact_delta=0.;
    for(int v=0;v<d.V;++v) for(int t=6*v-M;t<=M;++t) {
        int i=d.pair(v,t);
        compact.unpack(i,t,t-6*v,rect.data());
        compact2.unpack(i,t,t-6*v,rect2.data());
        for(size_t j=0;j<rect.size();++j) {
            size_t k=i*rect.size()+j;
            if(rect2[j]!=full.entries[k]) throw std::runtime_error("angular unpacking differs");
            compact_delta+=sq(rect[j]-reduced[k]);
        }
    }
    if(!(compact_delta<1.e-13*norm)) throw std::runtime_error("compact host packing differs");
    return std::sqrt(delta/norm);
}
double check_waves() {
    Mesh mesh(17.,1.6495721976846451,2.1,7.,6);
    constexpr int L=38,M=23;
    WaveInput data(mesh,L,M);
    std::vector<double> leg(data.shape.pairs()*mesh.n);
    WaveView view{data.shape,data.sites.data(),data.radial.data(),data.constants.data(),leg.data()};
    for(int u=0;u<=M;++u)
        for(int i=0;i<mesh.n;++i) view.generate(i,u);
    double worst=0.;
    for(int s=0;s<4;++s) for(int h=0;h<2;++h) {
        Basis basis(L,s,h);
        for(int mirror:{-1,0,1}) {
            if(bool(mirror)!=(s==0||s==3)) continue;
            auto ids=basis.subset(mirror,M);
            int n=(mirror?4:8)*mesh.n,q=ids.size();
            Matrix<Z> rhs(n,q),obs(q,n);
            illuminations(mesh,basis,ids,mirror,rhs,obs);
            std::vector<ComplexPair<double>> x(n*q),y(n*q);
            for(int j=0;j<q;++j) for(int i=0;i<mesh.n;++i)
                view.synthesize(i,j,mirror,basis.waves[ids[j]],x.data(),y.data());
            for(Slab r:slabs(mesh.n,mirror)) {
                std::vector<ComplexPair<double>> xp(r.rows()*q),yp(r.rows()*q);
                for(int j=0;j<q;++j) for(int i=r.first;i<r.first+r.count;++i) {
                    const auto m=basis.waves[ids[j]];
                    if(r.side) view.synthesize<double,1>(i,j,mirror,m,xp.data(),yp.data(),r);
                    else view.synthesize<double,0>(i,j,mirror,m,xp.data(),yp.data(),r);
                    for(int t=0;t<4;++t) {
                        const int a=4*(i-r.first)+t+r.rows()*j,c=4*(i+r.side*mesh.n)+t+n*j;
                        if(!same_sample(xp[a],x[c],wave_rows_gap) ||
                           !same_sample(yp[a],y[c],wave_rows_gap))
                            throw std::runtime_error("submatrix wave rows disagree");
                    }
                }
            }
            if(!mirror) {
                for(int half=0;half<2;++half) {
                    std::vector<ComplexPair<double>> xp(n/2*q),yp(n/2*q);
                    for(int j=0;j<q;++j) for(int i=0;i<mesh.n;++i) {
                        const auto m=basis.waves[ids[j]];
                        if(half) view.synthesize<double,1>(i,j,0,m,xp.data(),yp.data());
                        else view.synthesize<double,0>(i,j,0,m,xp.data(),yp.data());
                    }
                    for(int j=0;j<q;++j) for(int i=0;i<n/2;++i) {
                        const int a=i+j*n/2,c=i+j*n+half*n/2;
                        if(!same_sample(xp[a],x[c],wave_rows_gap) ||
                           !same_sample(yp[a],y[c],wave_rows_gap))
                            throw std::runtime_error("Schur wave rows disagree");
                    }
                }
            }
            WaveView compact=view;
            compact.legendre=nullptr;
            std::vector<ComplexPair<double>> xb(n*q),yb(n*q);
            for(int j=0;j<q;++j) for(int i=0;i<mesh.n;++i) {
                compact.synthesize<double>(i,j,mirror,basis.waves[ids[j]],xb.data(),nullptr);
                compact.synthesize<double>(i,j,mirror,basis.waves[ids[j]],nullptr,yb.data());
            }
            double diff=0,power=0;
            for(int j=0;j<q;++j) for(int i=0;i<n;++i) {
                const auto a=x[i+n*j],b=y[i+n*j];
                const auto c=xb[i+n*j],d=yb[i+n*j];
                diff+=std::norm(Z(a.r-c.r,a.i-c.i))+std::norm(Z(b.r-d.r,b.i-d.i));
                diff+=std::norm(rhs(i,j)-Z(a.r,a.i))+std::norm(obs(j,i)-Z(b.r,-b.i));
                power+=std::norm(rhs(i,j))+std::norm(obs(j,i));
            }
            if(!(diff<1e-25*power)) throw std::runtime_error("regular wave disagreement");
            worst=std::max(worst,std::sqrt(diff/power));
        }
    }
    return worst;
}

// Compare the CUDA tile algorithm evaluated here in portable C++ with the
// paired Fourier assembly on the CPU. This tests all signs, not just power.
double verify(double x,double m,double reach,double aspect) {
    Mesh mesh(x,aspect,1.8,7.,6);
    Near tables(mesh,m);
    tables.prepare(reach,10);
    if(tables.bytes()!=tables.estimate(reach)) throw std::runtime_error("estimated weights");
    PackedGeometry packed(tables);
    FlatView v{packed.points.data(),packed.images.data(),packed.weights.data(),mesh.n,m};
    Near reduced_tables(mesh,m);
    reduced_tables.prepare(reach,10,true);
    PackedGeometry light(reduced_tables);
    SourceGroups panels(tables),thin(reduced_tables);
    if(reduced_tables.bytes()*2!=tables.bytes())
        throw std::runtime_error("incorrect condensed weight size");
    FlatView w{light.points.data(),light.images.data(),nullptr,mesh.n,m,0,mesh.n,light.reduced.data()};
    double max_gap=0;
    for(int s=0;s<4;++s) {
        auto systems=assemble<Z>(tables,s,0,1);
        for(auto& sys:systems) {
            const int n=sys.a.nr/4;
            std::vector<ComplexPair<double>> tile(sys.a.data.size());
            std::vector<ComplexPair<float>> mixed(sys.a.data.size());
            std::vector<ComplexPair<float>> compact(mixed.size());
            for(int j=0;j<n;++j) for(int i=0;i<n;++i) {
                int eta=-parity(sys.parity_z);
                if(sys.mirror) matrix_tile<true>(v,s,eta,sys.mirror,i,j,tile.data());
                else matrix_tile<false>(v,s,eta,0,i,j,tile.data());
                if(sys.mirror) matrix_tile<true,float>(v,s,eta,sys.mirror,i,j,mixed.data());
                else matrix_tile<false,float>(v,s,eta,0,i,j,mixed.data());
                if(sys.mirror) matrix_tile<true,float>(w,s,eta,sys.mirror,i,j,compact.data());
                else matrix_tile<false,float>(w,s,eta,0,i,j,compact.data());
            }
            std::vector<ComplexPair<double>> banded(tile.size());
            for(Slab rows:slabs(mesh.n,sys.mirror)) for(Slab cols:slabs(mesh.n,sys.mirror)) {
                std::vector<ComplexPair<double>> part(rows.rows()*cols.rows());
                auto grouped=[&](const SourceGroups& groups,auto scalar) {
                    using T=decltype(scalar);
                    const auto& g=groups.select(cols);
                    const int full=rows.first+rows.count;
                    std::vector<ComplexPair<T>> trial(part.size());
                    for(int start=rows.first;start<full;start+=5) {
                        const int end=std::min(start+5,full);
                        const size_t a=g.offsets[start],b=g.offsets[end];
                        auto images=g.slice(start,end,sys.mirror);
                        std::vector<T> buf;
                        for(int f=0;f<=(sys.mirror?1:0);++f) {
                            const int side=sys.mirror?f:int(rows.side!=cols.side);
                            auto append=[&](const auto& data) {
                                buf.insert(buf.end(),data.begin()+a,data.begin()+b);
                            };
                            if constexpr(std::is_same_v<T,float>) append(g.reduced[side]);
                            else append(g.weights[side]);
                        }
                        if(g.bytes(start,end,sys.mirror)!=buf.size()*sizeof(T)+images.size()*sizeof(DeviceImage))
                            throw std::runtime_error("incorrect packed group size");
                        FlatView band{g.points.data(),images.data(),nullptr,mesh.n,m,start,end-start,
                                      nullptr,sys.mirror?18*(end-start):0};
                        if constexpr(std::is_same_v<T,float>) band.reduced=buf.data();
                        else band.weights=buf.data();
                        for(int i=start;i<end;++i) for(int j=0;j<cols.count;++j) {
                            const int r=i+rows.side*mesh.n,c=j+cols.offset(mesh.n);
                            auto ptr=static_cast<ComplexPair<T>*>(nullptr);
                            if(sys.mirror) matrix_tile<true,T,false,false,true>(band,s,-parity(sys.parity_z),
                                sys.mirror,r,c,trial.data(),ptr,rows,cols);
                            else matrix_tile<false,T,false,false,true>(band,s,-parity(sys.parity_z),
                                0,r,c,trial.data(),ptr,rows,cols);
                        }
                    }
                    for(int j=0;j<cols.rows();++j) for(int i=0;i<rows.rows();++i) {
                        const int pos=i+4*rows.offset(mesh.n)+sys.a.nr*(j+4*cols.offset(mesh.n));
                        const auto z=trial[i+rows.rows()*j];
                        auto check=[&](const auto& v) {
                            if(!same_sample(z,v,sizeof(T)==4?source_gap32:source_gap64))
                                throw std::runtime_error("incorrect source grouping");
                        };
                        if constexpr(std::is_same_v<T,float>) check(mixed[pos]);
                        else check(tile[pos]);
                    }
                };
                grouped(panels,0.);
                grouped(thin,0.f);
                for(int i=0;i<rows.count;++i) for(int j=0;j<cols.count;++j) {
                    int r=i+rows.offset(mesh.n),c=j+cols.offset(mesh.n);
                    auto ptr=static_cast<ComplexPair<double>*>(nullptr);
                    if(sys.mirror) matrix_tile<true,double,false,false,true>(v,s,-parity(sys.parity_z),
                        sys.mirror,r,c,part.data(),ptr,rows,cols);
                    else matrix_tile<false,double,false,false,true>(v,s,-parity(sys.parity_z),
                        0,r,c,part.data(),ptr,rows,cols);
                }
                for(int j=0;j<cols.rows();++j) for(int i=0;i<rows.rows();++i) {
                    const auto z=tile[i+4*rows.offset(mesh.n)+sys.a.nr*(j+4*cols.offset(mesh.n))];
                    const auto w=part[i+rows.rows()*j];
                    if(!(std::hypot(z.r-w.r,z.i-w.i)<2e-13*(1+std::hypot(z.r,z.i))))
                        throw std::runtime_error("tiled block LU matrix differs");
                }
            }
            if(!sys.mirror) {
                std::vector<ComplexPair<double>> part(tile.size()/4);
                for(int a=0;a<2;++a) for(int c=0;c<2;++c) {
                    for(int i=0;i<mesh.n;++i) for(int j=0;j<mesh.n;++j)
                        matrix_tile<false,double,false,true>(v,s,-parity(sys.parity_z),
                            0,i+a*mesh.n,j+c*mesh.n,part.data());
                    const int d=sys.a.nr/2;
                    for(int j=0;j<d;++j) for(int i=0;i<d;++i) {
                        auto z=tile[i+a*d+2*d*(j+c*d)],w=part[i+d*j];
                        if(!(std::hypot(z.r-w.r,z.i-w.i)<2e-13*(1+std::hypot(z.r,z.i))))
                            throw std::runtime_error("Schur quadrant differs");
                    }
                }
            }
            for(int first=0;first<mesh.n;first+=7) {
                const int last=std::min(first+7,mesh.n);
                PackedGeometry part(tables,first,last);
                FlatView band{part.points.data(),part.images.data(),part.weights.data(),mesh.n,m,first,last-first};
                for(int j=0;j<n;++j) for(int k=first;k<last;++k) for(int i=k;i<n;i+=mesh.n) {
                    int eta=-parity(sys.parity_z);
                    if(sys.mirror) matrix_tile<true>(band,s,eta,sys.mirror,i,j,banded.data());
                    else matrix_tile<false>(band,s,eta,0,i,j,banded.data());
                }
            }
            std::vector<ComplexPair<float>> both(tile.size()),partner(tile.size());
            for(int j=0;j<n;++j) for(int i=0;i<mesh.n;++i) {
                int eta=-parity(sys.parity_z);
                if(sys.mirror) matrix_tile<true,float,true>(v,s,eta,1,i,j,both.data(),partner.data());
                else matrix_tile<false,float,true>(v,s,eta,0,i,j,both.data(),both.data());
            }
            if(sys.mirror<0) both.swap(partner);
            double power=0.,gap=0.,reduced=0.,paired=0.;
            for(size_t j=0;j<tile.size();++j) {
                const Z r=sys.a.data[j];
                if(m==1 && r!=Z(j%(sys.a.nr+1)==0)) throw std::runtime_error("identity at m=1");
                power+=std::norm(r);
                gap+=std::norm(r-Z(tile[j].r,tile[j].i));
                gap+=std::norm(r-Z(banded[j].r,banded[j].i));
                reduced+=std::norm(r-Z(mixed[j].r,mixed[j].i));
                if(compact[j].r!=mixed[j].r || compact[j].i!=mixed[j].i)
                    throw std::runtime_error("mixed weights differ after CPU conversion");
                paired+=std::norm(r-Z(both[j].r,both[j].i));
            }
            if(!(gap<1e-25*power)) throw std::runtime_error("Fourier and CUDA tile matrices differ");
            if(!(reduced<4e-12*power)) throw std::runtime_error("mixed precision assembly differs");
            if(!(paired<4e-12*power)) throw std::runtime_error("paired assembly differs");
            max_gap=std::max(max_gap,std::sqrt(gap/power));
        }
    }
    return max_gap;
}

int main() {
    omp_set_num_threads(2);
    check_storage();
    std::cout<<"reduced packing gaps "<<check_packing(true)<<" "<<check_packing(false)<<"\n";
    std::cout<<"wave relative gap "<<check_waves()<<"\n";
    for(double gap:{verify(1.,1.,0.,1.4),verify(5.,1.3116,5.,1.6495721976846451),
                    verify(8.,1.5,1.25,.4),verify(.1,1.1,2.,2.2)})
        std::cout<<"matrix relative gap "<<gap<<"\n";
    std::cout<<"max component gap, waves "<<wave_rows_gap<<" grouped 32 "<<source_gap32
             <<" grouped 64 "<<source_gap64<<"\n";
}

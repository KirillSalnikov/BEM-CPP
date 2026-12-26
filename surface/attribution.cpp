// Attribute a difference in orientationally averaged M11, M44 and M22
// to the actual complex T entries. The discrete integral is quadratic, so
// its exact change is its derivative at (T_A+T_B)/2 in direction T_A-T_B.
// Work in FP64, without assigning intensities to separate incoming modes.
#include "angular.hpp"
#include "column_tag.hpp"
#include <iostream>
#include <iomanip>
#include <sstream>
#include <omp.h>
extern "C" void dgemm_(const char*,const char*,const int*,const int*,const int*,const double*,
                       const double*,const int*,const double*,const int*,const double*,double*,const int*);
namespace prism::attribution {
using namespace prism::angular;
struct Part {
    int t,m,v,n0,l0,rows,cols;
    size_t off,slab;
    int height() const { return 4*rows; }
    size_t count() const { return size_t(height())*cols; }
};
struct Plan {
    int L,N,E,V,threads;
    size_t matrix=0,slab=0;
    std::vector<Part> parts;
    std::vector<int> lookup;
    std::vector<double> middle,delta;
    std::vector<std::vector<double>> gradient;
    std::vector<double> theta;
    RotationConstants constants;
    RotationTables tab;
    Plan(int order,int j,std::vector<double> angles): L(order),N(order+1),E(2*L+1),V(L/3+1),threads(j),
        lookup(E*V,-1),theta(std::move(angles)),constants(N),
        tab{constants.log_binomial.data(),constants.inverse.data(),N} {
        for(int v=0;v<V;++v) for(int t=6*v-L;t<=L;++t) {
            int m=t-6*v,n0=std::max(1,std::abs(t)),l0=std::max(1,std::abs(m));
            lookup[v*E+t+L]=parts.size();
            parts.push_back({t,m,v,n0,l0,N-n0,N-l0,matrix,slab});
            matrix+=parts.back().count();
            slab+=2*parts.back().height();
        }
        middle.resize(matrix);delta.resize(matrix);
        gradient.resize(2*theta.size());
        for(auto& g:gradient) g.resize(matrix);
    }
    void add(Mode out, Mode in, Z z,bool mirror,int side) {
        const int n=out.l,l=in.l;
        const int sign=mirror?-1:1;
        const int t=out.m*sign,m=in.m*sign;
        if(t<m) return;
        const auto& d=parts.at(lookup[(t-m)/6*E+t+L]);
        // Multiplication by i^(l-n). The vertical reflection introduces
        // (-1)^(p+q)=(-1)^(n+l) for a non-self-conjugate sector.
        const Z phase[]={{1,0},{0,1},{-1,0},{0,-1}};
        z*=phase[(l-n)&3]*std::sqrt((l+.5)*(n+.5))*(mirror && ((l+n)&1)?-1.:1.);
        const auto i=d.off+size_t(l-d.l0)*d.height()+n-d.n0;
        const auto r=d.rows;
        for(int k=0;k<2;++k) {
            const double u=k?z.imag():z.real();
            const auto idx=i+k*r;
            middle[idx]+=.5*u;
            middle[idx+2*r]+=(out.p?-.5:.5)*u;
            delta[idx+out.p*2*r]+=side*u;
        }
    }
    double cavity=-1.;
    void read(std::string dir,int sign) {
        std::string identity;
        for(int s=0;s<4;++s) for(int h=0;h<2;++h) {
            std::string path=dir+"/s"+std::to_string(s)+"p"+std::to_string(h)+".bin";
            std::ifstream f(path,std::ios::binary);
            f.exceptions(std::ios::failbit|std::ios::badbit);
            std::string head,tag,x,index,aspect;
            int order,nr,nt,sec,parity,n;
            std::getline(f,head);
            std::istringstream parser(head);
            if(!(parser>>tag>>x>>index>>aspect>>order>>nr>>nt>>sec>>parity>>n)
               || sec!=s || parity!=h || order<L || order>native_max_degree
               || size_t(n)!=Basis(order,s,h).waves.size())
                throw std::invalid_argument("invalid T header "+path);
            const double mu=column_cavity(tag);
            const auto signature=tag+" "+x+" "+index+" "+aspect+" "+std::to_string(order)
                                 +" "+std::to_string(nr)+" "+std::to_string(nt);
            if((cavity>=0 && cavity!=mu) || (!identity.empty() && identity!=signature))
                throw std::invalid_argument("inconsistent column blocks "+path);
            identity=signature;
            cavity=mu;
            std::getline(f,head);
            if(std::stoi(head)!=nr) throw std::invalid_argument("incomplete T block "+path);
            const auto base=f.tellg();
            f.seekg(0,std::ios::end);
            if(f.tellg()-base!=std::streamoff(n)*n*16) throw std::invalid_argument("T size "+path);
            f.seekg(base);
            const auto& modes=Basis(L,s,h).waves;
            const int k=modes.size();
            // The input is a prefix of each column of the larger order.
            constexpr int chunk=96;
            std::vector<Z> a(size_t(k)*chunk);
            for(int start=0;start<k;start+=chunk) {
                int count=std::min(chunk,k-start);
                if(k==n) f.read((char*)a.data(),size_t(count)*k*sizeof(Z));
                else for(int j=0;j<count;++j) {
                    f.read((char*)(a.data()+size_t(j)*k),sizeof(Z)*k);
                    f.seekg(std::streamoff(n-k)*sizeof(Z),std::ios::cur);
                }
                #pragma omp parallel for schedule(static)
                for(int j=0;j<count;++j) {
                    const auto in=modes[j+start];
                    for(int i=0;i<k;++i) {
                        auto out=modes[i];
                        const Z z=a[size_t(j)*k+i];
                        add(out,in,z,false,sign);
                        if(s==1 || s==2) add(out,in,z,true,sign);
                    }
                }
            }
        }
    }
    static void gemm(bool ta,bool tb,int m,int n,int k,const double* a,int lda,
                     const double* b,int ldb,double* c,int ldc,double beta=0.) {
        const double alpha=1.;
        dgemm_(ta?"T":"N",tb?"T":"N",&m,&n,&k,&alpha,a,&lda,b,&ldb,&beta,c,&ldc);
    }
    // C_{n,chi;l} d^l_{m,tau}(beta). Fold (-1)^l into the incident
    // table for tau=-1, and (-1)^n into the rotation of the response.
    void inputs(int count,const double* incident,double* response) {
        #pragma omp parallel for schedule(dynamic,32)
        for(size_t p=0;p<parts.size();++p) {
            const auto& d=parts[p];
            gemm(false,false,d.height(),2*count,d.cols,middle.data()+d.off,d.height(),
                 incident+(d.m+L)*N+d.l0,E*N,response+count*d.slab,d.height());
        }
    }
    void accumulate(int count,const double* incident,const double* adjoint,int slot) {
        #pragma omp parallel for schedule(dynamic,32)
        for(size_t p=0;p<parts.size();++p) {
            const auto& d=parts[p];
            gemm(false,true,d.height(),d.cols,2*count,adjoint+count*d.slab,d.height(),
                 incident+(d.m+L)*N+d.l0,E*N,gradient[slot].data()+d.off,d.height(),1.);
        }
    }
    // One fixed incident zenith (cos beta >= 0). The Fourier coefficients
    // for v and -v contribute equally. Each outgoing order uses its
    // own Wigner rotation, applied by real BLAS in both directions.
    void rotate(int count,int b,const double* response,std::vector<double>& adjoint,
                Angle beta,const std::vector<double>& observation,double measure) {
        const int nang=theta.size(),dim=E*8*V;
        std::vector<double> r(size_t(E)*E*N),a(dim),z(dim),amp(dim*nang);
        for(int t=-L;t<=L;++t) for(int k=-L;k<=L;++k)
            rotate_degrees(tab,beta,t,k,L,[&](int n,double value) {
                r[(n*E+t+L)*E+k+L]=value;
            });
        for(int n=1;n<=L;++n) {
            const int vcount=(L+n)/6+1,nc=8*vcount,r0=L-n,size=2*n+1;
            for(int v=0;v<vcount;++v) for(int t=-n;t<=n;++t) {
                int p=lookup[v*E+t+L];
                if(p<0) {
                    for(int i=0;i<8;++i) a[(8*v+i)*E+t+L]=0.;
                    continue;
                }
                const auto& d=parts[p];
                const auto f=response+count*d.slab+2*b*d.height()+n-d.n0;
                for(int i=0;i<8;++i) a[(8*v+i)*E+t+L]=f[d.rows*i]*((n&1) && i<4?-1.:1.);
            }
            gemm(false,false,size,nc,size,r.data()+(n*E+r0)*E+r0,E,
                 a.data()+r0,E,z.data()+r0,E);
            for(int u=0;u<nang;++u) for(int j=0;j<nc;++j) {
                const int si=((j>>2)^(j>>1))&1;
                const double* d=observation.data()+((u*2+si)*N+n)*E;
                const double* src=z.data()+j*E;
                double* dst=amp.data()+u*dim+j*E;
                #pragma omp simd
                for(int k=r0;k<E-r0;++k) dst[k]+=src[k]*d[k];
            }
        }
        // M11 and M44 use the two helicity powers, with opposite signs
        // on flipped helicity in M44. For M22 the polarization matrix
        // interchanges both helicities at fixed u=k-tau.
        for(int u=0;u<nang;++u) for(int flip=0;flip<2;++flip) {
            auto* table=adjoint.data()+(2*u+flip)*count*slab;
            for(int n=1;n<=L;++n) {
                const int vcount=(L+n)/6+1,nc=8*vcount,r0=L-n,size=2*n+1;
                for(int j=0;j<nc;++j) {
                    const int si=((j>>2)^(j>>1))&1;
                    const double* d=observation.data()+((u*2+si)*N+n)*E;
                    const double* src=amp.data()+u*dim+(flip?j^4:j)*E;
                    const int shift=flip?(j&4?-2:2):0;
                    double* dst=z.data()+j*E;
                    #pragma omp simd
                    for(int k=r0;k<E-r0;++k) dst[k]=(k+shift<0||k+shift>=E)?0.:src[k+shift]*d[k];
                }
                gemm(true,false,size,nc,size,r.data()+(n*E+r0)*E+r0,E,
                     z.data()+r0,E,a.data()+r0,E);
                for(int v=0;v<vcount;++v) for(int t=std::max(-n,6*v-L);t<=n;++t) {
                    const auto& d=parts[lookup[v*E+t+L]];
                    auto* h=table+count*d.slab+2*b*d.height()+n-d.n0;
                    double f=measure*(v?2.:1.);
                    for(int i=0;i<8;++i) h[d.rows*i]=f*a[(8*v+i)*E+t+L]*((n&1)&&i<4?-1.:1.);
                }
            }
        }
    }
    void compute(double wave,int chunk) {
        const int nang=theta.size();
        std::vector<double> observation(size_t(nang)*2*N*E),incident(size_t(chunk)*2*E*N);
        for(int u=0;u<nang;++u) for(int k=-L;k<=L;++k) for(int si=0;si<2;++si) {
            rotate_degrees(tab,Angle::from(theta[u]*pi/180),k,2*si-1,L,[&](int n,double v) {
                observation[((u*2+si)*N+n)*E+k+L]=v;
            });
        }
        const Rule& q=gauss(2*L+1);
        std::vector<double> response(chunk*slab),adjoint(2*nang*chunk*slab);
        for(int first=0;first<N;first+=chunk) {
            const int count=std::min(chunk,N-first);
            std::vector<Angle> axes(count);
            for(int b=0;b<count;++b) {
                axes[b]=Angle::from(std::acos(q.x[L+first+b]));
                for(int m=-L;m<=L;++m) for(int ti=0;ti<2;++ti) {
                    rotate_degrees(tab,axes[b],m,2*ti-1,L,[&](int l,double v){
                        incident[((2*b+ti)*E+m+L)*N+l]=v*((l&1)&&!ti?-1.:1.);
                    });
                }
            }
            inputs(count,incident.data(),response.data());
            #pragma omp parallel for schedule(dynamic)
            for(int b=0;b<count;++b) {
                double w=q.w[L+first+b]*(first+b==0?.5:1.)*sq(wave/(2*pi));
                rotate(count,b,response.data(),adjoint,axes[b],observation,w);
            }
            for(int t=0;t<2*nang;++t) accumulate(count,incident.data(),adjoint.data()+t*count*slab,t);
            std::cout<<"polar "<<first+count<<"/"<<N<<std::endl;
        }
    }
    void report(std::string path) {
        struct Stats {
            double norm_a=0.,norm_b=0.,diff=0.;
            std::array<double,3*4> effect={};
        };
        std::vector<std::string> labels={"total","in_l","out_l","max_l","in_abs_m","out_abs_m",
                                          "max_abs_m","transfer","sector","polarization","degree_pair"};
        const int extents[]={1,N,N,N,N,N,N,V,8,4,N*N};
        std::vector<std::vector<Stats>> data;
        for(int n:extents) data.emplace_back(n);
        for(const auto& d:parts) {
            const int s0=std::abs(d.m%6),s=std::min(s0,6-s0);
            for(int l=d.l0;l<=L;++l) for(int n=d.n0;n<=L;++n) for(int p=0;p<2;++p) {
                const int h=(n+d.t+p)&1,q=(h+l+d.m)&1;
                const int codes[]={0,l,n,std::max(l,n),std::abs(d.m),std::abs(d.t),
                                std::max(std::abs(d.t),std::abs(d.m)),d.v,2*s+h,p*2+q,n*N+l};
                size_t start=d.off+size_t(l-d.l0)*d.height()+n-d.n0;
                Stats sample;
                const double mult=(d.v?2.:1.)/((n+.5)*(l+.5));
                for(int k=0;k<2;++k) {
                    const auto i=start+k*d.rows;
                    const double a=delta[i+2*d.rows*p];
                    const double mid=.5*(middle[i]+(p?-1:1)*middle[i+2*d.rows]);
                    sample.diff+=mult*a*a;
                    sample.norm_a+=mult*sq(mid+.5*a);
                    sample.norm_b+=mult*sq(mid-.5*a);
                    for(size_t u=0;u<theta.size();++u) {
                        auto sum=[&](int ch,int flip) {
                            return a*(ch&&p?-1.:1.)*gradient[2*u+flip][i+2*ch*d.rows];
                        };
                        const double plus=sum(0,0),minus=sum(1,0);
                        sample.effect[3*u]+=plus+minus;
                        sample.effect[3*u+1]+=sum(0,1)+sum(1,1);
                        sample.effect[3*u+2]+=plus-minus;
                    }
                }
                for(size_t t=0;t<data.size();++t) {
                    auto& sum=data[t][codes[t]];
                    sum.diff+=sample.diff;
                    sum.norm_a+=sample.norm_a;
                    sum.norm_b+=sample.norm_b;
                    for(size_t u=0;u<3*theta.size();++u) sum.effect[u]+=sample.effect[u];
                }
            }
        }
        std::ofstream out(path);
        out.exceptions(std::ios::failbit|std::ios::badbit);
        out<<std::setprecision(17)<<"group,bin,norm_a,norm_b,squared_diff";
        for(size_t u=0;u<theta.size();++u) out<<",M11_"<<u<<",M22_"<<u<<",M44_"<<u;
        out<<"\n";
        for(size_t t=0;t<data.size();++t) for(size_t j=0;j<data[t].size();++j) {
            const auto& g=data[t][j];
            if(g.norm_a+g.norm_b==0.) continue;
            out<<labels[t]<<","<<j<<","<<g.norm_a<<","<<g.norm_b<<","<<g.diff;
            for(size_t u=0;u<3*theta.size();++u) out<<","<<g.effect[u];
            out<<"\n";
        }
    }
};
} // namespace prism::attribution
int main(int argc,char** argv) {
    try {
        if(argc<9 || argc>12) throw std::invalid_argument(
            "usage: attribution A B output.csv L wavelength threads batch theta1 [theta2 ... theta4]");
        int L=std::stoi(argv[4]),threads=std::stoi(argv[6]),chunk=std::stoi(argv[7]);
        const double wave=std::stod(argv[5]);
        if(!(wave>0. && std::isfinite(wave) && L>=3 && L<=184 && threads>=1 && threads<=128
                && chunk>=1 && chunk<=64)) throw std::invalid_argument("invalid attribution settings");
        std::vector<double> theta;
        for(int i=8;i<argc;++i) {
            auto x=std::stod(argv[i]);
            if(!(x>=0. && x<=180.)) throw std::invalid_argument("invalid angle");
            theta.push_back(x);
        }
        omp_set_num_threads(threads);
        double start=omp_get_wtime();
        prism::attribution::Plan plan(L,threads,theta);
        plan.read(argv[1],1);plan.read(argv[2],-1);
        std::cout<<"input and work arrays GiB "<<(plan.matrix*(2+2*theta.size())+
                (1+2*theta.size())*plan.slab*chunk)*8./(1<<30)<<std::endl;
        plan.compute(wave,chunk);
        plan.report(argv[3]);
        std::cout<<"wall "<<omp_get_wtime()-start<<std::endl;
        return 0;
    } catch(const std::exception& e) {std::cerr<<e.what()<<std::endl;return 1;}
}

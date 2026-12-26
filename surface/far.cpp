// Evaluate a batch of outgoing two-polarization fields on their respective
// meridians. The coefficient order agrees with facets/solve.cpp.
#include "waves.hpp"
#include <fstream>
#include <iostream>
#include <omp.h>

namespace prism {
using Column=std::array<Z,2>;
using Jones=std::array<Z,4>;

void evaluate(const std::string& path,int L,int threads,int count,int beams) {
    std::ifstream in(path+"/outgoing.bin",std::ios::binary);
    in.exceptions(std::ios::failbit|std::ios::badbit);
    const int size=2*L*(L+2);
    std::vector<std::array<V,3>> rays(beams);
    std::vector<Column> columns(size_t(beams)*size);
    for(int i=0;i<beams;++i) {
        in.read(reinterpret_cast<char*>(&rays[i]),sizeof(rays[i]));
        in.read(reinterpret_cast<char*>(columns.data()+size_t(i)*size),sizeof(Column)*size);
    }
    std::vector<double> angles(count);
    in.read(reinterpret_cast<char*>(angles.data()),sizeof(double)*count);
    // Multiplying by the degree factor here saves one complex product
    // per outgoing mode and detection angle.
    for(int i=0;i<beams;++i) {
        Z phase=1.;
        for(int l=1,k=i*size;l<=L;++l) {
            phase*=-I;
            const Z scale=phase*std::sqrt((2.*l+1)/(l*(l+1)));
            for(int j=0;j<2*(2*l+1);++j,++k)
                for(auto& c:columns[k])c*=scale;
        }
    }
    std::vector<Jones> result(count*beams);
    #pragma omp parallel num_threads(threads)
    {
        Regular h(L);
        #pragma omp for schedule(static)
        for(int it=0;it<count*beams;++it) {
            const int i=it/count;
            const auto& [d,a,b]=rays[i];
            const auto* coeff=columns.data()+size_t(i)*size;
            double u=std::cos(angles[it%count]),v=std::sin(angles[it%count]);
            V r=d*u+a*v,p=a*u-d*v;
            if(std::hypot(r.x,r.y)<1.e-13){r.x=1.e-13;r.y=0.;}
            h.prepare(r,Frame{});
            Z x[2]{},y[2]{};
            for(int l=1,k=0;l<=L;++l) for(int m=-l;m<=l;++m,k+=2) {
                const int z=std::abs(m);
                const double leg=h.leg(l,z);
                const double P=m*leg/h.st;
                const double T=(l*h.ct*leg-std::sqrt(double(l*l-z*z))*h.leg(l-1,z))/h.st;
                const Z factor=m>=0?h.phases[z]:double(parity(z))*std::conj(h.phases[z]);
                for(int j=0;j<2;++j) {
                    const Z n=coeff[k][j],w=coeff[k+1][j];
                    x[j]+=factor*(T*n+P*w);
                    y[j]+=factor*(P*n+T*w);
                }
            }
            for(int j=0;j<2;++j) {
                result[it][j]=p.dot(h.et)*x[j]+I*p.dot(h.ep)*y[j];
                result[it][2+j]=b.dot(h.et)*x[j]+I*b.dot(h.ep)*y[j];
            }
        }
    }
    std::ofstream out(path+"/detected.bin",std::ios::binary);
    out.exceptions(std::ios::failbit|std::ios::badbit);
    out.write(reinterpret_cast<char*>(result.data()),sizeof(Jones)*result.size());
    out.close();
}
} // namespace prism

int main(int argc,char** argv) {
    try {
        if(argc!=5 && argc!=6)throw std::invalid_argument("usage: far directory L threads count [beams]");
        const int L=std::stoi(argv[2]),threads=std::stoi(argv[3]),count=std::stoi(argv[4]);
        const int beams=argc==6?std::stoi(argv[5]):1;
        if(L<1||L>prism::native_max_degree||threads<1||threads>1024||count<1||count>100000||beams<1||beams>16)
            throw std::invalid_argument("invalid angular data size");
        prism::evaluate(argv[1],L,threads,count,beams);
    } catch (const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}

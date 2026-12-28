#pragma once
#include "../surface/solver.hpp"
#include <sstream>
#include <functional>

namespace prism::directions {
struct Incidence {
    V d,a,b;
    double weight;
};
struct Grid {
    std::vector<Incidence> rays;
    std::vector<double> angles;
    std::vector<double> rolls;
    bool members=false, explicit_beams=false, nested_rolls=false;
    int replicas=1;
    size_t bins() const { return size_t(replicas)*angles.size(); }
    size_t bin(int ray,int angle) const {
        return size_t(ray/(int(rays.size())/replicas))*angles.size()+angle;
    }
    explicit Grid(const std::string& path) {
        std::ifstream input(path);
        input.exceptions(std::ios::failbit|std::ios::badbit);
        std::string line;
        std::getline(input,line);
        std::istringstream sizes(line);
        int n,nt,ng;
        if(!(sizes>>n>>nt>>ng)||n<1||nt<1||ng<1||n>250000||nt>100000||ng>100000)
            throw std::invalid_argument("invalid direction grid");
        sizes>>std::ws;
        if(!sizes.eof()) {
            // Optional fourth field identifies an explicit list of incident
            // frames. Only such lists may request all complex amplitudes.
            if(sizes.peek()=='n') {
                // One roll average per incident direction. The CUDA path
                // also stores half and quarter grids from the same fields.
                std::string kind;
                if(!(sizes>>kind) || kind!="nested" || ng%4)
                    throw std::invalid_argument("nested grid needs a multiple of four rolls");
                replicas=n;
                nested_rolls=true;
            } else if(sizes.peek()=='r') {
                std::string kind;
                if(!(sizes>>kind>>replicas) || kind!="rqmc" || replicas<4 || replicas>n || n%replicas)
                    throw std::invalid_argument("invalid randomized quadrature batches");
            } else {
                if(!(sizes>>members) || ng!=1)
                    throw std::invalid_argument("explicit beams require one roll per incident ray");
                explicit_beams=true;
            }
            sizes>>std::ws;
            if(!sizes.eof())throw std::invalid_argument("unexpected direction grid fields");
        }
        rays.resize(n);angles.resize(nt);rolls.resize(ng);
        double total=0.;
        for(auto& ray:rays) {
            double beta,phi,psi;
            input>>beta>>phi>>psi>>ray.weight;
            ray.d={std::cos(phi)*std::sin(beta),std::sin(phi)*std::sin(beta),std::cos(beta)};
            V v{-std::sin(phi),std::cos(phi),0.};
            ray.a=v.cross(ray.d)*std::cos(psi)+v*std::sin(psi);
            ray.b=ray.d.cross(ray.a);
            total+=ray.weight;
            if(!(ray.weight>=0.))throw std::invalid_argument("negative incident weight");
            if(replicas>1 && std::abs(n*ray.weight-1.)>2.e-12)
                throw std::invalid_argument("randomized quadrature requires equal weights");
        }
        if(std::abs(total-1.)>2.e-10) throw std::invalid_argument("misnormalized incident weights");
        for(double& x:angles)input>>x;
        for(double& x:rolls)input>>x;
    }
    bool single() const { return rays.size()==1 && rolls.size()==1; }
    size_t amplitudes() const { return single()||members ? rays.size()*angles.size() : 0; }
};

using Jones=std::array<Z,4>;
using Mueller=std::array<double,16>;
struct Position { V r,a,b;double area; };
#ifdef PRISM_CUDA
using LoadCurrent=std::function<void(int,void*)>;
void panel_radiation(const Grid&,const std::vector<Position>&,const void* input,
                     double wave,const std::string& directory,LoadCurrent load={},bool fast=false);
void device_radiation(const Grid&,const std::vector<Position>&,const void* input,bool input32,
                      bool mixed,double wave,const std::string& directory);
size_t device_radiation_ray(const Grid&,const std::vector<Position>&,const void* input,
                            double wave,int ray,std::vector<Mueller>& total,bool input32=true);
#endif
inline void accumulate(Mueller& out,const Jones& j,double weight) {
    // M_ij = Tr(sigma_i J sigma_j J^H) / 2. Positive V uses sigma_y.
    const auto [a,b,c,d]=j;
    auto h=[](Z x,Z y) { return x*std::conj(y); };
    auto channel=[&](int k,double u,double v,Z w) {
        out[k]+=.5*weight*(u+v);
        out[k+4]+=.5*weight*(u-v);
        out[k+8]+=weight*w.real();
        out[k+12]-=weight*w.imag();
    };
    channel(0,std::norm(a)+std::norm(b),std::norm(c)+std::norm(d),h(a,c)+h(b,d));
    channel(1,std::norm(a)-std::norm(b),std::norm(c)-std::norm(d),h(a,c)-h(b,d));
    channel(2,2.*h(a,b).real(),2.*h(c,d).real(),h(a,d)+h(b,c));
    channel(3,2.*h(a,b).imag(),2.*h(c,d).imag(),I*(h(b,c)-h(a,d)));
}
template<class T>
void dump(const std::string& filename,const T* data,size_t count) {
    std::ofstream out(filename,std::ios::binary);
    out.exceptions(std::ios::failbit|std::ios::badbit);
    out.write(reinterpret_cast<const char*>(data),sizeof(T)*count);
    out.close();
}

// Integrate the actual currents, with both polarizations sharing one phase.
// The field of a rotated polarization is a linear combination of the two
// solved right-hand sides. The roll never triggers a new boundary solve.
template<class Point,class T>
void radiation(const Grid& grid,const std::vector<Point>& points,const Matrix<T>& current,
               double wave,const std::string& directory) {
    const int nt=int(grid.angles.size()),np=int(points.size()),nr=int(grid.rays.size());
    const int ng=int(grid.rolls.size());
    if(current.nr!=4*np||current.nc!=2*nr) throw std::invalid_argument("invalid trace dimensions");
    std::vector<Mueller> table(grid.bins());
    std::vector<Jones> amplitude(grid.amplitudes());
    const double scale=wave/(8*pi*pi);
    const int threads=omp_get_max_threads();
    std::vector<std::vector<Mueller>> partial(threads,std::vector<Mueller>(grid.bins()));
    #pragma omp parallel
    {
        auto& dst=partial[omp_get_thread_num()];
        // Each (incidence, roll, angle) uses an independent amplitude.
        #pragma omp for collapse(2) schedule(static)
        for(int u=0;u<nr;++u) for(int h=0;h<nt;++h) {
            const auto& ray=grid.rays[u];
            const double st=std::sin(grid.angles[h]),ct=std::cos(grid.angles[h]);
            for(int k=0;k<ng;++k) {
                const double c=std::cos(grid.rolls[k]),s=std::sin(grid.rolls[k]);
                const V a=ray.a*c+ray.b*s,b=ray.b*c-ray.a*s;
                const V det=ray.d*ct+a*st,polar=a*ct-ray.d*st;
                Jones result{};
                for(int l=0;l<np;++l) {
                    const auto& pt=points[l];
                    const double phase=det.dot(pt.r);
                    const Z phase_area=pt.area*Z(std::sin(phase),std::cos(phase));
                    const double pa=polar.dot(pt.a),pb=polar.dot(pt.b);
                    const double qa=b.dot(pt.a),qb=b.dot(pt.b);
                    for(int j=0;j<2;++j) {
                        auto v=&current.data[size_t(2*u+j)*current.nr+4*l];
                        const Z x=v[0],y=v[1],z=v[2],w=v[3];
                        result[j]+=phase_area*(pa*x+pb*y+qa*z+qb*w);
                        result[2+j]+=phase_area*(qa*x+qb*y-pa*z-pb*w);
                    }
                }
                Jones rotated;
                for(int i=0;i<4;i+=2) {
                    rotated[i]=scale*(c*result[i]+s*result[i+1]);
                    rotated[i+1]=scale*(c*result[i+1]-s*result[i]);
                }
                accumulate(dst[grid.bin(u,h)],rotated,ray.weight*grid.replicas/ng);
                if(!amplitude.empty()) amplitude[size_t(u)*nt+h]=rotated;
            }
        }
    }
    for(const auto& part:partial)for(size_t h=0;h<table.size();++h)
        for(int j=0;j<16;++j)table[h][j]+=part[h][j];
    dump(directory+"/mean.bin",table.data(),table.size());
    if(!amplitude.empty()) dump(directory+"/jones.bin",amplitude.data(),amplitude.size());
}
} // namespace prism::directions

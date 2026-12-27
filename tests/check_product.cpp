#include "../surface/solver.hpp"
#include "../surface/cuda.hpp"
#include "../surface/product.hpp"
#include <future>
#include <iostream>

using namespace prism;

template<class T>
void test(Handles& ctx,double ka,double aspect,double index,double step,double reach,
          int margin,bool resident,bool mixed=false) {
    Mesh mesh(ka,aspect,step,6.,6);
    constexpr bool reduced=std::is_same_v<T,float>;
    Near cpu(mesh,index),gpu(mesh,index);
    const auto count=cpu.estimate(reach)/sizeof(double);
    DeviceBuffer<T> out;
    if(resident) out.reserve(count);
    double start=seconds();
    const auto stats=device_product(gpu,reach,margin,reduced,ctx.blas,out.ptr,0,-1,mixed);
    const double device=seconds()-start;
    start=seconds();
    cpu.prepare(reach,margin,false);
    const double baseline=seconds()-start;
    auto packed=PackedGeometry(gpu,0,-1,resident);
    if(packed.entries!=count || (resident && gpu.bytes()) ||
        (!resident && gpu.bytes()!=count*sizeof(T)))
        throw std::runtime_error("quadrature size or residency error");
    std::vector<T> host;
    if(resident) {host.resize(count);out.get(host.data(),count);}
    else if constexpr(reduced) host=std::move(packed.reduced);
    else host=std::move(packed.weights);
    size_t off=0,images=0;
    double error=0,power=0,worst=0,peak=0,planar2=0,cross2=0;
    for(int i=0;i<mesh.n;++i)
        for(int j=0;j<18;++j) {
            const auto& expected=cpu.rows[i][j].weights;
            const auto& image=packed.images[i*18+j];
            if(image.off!=off || image.stride!=expected.stride)
                throw std::runtime_error("quadrature layout mismatch");
            if(!image.stride) continue;
            ++images;
            double local=0,norm=0;
            for(double z:expected.values) {
                const double val=host.at(off++),delta=val-z;
                local+=delta*delta;norm+=z*z;
                peak=std::max(peak,std::abs(delta)/(1.+std::abs(z)));
            }
            error+=local;power+=norm;
            if(image.stride==3) planar2+=local;else cross2+=local;
            worst=std::max(worst,std::sqrt(local/std::max(1.e-200,norm)));
        }
    const double rel=std::sqrt(error/std::max(1.e-200,power));
    std::cout<<std::setprecision(14)<<"{\"ka\":"<<ka<<",\"aspect\":"<<aspect<<",\"index\":"<<index
             <<",\"step\":"<<step<<",\"reach\":"<<reach<<",\"margin\":"<<margin
             <<",\"points\":"<<24*mesh.n<<",\"bits\":"<<8*sizeof(T)<<",\"resident\":"<<int(resident)
             <<",\"entries\":"<<off<<",\"images\":"<<images<<",\"batches\":"<<stats.batches
             <<",\"samples\":"<<stats.samples<<",\"relative\":"<<rel<<",\"max_panel_relative\":"<<worst
             <<",\"max_component\":"<<peak<<",\"planar_error\":"<<std::sqrt(planar2)
             <<",\"other_error\":"<<std::sqrt(cross2)<<",\"peak_bytes\":"<<stats.peak
             <<",\"upload_bytes\":"<<stats.upload<<",\"download_bytes\":"<<stats.download
             <<",\"gpu_s\":"<<device<<",\"plan_s\":"<<stats.plan<<",\"integrate_s\":"<<stats.integrate
             <<",\"finish_s\":"<<stats.finish<<",\"cpu_s\":"<<baseline<<"}"<<std::endl;
    if(off!=count || images!=stats.images || !(rel<(reduced?8.e-8:1.e-9)) ||
       !(peak<(reduced?1.e-7:5.e-9)) || !(worst<(reduced?1.e-7:2.e-8)))
        throw std::runtime_error("CUDA product quadrature differs from CPU");
}

// A handful of targets from a real hollow column exercise the new 256-lane
// kernel and the strided vertical rule, without solving a large system.
void large_strip(Handles& ctx,double ka,bool mixed=false) {
    Mesh mesh(ka,1.6495721976846454,1.9,8.,6,1.,.8);
    Near gpu(mesh,1.3116);
    const auto& side=mesh.patches[0];
    if(side.max_u<=128 || (ka>=400 && side.v.n<=512))
        throw std::runtime_error("test does not exercise the large quadrature");
    const double start=seconds();
    double worst=0.,peak=0.;
    size_t entries=0,images=0;
    for(int index:{0,side.count-1,side.count,mesh.n-1}) {
        auto reference=gpu.rows.at(index);
        auto info=device_product(gpu,12.,12,true,ctx.blas,nullptr,index,index+1,mixed);
        if(!info.images) throw std::runtime_error("empty quadrature row");
        for(size_t j=0;j<reference.size();++j) {
            auto& target=reference[j];
            target.correct(mesh.patches[target.kind],gpu.m,12.,12);
            const auto& expected=target.weights.values;
            const auto& test=gpu.rows[index][j].weights.reduced;
            if(test.size()!=expected.size()) throw std::runtime_error("incomplete product strip");
            if(expected.empty()) continue;
            ++images;
            entries+=expected.size();
            double norm=0.,delta=0.;
            for(size_t t=0;t<expected.size();++t) {
                const double a=expected[t],e=test[t]-a;
                if(!std::isfinite(a+e)) throw std::runtime_error("nonfinite product weight");
                norm+=a*a;delta+=e*e;
                peak=std::max(peak,std::abs(e)/(1.+std::abs(a)));
            }
            worst=std::max(worst,std::sqrt(delta/std::max(1.e-200,norm)));
        }
    }
    std::cout<<std::setprecision(14)<<"{\"ka\":"<<ka<<",\"mixed\":"<<mixed<<",\"max_u\":"<<side.max_u
             <<",\"nv\":"<<side.v.n<<",\"images\":"<<images<<",\"entries\":"<<entries
             <<",\"max_panel_relative\":"<<worst<<",\"max_component\":"<<peak
             <<",\"elapsed_s\":"<<seconds()-start<<"}"<<std::endl;
    if(!entries || !(peak<1.e-7 && worst<2.e-7))
        throw std::runtime_error("wide product quadrature differs from CPU");
}

// A Gauss rule can be initialized by the mesh builder (C++) or by the
// quadrature planner (host code of a CUDA translation unit). In particular
// the master and a new worker have different thread-local cache histories.
void check_product_reproducibility(Handles& ctx) {
    Mesh mesh(20.,1.6495721976846454,1.9,8.,6,1.,.8);
    Near warm(mesh,1.3116),cold(mesh,1.3116);
    for(int n=1;n<=128;++n) (void)gauss(n);
    const int threads=omp_get_max_threads();
    omp_set_num_threads(1);
    device_product(warm,12.,12,false,ctx.blas,nullptr,0,8);
    omp_set_num_threads(threads);
    std::async(std::launch::async,[&] {
        omp_set_num_threads(1);
        Handles local;
        device_product(cold,12.,12,false,local.blas,nullptr,0,8);
    }).get();
    size_t entries=0;
    for(int i=0;i<8;++i) for(size_t j=0;j<warm.rows[i].size();++j) {
        const auto& a=warm.rows[i][j].weights.values;
        if(a!=cold.rows[i][j].weights.values)
            throw std::runtime_error("CUDA product weights depend on the Gauss rule cache");
        entries+=a.size();
    }
    if(!entries) throw std::runtime_error("empty quadrature reproducibility test");
}

int main(int argc,char** argv) {
    Handles ctx;
    omp_set_num_threads(8);
    if(argc==1) {
        check_product_reproducibility(ctx);
        test<double>(ctx,1.,1.4,1.,1.8,0.,10,false);
        test<double>(ctx,5.,1.6495721976846451,1.3116,1.8,5.,10,true);
        test<double>(ctx,8.,.4,1.5,1.7,1.25,10,false);
        test<float>(ctx,25.,2.2,1.1,2.,9.,10,true);
        test<float>(ctx,25.,2.2,1.1,2.,9.,10,false);
        test<float>(ctx,25.,2.2,1.1,2.,9.,10,true,true);
        large_strip(ctx,400.);
        large_strip(ctx,400.,true);
        return 0;
    }
    for(int i=1;i<argc;++i) {
        const double ka=std::stod(argv[i]);
        if(ka>=257 && ka<=521) {large_strip(ctx,ka);continue;}
        if(!(ka>=8 && ka<=160))
            throw std::invalid_argument("control size must be in [8,160] or [257,521]");
        test<double>(ctx,ka,1.6495721976846451,1.3116,2.3,9.,10,true);
        test<float>(ctx,ka,1.6495721976846451,1.3116,2.3,9.,10,true);
    }
}

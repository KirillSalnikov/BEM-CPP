#include "angular.hpp"
#include <iostream>
#include <memory>
#include <chrono>

#ifdef PRISM_CUDA
#include "cuda.hpp"
#else
#include <omp.h>
extern "C" void sgemm_(const char*,const char*,int*,int*,int*,const float*,const float*,int*,
                        const float*,int*,const float*,float*,int*);
#if defined(__GNUC__) && !defined(_WIN32)
extern "C" void openblas_set_num_threads(int) __attribute__((weak));
#endif
#endif

namespace prism::angular {

#ifdef PRISM_CUDA
template<typename F>
__global__ void each(int count,F f) {
    const int j=threadIdx.x+blockDim.x*blockIdx.x;
    if(j<count) f(j);
}
template<typename F>
void parallel(int count,F f) {
    each<<<(count+127)/128,128>>>(count,f);
    checked(cudaGetLastError(),"angular kernel");
}
#define ANGLE_LAMBDA [=] __device__
template<class T>
struct Array:DeviceBuffer<T> {
    explicit Array(size_t n) {this->reserve(n);}
    explicit Array(const std::vector<T>& vec) {this->put(vec.data(),vec.size());}
    Array(const T* first,size_t n) {this->put(first,n);}
    void zero(size_t n) {checked(cudaMemset(this->ptr,0,n*sizeof(T)),"zero angular array");}
};
struct Algebra {
    cublasHandle_t ctx=nullptr;
    Algebra() {
        checked(cublasCreate(&ctx),"angular cuBLAS");
    }
    ~Algebra() {if(ctx)cublasDestroy(ctx);}
    void batch(int m,int n,int k,int count,const float* a,const float* b,float* c) {
        const float one=1,zero=0;
        checked(cublasSgemmStridedBatched(ctx,CUBLAS_OP_N,CUBLAS_OP_N,m,n,k,&one,a,m,
                    size_t(m)*k,b,k,size_t(k)*n,&zero,c,m,size_t(m)*n,count),"angular matrix product");
    }
};
#else
#define ANGLE_LAMBDA [=]
template<typename F>
void parallel(int count,F f) {
    #pragma omp parallel for schedule(static)
    for(int i=0;i<count;++i) f(i);
}
template<class T>
struct Array {
    std::vector<T> buffer;
    T* ptr;
    explicit Array(size_t n):buffer(n),ptr(buffer.data()) {}
    explicit Array(std::vector<T>& vec):ptr(vec.data()) {}
    Array(T* first,size_t):ptr(first) {}
    void zero(size_t n) {std::fill_n(ptr,n,T{});}
    void get(T* host,size_t n) {std::copy_n(ptr,n,host);}
};
struct Algebra {
    int threads;
    Algebra():threads(omp_get_max_threads()) {
#if defined(__GNUC__) && !defined(_WIN32)
        if(openblas_set_num_threads) openblas_set_num_threads(1);
#endif
    }
    ~Algebra() {
#if defined(__GNUC__) && !defined(_WIN32)
        if(openblas_set_num_threads) openblas_set_num_threads(threads);
#endif
    }
    void batch(int m,int n,int k,int count,const float* a,const float* b,float* c) {
        const float one=1,zero=0;
        #pragma omp parallel for schedule(static) firstprivate(m,n,k)
        for(int i=0;i<count;++i)
            sgemm_("N","N",&m,&n,&k,&one,a+size_t(i)*m*k,&m,b+size_t(i)*k*n,&k,
                   &zero,c+size_t(i)*m*n,&m);
    }
};
#endif

// C(n,chi,l;t,v) d(l,m,tau;beta). At fixed (v,t), the two input
// helicities and all polar angles of this batch share the same matrix.
void illuminate(Algebra& alg,Layout d,int count,const int* azimuth,const float* coefficients,
                const float* rotation,float* incident,float* response) {
    parallel(2*count*d.P*d.N,ANGLE_LAMBDA(int off) {
        const int l=off%d.N,col=(off/d.N)%(2*count),pair=(off/d.N)/(2*count);
        const int m=azimuth[pair],tau=2*(col%2)-1;
        const int idx=((col/2*d.N+l)*d.E+(m+d.M))*d.K+tau+d.L;
        incident[off]=rotation[idx]*float(tau<0 && (l&1) ? -1:1);
    });
    alg.batch(4*d.N,2*count,d.N,d.P,coefficients,incident,response);
}

// The two changes of memory order are transposes of tiles in n and t or
// n and k. The GPU version coalesces both sides of the copies.
#ifdef PRISM_CUDA
__global__ void source_transpose(Layout d,int count,const float* src,float* out) {
    __shared__ float tile[32][33];
    const int a=blockIdx.z,c=a%8,v=(a/8)%d.V,b=a/(8*d.V);
    const int ti=c/4, si=(c/2)%2,channel=(ti!=si?2:0)+c%2;
    const int n0=blockIdx.x*32,t0=blockIdx.y*32,x=threadIdx.x;
    for(int y=threadIdx.y;y<32;y+=8) {
        const int n=n0+x,t=t0+y-d.M;
        float z=0.;
        if(n<d.N && t>=6*(v+d.v0)-d.M && t<=d.M) {
            const int p=d.pair(v+d.v0,t);
            const int idx=((p*2*count+2*b+ti)*4+channel)*d.N+n;
            z=src[idx]*float(!ti && (n&1) ? -1:1);
        }
        tile[y][x]=z;
    }
    __syncthreads();
    for(int y=threadIdx.y;y<32;y+=8) {
        const int n=n0+y,t=t0+x;
        if(n<d.N && t<d.E) out[((b*d.N+n)*8*d.V+8*v+c)*d.E+t]=tile[x][y];
    }
}
__global__ void target_transpose(Layout d,int count,const float* src,float* out) {
    __shared__ float tile[32][33];
    const int a=blockIdx.z,c=a%8,v=(a/8)%d.V,b=a/(8*d.V);
    const int ti=c/4,si=(c/2)%2;
    const int n0=blockIdx.y*32,k0=blockIdx.x*32,x=threadIdx.x;
    for(int y=threadIdx.y;y<32;y+=8) {
        const int n=n0+y,k=k0+x;
        tile[y][x]=(n<d.N && k<d.K) ? src[((b*d.N+n)*8*d.V+8*v+c)*d.K+k] : 0.;
    }
    __syncthreads();
    for(int y=threadIdx.y;y<32;y+=8) {
        const int n=n0+x,k=k0+y;
        if(n<d.N && k<d.K) out[(((2*k+si)*count*d.V+b*d.V+v)*4+ti*2+c%2)*d.N+n]=tile[x][y];
    }
}
#endif

void rotate_response(Algebra& alg,Layout d,int count,const float* rotation,const float* observation,
                     float* src,float* tmp) {
#ifdef PRISM_CUDA
    source_transpose<<<dim3((d.N+31)/32,(d.E+31)/32,8*d.V*count),dim3(32,8)>>>(d,count,src,tmp);
    checked(cudaGetLastError(),"azimuth transpose");
#else
    // Keep eight adjacent degrees together. Layout pads N to eight.
    parallel(count*(d.N/8)*d.V,ANGLE_LAMBDA(int z) {
        const int v=z%d.V, n=(z/d.V*8)%d.N,b=(z/d.V)/(d.N/8);
        const int first=6*(v+d.v0),last=2*d.M+1;
        const int base=d.pair(v+d.v0,first-d.M);
        for(int c=0;c<8;++c) {
            const int ti=c/4,si=c/2%2,channel=(ti!=si?2:0)+c%2;
            float* dst=tmp+(((b*d.N+n)*d.V+v)*8+c)*d.E;
            const int stride=d.V*8*d.E;
            for(int lane=0;lane<8;++lane) {
                std::fill_n(dst+lane*stride,first,0.f);
                std::fill_n(dst+lane*stride+last,d.E-last,0.f);
            }
            for(int t=first;t<last;++t) {
                const int idx=(((base+t-first)*2*count+2*b+ti)*4+channel)*d.N+n;
                for(int lane=0;lane<8;++lane)
                    dst[lane*stride+t]=src[idx+lane]*float(!ti && (lane&1) ? -1:1);
            }
        }
    });
#endif
    alg.batch(d.K,8*d.V,d.E,d.N*count,rotation,tmp,src);
#ifdef PRISM_CUDA
    target_transpose<<<dim3((d.K+31)/32,(d.N+31)/32,8*d.V*count),dim3(32,8)>>>(d,count,src,tmp);
    checked(cudaGetLastError(),"degree transpose");
#else
    parallel(count*8*d.V,ANGLE_LAMBDA(int a) {
        const int c=a%8,v=(a/8)%d.V,b=a/(8*d.V);
        const int ti=c/4,si=(c/2)%2;
        for(int k=0;k<d.K;k+=8) {
            const int dst=(((2*k+si)*count*d.V+b*d.V+v)*4+ti*2+c%2)*d.N;
            const int stride=8*count*d.V*d.N;
            for(int n=0;n<d.N;++n) {
                const float* row=src+((b*d.N+n)*8*d.V+8*v+c)*d.K+k;
                for(int lane=0;lane<8;++lane) tmp[dst+lane*stride+n]=row[lane];
            }
        }
    });
#endif
    alg.batch(d.K,4*d.V*count,d.N,2*d.K,observation,tmp,src);
}

ANGLE_HD inline double amplitude(const float* a,Layout d,int count,int angle,int j,
                                 int k,int si,int ti,int imag) {
    if(k<0 || k>2*d.L) return 0.;
    const int idx=(((2*k+si)*count*d.V+j)*4+2*ti+imag)*d.K+angle;
    return a[idx];
}

// Equal Fourier indices v=t-m and u=k-tau survive the alpha and gamma
// integrals. The reflection pairs v and -v have identical even entries.
void reduce(Layout d,int count,const float* amp,const double* weight,double* tmp,double* out) {
#ifndef PRISM_CUDA
    // Vectorize over angles, never across the Fourier sum. Every lane
    // visits the same u sequence as the scalar and CUDA implementations.
    parallel(count*d.V*(d.K/8),ANGLE_LAMBDA(int block) {
        const int j=(block*8)/d.K,first=(block*8)%d.K;
        alignas(64) double acc[8][8]={};
        const float zero[8]={};
        const int stride=count*d.V*4*d.K;
        auto pair=[&](int k,int ti) {
            return amp+((2*k*count*d.V+j)*4+2*ti)*d.K+first;
        };
        for(int u=-1;u<=2*d.L+1;++u) {
            const bool lo=u>=1,hi=u<2*d.L;
            const float* a=lo?pair(u-1,0):zero;
            const float* b=hi?pair(u+1,1):zero;
            const float* c=lo?a+stride:zero;
            const float* e=hi?b+stride:zero;
            const int il=lo?d.K:0,ih=hi?d.K:0;
            #pragma omp simd
            for(int lane=0;lane<8;++lane) {
                MuellerSum sum;
                sum.add(a[lane],a[il+lane],b[lane],b[ih+lane],
                        c[lane],c[il+lane],e[lane],e[ih+lane]);
                for(int p=0;p<8;++p) acc[p][lane]+=sum.z[p];
            }
        }
        const double w=weight[j/d.V]*(d.v0==0 && j%d.V==0?1.:2.);
        for(int p=0;p<8;++p)
            for(int lane=0;lane<8;++lane) tmp[(j*8+p)*d.K+first+lane]=w*acc[p][lane];
    });
#else
    parallel(count*d.V*d.K,ANGLE_LAMBDA(int off) {
        const int angle=off%d.K,j=off/d.K;
        MuellerSum sum;
        for(int u=-1;u<=2*d.L+1;++u) {
            sum.add(amplitude(amp,d,count,angle,j,u-1,0,0,0),
                    amplitude(amp,d,count,angle,j,u-1,0,0,1),
                    amplitude(amp,d,count,angle,j,u+1,0,1,0),
                    amplitude(amp,d,count,angle,j,u+1,0,1,1),
                    amplitude(amp,d,count,angle,j,u-1,1,0,0),
                    amplitude(amp,d,count,angle,j,u-1,1,0,1),
                    amplitude(amp,d,count,angle,j,u+1,1,1,0),
                    amplitude(amp,d,count,angle,j,u+1,1,1,1));
        }
        const double w=weight[j/d.V]*(d.v0==0 && j%d.V==0?1.:2.);
        for(int p=0;p<8;++p) tmp[(j*8+p)*d.K+angle]=w*sum.z[p];
    });
#endif
    parallel(8*d.K,ANGLE_LAMBDA(int off) {
        double s=0.;
        for(int j=0;j<count*d.V;++j) s+=tmp[j*8*d.K+off];
        out[off]+=s;
    });
}

static std::vector<double> evaluate(Coefficients& coefficients,Layout d) {
    if(!d.kernel_indices_fit()) throw std::invalid_argument("oversized angular kernel slice");
    std::cout<<"angular Gauss nodes "<<d.L+1<<" characters "<<d.V<<" batch "<<d.batch
             <<" MiB "<<d.bytes()/1048576.<<std::endl;
    Algebra alg;
    std::vector<int> m(d.P);
    for(int v=d.v0;v<d.v0+d.V;++v)
        for(int t=6*v-d.M;t<=d.M;++t) m[d.pair(v,t)]=t-6*v;
    std::vector<Angle> obs(d.K),pol(d.L+1);
    std::vector<double> weights(d.L+1);
    const Rule& q=gauss(2*d.L+1);
    for(int j=0;j<=2*d.L;++j) obs[j]=Angle::from(pi*j/(2*d.L));
    for(int j=0;j<=d.L;++j) {
        pol[j]=Angle::from(std::acos(q.x[d.L+j]));
        weights[j]=q.w[d.L+j]*(j==0?.5:1.);
    }
    RotationConstants constants(d.N);
    Array<int> azimuth(m);
    Array<Angle> theta(obs), beta(pol);
    Array<double> weight(weights), logs(constants.log_binomial), inverse(constants.inverse);
    std::unique_ptr<Array<float>> storage;
    float* matrix=nullptr;
    const size_t offset=size_t(d.base)*4*d.N*d.N;
    if(coefficients.device) matrix=coefficients.device+offset;
    else if(coefficients.indices()) {
        storage=std::make_unique<Array<float>>(d.coefficients());
        matrix=storage->ptr;
        const size_t words=4*d.N*d.N;
        // Stream rectangular tiles, keeping only a small staging slab on
        // the host while the compact table lives across all angular slices.
        const int block=std::max<int>(1,(8ULL<<20)/words);
#ifdef PRISM_CUDA
        std::vector<float> staging(words*std::min(block,d.P));
#endif
        std::vector<int> t(d.P);
        for(int v=d.v0;v<d.v0+d.V;++v)
            for(int j=6*v-d.M;j<=d.M;++j) t[d.pair(v,j)]=j;
        for(int first=0;first<d.P;first+=block) {
            const int end=std::min(d.P,first+block);
#ifdef PRISM_CUDA
            float* dst=staging.data();
#else
            float* dst=matrix+words*first;
#endif
            #pragma omp parallel for schedule(static) if(end-first>=8)
            for(int j=first;j<end;++j)
                coefficients.unpack(d.base+j,t[j],m[j],dst+words*(j-first));
#ifdef PRISM_CUDA
            checked(cudaMemcpy(matrix+words*first,dst,(end-first)*words*sizeof(float),
                               cudaMemcpyHostToDevice),"upload unpacked angular tiles");
#endif
        }
    }
    else {
        if(offset+d.coefficients()>coefficients.entries.size())
            throw std::runtime_error("invalid angular coefficient count");
        storage=std::make_unique<Array<float>>(coefficients.entries.data()+offset,d.coefficients());
        matrix=storage->ptr;
    }
    Array<float> rotations(d.rotation()), view(d.observation()),
                 tmp(d.scratch1()), response(d.scratch2());
    Array<double> partial(size_t(d.batch)*d.V*d.K*8), averaged(8*d.K);
    averaged.zero(8*d.K);
    const RotationTables tab{logs.ptr,inverse.ptr,d.N};
    const auto angles=theta.ptr;
    const auto observation=view.ptr;
    // The scattering-angle dependence is a polynomial of degree at most
    // 2L in cos(theta). Evaluate at Chebyshev-Lobatto points only.
    view.zero(d.observation());
    parallel(2*d.K*d.K,ANGLE_LAMBDA(int i) {
        const int a=i%d.K,k=i/(2*d.K),si=(i/d.K)%2;
        if(k>2*d.L || a>2*d.L) return;
        rotate_degrees(tab,angles[a],k-d.L,2*si-1,d.L,[=](int l,double x) {
            observation[((k*2+si)*d.N+l)*d.K+a]=float(x);
        });
    });
    for(int first=0;first<=d.L;first+=d.batch) {
        const int count=std::min(d.batch,d.L+1-first);
        const auto axis=beta.ptr+first;
        auto rotation=rotations.ptr;
        rotations.zero(size_t(count)*d.N*d.E*d.K);
        // d^l_{-t,-k}=(-1)^(t-k) d^l_{t,k}. Each output cell has a
        // unique writer, including the t=0 row and the central element.
        parallel(count*(d.M+1)*d.K,ANGLE_LAMBDA(int i) {
            const int k=i%d.K-d.L,t=(i/d.K)%(d.M+1),b=(i/d.K)/(d.M+1);
            if(k>d.L || (!t && k<0))return;
            const int shift=t*d.K+k;
            rotate_degrees(tab,axis[b],t,k,d.L,[=](int l,double x) {
                const int centre=((b*d.N+l)*d.E+d.M)*d.K+d.L;
                rotation[centre+shift]=float(x);
                if(shift)rotation[centre-shift]=float((t-k)&1?-x:x);
            });
        });
        illuminate(alg,d,count,azimuth.ptr,matrix,rotation,tmp.ptr,response.ptr);
        rotate_response(alg,d,count,rotation,observation,response.ptr,tmp.ptr);
        reduce(d,count,response.ptr,weight.ptr+first,partial.ptr,averaged.ptr);
    }
    std::vector<double> result(8*d.K);
    averaged.get(result.data(),result.size());
    return result;
}

Integration integrate(Coefficients& coefficients,const std::string& path,int groups,size_t gpu_limit,
                      const std::function<void(Coefficients&)>& refill) {
    if(coefficients.mask!=255) throw std::invalid_argument("angular quadrature needs all eight sectors");
    if(coefficients.band_ends.size()>1 && !refill)
        throw std::invalid_argument("successive angular host bands require a sector reader");
    auto& d=coefficients.layout;
    if(!groups) groups=d.V;
    if(groups<1) throw std::invalid_argument("invalid azimuthal batch");
    // A dense table is already allocated on the CPU or GPU that owns it.
    // The compact CPU table has to be expanded one band at a time.
#ifdef PRISM_CUDA
    const bool resident=coefficients.device!=nullptr;
    size_t free_bytes,total_bytes;
    checked(cudaMemGetInfo(&free_bytes,&total_bytes),"available CUDA memory for orientation average");
    constexpr size_t reserve=512ULL<<20;
    if(free_bytes<=reserve)throw std::runtime_error("insufficient GPU memory for orientation average");
    const size_t limit=std::min(free_bytes-reserve,gpu_limit?gpu_limit:size_t(-1));
    const size_t permanent=resident?sizeof(float)*d.coefficients():0;
#else
    (void)gpu_limit;
    const bool resident=!coefficients.indices();
    const size_t limit=std::numeric_limits<size_t>::max();
    const size_t permanent=sizeof(float)*coefficients.entries.size();
#endif
    const auto needed=[&](const Layout& part) {
        return part.bytes()-(resident?sizeof(float)*part.coefficients():0);
    };
    // Batch size affects scratch space but never the coefficient indices.
    while(needed(d.slice(0,1))>limit) {
        if(d.batch<=1)throw std::runtime_error("insufficient GPU memory for orientation average");
        --d.batch;
    }
    std::vector<double> result(8*d.K);
    // The azimuth integrals remove all cross terms between distinct v.
    // A band of Fourier indices can therefore be contracted independently.
    Integration info;
    size_t band=0;
    for(int start=0;start<d.V;) {
        if(start==coefficients.band_ends[band]) {
            const auto begin=std::chrono::steady_clock::now();
            coefficients.reset_band(++band);
            refill(coefficients);
            if(coefficients.mask!=255) throw std::invalid_argument("incomplete angular host band");
            info.refill_s+=std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
        }
        // High azimuthal differences contain fewer (out_m,in_m) pairs.
        // Use the saved space to amortize rotation tables across more v.
        int width=std::min(groups,coefficients.band_ends[band]-start);
        while(width>0 && (!d.slice(start,width).kernel_indices_fit() ||
                           needed(d.slice(start,width))>limit)) --width;
        if(!width)throw std::runtime_error("insufficient memory for angular slice");
        const auto part=d.slice(start,width);
        auto partial=evaluate(coefficients,part);
        for(size_t j=0;j<result.size();++j) result[j]+=partial[j];
        info.width=std::max(info.width,width);
        info.peak=std::max(info.peak,permanent+needed(part));
        ++info.passes;
        start+=width;
    }
    std::ofstream out(path+"/angular.bin",std::ios::binary);
    out.exceptions(std::ios::failbit|std::ios::badbit);
    for(int p=0;p<8;++p) {
        const double* row=result.data()+p*d.K;
        for(int i=0;i<=2*d.L;++i)
            if(!std::isfinite(row[i])) throw std::runtime_error("nonfinite angular result");
        out.write(reinterpret_cast<const char*>(row),sizeof(double)*(2*d.L+1));
    }
    return info;
}
} // namespace prism::angular

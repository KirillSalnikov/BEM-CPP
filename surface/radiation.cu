// Angular integral for fixed illumination and direct orientation quadrature.
// Each block shares one tile of current samples among detector directions.
#include "../facets/directions.hpp"
#include "cuda.hpp"
#include <iostream>

namespace prism::directions {
namespace {
constexpr int threads=128,tile=64;
template<class T> struct Vec {
    T x,y,z;
    __device__ T dot(Vec p) const {return x*p.x+y*p.y+z*p.z;}
};
template<class T> __device__ Vec<T> relative(V a,double c,V b,double s) {
    return {T(a.x*c+b.x*s),T(a.y*c+b.y*s),T(a.z*c+b.z*s)};
}
template<class T> struct Value {T x,y;};
template<class T> struct Sample {
    V r;
    Vec<T> a,b;
    Value<T> source[8];
};
struct Response {double x[8];};
static_assert(sizeof(Response)==sizeof(Jones));

template<class T,bool antipodes=false,class Input>
__global__ void detect(const Position* geometry,int np,const Value<Input>* current,
        const Incidence* rays,const double* theta,const double* roll,int nt,
        long long start,int count,int parts,Response* output) {
    const int j=threadIdx.x,idx=blockIdx.x*threads+j,u=blockIdx.y;
    const auto ray=rays[u];
    const long long detector=start+min(idx,count-1);
    double st,ct,s,c;
    sincos(theta[detector%nt],&st,&ct);
    sincos(roll[detector/nt],&s,&c);
    const auto a=relative<double>(ray.a,c,ray.b,s);
    const auto b=relative<T>(ray.b,c,ray.a,-s);
    const V uvec{a.x,a.y,a.z};
    const auto det=relative<double>(ray.d,ct,uvec,st);
    const auto polar=relative<T>(uvec,ct,ray.d,-st);
    __shared__ Sample<T> shared[tile];
    Response total{},opposite{};
    for(int offset=blockIdx.z*tile;offset<np;offset+=tile*parts) {
        const int n=min(tile,np-offset);
        if(j<n) {
            const int pos=offset+j;
            const auto& g=geometry[pos];
            auto& out=shared[j];
            out.r=g.r;
            out.a={T(g.a.x),T(g.a.y),T(g.a.z)};
            out.b={T(g.b.x),T(g.b.y),T(g.b.z)};
            #pragma unroll
            for(int col=0;col<2;++col) {
                #pragma unroll
                for(int l=0;l<4;++l) {
                    const auto v=current[(size_t(u*2+col)*np+pos)*4+l];
                    out.source[4*col+l]={T(g.area*v.x),T(g.area*v.y)};
                }
            }
        }
        __syncthreads();
        if(idx<count) {
            T sum[8]{},reverse[8]{};
            #pragma unroll 2
            for(int i=0;i<n;++i) {
                const auto& p=shared[i];
                const double phase=det.x*p.r.x+det.y*p.r.y+det.z*p.r.z;
                T sn,cs;
                if constexpr(std::is_same_v<T,float>) {
                    // Range-reduce in double before the single precision sine.
                    const double reduced=phase-(2*pi)*nearbyint(phase/(2*pi));
                    __sincosf(float(reduced),&sn,&cs);
                } else sincos(phase,&sn,&cs);
                const T pa=polar.dot(p.a),pb=polar.dot(p.b),qa=b.dot(p.a),qb=b.dot(p.b);
                #pragma unroll
                for(int k=0;k<2;++k) {
                    const auto* v=p.source+4*k;
                    const T jr=pa*v[0].x+pb*v[1].x,ji=pa*v[0].y+pb*v[1].y;
                    const T hr=qa*v[0].x+qb*v[1].x,hi=qa*v[0].y+qb*v[1].y;
                    T ar,ai,br,bi;
                    if constexpr(antipodes) {
                        // (theta,psi) -> (pi-theta,psi+pi) changes (s,p,b)
                        // to (-s,p,-b). Only the phase is conjugated, never
                        // the complex currents of this incident beam.
                        const T mr=qa*v[2].x+qb*v[3].x,mi=qa*v[2].y+qb*v[3].y;
                        const T nr=pa*v[2].x+pb*v[3].x,ni=pa*v[2].y+pb*v[3].y;
                        ar=jr+mr;ai=ji+mi;br=hr-nr;bi=hi-ni;
                        reverse[2*k]+=-sn*(jr-mr)-cs*(ji-mi);
                        reverse[2*k+1]+=cs*(jr-mr)-sn*(ji-mi);
                        reverse[4+2*k]+=sn*(hr+nr)+cs*(hi+ni);
                        reverse[5+2*k]+=-cs*(hr+nr)+sn*(hi+ni);
                    } else {
                        ar=jr+qa*v[2].x+qb*v[3].x;ai=ji+qa*v[2].y+qb*v[3].y;
                        br=hr-pa*v[2].x-pb*v[3].x;bi=hi-pa*v[2].y-pb*v[3].y;
                    }
                    sum[2*k]+=sn*ar-cs*ai;sum[2*k+1]+=cs*ar+sn*ai;
                    sum[4+2*k]+=sn*br-cs*bi;sum[5+2*k]+=cs*br+sn*bi;
                }
            }
            #pragma unroll
            for(int l=0;l<8;++l) {
                total.x[l]+=double(sum[l]);
                if constexpr(antipodes) opposite.x[l]+=double(reverse[l]);
            }
        }
        __syncthreads();
    }
    if(idx<count) {
        const auto offset=(size_t(u)*parts+blockIdx.z)*count+idx;
        output[offset]=total;
        if constexpr(antipodes) output[offset+size_t(gridDim.y)*parts*count]=opposite;
    }
}

template<class Input>
size_t evaluate(const Grid& grid,const std::vector<Position>& pts,const Value<Input>* data,
                bool mixed,double wave,int offset,int nr,std::vector<Mueller>& table,
                std::vector<Jones>& amplitude,const std::string& dir={}) {
    const int np=int(pts.size()),nt=int(grid.angles.size());
    const int ng=int(grid.rolls.size());
    bool paired=mixed && ng%2==0;
    for(int i=0;paired && i<nt;++i)
        paired=std::abs(grid.angles[i]+grid.angles[nt-1-i]-pi)<1e-14;
    for(int i=0;paired && i<ng/2;++i)
        paired=std::abs(grid.rolls[i+ng/2]-grid.rolls[i]-pi)<1e-14;
    const int sides=paired?2:1;
    const long long total=static_cast<long long>(nt)*(ng/sides);
    DeviceBuffer<Position> geometry;
    DeviceBuffer<Incidence> rays;
    DeviceBuffer<double> theta,roll;
    DeviceBuffer<Value<Input>> input;
    DeviceBuffer<Response> output;
    geometry.put(pts.data(),pts.size());
    theta.put(grid.angles.data(),nt);roll.put(grid.rolls.data(),ng);
    std::vector<Mueller> half(grid.nested_rolls?grid.bins():0),quarter(half.size());
    const double scale=wave/(8*pi*pi);
    int obs_limit=int(std::min(262144LL,total));
    const auto words=size_t(8)*np;
    const int ray_limit=std::min({nr,512,524288/obs_limit,
                   int(std::max<size_t>(1,(96ULL<<20)/(sizeof(Value<Input>)*words)))});
    // Cap work per launch on display GPUs with large sampled surfaces.
    if(grid.replicas>1)
        obs_limit=int(std::min<size_t>(obs_limit,std::max<size_t>(1,(size_t(1)<<32)/(size_t(np)*ray_limit))));
    for(int first=0;first<nr;first+=ray_limit) {
        const int count=std::min(nr-first,ray_limit);
        rays.put(grid.rays.data()+offset+first,count);
        input.put(data+words*first,words*count);
        for(long long base=0;base<total;base+=obs_limit) {
            const int n=int(std::min(total-base,static_cast<long long>(obs_limit)));
            const int blocks=(n+threads-1)/threads;
            const int parts=std::max(1,std::min({32,512/(count*blocks),np/512}));
            const size_t size=size_t(parts)*n*count;
            output.reserve(size*sides);
            const dim3 shape(blocks,count,parts);
            if(paired)
                detect<float,true><<<shape,threads>>>(geometry.ptr,np,input.ptr,rays.ptr,theta.ptr,roll.ptr,
                                                       nt,base,n,parts,output.ptr);
            else if(mixed)
                detect<float><<<shape,threads>>>(geometry.ptr,np,input.ptr,rays.ptr,theta.ptr,roll.ptr,
                                                  nt,base,n,parts,output.ptr);
            else
                detect<double><<<shape,threads>>>(geometry.ptr,np,input.ptr,rays.ptr,theta.ptr,roll.ptr,
                                                   nt,base,n,parts,output.ptr);
            checked(cudaGetLastError(),"plane wave radiation");
            std::vector<Response> partial(size*sides);
            output.get(partial.data(),partial.size());
            #pragma omp parallel for schedule(static)
            for(int h=0;h<nt;++h) for(int side=0;side<sides;++side) {
                const int sample=side?nt-1-h:h;
                const int begin=int((sample+nt-base%nt)%nt);
                for(int i=begin;i<n;i+=nt) {
                    const int roll_index=int((base+i)/nt)+side*(ng/2);
                    const double psi=grid.rolls[roll_index],c=std::cos(psi),s=std::sin(psi);
                    for(int u=0;u<count;++u) {
                        Jones z{},rotated;
                        for(int part=0;part<parts;++part) {
                            const auto& p=partial[side*size+(size_t(u)*parts+part)*n+i];
                            for(int j=0;j<4;++j)z[j]+=Z(p.x[2*j],p.x[2*j+1]);
                        }
                        for(int j=0;j<4;j+=2) {
                            rotated[j]=scale*(c*z[j]+s*z[j+1]);
                            rotated[j+1]=scale*(c*z[j+1]-s*z[j]);
                        }
                        const int ray=offset+first+u;
                        const auto bin=grid.bin(ray,h);
                        const double weight=grid.rays[ray].weight*grid.replicas/ng;
                        accumulate(table[bin],rotated,weight);
                        if(grid.nested_rolls) {
                            if(roll_index%2==0) accumulate(half[bin],rotated,2*weight);
                            if(roll_index%4==0) accumulate(quarter[bin],rotated,4*weight);
                        }
                        if(!amplitude.empty())amplitude[size_t(ray)*nt+h]=rotated;
                    }
                }
            }
        }
        if(grid.nested_rolls && (first==0 || first+count==nr || (first+count)%64<count))
            std::cout<<"radiation "<<first+count<<"/"<<nr<<std::endl;
    }
    if(grid.nested_rolls) {
        dump(dir+"/half.bin",half.data(),half.size());
        dump(dir+"/quarter.bin",quarter.data(),quarter.size());
    }
    return geometry.capacity*sizeof(Position)+rays.capacity*sizeof(Incidence)+
           (theta.capacity+roll.capacity)*sizeof(double)+input.capacity*sizeof(Value<Input>)+
           output.capacity*sizeof(Response);
}
} // namespace

size_t device_radiation_ray(const Grid& grid,const std::vector<Position>& pts,const void* input,
                            double wave,int ray,std::vector<Mueller>& total,bool input32) {
    if(grid.replicas<=1 || ray<0 || size_t(ray)>=grid.rays.size() || total.size()!=grid.bins())
        throw std::invalid_argument("invalid streamed RQMC direction");
    std::vector<Jones> unused;
    if(!input32)return evaluate(grid,pts,static_cast<const Value<double>*>(input),false,wave,ray,1,total,unused);
    return evaluate(grid,pts,static_cast<const Value<float>*>(input),true,wave,ray,1,total,unused);
}

void device_radiation(const Grid& grid,const std::vector<Position>& pts,const void* input,
                      bool input32,bool mixed,double wave,const std::string& dir) {
    std::vector<Mueller> table(grid.bins());
    std::vector<Jones> amplitude(grid.amplitudes());
    const int nr=int(grid.rays.size());
    if(input32)evaluate(grid,pts,static_cast<const Value<float>*>(input),mixed,wave,0,nr,table,amplitude,dir);
    else evaluate(grid,pts,static_cast<const Value<double>*>(input),mixed,wave,0,nr,table,amplitude,dir);
    dump(dir+"/mean.bin",table.data(),table.size());
    if(!amplitude.empty())dump(dir+"/jones.bin",amplitude.data(),amplitude.size());
}
} // namespace prism::directions

// Last axis of the doubled free-space convolution, one CUDA block
// per (kx,ky,polarization). Keep all six transforms in shared memory.
// DIF leaves frequency digits reversed. Multiply at the permuted index,
// then DIT consumes that order, so there is no global transpose or
// intermediate complex volume. The second half of each input is zero
// and only the first half of each inverse transform is needed.
#pragma once
namespace pencils {
template<int s>
__device__ __forceinline__ void dft4(C& a,C& b,C& c,C& d) {
    C e=a+c,f=a-c,g=b+d,h=b-d;
    h={-s*h.y,s*h.x};
    a=e+g;b=f+h;c=e-g;d=f-h;
}
template<int s>
__device__ __forceinline__ void dft3(C& a,C& b,C& c) {
    C e=b+c,g=a-e*.5f,h=(b-c)*(.8660254037844386f*s);
    h={-h.y,h.x};
    a=a+e;b=g+h;c=g-h;
}
// Paired sums for the two small odd primes. The factors are the
// positive roots of unity, pulled from the same N-entry table.
template<int N,int r,int s>
__device__ __forceinline__ void butterfly(C* v,const C* roots) {
    if constexpr(r==2) {
        const C a=v[0]+v[1],b=v[0]-v[1];
        v[0]=a;v[1]=b;
    } else if constexpr(r==3) {
        dft3<s>(v[0],v[1],v[2]);
    } else if constexpr(r==4) {
        dft4<s>(v[0],v[1],v[2],v[3]);
    } else if constexpr(r==5 || r==7) {
        C out[r];
        out[0]=v[0];
        #pragma unroll
        for(int p=1;p<=r/2;p++)out[0]=out[0]+(v[p]+v[r-p]);
        #pragma unroll
        for(int q=1;q<=r/2;q++) {
            C even=v[0],odd{};
            #pragma unroll
            for(int p=1;p<=r/2;p++) {
                const C w=roots[(p*q%r)*(N/r)];
                even=even+(v[p]+v[r-p])*w.x;
                odd=odd+(v[p]-v[r-p])*(-s*w.y);
            }
            const C t{-odd.y,odd.x};
            out[q]=even+t;out[r-q]=even-t;
        }
        #pragma unroll
        for(int p=0;p<r;++p)v[p]=out[p];
    } else {
        static_assert(r==6 || r==8 || r==9 || r==10 || r==12);
        constexpr int a=r==9 || r==12?3:2,b=r/a;
        C tmp[r];
        #pragma unroll
        for(int i=0;i<a;++i) {
            C t[b];
            #pragma unroll
            for(int j=0;j<b;++j)t[j]=v[a*j+i];
            butterfly<N,b,s>(t,roots);
            #pragma unroll
            for(int k=0;k<b;++k) {
                if(i && k) {
                    const C w=roots[i*k*(N/r)];
                    t[k]=t[k]*C{w.x,-s*w.y};
                }
                tmp[k*a+i]=t[k];
            }
        }
        #pragma unroll
        for(int k=0;k<b;++k) {
            butterfly<N,a,s>(tmp+a*k,roots);
            #pragma unroll
            for(int i=0;i<a;++i)v[k+b*i]=tmp[k*a+i];
        }
    }
}
// Break the bank conflicts of butterflies accessing every eighth value.
__device__ __forceinline__ int row(int i) {return i+(i>>3);}
template<int N,int r,int d,int s,int cols=6>
__device__ __forceinline__ void stage(C* data,const C* roots) {
    const int t=threadIdx.x;
    if(t<cols*N/r) {
        const int base=t/d*(d*r)+t%d;
        C a[r];
        #pragma unroll
        for(int j=0;j<r;j++) {
            a[j]=data[row(base+j*d)];
            if constexpr(d!=1 && s==1)if(j) {
                C w=roots[(t%d)*j*(N/(r*d))];
                a[j]=a[j]*C{w.x,-w.y};
            }
        }
        butterfly<N,r,s>(a,roots);
        #pragma unroll
        for(int j=0;j<r;j++) {
            if constexpr(d!=1 && s==-1)if(j)
                a[j]=a[j]*roots[(t%d)*j*(N/(r*d))];
            data[row(base+j*d)]=a[j];
        }
    }
    __syncthreads();
}
template<int A,int B,int D>
__global__ void __launch_bounds__(6*A*B) transform(C* __restrict__ tile,const C* __restrict__ kernel,const C* __restrict__ roots,int mx,int my,int block,int start) {
    constexpr int N=A*B*D;
    // Consecutive groups of six components correspond to one polarization.
    // A single-column FFT streams the two polarizations through the same grid.
    const int tid=threadIdx.x, xp=blockIdx.x, y=gridDim.y==2*my?blockIdx.y:blockIdx.y/2;
    const int x=xp+start,mz=N/2;
    C* a=tile+(blockIdx.y*6*block+xp)*mz;
    const int pitch=block*mz;
    __shared__ C values[(6*N*9+7)/8];
    for(int q=tid;q<6*mz;q+=blockDim.x) {
        int c=q/mz,z=q%mz;
        values[row(c*N+z)]=a[c*pitch+z];
        values[row(c*N+z+mz)]=C{};
    }
    __syncthreads();
    stage<N,A,B*D,-1>(values,roots);
    stage<N,B,D,-1>(values,roots);
    stage<N,D,1,-1>(values,roots);
    for(int j=tid;j<N;j+=blockDim.x) {
        int z=j/(B*D)+A*(j/D%B+B*(j%D));
        C f[6];
        #pragma unroll
        for(int k=0;k<6;k++)f[k]=values[row(k*N+j)];
        C symbol[12];
        load_symbol(symbol,kernel,x,y,z,mx,my,mz);
        spectral_product(symbol,f);
        #pragma unroll
        for(int k=0;k<6;k++)values[row(k*N+j)]=f[k];
    }
    __syncthreads();
    stage<N,D,1,1>(values,roots);
    stage<N,B,D,1>(values,roots);
    stage<N,A,B*D,1>(values,roots);
    for(int q=tid;q<6*mz;q+=blockDim.x) {
        int c=q/mz,z=q%mz;
        a[c*pitch+z]=values[row(c*N+z)];
    }
}
template<bool restore,int channels>
__global__ void halfcopy(C* tile,C* grid,int start,int block,int count,int my,int mz,size_t pitch) {
   int i=blockDim.x*blockIdx.x+threadIdx.x;
   int x=i/(my*mz),y=i/mz%my,z=i%mz;
   if(x>=count)return;
   for(int c=0;c<channels;++c) {
      size_t a=(size_t(start+x)*my+y)*mz+z+c*pitch;
      size_t b=((size_t(y)*channels+c)*block+x)*mz+z;
      if constexpr(restore)grid[a]=tile[b];
      else {tile[b]=grid[a];tile[b+size_t(my)*channels*block*mz]=C{};}
   }
}

// Fuse the cropped copy and the middle transform. Several adjacent
// z-samples of one component form a coalesced set of y transforms.
template<bool inverse,int A,int B,int D,int cols>
__global__ void __launch_bounds__(cols*A*B) transform_y(C* tile,C* grid,const C* roots,
                              int start,int block,int mz,size_t pitch) {
    constexpr int N=A*B*D,half=N/2;
    const int channels=6*gridDim.z;
    const int tid=threadIdx.x, loc=blockIdx.y/6,channel=blockIdx.y%6+6*blockIdx.z, fixed=blockIdx.x*cols;
    grid+=pitch*channel+(start+loc)*half*mz+fixed;
    tile+=(channel*block+loc)*mz+fixed;
    __shared__ C values[(cols*N*9+7)/8];
    for(int q=tid;q<cols*(inverse?N:half);q+=blockDim.x) {
        const int c=q%cols,k=q/cols;
        if constexpr(inverse) {
            const int y=k/(B*D)+A*(k/D%B+B*(k%D));
            values[row(c*N+k)]=fixed+c<mz?tile[y*channels*block*mz+c]:C{};
        } else {
            values[row(c*N+k)]=fixed+c<mz?grid[k*mz+c]:C{};
            values[row(c*N+k+half)]=C{};
        }
    }
    __syncthreads();
    if constexpr(!inverse) {
        stage<N,A,B*D,-1,cols>(values,roots);
        stage<N,B,D,-1,cols>(values,roots);
        stage<N,D,1,-1,cols>(values,roots);
    } else {
        stage<N,D,1,1,cols>(values,roots);
        stage<N,B,D,1,cols>(values,roots);
        stage<N,A,B*D,1,cols>(values,roots);
    }
    for(int q=tid;q<cols*(inverse?half:N);q+=blockDim.x) {
        const int c=q%cols,k=q/cols;
        if(fixed+c<mz) {
            if constexpr(inverse)grid[k*mz+c]=values[row(c*N+k)];
            else {
                const int y=k/(B*D)+A*(k/D%B+B*(k%D));
                tile[y*channels*block*mz+c]=values[row(c*N+k)];
            }
        }
    }
}

using Execute=void(*)(C*,const C*,const C*,int,int,int,int,int,int);
using Middle=void(*)(bool,C*,C*,const C*,int,int,int,int,size_t,int);
struct Operations { Execute last; Middle middle; };

template<int A,int B,int D>
void run(C* tile,const C* kernel,const C* roots,int mx,int my,int block,int start,int count,int pols) {
    static_assert(A>=B && B>=D && (A*B*D)%2==0);
    transform<A,B,D><<<dim3(count,2*my*pols),6*A*B>>>(tile,kernel,roots,mx,my,block,start);
}

template<int A,int B,int D>
void middle(bool inverse,C* tile,C* grid,const C* roots,int start,int block,int count,int mz,size_t pitch,int pols) {
    constexpr int cols=A*B*D<=672 && A*B<=100?8:4;
    constexpr int threads=cols*A*B;
    const dim3 blocks((mz+cols-1)/cols,count*6,pols);
    if(inverse)
        transform_y<true,A,B,D,cols><<<blocks,threads>>>(tile,grid,roots,start,block,mz,pitch);
    else
        transform_y<false,A,B,D,cols><<<blocks,threads>>>(tile,grid,roots,start,block,mz,pitch);
}
template<int A,int B,int D>
Operations plan() { return {run<A,B,D>,middle<A,B,D>}; }

// Balanced three-factor sizes. For all other lengths keep cuFFT's
// original 2D plan. The spatial grid never changes with this dispatch.
inline Operations select(int n) {
    switch(n) {
    case 200:return plan<8,5,5>();
    case 210:return plan<7,6,5>();
    case 216:return plan<6,6,6>();
    case 240:return plan<8,6,5>();
    case 250:return plan<10,5,5>();
    case 252:return plan<7,6,6>();
    case 270:return plan<9,6,5>();
    case 280:return plan<8,7,5>();
    case 288:return plan<8,6,6>();
    case 294:return plan<7,7,6>();
    case 300:return plan<10,6,5>();
    case 320:return plan<8,8,5>();
    case 324:return plan<9,6,6>();
    case 336:return plan<8,7,6>();
    case 350:return plan<10,7,5>();
    case 360:return plan<10,6,6>();
    case 378:return plan<9,7,6>();
    case 384:return plan<8,8,6>();
    case 392:return plan<8,7,7>();
    case 400:return plan<10,8,5>();
    case 420:return plan<10,7,6>();
    case 432:return plan<9,8,6>();
    case 448:return plan<8,8,7>();
    case 450:return plan<10,9,5>();
    case 480:return plan<10,8,6>();
    case 486:return plan<9,9,6>();
    case 490:return plan<10,7,7>();
    case 500:return plan<10,10,5>();
    case 504:return plan<9,8,7>();
    case 512:return plan<8,8,8>();
    case 540:return plan<10,9,6>();
    case 560:return plan<10,8,7>();
    case 576:return plan<9,8,8>();
    case 588:return plan<12,7,7>();
    case 600:return plan<10,10,6>();
    case 630:return plan<10,9,7>();
    case 640:return plan<10,8,8>();
    case 648:return plan<9,9,8>();
    case 672:return plan<12,8,7>();
    case 700:return plan<10,10,7>();
    case 720:return plan<10,9,8>();
    case 756:return plan<12,9,7>();
    case 768:return plan<12,8,8>();
    case 800:return plan<10,10,8>();
    case 810:return plan<10,9,9>();
    case 840:return plan<12,10,7>();
    case 864:return plan<12,9,8>();
    default:return {};
    }
}
} // namespace pencils

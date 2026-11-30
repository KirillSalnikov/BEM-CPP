// Real-wavenumber FP64 transforms on the Gauss-Legendre by uniform-azimuth sphere.
// Opposite directions share a sine/cosine evaluation for arbitrary complex coefficients.
namespace leaf_antipodal {
__device__ __forceinline__ int opposite(int index,int theta,int phi){
    return (theta-1-index/phi)*phi+(index%phi+phi/2)%phi;
}

constexpr int threads=128;
__global__ void upward(const double* xyz,const double* directions,double k,
    const double* xr,const double* xi,const double* yr,const double* yi,const double* zr,const double* zi,
    double* oxr,double* oxi,double* oyr,double* oyi,double* ozr,double* ozi,
    const int* nodes,const int* offsets,const int* ids,const double* centers,int theta,int phi)
{
    __shared__ double sources[9][threads];
    int leaf=blockIdx.x,node=nodes[leaf],lane=threadIdx.x;
    int l=blockIdx.y*threads+lane,L=theta*phi;
    int end=offsets[leaf+1];
    bool active=l<L/2;
    double d[3]={},even[6]={},odd[6]={};
    if(active)for(int j=0;j<3;++j)d[j]=directions[3*l+j];
    for(int start=offsets[leaf];start<end;start+=threads){
        if(start+lane<end){
            int point=ids[start+lane];
            for(int j=0;j<3;++j)sources[j][lane]=xyz[3*point+j]-centers[3*node+j];
            sources[3][lane]=xr[point];sources[4][lane]=xi[point];
            sources[5][lane]=yr[point];sources[6][lane]=yi[point];
            sources[7][lane]=zr[point];sources[8][lane]=zi[point];
        }
        __syncthreads();
        if(active)for(int j=0;j<min(threads,end-start);++j){
            double s,c;
            sincos(-k*(d[0]*sources[0][j]+d[1]*sources[1][j]+d[2]*sources[2][j]),&s,&c);
#pragma unroll
            for(int h=0;h<6;++h){even[h]+=c*sources[3+h][j];odd[h]+=s*sources[3+h][j];}
        }
        __syncthreads();
    }
    if(active){
        int a=node*L+l,b=node*L+opposite(l,theta,phi);
        double* out[6]={oxr,oxi,oyr,oyi,ozr,ozi};
#pragma unroll
        for(int j=0;j<6;j+=2){
            out[j][a]=even[j]-odd[j+1];out[j+1][a]=even[j+1]+odd[j];
            out[j][b]=even[j]+odd[j+1];out[j+1][b]=even[j+1]-odd[j];
        }
    }
}

// The angular derivatives and quadrature weights depend only on a direction and a leaf.
__device__ __forceinline__ void project(const double* d,double w,double x,double y,double z,double* out){
    double dot=d[0]*x+d[1]*y+d[2]*z,n=d[0]*d[0]+d[1]*d[1]+d[2]*d[2];
    out[0]=w*(d[1]*x-d[0]*y);out[1]=w*(d[2]*x-d[0]*z);out[2]=w*(d[2]*y-d[1]*z);
    out[3]=w*(d[0]*dot-n*x);out[4]=w*(d[1]*dot-n*y);out[5]=w*(d[2]*dot-n*z);
}

__global__ void downward(const double* xyz,const double* dirs,const double* weights,double k,
    const double* xr,const double* xi,const double* yr,const double* yi,const double* zr,const double* zi,
    double* curl_r,double* curl_i,double* action_r,double* action_i,
    const int* nodes,const int* offsets,const int* ids,const double* centers,int theta,int phi)
{
    constexpr int tile=32;
    __shared__ double direction[3][tile],sr[6][tile],si[6][tile],dr[6][tile],di[6][tile];
    int leaf=blockIdx.x,node=nodes[leaf],L=theta*phi;
    int start=offsets[leaf],end=offsets[leaf+1];
    for(int pos=start;pos<end;pos+=threads){
        int t=pos+threadIdx.x;
        int point=t<end?ids[t]:0;
        double coord[3]={},re[6]={},im[6]={};
        if(t<end)for(int h=0;h<3;++h)coord[h]=xyz[3*point+h]-centers[3*node+h];
        for(int base=0;base<L/2;base+=tile){
            int lane=threadIdx.x,l=base+lane;
            if(lane<tile && l<L/2){
                int b=opposite(l,theta,phi);
                int off=node*L,first=off+l,second=off+b;
                double ar[6],ai[6],br[6],bi[6];
                for(int h=0;h<3;++h)direction[h][lane]=dirs[3*l+h];
                project(dirs+3*l,weights[l],xr[first],yr[first],zr[first],ar);
                project(dirs+3*l,weights[l],xi[first],yi[first],zi[first],ai);
                project(dirs+3*b,weights[b],xr[second],yr[second],zr[second],br);
                project(dirs+3*b,weights[b],xi[second],yi[second],zi[second],bi);
#pragma unroll
                for(int h=0;h<6;++h){
                    sr[h][lane]=ar[h]+br[h];si[h][lane]=ai[h]+bi[h];
                    dr[h][lane]=ar[h]-br[h];di[h][lane]=ai[h]-bi[h];
                }
            }
            __syncthreads();
            if(t<end)for(int j=0;j<min(tile,L/2-base);++j){
                double s,c;sincos(k*(direction[0][j]*coord[0]+direction[1][j]*coord[1]+direction[2][j]*coord[2]),&s,&c);
#pragma unroll
                for(int h=0;h<6;++h){
                    re[h]+=c*sr[h][j]-s*di[h][j];
                    im[h]+=c*si[h][j]+s*dr[h][j];
                }
            }
            __syncthreads();
        }
        if(t<end){
            double curl_scale=-k*k/(16*M_PI*M_PI),action_scale=k*curl_scale;
            for(int h=0;h<3;++h){
                int dest=3*point+h;
                curl_r[dest]=curl_scale*re[h];curl_i[dest]=curl_scale*im[h];
                action_r[dest]=-action_scale*im[3+h];action_i[dest]=action_scale*re[3+h];
            }
        }
    }
}
}

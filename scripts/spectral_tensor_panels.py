"""Accelerate 6- and 12-column complex FFT panels with compensated Tensor Core products.

Coefficients are already stored as pairs of binary16. Expand only the narrow
input into a real matrix with rows (Re x, Im x) and (−Im x, Re x).
All outputs are complex64.
Split each input tile into upper and residual halves in FP32, use power-of-two
scaling and two dot products with FP32 accumulators. The second product is
important for stable accuracy under cancellation.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def _pair(x):
    largest=tl.max(tl.max(tl.abs(x),axis=1),axis=0)
    # Anchor to the largest exponent in the tile; keeps FP16 low parts away
    # from subnormal rounding. Zero tiles still produce exactly zero.
    exponent=tl.maximum(-108.,tl.minimum(108.,tl.floor(tl.log2(tl.maximum(largest,1.0e-35)))-12.))
    scale=tl.exp2(exponent)
    normalized=x*(1./scale)
    high=normalized.to(tl.float16)
    low=(normalized-high.to(tl.float32)).to(tl.float16)
    return high,low,scale

@triton.jit
def _apply(A,X,Y,ROWS:tl.constexpr,COLS:tl.constexpr,H:tl.constexpr,SPLITS:tl.constexpr,
           M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,DEPTH:tl.constexpr,USE_TF32:tl.constexpr):
    f=tl.program_id(1)
    row=tl.program_id(0)*M+tl.arange(0,M)
    col=tl.arange(0,N)
    block=tl.program_id(2)
    acc=tl.full((M,N),0.0,tl.float32)
    for it in range(DEPTH):
        k=(block*DEPTH+it)*K+tl.arange(0,K)
        a=tl.load(A+(f*ROWS+row[:,None])*(2*COLS)+k[None,:],
                  mask=(row[:,None]<ROWS)&(k[None,:]<2*COLS),other=0.)
        odd=k[:,None]%2
        x=tl.load(X+(f*COLS+k[:,None]//2)*(2*H)+(col[None,:]^odd),
                  mask=(k[:,None]<2*COLS)&(col[None,:]<2*H),other=0.)
        x=tl.where((odd==1)&(col[None,:]%2==0),-x,x)
        if USE_TF32:
            # 3x TF32 works without relying on range assumptions for the input.
            acc=tl.dot(a.to(tl.float32),x,acc=acc,input_precision='tf32x3')
        else:
            high,low,s=_pair(x)
            val=tl.dot(a,low,out_dtype=tl.float32)
            val=tl.dot(a,high,acc=val)
            acc+=val*s
    tl.store(Y+((f*ROWS+row[:,None])*SPLITS+block)*(2*H)+col[None,:],acc,
             mask=(row[:,None]<ROWS)&(col[None,:]<2*H))

def product(a, x, tf32=False):
    """Apply one batched complex matrix to 6 or 12 right sides on CUDA."""
    if a.ndim != 4 or x.ndim != 3 or a.device != x.device or not a.is_cuda:
        raise ValueError('expected matching CUDA factors and right sides')
    nf,nr,nc,c=a.shape
    h=x.shape[-1]
    if c!=2 or a.dtype!=torch.float16 or x.dtype!=torch.complex64 or x.shape[:2]!=(nf,nc) or h not in (6,12) or not a.is_contiguous():
        raise ValueError('invalid fused panel')
    if min(nf,nr,nc)<=0 or max(a.numel(),x.numel())>=2**31:
        raise ValueError('invalid FFT panel dimensions')
    m=min(64,max(16,triton.next_power_of_2(nr)))
    n=triton.next_power_of_2(2*h)
    k=32 if tf32 else 64
    it=min(8,triton.cdiv(2*nc,k))
    splits=triton.cdiv(2*nc,k*it)
    out=torch.empty((nf,nr,splits,h),dtype=x.dtype,device=x.device)
    _apply[(triton.cdiv(nr,m),nf,splits)](a,torch.view_as_real(x.contiguous()),torch.view_as_real(out),
        nr,nc,h,splits,m,n,k,it,tf32,num_warps=4,num_stages=2)
    return out[:,:,0] if splits==1 else out.sum(2)

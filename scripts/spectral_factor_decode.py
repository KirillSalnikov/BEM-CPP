"""Expand the mixed FFT transport format on the device that owns the spectral panel."""
import torch
import triton
import triton.language as tl

@triton.jit
def _unpack(H,Q,S,OUT,N,RANK:tl.constexpr,WIDTH:tl.constexpr,KEEP:tl.constexpr,
            GROUPS:tl.constexpr,LEFT:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    lane=i%2
    pos=i//2
    f=pos//(RANK*WIDTH)
    if LEFT:
        rank=pos%RANK
        w=(pos//RANK)%WIDTH
    else:
        w=pos%WIDTH
        rank=(pos//WIDTH)%RANK
    if KEEP>0:
        head=tl.load(H+2*((f*KEEP+rank)*WIDTH+w)+lane,(i<N)&(rank<KEEP),other=0.).to(tl.float32)
    else:
        head=tl.full((BLOCK,),0.,tl.float32)
    g=(f*(RANK-KEEP)+rank-KEEP)*GROUPS+w//32
    valid=(i<N)&(rank>=KEEP)
    q=tl.load(Q+2*(g*32+w%32)+lane,valid,other=0).to(tl.float32)
    scale=tl.load(S+g,valid,other=0.)
    value=tl.where(rank<KEEP,head,q*scale).to(tl.float16)
    tl.store(OUT+i,value,mask=i<N)

def unpack_factor(buffer,layout,dtype):
    nf,rank,width,keep,groups,base,quant,size,left=layout
    if buffer.dtype!=torch.uint8 or buffer.numel()!=size or dtype not in (torch.float16,torch.float32):
        raise ValueError('invalid encoded factor buffer')
    shape=(nf,width,rank,2) if left else (nf,rank,width,2)
    out=torch.empty(shape,device=buffer.device,dtype=dtype)
    # An empty tensor may have a null pointer. For KEEP=0 the specialization
    # never reads H, and the start of the packed allocation is a valid argument.
    h=buffer.view(torch.float16)
    q=buffer[base:base+quant].view(torch.int8)
    s=buffer[base+quant:].view(torch.float32)
    _unpack[(triton.cdiv(out.numel(),256),)](h,q,s,out,out.numel(),rank,width,keep,groups,left,256)
    return out

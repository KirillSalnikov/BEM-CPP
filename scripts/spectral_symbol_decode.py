"""GPU reconstruction of the exact original FP16 bits of a packed symbol panel."""
import torch
import triton
import triton.language as tl

@triton.jit
def _expand(V,B,T,Y,N,NC:tl.constexpr,RAW:tl.constexpr,MASK:tl.constexpr,K:tl.constexpr):
    i=tl.program_id(0)*K+tl.arange(0,K)
    j=i%NC;f=i//NC
    raw=tl.load(T+j*3)
    flip=tl.load(T+j*3+1)
    value=tl.load(V+f*RAW+raw,i<N,0).to(tl.uint32)^flip.to(tl.uint32)
    if MASK>0:
        which=tl.load(T+j*3+2)
        byte=tl.load(B+f*MASK+which//8,(i<N)&(which>=0),0)
        value=value^(((byte.to(tl.uint32)>>(which&7))&1)<<15)
    tl.store(Y+i,value.to(tl.uint16),mask=i<N)

@triton.jit
def _patch(I,V,Y,N,K:tl.constexpr):
    p=tl.program_id(0)*K+tl.arange(0,K)
    i=tl.load(I+p,p<N,0);v=tl.load(V+p,p<N,0)
    tl.store(Y+i,v,mask=p<N)

def unpack_symbol(buffer,layout,table,shape):
    count,nc,nraw,mask,offset,num=layout
    out=torch.empty((count,*shape),dtype=torch.float16,device=buffer.device)
    if out.numel()!=count*nc or table.shape!=(nc,3):raise ValueError('symbol layout mismatch')
    raw=buffer.view(torch.uint16)
    bits=buffer[count*nraw*2:] if mask else buffer
    y=out.view(torch.uint16)
    _expand[(triton.cdiv(y.numel(),256),)](raw,bits,table,y,y.numel(),nc,nraw,mask,256)
    if num:
        indices=buffer[offset:offset+4*num].view(torch.uint32)
        values=buffer[offset+4*num:offset+6*num].view(torch.uint16)
        _patch[(triton.cdiv(num,256),)](indices,values,y,num,256)
    return out

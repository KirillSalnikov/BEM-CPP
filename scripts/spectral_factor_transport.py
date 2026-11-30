"""Block quantization of the retained singular-vector factors in a mixed FFT action."""
import numpy as np

GROUP=32

def encode_tail(factor,head,*,left):
    """Pack the trailing ranks by groups of 32 complex transverse coefficients."""
    if factor.dtype!=np.float16 or factor.ndim!=4 or factor.shape[-1]!=2 or head<0:
        raise ValueError('expected an FP16 complex factor and a nonnegative protected rank')
    ordered=np.swapaxes(factor,1,2) if left else factor
    nf,rank,width,_=ordered.shape
    head=min(head,rank)
    protected=np.ascontiguousarray(ordered[:,:head])
    groups=(width+GROUP-1)//GROUP
    work=np.zeros((nf,rank-head,groups*GROUP,2),np.float32)
    work[:,:,:width]=ordered[:,head:]
    work=work.reshape(nf,rank-head,groups,GROUP,2)
    peak=np.max(np.abs(work),axis=(-2,-1))
    scale=np.where(peak>0,peak/np.float32(127),np.float32(1))
    if not np.isfinite(scale).all():raise ValueError('nonfinite spectral factor')
    work/=scale[...,None,None]
    np.rint(work,out=work)
    return protected,work.astype(np.int8),scale

def decode_tail(encoded,width,*,left):
    """Round back to the same FP16 storage consumed by the existing spectral products."""
    head,tail,scale=encoded
    restored=(tail.astype(np.float32)*scale[...,None,None]).astype(np.float16)
    restored=restored.reshape(tail.shape[0],tail.shape[1],tail.shape[2]*GROUP,2)[:,:,:width]
    result=np.concatenate([head,restored],axis=1)
    return np.ascontiguousarray(result.swapaxes(1,2) if left else result)

def packed_layout(shape,head,*,left):
    nf,rows,cols,pair=shape
    rank,width=(cols,rows) if left else (rows,cols)
    if pair!=2 or min(nf,rank,width)<1 or head<0:raise ValueError('invalid spectral transport shape')
    keep=min(head,rank)
    groups=(width+GROUP-1)//GROUP
    base=nf*keep*width*4
    quant=nf*(rank-keep)*groups*GROUP*2
    size=base+quant+nf*(rank-keep)*groups*4
    if size>=nf*rank*width*4:return None
    return (nf,rank,width,keep,groups,base,quant,size,left)

def pack_factor(array,layout):
    if layout is None:return array
    nf,rank,width,keep,groups,base,quant,size,left=layout
    parts=encode_tail(array,keep,left=left)
    out=np.empty(size,np.uint8)
    for value,first,last in zip(parts,(0,base,base+quant),(base,base+quant,size)):
        out[first:last]=value.reshape(-1).view(np.uint8)
    return out

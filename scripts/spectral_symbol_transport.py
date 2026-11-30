"""Lossless transport of repeated FP16 component channels in packed Galerkin symbols."""
import numpy as np

class SymbolTransport:
    def __init__(self,values,batch):
        if values.dtype!=np.float16 or values.ndim!=5 or values.shape[1]!=3 or values.shape[-1]!=2:
            raise ValueError('expected a packed FP16 Galerkin symbol')
        self.shape=values.shape[1:]
        data=values.view(np.uint16).reshape(len(values),-1)
        ns,nc=data.shape
        if not ns or not nc or batch<1 or batch*nc>=2**32:raise ValueError('invalid spectral symbol size')
        choice=np.random.default_rng(71031).choice(ns,min(96,ns),replace=False)
        sample=data[choice].copy()
        sample[(sample&32767)==0]=0
        keys={};source=np.empty(nc,np.int32);flip=np.zeros(nc,np.uint16)
        for j,column in enumerate(sample.T):
            key=column.tobytes()
            if key in keys:source[j],flip[j]=keys[key]
            else:
                source[j]=j
                keys[key]=(j,0)
                negative=column.copy()
                negative[(negative&32767)!=0]^=32768
                keys.setdefault(negative.tobytes(),(j,32768))
        misses=np.zeros(nc,np.int64);sign_only=misses.copy()
        for start in range(0,ns,batch):
            slab=data[start:start+batch]
            delta=(slab[:,source]^flip)^slab
            misses+=np.count_nonzero(delta,axis=0)
            sign_only+=np.count_nonzero(delta==32768,axis=0)
        mode=np.argmin(np.stack((np.full(nc,2*ns),6*misses,(ns+7)//8+6*(misses-sign_only))),axis=0)
        mode[source]=0
        self.raw=np.flatnonzero(mode==0)
        self.signed=np.flatnonzero(mode==2)
        source[self.raw]=self.raw;flip[self.raw]=0
        bit=np.full(nc,-1,np.int32);bit[self.signed]=np.arange(len(self.signed))
        self.table=np.stack((np.searchsorted(self.raw,source),flip,bit),axis=1).astype(np.int32)
        self.batches=[]
        self.sizes=[]
        for start in range(0,ns,batch):
            slab=data[start:start+batch]
            blob,layout=self.pack(slab)
            decoded=self.decode(blob,layout)
            if not np.array_equal(decoded,slab):raise ValueError('symbol transport verification failed')
            if blob.nbytes>=slab.nbytes:
                blob=np.ascontiguousarray(slab).reshape(len(slab),*self.shape).view(np.float16)
                layout=None
            self.batches.append(blob);self.sizes.append(layout)
        self.bytes=sum(b.nbytes for b in self.batches)

    def pack(self,slab):
        count,nc=slab.shape
        raw=np.ascontiguousarray(slab[:,self.raw])
        expected=raw[:,self.table[:,0]]^self.table[:,1].astype(np.uint16)
        delta=slab^expected
        signs=np.ascontiguousarray(np.packbits((delta[:,self.signed]>>15).astype(np.uint8),axis=1,bitorder='little'))
        delta[:,self.signed]&=32767
        positions=np.flatnonzero(delta).astype(np.uint32)
        corrections=slab.ravel()[positions]
        after_signs=raw.nbytes+signs.nbytes
        offset=(after_signs+3)//4*4
        size=(offset+positions.nbytes+corrections.nbytes+3)//4*4
        blob=np.zeros(size,np.uint8)
        for value,first in ((raw,0),(signs,raw.nbytes),(positions,offset),(corrections,offset+positions.nbytes)):
            blob[first:first+value.nbytes]=value.reshape(-1).view(np.uint8)
        return blob,(count,nc,len(self.raw),signs.shape[1],offset,len(positions))

    def decode(self,blob,layout):
        count,nc,nraw,maskbytes,offset,num=layout
        raw=blob[:count*nraw*2].view(np.uint16).reshape(count,nraw)
        values=raw[:,self.table[:,0]]^self.table[:,1].astype(np.uint16)
        sign=blob[raw.nbytes:raw.nbytes+count*maskbytes].reshape(count,maskbytes)
        bits=np.unpackbits(sign,axis=1,count=len(self.signed),bitorder='little')
        values[:,self.signed]^=bits.astype(np.uint16)<<15
        positions=blob[offset:offset+4*num].view(np.uint32)
        values.flat[positions]=blob[offset+4*num:offset+6*num].view(np.uint16)
        return values

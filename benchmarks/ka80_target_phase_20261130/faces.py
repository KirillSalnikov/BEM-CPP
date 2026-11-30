"""Share each forward face transform across four target classes and congruent faces."""
import json,sys,time
from pathlib import Path
import numpy as np
from scipy.fft import fftn,ifftn,next_fast_len
from phase import here,dest,work,native
from surface import geometry,kernel

def make_symbols(f,g,masks,k):
    active=np.any(masks,axis=0)
    offsets=np.argwhere(active)-k
    blocks=kernel(g,f,offsets)
    pad=np.max(abs(offsets),axis=0)
    shape=tuple(next_fast_len(int(n+p)) for n,p in zip((f.nx,f.ny),pad))
    ch=blocks.shape[1];out=[]
    for m in masks:
        take=m[active].astype(bool);d=offsets[take]
        symbol=np.empty((*shape,ch,ch),complex)
        for i in range(ch):
            a=np.zeros((*shape,ch),complex)
            a[d[:,0]%shape[0],d[:,1]%shape[1]]=blocks[take,i,:]
            symbol[:,:,i,:]=fftn(a,axes=(0,1),workers=2)
        out.append(symbol)
    return out


class PhaseFaces:
    def __init__(self,g):
        self.groups={}
        limits=np.fromfile(dest/'phase_limits',np.int32)
        phases=np.fromfile(dest/'phases',np.uint8)
        for i,tris in enumerate(g.faces):
            u,_,v=g.axes(i,i);layout=g.layout(i,u,v);f=layout['face']
            axes=np.stack((u,v))
            sign=int(np.sign(np.dot(np.cross(u,v),f.normal)))
            gram=tuple(np.round((axes@axes.T).ravel(),12))
            k=int(limits[i]);masks=np.fromfile(dest/f'phase_mask{i}',np.uint8).reshape(4,2*k+1,2*k+1)
            key=(f.nx,f.ny,f.patterns,gram,masks.tobytes())
            if key not in self.groups:
                symbols=make_symbols(f,g,masks,k)
                self.groups[key]=(symbols,sign,[])
            symbols,canonical,layouts=self.groups[key]
            ch=6*len(f.patterns)
            local=layout['local'].reshape(-1,2,6)[:,0,0]
            ix=(local//(f.ny*ch),local%f.ny)
            cell=np.zeros((f.nx,f.ny),np.uint8);cell[ix]=phases[tris]
            if not np.array_equal(cell[ix],phases[tris]):raise ValueError('invalid phase map')
            layouts.append((layout,canonical*sign,cell))
        self.symbol_bytes=sum(x.nbytes for s,_,_ in self.groups.values() for x in s)

    def apply(self,x,y):
        for symbols,_,layouts in self.groups.values():
            f=layouts[0][0]['face'];ch=6*len(f.patterns)
            shape=symbols[0].shape[:2]
            n=len(layouts)
            source=np.empty((f.nx,f.ny,ch,n,2),complex)
            for i,(layout,_,_) in enumerate(layouts):
                data=np.zeros(np.prod(layout['shape']),complex)
                data[layout['local']]=layout['signs']*x[layout['global_']]
                source[:,:,:,i,:]=data.reshape(2,f.nx,ch,f.ny).transpose(1,3,2,0)
            z=np.ascontiguousarray(fftn(source.reshape(f.nx,f.ny,ch,2*n),s=shape,axes=(0,1),workers=4))
            result=np.empty_like(source)
            for cls,h in enumerate(symbols):
                spec=h@z
                field=ifftn(spec,axes=(0,1),workers=4)[:f.nx,:f.ny].reshape(f.nx,f.ny,ch,n,2)
                for i,(_,__,cells) in enumerate(layouts):
                    keep=cells==cls
                    result[keep,:,i,:]=field[keep,:,i,:]
            for i,(layout,sign,_) in enumerate(layouts):
                field=result[:,:,:,i,:]
                field[:,:,:,1]*=-1
                local=field.transpose(3,0,2,1).reshape(-1)
                values=layout['signs']*local[layout['local']]
                np.add.at(y,layout['global_'],values if sign==1 else -values)


def main():
    start=time.monotonic();g=geometry();op=PhaseFaces(g);setup=time.monotonic()-start
    rows=[]
    for kind in ('random','smooth'):
        x=np.memmap(native/(kind+'.bin'),complex,'r');y=np.zeros(len(x),complex)
        start=time.monotonic();op.apply(x,y);elapsed=time.monotonic()-start
        y.tofile(dest/(kind+'.planar'))
        rows.append(dict(current=kind,fft_s=elapsed))
    r=dict(setup_s=setup,bytes=op.symbol_bytes,times=rows);print(r,flush=True)
    (here/'faces.json').write_text(json.dumps(r,indent=2)+'\n')
if __name__=='__main__':main()

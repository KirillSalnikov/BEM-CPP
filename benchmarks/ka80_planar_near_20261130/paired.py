"""Persistent face symbols and a concurrently calculated FP64 signed near correction."""
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from baseline import project
from surface import geo,work,native,here,geometry,kernel,symbol,action

class CpuNear:
    def __init__(self,assets):
        self.assets=assets
        self.range_assets=assets
        self.geometry=geometry()
        self.faces=[]
        limits=np.fromfile(assets/'signed_limits',np.int32)
        canonical={}
        for i,indices in enumerate(self.geometry.faces):
            u,_,v=self.geometry.axes(i,i)
            layout=self.geometry.layout(i,u,v)
            face=layout['face'];k=int(limits[i])
            mask=np.fromfile(assets/f'signed_mask{i}',np.uint8).reshape((2*k+1,)*2)
            offsets=np.argwhere(mask)-k
            axes=np.stack((face.transverse,face.common))
            gram=tuple(np.round((axes@axes.T).ravel(),12))
            orientation=int(np.sign(np.dot(np.cross(*axes),face.normal)))
            key=(face.nx,face.ny,face.patterns,gram,mask.tobytes())
            if key not in canonical:
                h=symbol(face,offsets,kernel(self.geometry,face,offsets))
                canonical[key]=(h,orientation,face)
                sign=1
            else:
                h,original,representative=canonical[key]
                sign=orientation*original
                probes=np.unique(np.r_[0,len(offsets)//2,len(offsets)-1,np.arange(0,len(offsets),127)])
                a=kernel(self.geometry,face,offsets[probes])
                b=kernel(self.geometry,representative,offsets[probes])
                if np.linalg.norm(a-sign*b)>1.e-11*np.linalg.norm(a):
                    raise ArithmeticError('non-congruent face symbol')
            self.faces.append((h,layout,sign))
        self.symbol_bytes=sum(h.nbytes for h,_,_ in canonical.values())

    def apply_fft(self,x,y):
        for h,layout,sign in self.faces:action(h,layout,x,y,sign)

    def apply(self,binary,source):
        start=time.monotonic()
        x=np.memmap(source,np.complex128,'r')
        if x.shape!=(self.geometry.N,):raise ValueError('incomplete current')
        y=np.zeros_like(x,subok=False)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='16',OMP_PLACES='cores',OMP_PROC_BIND='spread')
        with tempfile.TemporaryDirectory(dir=self.assets) as temp:
            path=Path(temp)/'remainder'
            with subprocess.Popen([binary,geo,self.range_assets,source,self.range_assets/'range_order',path,'cpu_project'],
                                  stdout=subprocess.PIPE,text=True,env=env) as worker:
                t=time.monotonic()
                self.apply_fft(x,y)
                planar_s=time.monotonic()-t
                output,_=worker.communicate()
                if worker.returncode:raise RuntimeError(('correction failed',worker.returncode))
            y+=np.memmap(path,np.complex128,'r')
        return y,dict(direct_kernel_s=float(output.strip()),planar_fft_s=planar_s,
                      from_current_to_projected_vector_s=time.monotonic()-start)

def main(direct,anchor):
    t=time.monotonic();op=CpuNear(work);setup=time.monotonic()-t
    order=np.fromfile(work/'range_order',np.int32)
    truth=project(work/'baseline/all.fields',order)
    out=[]
    for binary in (direct,anchor,anchor,direct):
        y,timing=op.apply(binary,native/'smooth.bin')
        rel=float(np.linalg.norm(y-truth)/np.linalg.norm(truth))
        if not np.isfinite(rel) or rel>1.e-11:raise ArithmeticError((binary,rel))
        row=dict(kernel=binary.name,full_equations=len(truth),relative_to_native_near=rel,**timing)
        print(row,flush=True);out.append(row)
        (here/'paired.json').write_text(json.dumps(dict(prepare_s=setup,symbol_bytes=op.symbol_bytes,
                includes_current_read_charge_fill_projection_and_output_transfer=True,runs=out),indent=2)+'\n')
if __name__=='__main__':main(*map(Path,sys.argv[1:]))

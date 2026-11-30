"""Time exact same native lists and all directional coefficients at each occupied level."""
import argparse
import ctypes as ct
import json
import time
from pathlib import Path
import sys
import numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'ka80_far_tree_20261130'))
from hierarchy import Tree,vector

def load(path):
    lib=ct.CDLL(str(path));fn=lib.spectrum_m2l
    fn.argtypes=[ct.c_int]*5+[ct.c_void_p]*6;fn.restype=ct.c_int
    return fn

def run(a):
    fast=load(a.library);rows=[]
    for medium in ('ext','int'):
        tree=Tree(a.tree,medium)
        for dep in (6,5,4,3):
            _,d,_,center,_,ptr,src,idx,c=tree.levels[dep]
            rng=np.random.default_rng(dep+821)
            n=len(center);x=np.empty((n,6,len(d)),complex)
            for start in range(0,n,32):
                view=x[start:start+32].view(float);rng.standard_normal(view.shape,out=view)
            ref=np.empty_like(x);out=np.empty_like(x)
            timings={k:[] for k in ('original',*map(str,a.tiles))}
            errors={}
            for tile in [0,*a.tiles,*reversed(a.tiles),0]:
                original=tile==0
                dest=ref if original else out
                pointers=[vector(t) for t in (ptr,src,idx,c,x,dest)]
                start=time.monotonic()
                if original:tree.lib.m2l(n,len(d),6,64,*pointers)
                elif fast(n,len(d),6,tile,len(c),*pointers)!=0:raise ValueError('native M2L setup failed')
                timings['original' if original else str(tile)].append(time.monotonic()-start)
                if not original and tile not in errors:
                    sq=total=0.
                    for j in range(0,n,32):
                        seg=slice(j,j+32);v=out[seg]-ref[seg];sq+=np.vdot(v,v).real
                        total+=np.vdot(ref[seg],ref[seg]).real
                    errors[tile]=float(np.sqrt(sq/total))
                    if not errors[tile]<2e-14:raise ArithmeticError(errors)
            row=dict(medium=medium,level=dep,nodes=n,directions=len(d),links=len(src),kernels=len(c),
                     errors=errors,times=timings);rows.append(row)
            print(row,flush=True);a.output.write_text(json.dumps(rows,indent=2)+'\n')
            del ref,out,x
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('tree','library','output'):p.add_argument(k,type=Path)
    p.add_argument('--tiles',type=int,nargs='+',default=[32,128]);run(p.parse_args())

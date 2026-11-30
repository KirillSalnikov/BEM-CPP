"""Native multilevel angular translations on a CPU with the same level lists and quadrature."""
import ctypes as ct
from pathlib import Path
import sys,time,os
from angular import half
import numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'ka80_leaf_phases_20261130'))
from layout import quadrature


def vector(a):
    if not a.flags.c_contiguous:raise ValueError('C-contiguous input required')
    return a.ctypes.data_as(ct.c_void_p)


class Tree:
    def __init__(self,path,medium,tile=64):
        self.path=path;self.tile=tile;self.fast_link=os.getenv("BEM_FAR_HALF_LINK","0")=="1"
        self.lib=ct.CDLL(str(path/'transfer.so'))
        self.lib.m2l.argtypes=[ct.c_int]*4+[ct.c_void_p]*6
        self.lib.m2l.restype=None
        self.lib.correction.argtypes=[ct.c_int,ct.c_double]+[ct.c_void_p]*5
        self.lib.correction.restype=None
        self.k,self.orders=(80.,[50,50,23,16]) if medium=='ext' else (80.*1.3116,[60,60,26,19])
        self.levels={}
        self.links={}
        for dep,p in zip(range(3,7),self.orders):
            def load(name,dtype):return np.memmap(path/f'd{dep}_{name}',dtype,'r')
            center=load('center',float).reshape(-1,3)
            dirs,w=quadrature(p)
            self.levels[dep]=(p,dirs,w,center,load('parent',np.int32),load('ptr',np.int32),
                              load('src',np.int32),load('index',np.int32),load(medium,complex).reshape(-1,len(dirs)))
            if dep==3:continue
            coarse,dc,wc,cc=self.levels[dep-1][:4];parent=self.levels[dep][4]
            # Octant translations repeat across many nodes. Preserve each native floating-point displacement.
            shift,ids=np.unique(center-cc[parent],axis=0,return_inverse=True)
            phases=np.exp(-1j*self.k*(shift@dc.T))
            if p!=coarse:
                def interp(key,factor):return np.fromfile(path/f'interp{p}_{key}',float).reshape(factor*(coarse+1),factor*(p+1))
                matrices=(interp('te',1),interp('to',1),interp('pe',2),interp('po',2))
            else:matrices=None
            self.links[dep]=(parent,phases,ids,matrices)

    def transfer(self,dep,child,parent_values,down):
        parent,ph,ids,mats=self.links[dep]
        p,_,wf=self.levels[dep][:3];pc,_,wc=self.levels[dep-1][:3]
        nc=child.shape[1]
        for first in range(0,len(child),24):
            ix=slice(first,min(first+24,len(child)))
            shift=ph[ids[ix],None,:]
            if down:
                x=parent_values[parent[ix]]*shift.conj()
                if mats is None:child[ix]+=x;continue
                te,to,pe,po=mats
                x=(x*wc).reshape(-1,nc,pc+1,2*(pc+1))
                result=half(x,te,to,pe,po,True) if self.fast_link else te.T@x@pe+to.T@x@po
                child[ix]+=result.reshape(len(x),nc,-1)/wf
            else:
                x=child[ix]
                if mats is not None:
                    te,to,pe,po=mats
                    x=x.reshape(-1,nc,p+1,2*(p+1))
                    x=(half(x,te,to,pe,po,False) if self.fast_link else te@x@pe.T+to@x@po.T).reshape(len(x),nc,-1)
                part=shift*x
                # Each group contains the children of a single parent.
                pp=parent[ix];starts=np.r_[0,np.flatnonzero(pp[1:]!=pp[:-1])+1]
                groups=pp[starts]
                if len(np.unique(groups))==len(groups):parent_values[groups]+=np.add.reduceat(part,starts,axis=0)
                else:np.add.at(parent_values,pp,part)

    def apply(self,leaf):
        if not leaf.flags.c_contiguous:raise ValueError('leaf layout')
        local={};timings={};x=leaf
        for dep in (6,5,4,3):
            _,d,_,center,_,ptr,src,index,coeff=self.levels[dep]
            y=np.empty_like(x)
            t=time.monotonic()
            self.lib.m2l(len(x),len(d),x.shape[1],self.tile,*map(vector,(ptr,src,index,coeff,x,y)))
            timings[f'm2l_{dep}']=time.monotonic()-t;local[dep]=y
            if dep>3:
                _,dc,_,cc=self.levels[dep-1][:4];z=np.zeros((len(cc),x.shape[1],len(dc)),complex)
                t=time.monotonic();self.transfer(dep,x,z,False);timings[f'up_{dep}']=time.monotonic()-t;x=z
        for dep in (4,5,6):
            t=time.monotonic();self.transfer(dep,local[dep],local.pop(dep-1),True);timings[f'down_{dep}']=time.monotonic()-t
        return local[6],timings

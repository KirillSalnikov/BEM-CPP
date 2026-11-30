"""Per-node FP64 angular translations using private real BLAS panels."""
import ctypes as ct
import sys
from pathlib import Path

import numpy as np
import scipy.linalg
from threadpoolctl import threadpool_info

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'ka80_far_tree_20261130'))
from hierarchy import vector

class NativeTransfer:
    def __init__(self,tree,library,threads):
        self.threads=threads
        self.native=ct.CDLL(str(library))
        self.apply=self.native.angular_transfer
        self.apply.argtypes=[ct.c_void_p]+[ct.c_int]*6+[ct.c_void_p]*12
        self.apply.restype=None
        # Keep NumPy's BLAS thread count for the rest of the checker.
        lib=next(row for row in threadpool_info() if '/scipy.libs/' in row['filepath'])
        self.blas=ct.CDLL(lib['filepath'])
        self.blas.scipy_openblas_set_num_threads(1)
        self.gemm=ct.cast(self.blas.scipy_cblas_dgemm,ct.c_void_p)
        self.levels={}
        for dep,(parent,ph,ids,mats) in tree.links.items():
            pf,_,wf=tree.levels[dep][:3]
            pc,_,wc=tree.levels[dep-1][:3]
            count=len(tree.levels[dep-1][3])
            ptr=np.r_[0,np.bincount(parent,minlength=count).cumsum()].astype(np.int32)
            children=np.argsort(parent,kind='stable').astype(np.int32)
            for down in (False,True):
                m=[]
                if mats is not None:
                    n,k=pf+1,pc+1
                    for i,mat in enumerate(mats):
                        a=mat if i<2 else mat[:k,:n]
                        m.append(np.ascontiguousarray(a.T if down else a))
                else:m=[None]*4
                self.levels[dep,down]=(count,pf+1,pc+1,[ptr,children,ids.astype(np.int32),ph,wf,wc,*m])

    def __call__(self,dep,child,parent_values,down):
        n,p,pc,arrays=self.levels[dep,down]
        self.apply(self.gemm,n,child.shape[1],p,pc,int(down),self.threads,
                   *(vector(a) if a is not None else None for a in arrays),vector(child),vector(parent_values))

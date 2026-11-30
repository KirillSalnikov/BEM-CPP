"""Complete FP64 Muller check: parent-wise angular transfer and tiled SIMD M2L."""
import argparse
import ctypes as ct
import os
from pathlib import Path
import sys
import tempfile

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'ka80_angular_transfer_20261130'))
from angular_service import NativeTransfer,Strict,back_near_symbols,stream

class VectorM2L:
    def __init__(self,tree,library):
        self.lib=ct.CDLL(str(library))
        self.kernel=self.lib.spectrum_m2l
        self.kernel.argtypes=[ct.c_int]*5+[ct.c_void_p]*6
        self.kernel.restype=ct.c_int
        self.kernel_counts={level[-1].ctypes.data:len(level[-1]) for level in tree.levels.values()}

    def __call__(self,n,count,channels,unused_tile,ptr,src,index,coeff,x,y):
        num_coeff=self.kernel_counts[coeff.value]
        if self.kernel(n,count,channels,128,num_coeff,ptr,src,index,coeff,x,y):
            raise ValueError('invalid vector M2L arguments')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('socket','binary','leaf_tree','far_tree'):p.add_argument(name,type=Path)
    args=p.parse_args()
    op=Strict(args.far_tree,args.leaf_tree,args.binary)
    for medium in op.far:
        tree=medium.tree
        tree.transfer=NativeTransfer(tree,Path(os.environ['BEM_CPU_ANGULAR_LIBRARY']),int(os.environ['OMP_NUM_THREADS']))
        tree.lib.m2l=VectorM2L(tree,Path(os.environ['BEM_CPU_M2L_LIBRARY']))
    size=back_near_symbols(op.near,tempfile.gettempdir())
    print(f'Native angular transfer and vector M2L; file-backed symbols {size}',flush=True)
    stream(args.socket,op.apply,0x42454d5354524331)

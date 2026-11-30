import argparse
import os
from pathlib import Path
import sys
import tempfile
from tangent import install

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'ka80_m2l_20261130'))
from vector_service import NativeTransfer,VectorM2L,Strict,back_near_symbols,stream

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('socket','binary','leaf_tree','far_tree'):p.add_argument(name,type=Path)
    a=p.parse_args()
    op=Strict(a.far_tree,a.leaf_tree,a.binary)
    for medium in op.far:
        tree=medium.tree
        tree.transfer=NativeTransfer(tree,Path(os.environ['BEM_CPU_ANGULAR_LIBRARY']),int(os.environ['OMP_NUM_THREADS']))
        tree.lib.m2l=VectorM2L(tree,Path(os.environ['BEM_CPU_M2L_LIBRARY']))
    install(op,Path(os.environ['BEM_CPU_TANGENT_LIBRARY']))
    size=back_near_symbols(op.near,tempfile.gettempdir())
    print(f'Tangential leaf maps; file-backed symbols {size}',flush=True)
    stream(a.socket,op.apply,0x42454d5354524331)

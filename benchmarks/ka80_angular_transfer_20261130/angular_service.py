"""Full FP64 checker with native per-parent transfers and file-backed near symbols."""
import argparse
import os
import sys
import tempfile
from pathlib import Path

from native import NativeTransfer,here
sys.path.insert(0,str(here.parent/'ka80_compact_strict_20261130'))
from backed_service import Strict,back_near_symbols,stream

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('socket','binary','leaf_tree','far_tree'):p.add_argument(n,type=Path)
    args=p.parse_args()
    op=Strict(args.far_tree,args.leaf_tree,args.binary)
    library=Path(os.environ['BEM_CPU_ANGULAR_LIBRARY'])
    for medium in op.far:
        medium.tree.transfer=NativeTransfer(medium.tree,library,int(os.environ['OMP_NUM_THREADS']))
    size=back_near_symbols(op.near,tempfile.gettempdir())
    print(f'Native per-parent FP64 transfer; file-backed symbols {size}',flush=True)
    stream(args.socket,op.apply,0x42454d5354524331)

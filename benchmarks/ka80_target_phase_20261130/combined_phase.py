"""Full host near field with four target-dependent planar stencils."""
import json
import sys
import time
from pathlib import Path

import numpy as np
from faces import PhaseFaces
from phase import dest,work,assets,here,native
from surface import geometry
from baseline import project
from edge import Edges
from paired import CpuNear


class PhaseNear(CpuNear):
    def __init__(self,tree):
        self.geometry=geometry()
        self.assets=work
        self.range_assets=dest
        self.planar=PhaseFaces(self.geometry)
        selected=assets/'w24d22guard'
        masks=np.fromfile(selected/'mask',np.uint8).reshape(4,24,24,45).astype(bool)
        self.edges=Edges(self.geometry,tree,24,22,masks=masks)
        for name,array in [('edge_t',self.edges.mt),('edge_s',self.edges.ms),
                           ('row_t',self.edges.rt),('row_s',self.edges.rs),('family',self.edges.family)]:
            if not np.array_equal(np.fromfile(selected/name,array.dtype),array.ravel()):
                raise ValueError(f'incompatible edge metadata in {name}')
        self.symbol_bytes=self.planar.symbol_bytes+self.edges.symbol_bytes

    def apply_fft(self,x,y):
        self.planar.apply(x,y)
        self.edges.apply(x,y)


def main(tree,binary):
    t=time.monotonic()
    op=PhaseNear(tree)
    report=dict(setup_s=time.monotonic()-t,symbol_bytes=op.symbol_bytes,runs=[])
    order=np.fromfile(work/'range_order',np.int32)
    for name in ('smooth','random','random','smooth'):
        y,timing=op.apply(binary,native/(name+'.bin'))
        reference=project(work/'baseline'/('random.fields' if name=='random' else 'all.fields'),order)
        rel=float(np.linalg.norm(y-reference)/np.linalg.norm(reference))
        if not rel<1.e-11:raise ArithmeticError((name,rel))
        row=dict(current=name,near_relative_l2=rel,**timing)
        report['runs'].append(row)
        print(row,flush=True)
        (here/'combined.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main(*map(Path,sys.argv[1:]))

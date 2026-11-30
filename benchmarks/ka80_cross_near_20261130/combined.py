"""End-to-end simultaneous face FFT, edge FFT and direct signed remainder on the host."""
import json
import sys
import time
from pathlib import Path

import numpy as np
from edge import Edges,assets,here
from paired import CpuNear
from baseline import project
from surface import work,native


class EdgeNear(CpuNear):
    def __init__(self,tree,w,d,variant="opt"):
        super().__init__(work)
        self.range_assets=assets/f'w{w}d{d}{variant}'
        masks=np.fromfile(self.range_assets/'mask',np.uint8).reshape(4,w,w,2*d+1).astype(bool)
        self.edges=Edges(self.geometry,tree,w,d,masks=masks)
        # Bind FFT cell membership to the exact schedule prepared for this calculation.
        for name,expected,dtype in (('edge_t',self.edges.mt,np.int16),('edge_s',self.edges.ms,np.int16),
                                     ('row_t',self.edges.rt,np.int8),('row_s',self.edges.rs,np.int8),
                                     ('family',self.edges.family,np.int8)):
            got=np.fromfile(self.range_assets/name,dtype).reshape(expected.shape)
            if not np.array_equal(expected,got):raise ValueError(('different edge membership',name))
        self.symbol_bytes+=self.edges.symbol_bytes

    def apply_fft(self,x,y):
        super().apply_fft(x,y)
        self.edges.apply(x,y)


def main(tree,binary,w,d,variant="opt"):
    start=time.monotonic();op=EdgeNear(tree,w,d,variant);setup=time.monotonic()-start
    order=np.fromfile(work/'range_order',np.int32)
    names=('smooth','random')
    truths={name:project(work/'baseline'/('all.fields' if name=='smooth' else name+'.fields'),order) for name in names}
    results=[]
    for name in ('smooth','random','random','smooth'):
        y,timing=op.apply(binary,native/(name+'.bin'))
        diff=y-truths[name]
        full=np.memmap(native/('current_depth6_'+name+'.bin'),complex,'r')
        rel=float(np.linalg.norm(diff)/np.linalg.norm(truths[name]))
        rec=dict(current=name,near_relative_l2=rel,near_difference_over_native_full_norm=float(np.linalg.norm(diff)/np.linalg.norm(full)),**timing)
        results.append(rec);print(rec,flush=True)
        (here/f'combined_w{w}d{d}{variant}.json').write_text(json.dumps(dict(setup_s=setup,symbol_bytes=op.symbol_bytes,full_equations=len(y),runs=results),indent=2)+'\n')
        if not np.isfinite(rel) or rel>1.e-10:raise ArithmeticError(rec)
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),*sys.argv[5:])

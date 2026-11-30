"""Select a common frequency-domain stencil for each rigidly equivalent edge family."""
import json,sys
from pathlib import Path
import numpy as np
from edge import here,assets

def main():
    w,d=40,48
    array=np.fromfile(assets/'w40d48/counts',np.int64).reshape(4,w,w,2*d+1,2)
    total=int(array[...,1].sum())
    if total!=22110564064:raise ArithmeticError(('native cross pairs outside training window',total))
    result=[]
    for u in (12,16,20,24,28,32):
        trimmed=array[:,:u,:u]
        useful=trimmed[...,1]*2>trimmed[...,0]
        nz=np.nonzero(useful)
        v=int(abs(nz[-1]-d).max())
        if not len(nz[0]):continue
        sub=trimmed[:,:,:,d-v:d+v+1,:];mask=useful[:,:,:,d-v:d+v+1]
        selected=int(sub[...,1][mask].sum())
        added=int((sub[...,0]-sub[...,1])[mask].sum())
        newtotal=38244154688-selected+added
        folder=assets/f'w{u}d{v}opt';folder.mkdir(exist_ok=True)
        mask.astype(np.uint8).tofile(folder/'mask')
        result.append(dict(w=u,d=v,selected_native=selected,negative_extra=added,
                           remaining_direct=newtotal,net_fraction_cross_removed=(selected-added)/total))
    print(result,flush=True);(here/'selection.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()

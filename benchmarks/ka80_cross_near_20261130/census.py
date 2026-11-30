"""Enumerate cross-face leaf interactions and record cluster separation and group sizes."""
import json,sys
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
prev=here.parent/'ka80_planar_near_20261130'
sys.path.insert(0,str(prev))
from surface import work,geo
def main(tree):
    leaf,ptr,col=[np.fromfile(tree/name,np.int32) for name in ('leaf','ptr','col')]
    face=np.repeat(np.fromfile(work/'triangle_cells',np.int32).reshape(-1,3)[:,0],7)
    ids=leaf*8+face
    p=np.memmap(geo/'points.bin',float,'r').reshape(-1,3)
    m=(len(ptr)-1)*8
    count=np.bincount(ids,minlength=m)
    low=np.full((m,3),np.inf)
    high=-low
    for i in range(3):
        np.minimum.at(low[:,i],ids,p[:,i]);np.maximum.at(high[:,i],ids,p[:,i])
    c=(low[count>0]+high[count>0])/2
    centers=np.zeros_like(low);centers[count>0]=c
    radii=np.zeros(m);np.maximum.at(radii,ids,np.linalg.norm(p-centers[ids],axis=1))
    rows=np.repeat(np.arange(len(ptr)-1),np.diff(ptr))
    targets=[];sources=[]
    for a in range(8):
        for b in range(8):
            if a==b:continue
            t=8*rows+a;s=8*col+b
            mask=(count[t]*count[s])>0
            targets.append(t[mask]);sources.append(s[mask])
    t=np.concatenate(targets);s=np.concatenate(sources)
    distance=np.linalg.norm(centers[t]-centers[s],axis=1)
    ratio=(radii[t]+radii[s])/distance
    cost=count[t]*count[s]
    total=int(sum(cost))
    assert total==22110564064
    print('cross groups',len(t),'active source/target groups',len(np.unique(t)))
    print([(r,int(np.sum(cost[ratio<r])),float(np.mean(ratio<r))) for r in (.3,.4,.5,.6,.7,.8,1,1.5)])
    print('weighted group population',[(q,np.quantile(count[t],q)) for q in (0,.25,.5,.75,.9,1)])
    data=dict(groups=len(t),active=len(np.unique(t)),points_touched=int(count[np.unique(t)].sum()),total=total)
    (here/'census.json').write_text(json.dumps(data,indent=2)+'\n')
    dest=Path('/tmp/bem80-cross-1130');dest.mkdir(exist_ok=True)
    np.savez(dest/'cross.npz',t=t,s=s,ids=ids,count=count,centers=centers,radii=radii,ratio=ratio)
if __name__=='__main__':main(Path(sys.argv[1]))

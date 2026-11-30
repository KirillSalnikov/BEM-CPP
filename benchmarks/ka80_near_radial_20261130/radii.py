"""Distances of same-face quadrature pairs on the exact native prism lattice."""
import os,sys,json
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'ka80_planar_near_20261130'))
from surface import geometry,work
dest=Path(os.environ.get('BEM_RADIAL_ASSETS','/tmp/bem80-near-radial'))


def main():
    g=geometry();centers=[]
    for i in (0,2,6):
        u,_,v=g.axes(i,i)
        f=g.layout(i,u,v)['face'];a=np.stack((u,v))
        pq=np.vstack([np.asarray(g.fixture['patterns'][p]['points'])@a for p in f.patterns])
        delta=(pq[:,None,:]-pq).reshape(-1,3)
        steps=np.array(np.meshgrid(np.arange(-55,56),np.arange(-55,56),indexing='ij')).reshape(2,-1).T
        ds=(steps@a)[:,None,:]+delta
        r2=np.sum(ds*ds,axis=-1).ravel()
        r2=np.unique(np.rint(r2[(r2>=.002)&(r2<.056)]*1e11).astype(np.int64))/1e11
        centers.extend(r2);print(i,len(r2),flush=True)
    centers=np.unique(centers)
    for bits in (14,16,18,20):
        labels=(centers*2**bits/.0625).astype(int)
        sizes=np.bincount(labels,minlength=2**bits)
        print(bits,len(centers),np.count_nonzero(sizes),np.max(sizes),np.quantile(sizes[sizes>0],[.5,.99]),flush=True)
    centers.tofile(dest/'centers')
    normals=np.memmap(g.directory/'normals.bin',float,'r').reshape(-1,3)
    face=np.array([normals[t[0]] for t in g.faces])
    tangent=[]
    for v in face:
        a=np.eye(3)[np.argmin(abs(v))];a-=v*np.dot(a,v);a/=np.linalg.norm(a)
        tangent.append([a,np.cross(v,a)])
    np.asarray(tangent).tofile(dest/'axes')
if __name__=='__main__':main()

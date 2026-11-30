"""Factor native leaf phases into a translated face lattice and a leaf shift."""
import functools,json,sys,subprocess,tempfile
from pathlib import Path
import numpy as np

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'ka80_planar_near_20261130'))
from surface import geometry,work


def layouts(tree):
    g=geometry()
    xyz=g.points.reshape(-1,3)
    leaf=np.fromfile(tree/'leaf',np.int32)
    grid=np.fromfile(tree/'grid',np.int32).reshape(-1,3)
    low=xyz.min(axis=0);high=xyz.max(axis=0)
    width=(high-low).max()*1.001/64
    centers=np.broadcast_to((low+high)*.5,grid.shape).copy()
    half=width*32
    for bit in reversed(range(6)):
        half*=.5
        centers+=np.where((grid>>bit)&1,half,-half)
    if np.max(abs(xyz-centers[leaf]))>width*.500000001:
        raise ValueError('points outside their native leaves')
    cells=np.fromfile(work/'triangle_cells',np.int32).reshape(-1,3)
    result=[]
    for face,tris in enumerate(g.faces):
        u,_,v=g.axes(face,face)
        f=g.layout(face,u,v)['face']
        ids=(7*tris[:,None]+np.arange(7)).ravel()
        members=leaf[ids]
        leaves,owner=np.unique(members,return_inverse=True)
        cell=np.repeat(cells[tris,1:],7,axis=0)
        anchor=np.full((len(leaves),2),2**30,np.int32)
        np.minimum.at(anchor,owner,cell)
        base=f.origin+anchor@np.stack((u,v))
        delta=xyz[ids]-base[owner]
        # Group points by coordinates, retaining one actual FP64 displacement for each group.
        key=np.rint(delta*1.e10).astype(np.int64)
        _,first,slots=np.unique(key.view('V24').ravel(),return_index=True,return_inverse=True)
        relative=delta[first].copy()
        # Fit the physical translation for each patch, eliminating drift from rounded lattice axes.
        for _ in range(3):
            for labels,coordinates,count in ((owner,base,len(base)),(slots,relative,len(relative))):
                residual=xyz[ids]-(base[owner]+relative[slots])
                n=np.bincount(labels,minlength=count)
                coordinates+=np.column_stack([np.bincount(labels,weights=r,minlength=count)/n for r in residual.T])
        err=np.max(np.linalg.norm(xyz[ids]-(base[owner]+relative[slots]),axis=1))
        if err>1.e-13:raise ValueError(('lattice displacement',face,err))
        width_slots=len(relative)
        address=owner*width_slots+slots
        if len(np.unique(address))!=len(ids):raise ValueError('repeated quadrature point in a leaf slot')
        result.append(dict(face=face,indices=ids.astype(np.int32),leaves=leaves,owner=owner.astype(np.int32),
                           slots=slots.astype(np.int32),relative=relative,shifts=base-centers[leaves],
                           max_coordinate_error=err))
    return xyz,leaf,centers,result


@functools.cache
def quadrature(p):
    with tempfile.TemporaryDirectory() as tmp:
        exe=Path(tmp)/'quad';out=Path(tmp)/'angles'
        subprocess.run(['g++','-O2','-I',here.parents[1]/'src',here/'quadrature.cpp','-o',exe],check=True)
        subprocess.run([exe,str(p),out],check=True,stdout=subprocess.DEVNULL)
        data=np.fromfile(out,float)
    l=2*(p+1)**2
    return data[:3*l].reshape(l,3),data[3*l:]


def directions(p):
    return quadrature(p)[0]


if __name__=='__main__':
    xyz,leaf,centers,faces=layouts(Path(sys.argv[1]))
    rows=[dict(face=f['face'],leaves=len(f['leaves']),points=len(f['indices']),slots=len(f['relative']),
               max_coordinate_error=f['max_coordinate_error']) for f in faces]
    (here/'layout.json').write_text(json.dumps(rows,indent=2)+'\n');print(rows)

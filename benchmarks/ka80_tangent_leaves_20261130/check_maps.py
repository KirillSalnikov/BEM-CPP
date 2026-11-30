"""Check both contractions against explicit six Cartesian derivatives per current."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import numpy as np
from tangent import mixed_weights,ptr,frames_for

def check(library):
    lib=ct.CDLL(str(library))
    fn=lib.test_directions;fn.argtypes=[ct.c_int]*3+[ct.c_void_p]*5;fn.restype=None
    rng=np.random.default_rng(22023)
    def z(shape):return rng.normal(size=shape)+1j*rng.normal(size=shape)
    rows=[]
    for interior in (False,True):
        k=80*(1.3116 if interior else 1)
        n=5;D=29
        d=rng.normal(size=(D,3));d/=np.linalg.norm(d,axis=1)[:,None]
        w=rng.uniform(.01,.1,D);norm=rng.normal(size=3);norm/=np.linalg.norm(norm)
        _,frames=frames_for([[0]],norm[None,:]);f=frames[0]
        leaves=np.array([8,3,9,1,6],np.int32)
        loc=z((10,6,D));shift=z((D,11))[:,2:n+2]
        mix=mixed_weights(d,w,k,f,interior)
        out=np.empty((D,n,4),complex)
        fn(n,D,shift.strides[0]//16,ptr(leaves),ct.c_void_p(shift.ctypes.data),ptr(mix),ptr(loc),ptr(out))
        # Each original Cartesian derivative follows the worker's xy,xz,yz convention.
        def fields(v):
            dx,dy,dz=d.T[:, :, None]
            x,y,z0=v.transpose(2,0,1)
            q=(1j*k*w/(16*np.pi**2))[:,None]*shift.conj()
            rot=(q*1j*k)[:,:,None]*np.stack([dz*y-dy*z0,dx*z0-dz*x,dy*x-dx*y],axis=2)
            axes=d[:,None,:]
            hess=(-q*k*k)[:,:,None]*(axes*np.sum(axes*v,axis=2)[:,:,None]-np.sum(d*d,axis=1)[:,None,None]*v)
            return rot,hess
        vel=loc[leaves].transpose(2,0,1)
        rj,hj=fields(vel[:,:,:3]);rm,hm=fields(vel[:,:,3:])
        a=(1j/80)*hj+(1.3116**2 if interior else 1.)*rm
        b=rj-(1j/80)*hm
        ref=np.concatenate([a@f.T,b@f.T],axis=2)
        field_error=float(np.linalg.norm(out-ref)/np.linalg.norm(ref))
        pack=lib.pack_source;pack.argtypes=[ct.c_int]*2+[ct.c_void_p]*6;pack.restype=None
        expand=lib.expand_source;expand.argtypes=[ct.c_int]*3+[ct.c_void_p]*5;expand.restype=None
        slots=8
        pairs=rng.permutation(slots*n)[:21].astype(np.int32)
        slot=pairs//n;owner=pairs%n;point=rng.permutation(len(pairs)).astype(np.int32)
        charges=(z((len(point),2,2))@f).reshape(len(point),6)
        packed=np.zeros((slots,n,4),complex)
        pack(len(point),n,*map(ptr,(point,slot,owner,f,charges,packed)))
        phase=z((D,slots))
        compressed=(phase@packed.reshape(slots,-1)).reshape(D,n,4)
        expanded=np.zeros_like(loc)
        expand(n,D,shift.strides[0]//16,ptr(leaves),ct.c_void_p(shift.ctypes.data),*map(ptr,(f,compressed,expanded)))
        original=np.zeros((slots,n,6),complex);original[slot,owner]=charges[point]
        expected=np.zeros_like(loc)
        expected[leaves]=((phase@original.reshape(slots,-1)).reshape(D,n,6)*shift[:,:,None]).transpose(1,2,0)
        source_error=float(np.linalg.norm(expanded-expected)/np.linalg.norm(expected))
        rows.append(dict(interior=interior,source_relative=source_error,test_field_relative=field_error,
                         relative=max(field_error,source_error)))
    if max(r['relative'] for r in rows)>2e-14:raise ValueError(rows)
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('library',type=Path)
    print(json.dumps(check(p.parse_args().library),indent=2))

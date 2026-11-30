"""Tangential P2M and tested L2P on each planar face; Cartesian six-component tree."""
import ctypes as ct
from pathlib import Path
import time

import numpy as np

def ptr(a):
    if not a.flags.c_contiguous:raise ValueError('non-contiguous coefficient or data buffer')
    return ct.c_void_p(a.ctypes.data)

def frames_for(faces,normals):
    normals=normals.reshape(-1,3)
    tags=np.full(len(normals),-1,np.int32);frames=[]
    for face,triangles in enumerate(faces):
        n=normals[triangles[0]].copy()
        n/=np.linalg.norm(n)
        if np.max(np.linalg.norm(normals[triangles]-n,axis=1))>1.e-11:raise ValueError('nonplanar patch')
        t=np.cross(n,np.eye(3)[np.argmin(abs(n))]);t/=np.linalg.norm(t)
        frames.append([t,np.cross(n,t)]);tags[triangles]=face
    if np.any(tags<0):raise ValueError('missing face')
    return tags,np.ascontiguousarray(frames)

def mixed_weights(d,w,k,frame,interior):
    # Curl is v cross d, so t dot (v cross d) equals v dot (d cross t).
    magnitude=np.sum(d*d,axis=1)[:,None]
    pref=(1j*k/(16*np.pi**2))*w[:,None]
    out=np.empty((len(d),4,6),complex)
    for h,t in enumerate(frame):
        H=(-k*k)*pref*((d@t)[:,None]*d-magnitude*t)
        curl=(1j*k)*pref*np.cross(d,t)
        out[:,h,:3]=(1j/80)*H;out[:,h,3:]=(1.3116**2 if interior else 1.)*curl
        out[:,h+2,:3]=curl;out[:,h+2,3:]=(-1j/80)*H
    return out

class TangentFar:
    def __init__(self,op,lib,frames,tags,interior):
        self.tree=op.tree;self.lib=lib;self.d=op.d;self.centers=op.center
        self.faces=[]
        for face,(a,b,chunks) in enumerate(op.factors):
            frame=frames[face]
            mix=mixed_weights(op.d,op.w,self.tree.k,frame,interior)
            for _,_,slot,owner,point in chunks:
                if any(v.dtype!=np.int32 for v in (slot,owner,point)):raise ValueError('leaf index type')
                if not np.all(tags[point//7]==face):raise ValueError('incorrect face order')
            self.faces.append((frame,mix,a,b,np.ascontiguousarray(a.conj().T),np.ascontiguousarray(b.conj().T),chunks))

    def apply(self,q):
        start=time.monotonic()
        D=len(self.d);moments=np.zeros((len(self.centers),6,D),complex)
        for frame,_,a,b,_,__,chunks in self.faces:
            for leaves,shift,slot,owner,point in chunks:
                n=len(leaves)
                x=np.zeros((b.shape[1],n*4),complex)
                self.lib.pack_source(len(point),n,*map(ptr,(point,slot,owner,frame,q,x)))
                z=a@(b@x)
                self.lib.expand_source(n,D,shift.strides[0]//16,ptr(leaves),ct.c_void_p(shift.ctypes.data),
                                       *map(ptr,(frame,z,moments)))
        up=time.monotonic()-start
        local,spans=self.tree.apply(moments);del moments
        start=time.monotonic()
        fields=np.empty((len(q),4),complex)
        for _,mix,__,b,ah,bh,chunks in self.faces:
            for leaves,shift,slot,owner,point in chunks:
                n=len(leaves);z=np.empty((D,n*4),complex)
                self.lib.test_directions(n,D,shift.strides[0]//16,ptr(leaves),ct.c_void_p(shift.ctypes.data),
                                         *map(ptr,(mix,local,z)))
                out=(bh@(ah@z)).reshape(b.shape[1],n,4);fields[point]=out[slot,owner]
        spans.update(leaf_up_s=up,leaf_down_s=time.monotonic()-start)
        return fields,spans

def install(op,library):
    lib=ct.CDLL(str(library))
    for name,ints,pointers in [('pack_source',2,6),('expand_source',3,5),('test_directions',3,5),('project_tangent',3,7)]:
        fn=getattr(lib,name);fn.argtypes=[ct.c_int]*ints+[ct.c_void_p]*pointers;fn.restype=None
    tags,frames=frames_for(op.near.geometry.faces,op.normals)
    op.far=[TangentFar(f,lib,frames,tags,i) for i,f in enumerate(op.far)]
    def project(nt,n,interior,dof,basis,normal,field,y):
        lib.project_tangent(nt,n,interior,dof,basis,normal,field,y,ptr(tags),ptr(frames))
    # Strict.apply owns the lifetime of each field through this synchronous projection.
    op.lib.project_medium=project

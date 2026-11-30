"""Finite convolutions around the 18 edges, using native rotations and parity maps."""
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
from scipy.fft import fft,ifft,next_fast_len
from contextlib import nullcontext

here=Path(__file__).resolve().parent
prev=here.parent/'ka80_planar_near_20261130'
sys.path.insert(0,str(prev))
from surface import work,geo,native,geometry,ka,ri
from galerkin_cross_fft import derivatives
assets=Path(os.getenv('BEM_CROSS_WORK','/tmp/bem80-cross-1130'))


def strip(g,i,other,u,axis,ref,w):
    layout=g.layout(i,u,axis)
    f=layout['face'];othernormal=g.normals[g.faces[other][0]]
    distance=np.abs((f.origin+(np.arange(f.nx)[:,None]+.5)*u-g.vertices[g.faces[other][0],0])@othernormal)
    selected=np.argsort(distance)[:w]
    if not np.all(np.diff(np.sort(selected))==1):raise ValueError('noncontiguous strip')
    shifts=np.rint((f.origin+selected[:,None]*u-ref)@axis/(axis@axis)).astype(int)
    width=6*len(f.patterns)
    local=layout['local'].reshape(-1,2,6)[:,0,:]
    us=local[:,0]//(f.ny*width);vs=local[:,0]%f.ny
    invert=np.full(f.nx,-1,int);invert[selected]=np.arange(w)
    keep=invert[us]>=0
    ix=invert[us[keep]]
    y=vs[keep]+shifts[ix]
    center=f.origin+selected[:,None]*u-shifts[:,None]*axis
    grad=[];q=[];tests=[]
    for p in f.patterns:
        pattern=g.fixture['patterns'][p];axes=np.stack((u,axis))
        q.append(np.asarray(pattern['points'])@axes)
        b=np.asarray(pattern['weighted_basis'])@axes
        grad.append(b.transpose(0,2,1).reshape(21,6))
        tests.append(np.cross(b,f.normal).transpose(0,2,1).reshape(21,6))
    return dict(face=i,tri=g.faces[i][keep],row=ix,y=y,channel=ix[:,None]*width+(local[keep]//f.ny)%width,
                dof=layout['global_'].reshape(-1,2,6)[keep],sign=layout['signs'].reshape(-1,2,6)[keep],
                centers=center,q=q,b=grad,rot=tests,n=f.normal,width=width,w=w)


def build_symbols(t,s,axis,d,tile,mask=None):
    count=next_fast_len(2*d+tile)
    wt,ws=t['width'],s['width'];ut,us=t['w'],s['w']
    deltas=np.arange(-d,d+1)
    # Each transverse pair is its own 1D kernel; empty axial samples zero-pad it.
    spectra=np.empty((3,count,ut*wt,us*ws),complex)
    for row in range(ut):
        for col in range(us):
            keep=np.ones(len(deltas),bool) if mask is None else mask[row,col]
            if not np.any(keep):
                spectra[:,:,row*wt:(row+1)*wt,col*ws:(col+1)*ws]=0
                continue
            used=deltas[keep]
            offset=(t['centers'][row]-s['centers'][col])+used[:,None]*axis
            data=np.zeros((3,count,wt,ws),complex)
            for a,qt in enumerate(t['q']):
                for b,qs in enumerate(s['q']):
                    r=offset[:,None,None,:]+qt[:,None]-qs[None,:]
                    ge,de,he=derivatives(r,ka);gi,di,hi=derivatives(r,ka*ri)
                    eye=np.eye(3)
                    h=he-hi+(ka**2*ge-(ka*ri)**2*gi)[...,None,None]*eye
                    def project(v,test):
                        z=v.transpose(0,1,3,2,4).reshape(len(used),21,21)
                        return (test.T@z)@s['b'][b]
                    def curl(dv):
                        return np.einsum('...i,i->...',dv,t['n'])[...,None,None]*eye-dv[..., :,None]*t['n']
                    A=slice(6*a,6*a+6);B=slice(6*b,6*b+6);ix=used%count
                    data[0,ix,A,B]=1j/ka*project(h,t['rot'][a])
                    data[1,ix,A,B]=project(curl(de-ri**2*di),t['b'][a])
                    data[2,ix,A,B]=project(curl(de-di),t['b'][a])
            spectra[:,:,row*wt:(row+1)*wt,col*ws:(col+1)*ws]=fft(data,axis=1)
    return spectra


class Edge:
    def __init__(self,g,a,b,w,d,tile,tree,maps,metadata,index,mask,prepare):
        u,v,c=g.axes(a,b);ref=g.vertices[g.faces[a][0],0]
        self.t=strip(g,a,b,u,c,ref,w)
        self.s=strip(g,b,a,v,c,ref,w)
        self.tile=tile;self.d=d
        self.symbols=build_symbols(self.t,self.s,c,d,tile,mask) if prepare else None
        self.count=next_fast_len(2*d+tile)
        self.images=[]
        # Map the canonical strip's local BDM DOFs to each physical edge.
        # The source-current maps and tested-equation maps differ under reflection.
        for h in range(2 if max(a,b)>=6 else 1):
            ti=self.t['tri'].copy();si=self.s['tri'].copy()
            td=self.t['dof'].copy();sd=self.s['dof'].copy()
            ts=self.t['sign'].copy();ss=self.s['sign'].copy()
            def move(gen):
                nonlocal ti,si,td,sd,ts,ss
                ti=maps[gen+'t'][ti];si=maps[gen+'t'][si]
                tm,sg=maps[gen+'b'];ts=ts*sg[td];td=tm[td]
                sm,sg=maps[gen+'x'];ss=ss*sg[sd];sd=sm[sd]
            if h:move('H')
            for k in range(6):
                ft=int(maps['face'][ti[0]]);fs=int(maps['face'][si[0]])
                if np.any(maps['face'][ti]!=ft) or np.any(maps['face'][si]!=fs):
                    raise ArithmeticError('mapped face index inconsistent')
                key=(ft,fs)
                if key in metadata:raise ArithmeticError(('duplicate edge',key))
                metadata[key]=(ti,self.t['y'],self.t['row'],si,self.s['y'],self.s['row'],index)
                self.images.append((td,sd,ts,ss))
                move('R')

    def apply(self,x,y):
        t,s=self.t,self.s;d=self.d;tile=self.tile;nf=self.count
        start=min(t['y'].min(),s['y'].min())
        ty=t['y']-start;sy=s['y']-start
        length=int(max(ty.max(),sy.max())+1)
        chunks=(length+tile-1)//tile
        nt=t['w']*t['width'];ns=s['w']*s['width'];images=len(self.images)
        input_=np.zeros((images,2,ns,chunks*tile+2*d+nf),complex)
        for k,(_,dof,_,sign) in enumerate(self.images):
            for j in range(2):
                input_[k,j,s['channel'],sy[:,None]+d]=x[dof[:,j]]*sign[:,j]
        samples=np.arange(chunks)[:,None]*tile+np.arange(nf)
        z=fft(input_[:,:,:,samples],axis=-1,workers=2).transpose(4,2,0,1,3)
        z=np.ascontiguousarray(z.reshape(nf,ns,-1))
        h,e,m=self.symbols
        # Columns carry edge copies, current type and tile number.
        diag=(h@z).reshape(nf,nt,images,2,chunks)
        cols=z.reshape(nf,ns,images,2,chunks)
        j=np.ascontiguousarray(cols[:,:,:,0,:]).reshape(nf,ns,-1)
        msrc=np.ascontiguousarray(cols[:,:,:,1,:]).reshape(nf,ns,-1)
        diag[:,:,:,0,:]+=(e@msrc).reshape(nf,nt,images,chunks)
        diag[:,:,:,1,:]=(m@j).reshape(nf,nt,images,chunks)-diag[:,:,:,1,:]
        out=ifft(diag,axis=0,workers=2)[d:d+tile].transpose(2,3,1,4,0).reshape(images,2,nt,-1)
        for k,(dof,_,sign,_) in enumerate(self.images):
            for j in range(2):
                np.add.at(y,dof[:,j],sign[:,j]*out[k,j,t['channel'],ty[:,None]])


def load_maps(tree):
    m={}
    for a in ('R','H'):
        for b in ('x','b'):
            m[a+b]=(np.fromfile(tree/(a+b+'.map'),np.int32),np.fromfile(tree/(a+b+'.sign'),np.int8))
        actual=np.memmap(tree/('rot' if a=='R' else 'mirror'),np.int32,'r').reshape(-1,7)//7
        if np.any(actual!=actual[:,:1]):raise ArithmeticError('triangle map')
        m[a+'t']=actual[:,0].copy()
    m['face']=np.fromfile(work/'triangle_cells',np.int32).reshape(-1,3)[:,0].copy()
    return m


class Edges:
    def __init__(self,g,tree,w=12,d=18,tile=24,masks=None,prepare=True):
        self.operators=[];metadata={};maps=load_maps(tree)
        for index,(a,b) in enumerate(((0,1),(1,0),(0,6),(6,0))):
            self.operators.append(Edge(g,a,b,w,d,tile,tree,maps,metadata,index,None if masks is None else masks[index],prepare))
        if len(metadata)!=36:raise ArithmeticError('missing directed edge')
        # The source and target coordinate systems for the reverse edge may
        # differ, so keep their signed stencil conventions independent.
        n=len(maps['face']);sentinel=np.iinfo(np.int16).min
        mt=np.full((n,8),sentinel,np.int16);ms=mt.copy()
        self.rt=np.full((n,8),-1,np.int8);self.rs=self.rt.copy();self.family=np.full((8,8),-1,np.int8)
        for (a,b),(t,ty,tr,s,sy,sr,index) in metadata.items():
            self.rt[t,b]=tr;self.rs[s,a]=sr;self.family[a,b]=index
            if max(abs(ty).max(),abs(sy).max())>=32000:raise ValueError('coordinate too large')
            mt[t,b]=ty;ms[s,a]=sy
        self.mt,self.ms=mt,ms
        total=0
        for (a,b),(t,ty,tr,s,sy,sr,index) in metadata.items():
            self.rt[t,b]=tr;self.rs[s,a]=sr;self.family[a,b]=index
            start=min(ty.min(),sy.min())-d
            end=max(ty.max(),sy.max())+d
            ct=np.bincount(ty-start,minlength=end-start+1)
            cs=np.bincount(sy-start,minlength=end-start+1)
            if masks is None:
                total+=int(ct@np.convolve(cs,np.ones(2*d+1,np.int64),mode='same'))*49
            else:
                sources=[np.bincount(sy[sr==j]-start,minlength=end-start+1) for j in range(w)]
                for i in range(w):
                    targets=np.bincount(ty[tr==i]-start,minlength=end-start+1)
                    for j,bins in enumerate(sources):
                        coeff=masks[index,i,j].astype(np.int64)
                        total+=int(targets@np.convolve(bins,coeff,mode='same'))*49
        self.stencil_pairs=total
        self.symbol_bytes=sum(o.symbols.nbytes for o in self.operators if o.symbols is not None)

    def apply(self,x,y):
        for op in self.operators:op.apply(x,y)


def main(tree,w,d,mode="rect"):
    tag=f'w{w}d{d}'+(mode if mode in ('opt','guard') else '')
    folder=assets/tag;folder.mkdir(parents=True,exist_ok=True)
    masks=np.fromfile(folder/'mask',np.uint8).reshape(4,w,w,2*d+1).astype(bool) if mode in ('opt','guard') else None
    cpu=time.monotonic();ops=Edges(geometry(),tree,w,d,masks=masks,prepare=mode!='geometry');prep=time.monotonic()-cpu
    ops.mt.tofile(folder/'edge_t');ops.ms.tofile(folder/'edge_s')
    ops.rt.tofile(folder/'row_t');ops.rs.tofile(folder/'row_s');ops.family.tofile(folder/'family')
    if mode=='geometry':return
    out=[]
    with nullcontext():
        for kind in ('random','smooth'):
            x=np.memmap(native/(kind+'.bin'),complex,'r')
            y=np.zeros(len(x),complex);t=time.monotonic();ops.apply(x,y);wall=time.monotonic()-t
            y.tofile(folder/(kind+'.edges'));out.append(wall)
    result=dict(w=w,d=d,stencil_pairs=ops.stencil_pairs,preparation_s=prep,application_s=out,symbol_bytes=ops.symbol_bytes)
    print(result,flush=True);(here/f'edge_{tag}.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),*(sys.argv[4:]))

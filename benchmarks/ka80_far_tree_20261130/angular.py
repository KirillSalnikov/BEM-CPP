"""Apply the native tensor-product angular map with even/odd azimuth half grids."""
import numpy as np


def theta(a,x):
    # Each remaining index is an independent RHS for a single real matrix multiplication.
    b,h,p,q=x.shape
    y=np.ascontiguousarray(x.transpose(2,0,1,3))
    z=(a@y.view(float).reshape(p,-1)).view(complex)
    return z.reshape(len(a),b,h,q).transpose(1,2,0,3)


def half(x,te,to,pe,po,down):
    if down:te,to,pe,po=te.T,to.T,pe.T,po.T
    b,h,p,n=x.shape;nf=n//2;nc=pe.shape[0]//2
    u=x[:,:,:,:nf];v=x[:,:,:,nf:]
    # Combine polar/azimuth contractions as matrix multiplies over all leaves and currents.
    y=(u+v).reshape(-1,nf)@pe[:nc,:nf].T
    z=(u-v).reshape(-1,nf)@po[:nc,:nf].T
    even=theta(te,y.reshape(b,h,p,nc));odd=theta(to,z.reshape(b,h,p,nc))
    return np.concatenate((even+odd,even-odd),axis=-1)

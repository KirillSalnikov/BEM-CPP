"""Optional native kernels for contiguous separable spherical-wave packets."""
import ctypes as ct

import numpy as np


class PacketKernels:
    def __init__(self, path):
        self.lib=ct.CDLL(path)
        size,integer,real,pointer=ct.c_size_t,ct.c_int,ct.c_double,ct.c_void_p
        self.lib.bem_field.argtypes=[size,integer,integer,integer]+[pointer]*13
        self.lib.bem_field.restype=real
        self.lib.bem_pack.argtypes=[size,integer,integer,integer]+[real]*5+[pointer]*3
        self.lib.bem_pack.restype=None
        self.lib.bem_normalize.argtypes=[size,integer,pointer]
        self.lib.bem_normalize.restype=real

    def field(self,cache,mode,output):
        p,_,m=mode
        arrays=(cache.radial_index,cache.polar_index,cache.positions,cache.radii,cache.theta,
                cache.phi,cache.j,cache.tangential,cache.radial,cache.y,cache.xt,cache.xp,output)
        return self.lib.bem_field(len(output),p,m,cache.threads,*(a.ctypes.data for a in arrays))

    def encode(self,cache,modes,fields,codes):
        scratch=np.empty_like(fields[0])
        scales=[]
        j=0
        while j<len(modes):
            mode=modes[j]
            scale=cache.fill(mode,scratch)
            if not np.isfinite(scale) or scale<1e-280:
                raise RuntimeError('regular-wave field underflow/nonfinite values in C6 packet')
            dual=j+1<len(modes) and modes[j+1][1:]==mode[1:] and modes[j+1][0]!=mode[0]
            w=codes[1,j]
            d=codes[1,j+1] if dual else 0j
            self.lib.bem_pack(len(scratch),cache.threads,j==0,dual,scale,w.real,w.imag,d.real,d.imag,
                              scratch.ctypes.data,fields[0].ctypes.data,fields[1].ctypes.data)
            scales.extend([scale]*(1+int(dual)))
            j+=1+int(dual)
        combined=np.array([self.lib.bem_normalize(a.size,cache.threads,a.ctypes.data) for a in fields])
        if not np.isfinite(combined).all() or np.any(combined<1e-280):
            raise RuntimeError('invalid combined C6 incident field')
        return np.array(scales),combined

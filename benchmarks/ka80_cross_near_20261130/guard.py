"""Keep the closest cross-edge samples in native physical coordinates."""
import sys
import numpy as np
from edge import assets
def guard(w,d):
    folder=assets/f'w{w}d{d}guard';folder.mkdir(exist_ok=True)
    mask=np.fromfile(assets/f'w{w}d{d}opt/mask',np.uint8).reshape(4,w,w,2*d+1)
    mask[:,:3,:3,d-4:d+5]=0
    mask.tofile(folder/'mask')
if __name__=='__main__':guard(int(sys.argv[1]),int(sys.argv[2]))

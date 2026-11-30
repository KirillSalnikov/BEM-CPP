"""Validate every 48-byte native coefficient triple and compare both correction actions."""
from pathlib import Path
import ctypes as ct,json,sys,time
import numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'ka80_far_tree_20261130'))
from hierarchy import vector
from surface import native

def main(base,far):
    load=lambda path,dtype:np.memmap(path,dtype,'r')
    values=load(native/'near_values.bin',np.uint64).reshape(-1,6);ids=load(base/'correction.ids',np.uint16)
    table=load(base/'correction.values',np.uint64).reshape(-1,6)
    assert len(values)==len(ids)
    for ix in range(0,len(ids),500000):
        s=slice(ix,ix+500000)
        if not np.array_equal(values[s],table[ids[s]]):raise ArithmeticError('dictionary bit mismatch')
    ptr=load(native/'near_rows.bin',np.int32);col=load(native/'near_cols.bin',np.int32)
    old=ct.CDLL(str(far/'transfer.so')).correction;new=ct.CDLL(str(base/'compact.so')).compressed_correction
    old.argtypes=[ct.c_int,ct.c_double]+[ct.c_void_p]*5;new.argtypes=[ct.c_int]+[ct.c_void_p]*6
    old.restype=new.restype=None
    rows=[]
    for name in ('smooth','random'):
        x=load(native/(name+'.bin'),complex);n=len(x)//2
        y=np.empty_like(x,subok=False);z=np.empty_like(y)
        t=time.monotonic();old(n,1.3116,*map(vector,(ptr,col,values,x,y)));told=time.monotonic()-t
        t=time.monotonic();new(n,*map(vector,(ptr,col,ids,table,x,z)));tnew=time.monotonic()-t
        same=np.array_equal(y.view(np.uint64),z.view(np.uint64))
        if not same:raise ArithmeticError('native CSR result differs')
        rows.append(dict(current=name,dense_s=told,compact_s=tnew,identical_output=bool(same)))
    report=dict(entries=len(values),unique=len(table),original_value_bytes=values.nbytes,
                compact_value_bytes=ids.nbytes+table.nbytes,all_coefficient_bits_verified=True,runs=rows)
    print(report);(here/'correction.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main(*map(Path,sys.argv[1:]))

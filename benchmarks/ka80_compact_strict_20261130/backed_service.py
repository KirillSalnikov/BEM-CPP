"""Complete FP64 checker with immutable near-field symbols backed by temporary NVMe files."""
import argparse
import sys
import tempfile
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent / 'ka80_far_tree_20261130'))
from strict import Strict
from service import stream
from symbol_backing import back_near_symbols

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('socket','binary','leaf_tree','far_tree'):
        parser.add_argument(name,type=Path)
    a = parser.parse_args()
    operator = Strict(a.far_tree,a.leaf_tree,a.binary)
    size = back_near_symbols(operator.near,tempfile.gettempdir())
    print(f'File-backed FP64 FFT symbols: {size} bytes',flush=True)
    stream(a.socket,operator.apply,0x42454d5354524331)

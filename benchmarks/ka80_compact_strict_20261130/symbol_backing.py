"""Store immutable complex128 FFT symbols in reclaimable file-backed pages."""
import tempfile
from pathlib import Path

import numpy as np

def backed(array, directory):
    if not array.flags.c_contiguous or array.dtype != np.complex128:
        raise ValueError('unexpected FFT symbol layout')
    with tempfile.TemporaryFile(dir=directory) as file:
        array.tofile(file)
        mapped = np.memmap(file, array.dtype, mode='r', shape=array.shape)
        return mapped

def back_near_symbols(near, directory):
    directory = Path(directory)
    size = 0
    for symbols, _, _ in near.planar.groups.values():
        for i, array in enumerate(symbols):
            symbols[i] = backed(array, directory)
            size += array.nbytes
    for edge in near.edges.operators:
        if edge.symbols is not None:
            edge.symbols = backed(edge.symbols, directory)
            size += edge.symbols.nbytes
    if size != near.symbol_bytes:
        raise ArithmeticError('incomplete FFT symbol backing')
    return size

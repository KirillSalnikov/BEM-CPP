"""Common definitions shared by the independent runs and the comparisons."""

from pathlib import Path
import numpy as np

WAVE = 0.532
ASPECT = 1.6495721976846451
EULER = [13.0, 54.0, 23.0]
THETA = np.linspace(0, 180, 1801)
FIXED = np.linspace(0, 180, 181)
ELEMENTS = ("M11", "M12", "M22", "M33", "M34", "M44")
ROW = [0, 0, 1, 2, 2, 3]
COL = [0, 1, 1, 2, 3, 3]
RESULTS = Path("results")
CASES = {
    # ka, index, final transverse and axial degree, angular order
    "k0.5": (0.5, 1.3116, 14, 18, 10),
    "k2": (2.0, 1.3116, 16, 20, 14),
    "k5": (5.0, 1.3116, 16, 20, 19),
    "k8": (8.0, 1.3116, 18, 24, 24),
    "k12": (12.0, 1.3116, 22, 30, 30),
    "k2abs": (2.0, 1.3116 + 0.05j, 16, 20, 14),
}
LEVELS = [
    (2, 3),
    (4, 6),
    (6, 8),
    (8, 10),
    (10, 13),
    (12, 16),
    (14, 18),
    (16, 20),
    (18, 24),
    (20, 27),
    (22, 30),
]
GRIDS = [(16, 64, 128), (24, 96, 192), (32, 128, 256), (44, 192, 384), (56, 240, 480), (68, 288, 576)]


def grids(name):
    return GRIDS if name == "k2" else GRIDS[2:]


def ldr(m):
    return float((m[-1, 0] - m[-1, 2]) / (m[-1, 0] + m[-1, 2]))


def changes(a, b):
    return abs(a - b) / b[:, :1]

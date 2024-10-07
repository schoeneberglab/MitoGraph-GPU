import os
import numpy as np
from numba import jit, prange
from dataclasses import dataclass, field


@dataclass
class MitoObject:
    filename: str = field(default=None)
    image_data: np.ndarray = field(default=None)
    ox: float = field(default=None)
    oy: float = field(default=None)
    oz: float = field(default=None)
    attributes: list = field(default=None)


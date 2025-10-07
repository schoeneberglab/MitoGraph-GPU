from dataclasses import dataclass, field
from typing import List

@dataclass
class Attribute:
    name: str
    value: float

@dataclass
class MitoObject:
    Type: str = "TIF"
    Folder: str = ""
    FileName: str = ""
    _analyze: bool = False
    _binary_input: bool = False
    Ox: float = 0.0
    Oy: float = 0.0
    Oz: float = 0.0
    _dxy: float = 0.111
    _dz: float = 0.111
    _rad: float = 0.150
    _div_threshold: float = 0.1666667
    _sigmai: float = 1.00
    _sigmaf: float = 1.50
    _dsigma: float = 0.0
    _nsigma: int = 6
    _adaptive_threshold: bool = False
    _nblks: int = 3
    attributes: List[Attribute] = field(default_factory=list)


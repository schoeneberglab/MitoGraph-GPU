import numpy as np
from numba import cuda, jit
from mitopology.mito_object import MitoObject

class Mitopology:
    """ Main class for the Mitopology analysis """
    VERSION = "v0.1"
    def __init__(self):
        self.mito_object = None
        self.file_list = []
        self._check_only = False

        self._rad = 0.15
        self._dxy = -1.0
        self._dz = -1.0

        self._export_graph_files = True
        self._export_image_binary = False
        self._export_image_resampled = False
        self._scale_polydata_before_save = True
        self._export_nodes_label = True
        self._div_threshold = np.float64(5./3.) # 0.166...67
        self._resample = -1.0
        self._improve_skeleton_quality = True
        self._kernel = "SingleCPU"

        self.ssdx_sort = [0, -1, 0, 1, 0, 0, -1, 0, 1, 0, -1, 1, 1, -1, -1, 0, 1, 0, -1, 1, 1, -1, -1, 1, 1, -1]
        self.ssdy_sort = [0, 0, -1, 0, 1, 0, 0, -1, 0, 1, -1, -1, 1, 1, 0, -1, 0, 1, -1, -1, 1, 1, -1, -1, 1, 1]
        self.ssdz_sort = [-1, 0, 0, 0, 0, 1, -1, -1, -1, -1, 0, 0, 0, 0, 1, 1, 1, 1, -1, -1, -1, -1, 1, 1, 1, 1]

    @property
    def kernel(self):
        return self._kernel

    @kernel.setter
    def kernel(self, value):
        assert value in ["SingleCPU", "CPU", "GPU"], "Available kernels: 'SingleCPU', 'CPU', or 'GPU'."
        self._kernel = value

    def run(self):
        """ Runs the main Loop """
        pass

    def setup_mito_object(self, filename):
        """ Setup the MitoObject """
        self.mito_object = MitoObject(filename)

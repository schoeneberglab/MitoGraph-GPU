import numpy as np
from numba import cuda, jit
from mitopology.mito_object import MitoObject

def parse_arguments():
    parser = argparse.ArgumentParser(description="Process MitoGraph arguments.")
    parser.add_argument("-vtk", action="store_true", help="Use VTK input")
    parser.add_argument("-path", type=str, default="", help="Folder path")
    parser.add_argument("-xy", type=float, default=0.0, help="XY pixel size")
    parser.add_argument("-z", type=float, default=0.0, help="Z pixel size")
    parser.add_argument("-rad", type=float, default=0.0, help="Radius")
    parser.add_argument("-scales", nargs=3, type=float, default=[1.00, 1.50, 6], help="Sigmai, Sigmaf, Nsigma values")
    parser.add_argument("-adaptive", type=int, default=None, help="Adaptive threshold with n blocks")
    parser.add_argument("-threshold", type=float, default=0.0, help="Division threshold")
    parser.add_argument("-scale_off", action="store_true", help="Disable scaling polydata")
    parser.add_argument("-graph_off", action="store_true", help="Disable graph export")
    parser.add_argument("-labels_off", action="store_true", help="Disable node labels export")
    parser.add_argument("-checkonly", action="store_true", help="Only check without full processing")
    parser.add_argument("-precision_off", action="store_true", help="Disable precision skeleton quality")
    parser.add_argument("-export_image_resampled", action="store_true", help="Export resampled image")
    parser.add_argument("-export_image_binary", action="store_true", help="Export binary image")
    parser.add_argument("-binary", action="store_true", help="Use binary input")
    parser.add_argument("-resample", type=float, default=0.0, help="Resample value")
    parser.add_argument("-analyze", action="store_true", help="Analyze flag")
    
    return parser.parse_args()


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

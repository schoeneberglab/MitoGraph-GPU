import os
import vtk
import time
import numpy as np
from tqdm import tqdm
from numba import jit, prange, int32, int64
from mitopology.mito_object import MitoObject


class Mitopology:
    """ Main class for the Mitopology analysis """
    VERSION = "v0.1"
    def __init__(self):
        self.mito_object = MitoObject()

        self._rad = 0.15
        self._dxy = -1.0
        self._dz = -1.0

        self._export_graph_files = True
        self._export_image_binary = False
        self._export_image_resampled = False
        self._scale_polydata_before_save = True
        self._export_nodes_label = True
        self._div_threshold = np.float64(5./3.) # 0.166...67
        self._check_only = False
        self._resample = -1.0
        self._improve_skeleton_quality = True

        self.ssdx_sort = [0, -1, 0, 1, 0, 0, -1, 0, 1, 0, -1, 1, 1, -1, -1, 0, 1, 0, -1, 1, 1, -1, -1, 1, 1, -1]
        self.ssdy_sort = [0, 0, -1, 0, 1, 0, 0, -1, 0, 1, -1, -1, 1, 1, 0, -1, 0, 1, -1, -1, 1, 1, -1, -1, 1, 1]
        self.ssdz_sort = [-1, 0, 0, 0, 0, 1, -1, -1, -1, -1, 0, 0, 0, 0, 1, 1, 1, 1, -1, -1, -1, -1, 1, 1, 1, 1]


    def main(self):
        file_list = self.scan_folder_for_extension(self.mito_object.folder, self.mito_object.input_type)

        # Set up spacing values if required
        if self.mito_object.nsigma > 1:
            self.mito_object.dsigma = (self.mito_object.sigmaf - self.mito_object.sigmai) / (
                    self.mito_object.nsigma - 1)
        else:
            self.mito_object._dsigma = self.mito_object.sigmaf

        print("Starting Analysis...")
        print(f"Found {len(file_list)} files to process")

        # Main loop
        for i in tqdm(range(len(file_list)), leave=False, desc="Mitopology Analysis"):
            self.mito_object.attributes = []
            self.mito_object.filename = file_list[i]

            if self._check_only:
                self.ExportDetailedMaxProjection()
            else:
                self.MultiScaleVesselness()
                self.DumpResults()
                self.ExportConfigFile()

            if self.mito_object.analyze:
                self.RunGraphAnalysis(file_list[i])

        print("Analysis Complete!")

    @staticmethod
    def scan_folder_for_extension(root: str, ext: str) -> list:
        file_list = []
        try:
            with os.scandir(root) as entries:
                for entry in entries:
                    if entry.is_file() and entry.name.endswith(ext):
                        file_list.append(os.path.join(root, entry.name))
        except FileNotFoundError:
            return []
        return file_list

    @staticmethod
    def convert16To8bit(image_data):
        scalars = image_data.GetPointData().GetScalars()
        num_tuples = scalars.GetNumberOfTuples()
        new_scalars = vtk.vtkUnsignedCharArray()
        new_scalars.SetNumberOfComponents(1)
        new_scalars.SetNumberOfTuples(num_tuples)

        for i in range(num_tuples):
            value = scalars.GetTuple1(i)
            new_value = int((value / 65535) * 255)  # Convert 16-bit to 8-bit
            new_scalars.SetTuple1(i, new_value)

        new_image_data = vtk.vtkImageData()
        new_image_data.DeepCopy(image_data)
        new_image_data.GetPointData().SetScalars(new_scalars)
        return new_image_data

    @staticmethod
    @jit(parallel=True)
    def max_projection(dimensions, image_data, zi, zf, upper_limit):
        width, height, depth = dimensions
        projection_array = np.zeros((width, height), dtype=np.uint8)

        for x in range(width):
            for y in range(height):
                upper_vproj = lower_vproj = 0
                for z in range(zi, upper_limit):
                    v = image_data[x, y, z]
                    upper_vproj = max(upper_vproj, v)
                for z in range(zf - 8, zf):
                    v = image_data[x, y, z]
                    lower_vproj = max(lower_vproj, v)
                projection_array[x, y] = max(upper_vproj, lower_vproj)

        return projection_array

    @staticmethod
    @jit(parallel=True)
    def find_point(x, y, width):
        return x + y * width

    def DumpResults(self):
        file_path = f"{self.mito_object.filename}.mitograph"

        # Saving network attributes in the individual file
        with open(file_path, "w") as file:
            # Writing attribute names
            for attribute in self.mito_object.attributes:
                file.write(f"{attribute.name}\t")
            file.write("\n")

            # Writing attribute values
            for attribute in self.mito_object.attributes:
                file.write(f"{attribute.value:1.5f}\t")
            file.write("\n")
        print(f"{self.mito_object.filename}\t[done]")

    def ExportConfigFile(self):
        file_path = f"{self.mito_object.folder}/mitograph.config"

        with open(file_path, "w") as f:
            if self.mito_object.adaptive_threshold:
                f.write(f"Mitopology {self.VERSION} [Adaptive Algorithm]\n")
            else:
                f.write(f"MitoGraph {self.VERSION}\n")

            f.write(f"Folder: {self.mito_object.folder}\n")

            if self.mito_object.adaptive_threshold:
                f.write(f"NBlocks: {self.mito_object.nblks}\n")

            f.write(f"Pixel size: -xy {self.mito_object.dxy:.4f}um, -z {self.mito_object.dz:.4f}um\n")
            f.write(f"Average tubule radius: -r {self._rad:.4f}um\n")

            scales = f"-scales {self.mito_object.sigmai:.2f}"
            sigma = self.mito_object.sigmai + self.mito_object.dsigma
            while sigma < self.mito_object.sigmaf + 0.5 * self.mito_object.dsigma:
                scales += f" {sigma:.2f}"
                sigma += self.mito_object.dsigma

            f.write(f"Scales: {scales}\n")
            f.write(f"Post-divergence threshold: -threshold {self._div_threshold:.5f}\n")
            f.write(f"Input type: {self.mito_object.input_type}\n")

            _t = "[True]"
            _f = "[False]"

            f.write(f"Analyze: {_t if self.mito_object.analyze else _f}\n")
            f.write(f"Binary input: {_t if self.mito_object.binary_input else _f}\n")

            now = time.localtime()
            f.write(time.strftime("%c\n", now))

        print(f"{self.mito_object.folder}/mitograph.config [done]")

    @staticmethod
    @jit(parallel=True)
    def find_point(x, y, width):
        return x + y * width

    @staticmethod
    @jit(parallel=True)
    def max_projection(dimensions, image_data):
        width, height, depth = dimensions
        max_projection_array = np.zeros((width, height), dtype=np.uint8)

        for x in range(width):
            for y in range(height):
                vproj = 0
                for z in range(depth):
                    v = image_data[x, y, z]
                    if v > vproj:
                        vproj = v
                max_projection_array[x, y] = vproj

        return max_projection_array

    def ExportMaxProjection(self, Image, FileName):
        dimensions = Image.GetDimensions()

        # Create a numpy array of the image data for numba processing
        sc = Image.GetPointData().GetScalars()
        image_data = np.zeros(dimensions, dtype=np.float32)

        for z in range(dimensions[2]):
            for y in range(dimensions[1]):
                for x in range(dimensions[0]):
                    image_data[x, y, z] = sc.GetComponent(self.find_point(x, y, dimensions[0]), z)

        # Calculate the maximum intensity projection
        max_projection_array = self.max_projection(dimensions, image_data)

        # Create a new VTK image data object to store the max projection
        MaxP = vtk.vtkImageData()
        MaxP.SetDimensions(dimensions[0], dimensions[1], 1)

        # Convert the numpy array back to a VTK array
        MaxPArray = vtk.vtkUnsignedCharArray()
        MaxPArray.SetNumberOfComponents(1)
        MaxPArray.SetNumberOfTuples(dimensions[0] * dimensions[1])

        for y in range(dimensions[1]):
            for x in range(dimensions[0]):
                MaxPArray.SetTuple1(self.find_point(x, y, dimensions[0]), max_projection_array[x, y])

        MaxPArray.Modified()
        MaxP.GetPointData().SetScalars(MaxPArray)

        # Create a PNG writer and save the file
        PNGWriter = vtk.vtkPNGWriter()
        PNGWriter.SetFileName(FileName)
        PNGWriter.SetInputData(MaxP)
        PNGWriter.Write()

        print("File Saved!")

    @staticmethod
    @jit(parallel=True)
    def max_projection_along_dim(image, z_start, z_end):
        dims = image.shape
        max_proj = np.zeros((dims[0], dims[1]), dtype=np.float64)

        for x in prange(dims[0]):
            for y in prange(dims[1]):
                max_value = 0.0
                for z in range(z_start, z_end + 1):
                    value = image[x, y, z]
                    if value > max_value:
                        max_value = value
                max_proj[x, y] = max_value
        return max_proj

    @staticmethod
    @jit(parallel=True)
    def scatter_max_projection_to_plane(image, plane, offsets):
        dims = image.shape
        for x in prange(dims[0]):
            for y in prange(dims[1]):
                for z in range(dims[2]):
                    value = image[x, y, z]
                    pos = (int(x + offsets[0]), int(y + offsets[1]))
                    if plane[pos] < value:
                        plane[pos] = value
        return plane

    @staticmethod
    @jit(int32(int64, int32[:]))
    def get_x(id, dim):
        return int32(id % int64(dim[0]))

    @staticmethod
    @jit(int32(int64, int32[:]))
    def get_y(id, dim):
        return int32((id % int64(dim[0] * dim[1])) / int64(dim[0]))

    @staticmethod
    @jit(int32(int64, int32[:]))
    def get_z(id, dim):
        return int32(id / int64(dim[0] * dim[1]))

    @staticmethod
    @jit(int64(int32, int32, int32, int32[:]))
    def get_id(x, y, z, dim):
        return int64(x + y * dim[0] + z * dim[0] * dim[1])

    # Placeholder; using built-in functions
    # def swap():
    #     pass

    @staticmethod
    @jit(parallel=True)
    def psort(array):
        """ Parallelized sorting of a 1D NumPy array """
        return np.sort(array)

    @staticmethod
    @jit(parallel=True)
    def frobenius_norm(matrix):
        """ Parallelized Frobenius norm calculation for a 2D NumPy array """
        norm = 0.0
        rows, cols = matrix.shape
        for i in prange(rows):
            for j in range(cols):
                norm += matrix[i, j] ** 2
        return np.sqrt(norm)

    @staticmethod
    @jit(parallelize=True)
    def scale_points(points_array, dxy, dz, ox, oy, oz):
        for id in range(points_array.shape[0]):
            x, y, z = points_array[id]
            points_array[id] = [dxy * (x + ox), dxy * (y + oy), dz * (z + oz)]
        return points_array


    def ScalePolyData(self, PolyData):
        points = PolyData.GetPoints()
        num_points = points.GetNumberOfPoints()

        # Extract points into a numpy array
        points_array = np.zeros((num_points, 3))
        for id in range(num_points):
            points_array[id] = points.GetPoint(id)

        ox, oy, oz = self.mito_object.ox, self.mito_object.oy, self.mito_object.oz

        # Scale points using numba
        scaled_points_array = self.scale_points(points_array, self._dxy, self._dz, ox, oy, oz)

        # Transfer scaled points back to vtkPoints
        for id in range(num_points):
            points.SetPoint(id, scaled_points_array[id])

        points.Modified()

    @staticmethod
    @jit(parallel=True)
    def sample_background_intensity(scalars, num_tuples):
        N = 1000
        v = 1e6
        for i in range(N):
            j = np.random.randint(0, num_tuples)
            scalar_value = scalars[j]
            if scalar_value < v:
                v = scalar_value
        return v

    def SampleBackgroundIntensity(self, Scalar):
        num_tuples = Scalar.GetNumberOfTuples()
        scalars = np.array([Scalar.GetTuple1(i) for i in range(num_tuples)])
        return self.sample_background_intensity(scalars, num_tuples)

    @staticmethod
    @jit(parallel=True)
    def poisson_gen(mu):
        k = 0
        p = 1.0
        L = np.exp(-mu)
        while p > L:
            k += 1
            p *= np.random.random()
        return k - 1


    @staticmethod
    @jit(parallel=True)
    def calculate_scale_and_shift(range_min, range_max):
        scale = 65535.0 / (range_max - range_min)
        shift = -range_min
        return scale, shift

    def SaveImageData(self, image):
        print("Saving ImageData File...")

        flip = vtk.vtkImageFlip()
        flip.SetInputData(image)
        flip.SetFilteredAxis(1)
        flip.PreserveImageExtentOn()
        flip.Update()

        writer = vtk.vtkTIFFWriter()
        writer.SetFileName(self.mito_object.filename + "_resampled.tif")

        if image.GetScalarType() == vtk.VTK_DOUBLE:
            range_min, range_max = image.GetScalarRange()
            scale, shift = self.calculate_scale_and_shift(range_min, range_max)

            shift_filter = vtk.vtkImageShiftScale()
            shift_filter.SetInputData(flip.GetOutput())
            shift_filter.SetScale(scale)
            shift_filter.SetShift(shift)
            shift_filter.SetOutputScalarTypeToUnsignedShort()
            shift_filter.Update()

            writer.SetInputData(shift_filter.GetOutput())
        else:
            if self._resample:
                print("\tResampling data... \t{:.3f}\t{:.3f}".format(self._dxy, self._dz))

                resample_filter = vtk.vtkImageResample()
                resample_filter.SetInterpolationModeToLinear()
                resample_filter.SetDimensionality(3)
                resample_filter.SetInputData(flip.GetOutput())
                resample_filter.SetAxisMagnificationFactor(0, 1.0)
                resample_filter.SetAxisMagnificationFactor(1, 1.0)
                resample_filter.SetAxisMagnificationFactor(2, self._dz / self._dxy)
                resample_filter.Update()

                image_resampled = resample_filter.GetOutput()
                image_resampled.SetSpacing(1, 1, 1)

                writer.SetInputData(image_resampled)
            else:
                writer.SetInputData(flip.GetOutput())

        writer.Write()
        print("\tFile Saved!")

    @staticmethod
    def debug_message(message, value=None):
        print(message)
        if value is not None:
            print(value)


    def SavePolyData(self, poly_data, filename):
        self.debug_message("Saving PolyData...")

        num_points = poly_data.GetNumberOfPoints()
        self.debug_message("\t#Points in PolyData file: ", num_points)

        writer = vtk.vtkPolyDataWriter()
        if not __debug__:
            writer.SetFileTypeToBinary()

        writer.SetFileName(filename)
        writer.SetInputData(poly_data)
        writer.Write()

        self.debug_message("\tFile Saved!")


    def GetEdgeLength(edge, poly_data):
        # Calculate the length of the edge
        cell = poly_data.GetCell(edge)
        npoints = cell.GetNumberOfPoints()
        point_ids = [cell.GetPointId(i) for i in range(npoints)]
        pts = [np.array(poly_data.GetPointData().GetPoints().GetPoint(pid)) for pid in point_ids]

        length = sum(np.linalg.norm(pts[i + 1] - pts[i]) for i in range(npoints - 1))
        return length

    @staticmethod
    @jit(parallel=True)
    def filter_valid_ids(nnodes, valid_id):
        filtered_ids = [i for i in range(nnodes) if valid_id[i] >= 0]
        return len(filtered_ids), filtered_ids


    def ExportGraphFiles(self, poly_data, nnodes, valid_id, prefix):
        print("Saving .coo file...")

        points = poly_data.GetPoints()
        exact_nnodes, valid_indices = self.filter_valid_ids(nnodes, valid_id)

        coo_filename = f"{prefix}.coo"
        with open(coo_filename, "w") as fcoo:
            for node in range(nnodes):
                if valid_id[node] >= 0:
                    r = points.GetPoint(node)
                    fcoo.write(f"{self._dxy * r[0]:1.4f}\t{self._dxy * r[1]:1.4f}\t{self._dz * r[2]:1.4f}\n")

        print("Saving .gnet file...")

        gnet_filename = f"{prefix}.gnet"
        with open(gnet_filename, "w") as fgnet:
            fgnet.write(f"{exact_nnodes}\n")
            for edge in range(poly_data.GetNumberOfCells()):
                cell = poly_data.GetCell(edge)
                npoints = cell.GetNumberOfPoints()
                i = cell.GetPointId(0)
                j = cell.GetPointId(npoints - 1)
                if valid_id[i] >= 0 and valid_id[j] >= 0:
                    length = self.GetEdgeLength(edge, poly_data)
                    fgnet.write(f"{valid_id[i]}\t{valid_id[j]}\t{length:1.5f}\n")

        print("\tFile Saved!")


    @staticmethod
    def SavePolyData(poly_data, filename):
        """Save a vtkPolyData object to a file."""
        writer = vtk.vtkPolyDataWriter()
        writer.SetFileName(filename)
        writer.SetInputData(poly_data)
        writer.Write()

    @staticmethod
    def format_node_text(node_text, node_value):
        node_text.append(f"{node_value}")

    def ExportNodes(self, poly_data, nnodes, valid_id):
        if self._export_nodes_label:
            print("Exporting nodes and their labels...")
        else:
            print("Exporting nodes...")

        points = poly_data.GetPoints()
        append = vtk.vtkAppendPolyData()
        append.SetOutputPointsPrecision(vtk.vtkAlgorithm.DEFAULT_PRECISION)

        for node in range(nnodes):
            if valid_id[node] >= 0:
                r = points.GetPoint(node)

                print(f"Node = {node}")

                sphere = vtk.vtkSphereSource()
                if self._scale_polydata_before_save:
                    sphere.SetRadius(2 * self._dxy)
                    sphere.SetCenter(self._dxy * (r[0] + self.mito_object.ox), self._dxy * (r[1] + self.mito_object.oy),
                                     self._dz * (r[2] + self.mito_object.oz))
                else:
                    sphere.SetRadius(2.0)
                    sphere.SetCenter(r[0] + self.mito_object.ox, r[1] + self.mito_object.oy, r[2] + self.mito_object.oz)

                sphere.SetThetaResolution(6)
                sphere.SetPhiResolution(6)
                sphere.Update()
                append.AddInputData(sphere.GetOutput())
                append.Update()

                if self._export_nodes_label:
                    node_text = []
                    self.format_node_text(node_text, valid_id[node])
                    vector_text = vtk.vtkVectorText()
                    vector_text.SetText(node_text[0])
                    vector_text.Update()

                    transform = vtk.vtkTransform()
                    if self._scale_polydata_before_save:
                        transform.Translate(self._dxy * (r[0] + 1 + self.mito_object.ox), self._dxy * (r[1] + 1 + self.mito_object.oy),
                                            self._dz * (r[2] + self.mito_object.oz))
                        transform.Scale(2 * self._dxy, 2 * self._dxy, 1)
                    else:
                        transform.Translate(r[0] + 2 + self.mito_object.ox,
                                            r[1] + self.mito_object.oy, r[2] + self.mito_object.oz)

                        transform.Scale(2, 2, 1)

                    transform_filter = vtk.vtkTransformPolyDataFilter()
                    transform_filter.SetInputData(vector_text.GetOutput())
                    transform_filter.SetTransform(transform)
                    transform_filter.Update()

                    append.AddInputData(transform_filter.GetOutput())
                    append.Update()

        self.SavePolyData(append.GetOutput(), f"{self.mito_object.filename}_nodes.vtk")
        print("\tFile Saved!")

    @staticmethod
    @jit(parallel=True)
    def clean_image_boundaries(dims, image_data_ptr):
        # Clean the boundaries of the images
        for p in range(dims[0]):
            for q in range(dims[1]):
                # Python uses row-major order for accessing multidimensional arrays
                # Cleaning front and back planes
                image_data_ptr[p, q, 0] = 0
                image_data_ptr[p, q, dims[2] - 1] = 0

        for p in range(dims[0]):
            for q in range(dims[2]):
                # Cleaning top and bottom planes
                image_data_ptr[p, 0, q] = 0
                image_data_ptr[p, dims[1] - 1, q] = 0

        for p in range(dims[1]):
            for q in range(dims[2]):
                # Cleaning left and right planes
                image_data_ptr[0, p, q] = 0
                image_data_ptr[dims[0] - 1, p, q] = 0

    def CleanImageBoundaries(self, image_data):
        dims = image_data.GetDimensions()
        image_data_ptr = vtk.util.numpy_support.vtk_to_numpy(image_data.GetPointData().GetScalars()).reshape(dims,
                                                                                                             order='F')

        self.clean_image_boundaries(dims, image_data_ptr)

        # Update the VTK object with the modified numpy array
        vtk_array = vtk.util.numpy_support.numpy_to_vtk(image_data_ptr.ravel(), deep=True, array_type=vtk.VTK_DOUBLE)
        image_data.GetPointData().SetScalars(vtk_array)

    @staticmethod
    @jit(parallel=True)
    def is_border(id, dims, image_data_ptr):
        point = np.unravel_index(id, dims, order='F')
        x, y, z = point
        if not image_data_ptr[x, y, z]: return False
        if not image_data_ptr[x + 1, y, z]: return True
        if not image_data_ptr[x - 1, y, z]: return True
        if not image_data_ptr[x, y + 1, z]: return True
        if not image_data_ptr[x, y - 1, z]: return True
        if not image_data_ptr[x, y, z + 1]: return True
        if not image_data_ptr[x, y, z - 1]: return True
        return False

    def IsBorder(self, id, image):
        dims = image.GetDimensions()
        image_data_ptr = vtk.util.numpy_support.vtk_to_numpy(image.GetPointData().GetScalars()).reshape(dims, order='F')
        return self.is_border(id, dims, image_data_ptr)

    @staticmethod
    @jit(parallel=True)
    def SmoothEdgesCoordinates(poly_data, sigma):
        points = poly_data.GetPoints()
        nlines = poly_data.GetNumberOfCells()

        for line in range(nlines):
            cell = poly_data.GetCell(line)
            n = cell.GetNumberOfPoints()
            X = np.zeros(n)
            Y = np.zeros(n)
            Z = np.zeros(n)

            for s in range(int(sigma)):
                for id in range(1, n - 1):
                    r1 = points.GetPoint(cell.GetPointId(id - 1))
                    r2 = points.GetPoint(cell.GetPointId(id))
                    r3 = points.GetPoint(cell.GetPointId(id + 1))
                    X[id] = 0.125 * (r1[0] + 6 * r2[0] + r3[0])
                    Y[id] = 0.125 * (r1[1] + 6 * r2[1] + r3[1])
                    Z[id] = (1.0 / 3.0) * (r1[2] + r2[2] + r3[2])

                for id in range(1, n - 1):
                    points.SetPoint(cell.GetPointId(id), X[id], Y[id], Z[id])
        poly_data.Modified()

    def GetVolumeFromVoxels(self, image, atts):
        nv = sum(1 for id in range(image.GetNumberOfPoints()) if image.GetPointData().GetScalars().GetTuple1(id))
        new_att = ("Volume from voxels", nv * (self._dxy * self._dxy * self._dz))
        atts.append(new_att)

    @jit(parallel=True)
    def GetEdgeLength(self, edge, poly_data):
        points = poly_data.GetPoints()
        cell = poly_data.GetCell(edge)
        length = 0.0

        for n in range(1, cell.GetNumberOfPoints()):
            r1 = np.array(points.GetPoint(cell.GetPointId(n - 1)))
            r2 = np.array(points.GetPoint(cell.GetPointId(n)))
            length += np.sqrt(self._dxy ** 2 * np.sum((r2[:2] - r1[:2]) ** 2) + self._dz ** 2 * (r2[2] - r1[2]) ** 2)

        return length

    @staticmethod
    @jit(parallel=True)
    def calculate_width_points(skeleton_points, surface_points, k):
        N = skeleton_points.shape[0]
        widths = np.zeros(N)
        av_w = 0.0
        sd_w = 0.0

        for id in range(N):
            r = skeleton_points[id]
            distances = np.linalg.norm(surface_points - r, axis=1)
            nearest_indices = np.argsort(distances)[:k]
            w = np.sum(2.0 * distances[nearest_indices]) / k
            av_w += w
            sd_w += w * w
            widths[id] = w

        return widths, av_w / N, np.sqrt(sd_w / N - (av_w / N) ** 2)

    @jit(parallel=True)
    def EstimateTubuleWidth(self, skeleton, surface):
        print("Calculating tubules width...")

        skeleton_points = np.array([skeleton.GetPoint(i) for i in range(skeleton.GetNumberOfPoints())])
        surface_points = np.array([surface.GetPoint(i) for i in range(surface.GetNumberOfPoints())])

        print("\tGenerating point locator...")

        k = 3
        widths, average_width, std_width = self.calculate_width_points(skeleton_points, surface_points, k)

        width_array = vtk.vtkDoubleArray()
        width_array.SetName("Width")
        width_array.SetNumberOfComponents(1)
        width_array.SetNumberOfTuples(len(widths))

        for i, width in enumerate(widths):
            width_array.SetTuple1(i, width)

        width_array.Modified()
        skeleton.GetPointData().SetScalars(width_array)

        self.mito_object.attributes.append({"Average width (um)": average_width})
        self.mito_object.attributes.append({"Std width (um)": std_width})

    @staticmethod
    @jit(parallel=True)
    def calculate_tubule_lengths(cells, points):
        N = points.shape[0]
        lengths = np.zeros(N)

        for edge in range(cells.shape[0]):
            length = 0.0
            for n in range(1, cells[edge].shape[0]):
                r1 = points[cells[edge, n - 1]]
                r2 = points[cells[edge, n]]
                h = np.sqrt(np.sum((r2 - r1) ** 2))
                length += h
            for n in range(cells[edge].shape[0]):
                lengths[cells[edge, n]] = length

        return lengths

    @jit(parallel=True)
    def EstimateTubuleLength(self, skeleton):
        N = skeleton.GetNumberOfPoints()
        length_array = vtk.vtkDoubleArray()
        length_array.SetName("Length")
        length_array.SetNumberOfComponents(1)
        length_array.SetNumberOfTuples(N)

        points = np.array([skeleton.GetPoint(i) for i in range(N)])

        # Retrieve cell data
        cells = [skeleton.GetCell(i).GetPointIds().GetId(j) for i in range(skeleton.GetNumberOfCells()) for j in
                 range(skeleton.GetCell(i).GetNumberOfPoints())]
        max_cell_size = max([skeleton.GetCell(i).GetNumberOfPoints() for i in range(skeleton.GetNumberOfCells())])

        cells_array = -np.ones(shape=(skeleton.GetNumberOfCells(), max_cell_size), dtype=np.int32)
        for i, cell in enumerate(cells):
            for j in range(skeleton.GetCell(i).GetNumberOfPoints()):
                cells_array[i, j] = cell.GetId(j)

        lengths = self.calculate_tubule_lengths(cells_array, points)

        for i in range(len(lengths)):
            length_array.SetTuple1(i, lengths[i])

        length_array.Modified()
        skeleton.GetPointData().AddArray(length_array)

    @staticmethod
    @jit(parallel=True)
    def calculate_volume_and_length(pts, widths, num_cells, num_points_per_cell):
        volume = 0.0
        length = 0.0
        for edge in range(num_cells):
            for n in range(1, num_points_per_cell):
                r1 = pts[edge * num_points_per_cell + n - 1]
                r2 = pts[edge * num_points_per_cell + n]
                r1_width = widths[edge * num_points_per_cell + n - 1]
                r2_width = widths[edge * num_points_per_cell + n]
                h = np.sqrt(np.sum((r2 - r1) ** 2))
                length += h
                volume += (np.pi / 3.0) * h * (r1_width ** 2 + r2_width ** 2 + r1_width * r2_width)
        return length, volume


    def GetVolumeFromSkeletonLengthAndWidth(self, poly_data):
        # Extract points and widths
        points = poly_data.GetPoints()
        num_points = points.GetNumberOfPoints()
        pts = np.array([points.GetPoint(i) for i in range(num_points)])

        width_array = poly_data.GetPointData().GetArray("Width")
        widths = np.array([width_array.GetTuple1(i) for i in range(num_points)])

        # Extract cells
        num_cells = poly_data.GetNumberOfCells()
        num_points_per_cell = [poly_data.GetCell(i).GetNumberOfPoints() for i in range(num_cells)]
        cell = [[poly_data.GetCell(i).GetPointId(j) for j in range(len(num_points_per_cell[i]))] for i in range(num_cells)]

        # Calculate length and volume
        length, volume = self.calculate_volume_and_length(pts, widths, num_cells, len(num_points_per_cell[0]))

        # Add attributes to the mito object
        self.mito_object.attributes.append(("Total length (um)", length))
        self.mito_object.attributes.append(("Volume from length (um3)", length * (np.pi * self._rad ** 2)))


    @jit(nopython=True)
    def calculate_intensity(self, N, points, dims, image_data, nneigh):
        intensities = np.zeros(N)
        for id in range(N):
            v = 0.0
            r = points[id]
            x = round(r[0] / self._dxy)
            y = round(r[1] / self._dxy)
            z = round(r[2] / self._dz)
            for k in range(nneigh):
                if (0 <= x + self.ssdx_sort[k] < dims[0] and
                        0 <= y + self.ssdy_sort[k] < dims[1] and
                        0 <= z + self.ssdz_sort[k] < dims[2]):
                    v += image_data[x + self.ssdx_sort[k], y + self.ssdy_sort[k], z + self.ssdz_sort[k]]
            intensities[id] = v / float(nneigh)
        return intensities


    def MapImageIntensity(self, skeleton, image_data, nneigh):
        dims = image_data.GetDimensions()
        N = skeleton.GetNumberOfPoints()

        intensity_array = vtk.vtkDoubleArray()
        intensity_array.SetName("Intensity")
        intensity_array.SetNumberOfComponents(1)
        intensity_array.SetNumberOfTuples(N)

        points = np.array([skeleton.GetPoint(i) for i in range(N)])
        image_data_np = vtk.util.numpy_support.vtk_to_numpy(image_data.GetPointData().GetScalars()).reshape(dims)

        intensities = self.calculate_intensity(N, points, dims, image_data_np, nneigh, self.ssdx_sort, self.ssdy_sort, self.ssdz_sort)

        for i in range(len(intensities)):
            intensity_array.SetTuple1(i, intensities[i])

        intensity_array.Modified()
        skeleton.GetPointData().AddArray(intensity_array)


    @staticmethod
    @jit(parallel=True)
    def count_endpoints_and_bifurcations(endpoints):
        unique_nodes = np.unique(endpoints)
        ne = 0
        nb = 0
        for node in unique_nodes:
            k = np.count_nonzero(endpoints == node)
            ne += (k == 1)
            nb += (k >= 3)
        return ne, nb

    @jit(parallel=True)
    def get_topological_attributes(self, poly_data):
        endpoints = []

        for edge in range(poly_data.GetNumberOfCells()):
            cell = poly_data.GetCell(edge)
            n = cell.GetNumberOfPoints()
            endpoints.extend([cell.GetPointId(0), cell.GetPointId(n - 1)])

        endpoints = np.array(endpoints, dtype=np.int64)

        ne, nb = self.count_endpoints_and_bifurcations(endpoints)

        self.mito_object.attributes.append(("#End points", float(ne)))
        self.mito_object.attributes.append(("#Bifurcations", float(nb)))

        connectivity_filter = vtk.vtkPolyDataConnectivityFilter()
        connectivity_filter.SetInputData(poly_data)
        connectivity_filter.ColorRegionsOn()
        connectivity_filter.Update()

        cc_poly_data = connectivity_filter.GetOutput()
        region_id_array = cc_poly_data.GetPointData().GetArray("RegionId")

        range_min, range_max = region_id_array.GetRange()
        self.mito_object.attributes.append(("#CComps", range_max + 1))


    @jit(parallel=True)
    def get_divergence_filter(self, dim, scalars_array, Div_array):
        Dx = np.array([1, -1, 0, 0, 0, 0])
        Dy = np.array([0, 0, 1, -1, 0, 0])
        Dz = np.array([0, 0, 0, 0, 1, -1])
        MI = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])

        s = 2
        for z in range(s + 1, dim[2] - s - 1):
            for y in range(s + 1, dim[1] - s - 1):
                for x in range(s + 1, dim[0] - s - 1):
                    v = 0.0
                    id = self.get_id(x, y, z, dim)
                    if scalars_array[id]:
                        V = np.zeros((6, 3))
                        for i in range(6):
                            for j in range(3):
                                V[i][j] = (scalars_array[self.get_id(x + s * Dx[i] + MI[j][0],
                                                                y + s * Dy[i] + MI[j][1],
                                                                z + s * Dz[i] + MI[j][2], dim)] -
                                           scalars_array[self.get_id(x + s * Dx[i] - MI[j][0],
                                                                y + s * Dy[i] - MI[j][1],
                                                                z + s * Dz[i] - MI[j][2], dim)])
                            # Normalize the vector
                            V[i] = np.linalg.norm(V[i])
                        v = (V[0][0] - V[1][0]) + (V[2][1] - V[3][1]) + (V[4][2] - V[5][2])
                        if v < 0:
                            v = -v / 6.0
                        else:
                            v = 0.0
                    Div_array[id] = v

    @jit(parallel=True)
    def GetDivergenceFilter(self, dim, Scalars):
        print("Calculating Divergent Filter...")

        scalars_array = np.array([Scalars.GetTuple1(i) for i in range(Scalars.GetNumberOfTuples())])
        Div_array = np.zeros(Scalars.GetNumberOfTuples())

        self.get_divergence_filter(np.array(dim), scalars_array, Div_array)

        Div = vtk.vtkDoubleArray()
        Div.SetNumberOfComponents(1)
        Div.SetNumberOfTuples(Scalars.GetNumberOfTuples())

        for i in range(Div.GetNumberOfTuples()):
            Div.SetTuple1(i, Div_array[i])

        Div.Modified()
        Scalars.DeepCopy(Div)
        Scalars.Modified()

    @jit(parallel=True)
    def get_vesselness(self, sigma, image_data, l1_array, l2_array, l3_array, adaptive_threshold=True):
        c = 500.0
        beta = 0.5
        alpha = 0.5
        std = 2 * c * c
        rbd = 2 * beta * beta
        rad = 2 * alpha * alpha
        N = image_data.shape[0]

        if self.mito_object._adaptive_threshold:
            self.get_hessian_eigenvalues_discrete_z_dependent_threshold(sigma, image_data, l1_array, l2_array, l3_array)
        else:
            self.get_hessian_eigenvalues_discrete(sigma, image_data, l1_array, l2_array, l3_array)

        for id in prange(N):
            l1 = l1_array[id]
            l2 = l2_array[id]
            l3 = l3_array[id]
            if l2 < 0 and l3 < 0:
                ra = np.abs(l2) / np.abs(l3)
                ran = -ra * ra

                rb = np.abs(l1) / np.sqrt(l2 * l3)
                rbn = -rb * rb

                st = np.sqrt(l1 * l1 + l2 * l2 + l3 * l3)
                stn = -st * st

                ft_new = (1 - np.exp(ran / rad)) * np.exp(rbn / rbd) * (1 - np.exp(stn / std))

                # l1_array is used to return vesselness values
                l1_array[id] = ft_new
            else:
                l1_array[id] = 0.0
        return l1_array

    from numba import jit
    from scipy.ndimage import gaussian_filter

    @jit(parallel=True)
    def frobenius_norm(array):
        """ Frobenius norm calculation for an N-dimensional NumPy array """
        return np.sqrt(np.sum(array ** 2))

    @jit(parallel=True)
    def get_image_derivative_discrete(image, dim, direction):
        print("Calculating Image Derivatives (Discrete)...")
        derivative = np.zeros_like(image)

        if direction == 'x':
            for j in prange(dim[1]):
                for k in prange(dim[2]):
                    d1 = np.roll(image[:, j, k], -1)
                    d2 = np.roll(image[:, j, k], 1)
                    d1[-1] = image[-1, j, k]
                    d2[0] = image[0, j, k]
                    derivative[:, j, k] = 0.5 * (d1 - d2)

        elif direction == 'y':
            for i in prange(dim[0]):
                for k in prange(dim[2]):
                    d1 = np.roll(image[i, :, k], -1)
                    d2 = np.roll(image[i, :, k], 1)
                    d1[-1] = image[i, -1, k]
                    d2[0] = image[i, 0, k]
                    derivative[i, :, k] = 0.5 * (d1 - d2)

        elif direction == 'z':
            for i in prange(dim[0]):
                for j in prange(dim[1]):
                    d1 = np.roll(image[i, j, :], -1)
                    d2 = np.roll(image[i, j, :], 1)
                    d1[-1] = image[i, j, -1]
                    d2[0] = image[i, j, 0]
                    derivative[i, j, :] = 0.5 * (d1 - d2)
        return derivative

    @jit(parallel=True)
    def get_hessian_eigenvalues_discrete(self, sigma, image):
        dim = image.shape
        N = image.size
        image_smoothed = self.gaussian_filter(image, sigma=sigma)

        Dxx = self.get_image_derivative_discrete(image_smoothed, dim, 'x')
        Dyy = self.get_image_derivative_discrete(image_smoothed, dim, 'y')
        Dzz = self.get_image_derivative_discrete(image_smoothed, dim, 'z')

        Dxy = self.get_image_derivative_discrete(Dxx, dim, 'y')
        Dxz = self.get_image_derivative_discrete(Dxx, dim, 'z')
        Dyz = self.get_image_derivative_discrete(Dyy, dim, 'z')

        L1 = np.zeros(N)
        L2 = np.zeros(N)
        L3 = np.zeros(N)
        fro = np.zeros(N)

        for id in range(N):
            H = np.array([
                [Dxx[id], Dxy[id], Dxz[id]],
                [Dxy[id], Dyy[id], Dyz[id]],
                [Dxz[id], Dyz[id], Dzz[id]]
            ])
            frobnorm = self.frobenius_norm(H)
            if np.trace(H) < 0.0:
                Eva, Eve = np.linalg.eigh(H)
                l1, l2, l3 = np.sort(Eva)
            else:
                l1, l2, l3 = 0.0, 0.0, 0.0

            L1[id] = l1
            L2[id] = l2
            L3[id] = l3
            fro[id] = frobnorm

        frobenius_norm_range = (np.min(fro), np.max(fro))
        ftresh = np.sqrt(frobenius_norm_range[1])

        for id in range(N):
            if fro[id] < ftresh:
                L1[id] = 0.0
                L2[id] = 0.0
                L3[id] = 0.0

        return L1, L2, L3

    @jit(parallel=True, fastmath=True)
    def get_hessian_eigenvalues_discrete_z_dependent_threshold(self, sigma, image, L1, L2, L3):
        # Extract image dimensions and number of points
        dim = image.shape
        n = image.size

        # Pre-allocate arrays for derivatives and Frobenius norm
        Dx, Dy, Dz = np.zeros(n), np.zeros(n), np.zeros(n)
        Dxx, Dyy, Dzz = np.zeros(n), np.zeros(n), np.zeros(n)
        Dxy, Dxz, Dyz = np.zeros(n), np.zeros(n), np.zeros(n)
        Fro = np.zeros(n)

        # Calculate image derivatives (assuming image_derivative handles this)
        Dx = self.get_image_derivative_discrete(image, dim, 'x')
        Dy = self.get_image_derivative_discrete(image, dim, 'y')
        Dz = self.get_image_derivative_discrete(image, dim, 'z')

        Dxx = self.get_image_derivative_discrete(Dx, dim, 'x')
        Dyy = self.get_image_derivative_discrete(Dy, dim, 'y')
        Dzz = self.get_image_derivative_discrete(Dz, dim, 'z')

        Dxy = self.get_image_derivative_discrete(Dy, dim, 'x')
        Dxz = self.get_image_derivative_discrete(Dz, dim, 'x')
        Dyz = self.get_image_derivative_discrete(Dz, dim, 'y')

        nblks = self.mito_object._nblks
        f_thresh = np.zeros((nblks, nblks, dim[2]))

        # Main loop for calculating Hessians and eigenvalues
        for id in prange(n):
            l1 = l2 = l3 = 0.0
            H = np.array([[Dxx[id], Dxy[id], Dxz[id]],
                          [Dxy[id], Dyy[id], Dyz[id]],
                          [Dxz[id], Dyz[id], Dzz[id]]])

            frobnorm = self.frobenius_norm(H)

            if np.trace(H) < 0.0:
                # Diagonalize the matrix (use numpy's eigh for symmetric matrices)
                Eva, Eve = np.linalg.eigh(H)
                l1, l2, l3 = sorted(Eva)

            L1[id] = l1
            L2[id] = l2
            L3[id] = l3
            Fro[id] = frobnorm

            x = self.get_x(id, dim)
            y = self.get_y(id, dim)
            z = self.get_z(id, dim)
            f_thresh[int((nblks * x) / dim[0])][int((nblks * y) / dim[1])][z] = max(frobnorm,
                                                                                    f_thresh[int((nblks * x) / dim[0])][
                                                                                        int((nblks * y) / dim[1])][z])

        # Threshold adjustment loop
        for z in prange(dim[2]):
            for x in prange(nblks):
                for y in prange(nblks):
                    f_thresh[x, y, z] = np.sqrt(f_thresh[x, y, z])

        # Region-based thresholding
        for id in prange(n):
            x = self.get_x(id, dim)
            y = self.get_y(id, dim)
            z = self.get_z(id, dim)
            frob_neigh = 0.0
            if 0 < x < dim[0] - 1 and 0 < y < dim[1] - 1 and 0 < z < dim[2] - 1:
                for j in range(6):
                    x = self.get_x(id + j, dim)
                    y = self.get_y(id + j, dim)
                    z = self.get_z(id + j, dim)
                    frob_neigh += Fro[self.get_id(x, y, z, dim)]
                frob_neigh /= 6.0

            if frob_neigh < f_thresh[int((nblks * x) / dim[0])][int((nblks * y) / dim[1])][z]:
                L1[id] = 0.0
                L2[id] = 0.0
                L3[id] = 0.0

        return L1, L2, L3

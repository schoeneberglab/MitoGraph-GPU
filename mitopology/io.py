import os
import vtk
import numpy as np
import skimage as ski


def scan_folder_for_extension(root, ext):
    file_list = []
    try:
        with os.scandir(root) as dir_entries:
            for entry in dir_entries:
                if entry.is_file() and entry.name.endswith(ext):
                    file_list.append(os.path.join(root, entry.name))
    except Exception as e:
        raise Exception(f"Error scanning folder: {e}")
    return file_list

def load_tiffile(filename):
    """ Load a TIFF file """
    # Load the tiffile with skimage
    try:
        image = ski.io.imread(filename)
    except Exception as e:
        raise Exception(f"Error loading file {filename}: {e}")
    return image

def export_detailed_max_projection(self):
    print("Saving Detailed Max projection...\n")
    # Reading TIFF file
    tiff_reader = vtk.vtkTIFFReader()
    errlog = tiff_reader.CanReadFile(f"{self.mito_object.filename}.tif")
    if not errlog:
        print(f"File {self.mito_object.filename}.tif cannot be opened.")
        return

    tiff_reader.SetFileName(f"{self.mito_object.filename}.tif")
    tiff_reader.Update()
    image = tiff_reader.GetOutput()
    image = self.convert16To8bit(image)

    # Loading PolyData Surface
    polydata_reader = vtk.vtkPolyDataReader()
    polydata_reader.SetFileName(f"{self.mito_object.filename}_mitosurface.vtk")
    polydata_reader.Update()
    surface = polydata_reader.GetOutput()

    # Loading Skeleton
    polydata_reader_skell = vtk.vtkPolyDataReader()
    polydata_reader_skell.SetFileName(f"{self.mito_object.filename}_skeleton.vtk")
    polydata_reader_skell.Update(port=0)
    skeleton = polydata_reader_skell.GetOutput()

    # Stack Dimensions
    dimensions = image.GetDimensions()
    print(f"Dim = {dimensions}")

    # Surface Bounds
    bounds = surface.GetBounds()
    zi = round(bounds[4] / self.mito_object.dz)
    zi = zi - 1 if zi > 1 else zi
    zf = round(bounds[5] / self.mito_object.dz)
    zf = zf + 1 if zi < dimensions[2] - 1 else zf
    print(f"Z = [{zi},{zf}]")

    # Plane
    plane = vtk.vtkImageData()
    plane.SetDimensions(5 * dimensions[0], 2 * dimensions[1], 1)
    N = 10 * dimensions[0] * dimensions[1]

    # Scalar Vector
    max_projection_array = np.zeros(N, dtype=np.uint8)
    range = image.GetScalarRange()
    max_projection_array.fill(range[0])

    # Max Projection
    scalars = image.GetPointData().GetScalars()
    image_data = np.zeros(dimensions, dtype=np.float32)

    for z in range(dimensions[2]):
        for y in range(dimensions[1]):
            for x in range(dimensions[0]):
                image_data[x, y, z] = scalars.GetComponent(self.find_point(x, y, dimensions[0]), z)

    projection_array = self.max_projection(dimensions, image_data, zi, zf, zi + 8)

    # points = plane.GetPoints()
    for x in range(dimensions[0]):
        for y in range(dimensions[1]):
            max_projection_array[self.find_point(x, y + dimensions[1], dimensions[0])] = projection_array[x, y]

    # First and last slice
    for x in range(dimensions[0]):
        for y in range(dimensions[1]):
            v = image.GetScalarComponentAsFloat(x, y, 0, 0)
            max_projection_array[self.find_point(x + dimensions[1], y, dimensions[0])] = v
            v = image.GetScalarComponentAsFloat(x, y, dimensions[2] - 1, 0)
            max_projection_array[self.find_point(x + dimensions[1], y + dimensions[1], dimensions[0])] = v

    max_projection_array = vtk.vtkUnsignedCharArray()
    max_projection_array.SetNumberOfComponents(1)
    max_projection_array.SetNumberOfTuples(N)
    # max_projection_array.SetNumberOfTuples(len(max_projection_array))

    for id in range(N):
        max_projection_array.SetTuple1(id, max_projection_array[id])
    # for index, value in enumerate(max_projection_array):
    #     max_projection_array.SetTuple1(index, value)

    plane.GetPointData().SetScalars(max_projection_array)

    # Saving PNG File
    png_writer = vtk.vtkPNGWriter()
    png_writer.SetFileName(f"{self.mito_object.filename}_detailed.png")
    png_writer.SetInputData(plane)
    png_writer.Write()

    print(f"{self.mito_object.filename} [done]")
    print("File Saved!\n")


if __name__ == "__main__":
    pass
import numpy as np
from scipy.spatial import KDTree
from numba import jit, prange
import vtk
from scipy.ndimage import gaussian_filter, binary_fill_holes


@jit(parallel=True)
def scale_image(image, image_min, image_max):
    rows, cols, depth = image.shape
    scaled_image = np.zeros((rows, cols, depth), dtype=np.uint8)
    scale_factor = 255.0 / (image_max - image_min)
    for i in prange(rows):
        for j in prange(cols):
            for k in prange(depth):
                scaled_image[i, j, k] = np.uint8(
                    scale_factor * (image[i, j, k] - image_min))
    return scaled_image


@jit(parallel=True)
def apply_threshold(image, threshold, image_min, image_max):
    rows, cols, depth = image.shape
    binarized_image = np.zeros((rows, cols, depth), dtype=np.uint8)

    if threshold > 0:
        for i in prange(rows):
            for j in prange(cols):
                for k in prange(depth):
                    binarized_image[i, j, k] = 255 if image[i, j, k] > threshold else 0
    else:
        scale_factor = 255.0 / (image_max - image_min)
        for i in prange(rows):
            for j in prange(cols):
                for k in prange(depth):
                    x = image[i, j, k]
                    binarized_image[i, j, k] = int(255 * (x - image_min) / (image_max - image_min))

    return binarized_image


@jit
def convert_scalar_value(value, range_min, range_max):
    return 255.0 * (value - range_min) / (range_max - range_min)

# TODO: Optimize this function
def Convert16To8bit(image):
    scalar_type = image.GetScalarType()

    # If the image is already 8-bit, return it as is
    if scalar_type == vtk.VTK_UNSIGNED_CHAR:
        return image

    # If the image is 16-bit, convert it to 8-bit
    elif scalar_type == vtk.VTK_UNSIGNED_SHORT:
        print("Converting from 16-bit to 8-bit...")

        image8 = vtk.vtkImageData()
        image8.ShallowCopy(image)

        scalars_short = image.GetPointData().GetScalars()
        num_tuples = scalars_short.GetNumberOfTuples()
        range_min, range_max = scalars_short.GetRange()

        print(f"\tOriginal intensities range: [{int(range_min)}-{int(range_max)}]")

        scalars_char = vtk.vtkUnsignedCharArray()
        scalars_char.SetNumberOfComponents(1)
        scalars_char.SetNumberOfTuples(num_tuples)

        # Convert each scalar value from 16-bit to 8-bit using Numba for efficiency
        for id in range(num_tuples):
            short_value = scalars_short.GetTuple1(id)
            char_value = convert_scalar_value(short_value, range_min, range_max)
            scalars_char.SetTuple1(id, np.uint8(char_value))

        scalars_char.Modified()
        image8.GetPointData().SetScalars(scalars_char)
        return image8

    # If the depth is not supported, return None
    else:
        return None


@jit(parallel=True)
def binarize_and_convert(scalars_double, threshold, range_min, range_max, num_tuples):
    scalars_char = np.zeros(num_tuples, dtype=np.uint8)

    if threshold > 0:
        for id in prange(num_tuples):  # Using prange for parallel execution
            x = scalars_double[id]
            scalars_char[id] = 0 if x <= threshold else 255
    else:
        for id in prange(num_tuples):  # Using prange for parallel execution
            x = scalars_double[id]
            scalars_char[id] = int(255 * (x - range_min) / (range_max - range_min))

    return scalars_char


def BinarizeAndConvertDoubleToChar(image, threshold):
    image8 = vtk.vtkImageData()
    image8.ShallowCopy(image)

    scalars_double = vtk.vtkDoubleArray.SafeDownCast(image.GetPointData().GetScalars())
    num_tuples = scalars_double.GetNumberOfTuples()
    range_min, range_max = scalars_double.GetRange()

    # Convert VTK array to NumPy array for efficiency
    scalars_double_np = np.zeros(num_tuples, dtype=np.float64)
    for i in range(num_tuples):
        scalars_double_np[i] = scalars_double.GetValue(i)

    # Call the Numba function for binarization and conversion
    scalars_char_np = binarize_and_convert(scalars_double_np, threshold, range_min, range_max, num_tuples)

    # Convert the result back to VTK array
    scalars_char = vtk.vtkUnsignedCharArray()
    scalars_char.SetNumberOfComponents(1)
    scalars_char.SetNumberOfTuples(num_tuples)
    for i in range(num_tuples):
        scalars_char.SetTuple1(i, scalars_char_np[i])

    scalars_char.Modified()
    image8.GetPointData().SetScalars(scalars_char)
    return image8

@jit(parallel=True)
def process_volume(dim, volume_data, ssdx_sort, ssdy_sort, ssdz_sort):
    N = dim[0] * dim[1] * dim[2]
    label = 0
    find = True
    CSz = []
    scluster = 0

    CurrA = []
    NextA = []

    ro = N
    while find:
        for s in range(len(CurrA)):
            ido = CurrA[s]
            x = (ido // (dim[1] * dim[2])) % dim[0]
            y = (ido // dim[2]) % dim[1]
            z = ido % dim[2]
            for i in range(6):
                nx = x + ssdx_sort[i]
                ny = y + ssdy_sort[i]
                nz = z + ssdz_sort[i]
                if 0 <= nx < dim[0] and 0 <= ny < dim[1] and 0 <= nz < dim[2]:
                    id = nx * dim[1] * dim[2] + ny * dim[2] + nz
                    if volume_data[id] > 0:
                        NextA.append(id)
                        volume_data[id] = -label
                        scluster += 1

        if not NextA:
            find = False
            for id in range(N):
                if volume_data[id] > 0:
                    find = True
                    ro = id
                    break
            if label:
                CSz.append(scluster)
            if find:
                label += 1
                scluster = 1
                volume_data[ro] = -label
                CurrA.append(ro)
        else:
            CurrA.clear()
            CurrA.extend(NextA)
            NextA.clear()
    return label, volume_data


def FillHoles(image_data):
    print("\tSearching for holes in the image...")

    dim = image_data.GetDimensions()
    N = image_data.GetNumberOfPoints()

    volume_data = np.ones(N, dtype=np.int32)

    for x in prange(1, dim[0] - 1):
        for y in prange(1, dim[1] - 1):
            for z in prange(1, dim[2] - 1):
                id = image_data.FindPoint(x, y, z)
                if image_data.GetScalarComponentAsDouble(x, y, z, 0):
                    volume_data[id] = 0

    label, processed_volume = process_volume(np.array(dim), volume_data, ssdx_sort, ssdy_sort, ssdz_sort)

    scalars = image_data.GetPointData().GetScalars()
    for id in range(N):
        if processed_volume[id] < -1:
            scalars.SetTuple1(id, 255)
    scalars.Modified()

    print(f"\tNumber of filled holes: {label - 1}")
#
# @jit(parallel=True)
# def find_holes(volume, dims):
#     for x in prange(1, dims[0] - 1):
#         for y in prange(1, dims[1] - 1):
#             for z in prange(1, dims[2] - 1):
#                 if volume[x, y, z] != 0:
#                     volume[x, y, z] = 0
#                 else:
#                     volume[x, y, z] = 1
#     return volume
#
# @jit(parallel=True)
# def fill_connected_components(volume, dims, ssdx_sort, ssdy_sort, ssdz_sort):
#     ro = dims[0] * dims[1] * dims[2]
#     label = 0
#     scluster = 0
#     find = True
#     results = []
#     while find:
#         NextA = []
#         for id_ in range(len(current_a)):
#             x, y, z = current_a[id_]
#             for i in range(6):
#                 new_x = x + ssdx_sort[i]
#                 new_y = y + ssdy_sort[i]
#                 new_z = z + ssdz_sort[i]
#                 if 1 <= new_x < dims[0] - 1 and 1 <= new_y < dims[1] - 1 and 1 <= new_z < dims[2] - 1:
#                     id_new = new_x * dims[1] * dims[2] + new_y * dims[2] + new_z
#                     v = volume[new_x, new_y, new_z]
#                     if v > 0:
#                         NextA.append((new_x, new_y, new_z))
#                         volume[new_x, new_y, new_z] = -label
#                         scluster += 1
#         if len(NextA) == 0:
#             find = False
#             for idx in range(ro):
#                 x = idx // (dims[1] * dims[2])
#                 y = (idx % (dims[1] * dims[2])) // dims[2]
#                 z = idx % dims[2]
#                 v = volume[x, y, z]
#                 if v > 0:
#                     find = True
#                     break
#             if label:
#                 results.append(scluster)
#             if find:
#                 label += 1
#                 scluster = 1
#                 volume[x, y, z] = -label
#                 current_a = [(x, y, z)]
#         else:
#             current_a = NextA
#
#     return volume, results
#
# @jit(parallel=True)
# def fill_holes(image_data):
#     print("\tSearching for holes in the image...")
#
#     dims = image_data.shape
#     volume = np.zeros((dims[0], dims[1], dims[2]), dtype=np.int32)
#
#     ssdx_sort = [-1, 1, 0, 0, 0, 0]
#     ssdy_sort = [0, 0, -1, 1, 0, 0]
#     ssdz_sort = [0, 0, 0, 0, -1, 1]
#
#     volume = find_holes(volume, dims)
#     volume, results = fill_connected_components(volume, dims, ssdx_sort, ssdy_sort, ssdz_sort)
#
#     for i in prange(dims[0]):
#         for j in prange(dims[1]):
#             for k in prange(dims[2]):
#                 if volume[i, j, k] < -1:
#                     image_data[i, j, k] = 255
#
#     print("\tNumber of filled holes: {}".format(len(results)))

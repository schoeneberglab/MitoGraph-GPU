import argparse
import os
import time
import numpy as np
from skimage import io
from skimage.morphology import skeletonize
from mitopology.mito_object import MitoObject
from imageTransforms import *

# Constants and global defaults
MITOGRAPH_VERSION = "v0.1"
_rad = 0.150
_dxy = -1.0
_dz = -1.0
_export_graph_files = True
_export_image_binary = False
_export_image_resampled = False
_scale_polydata_before_save = True
_export_nodes_label = True
_div_threshold = 0.1666667
_checkonly = False
_resample = -1.0
_improve_skeleton_quality = True

# Neighbor lookup table
ssdx_sort = [0, -1, 0, 1, 0, 0, -1, 0, 1, 0, -1, 1, 1, -1, -1, 0, 1, 0, -1, 1, 1, -1, -1, 1, 1, -1]
ssdy_sort = [0, 0, -1, 0, 1, 0, 0, -1, 0, 1, -1, -1, 1, 1, 0, -1, 0, 1, -1, -1, 1, 1, -1, -1, 1, 1]
ssdz_sort = [-1, 0, 0, 0, 0, 1, -1, -1, -1, -1, 0, 0, 0, 0, 1, 1, 1, 1, -1, -1, -1, -1, 1, 1, 1, 1]

def scale_polydata(polydata, mito_object):
    points = polydata.points
    points[:, 0] = mito_object['_dxy'] * (points[:, 0] + mito_object['Ox'])
    points[:, 1] = mito_object['_dxy'] * (points[:, 1] + mito_object['Oy'])
    points[:, 2] = mito_object['_dz'] * (points[:, 2] + mito_object['Oz'])
    polydata.points = points  # Update the points in the polydata object

def sample_background_intensity(scalars, N=1000):
    idx = np.random.randint(0, scalars.size, size=N)
    return np.min(scalars[idx])

def poisson_gen(mu):
    return np.random.poisson(mu)

def convert_16bit_to_8bit(image):
    # Check if the image is already 8-bit
    if image.point_data['ImageScalars'].dtype == np.uint8:
        return image
    
    # Check if the image is 16-bit
    if image.point_data['ImageScalars'].dtype == np.uint16:
        print("Converting from 16-bit to 8-bit...")

        # Create a new image for the 8-bit result
        image8 = image.copy(deep=True)

        # Get the scalars (pixel values) from the 16-bit image
        scalars_short = image.point_data['ImageScalars'] # Change the key if needed
        
        # Compute the range (min, max) of the pixel intensities
        intensity_range = (scalars_short.min(), scalars_short.max())
        print(f"\tOriginal intensities range: {intensity_range}")

        # Scale the 16-bit values to 8-bit values
        scalars_char = ((scalars_short - intensity_range[0]) / (intensity_range[1] - intensity_range[0]) * 255.0).astype(np.uint8)

        # Update the 8-bit image with the new scaled scalars
        image8.point_data['ImageScalars'] = scalars_char
        return image8

    # If the image is neither 8-bit nor 16-bit, return None
    else:
        return None

def ScanFolderForThisExtension(folder, extension):
    # Placeholder for actual implementation
    return [f for f in os.listdir(folder) if f.endswith(extension)]

def export_max_projection(image: pv.UniformGrid, file_name: str):
    """
    Save the max projection of a 3D image into a PNG file.
    
    Parameters:
    image (pv.UniformGrid): The input 3D image in pyvista format.
    file_name (str): The output PNG file name.
    """
    
    # Debug Message
    print("Saving Max projection...")

    # Get image dimensions
    dim = image.dimensions
    max_p = pv.UniformGrid((dim[0], dim[1], 1))
    n = dim[0] * dim[1]

    # Get the numpy array of the image data (assuming it's a scalar field)
    image_array = image['ImageScalars']  # Adjust the key to match the actual scalar name in your image

    # Create the array for the max projection
    max_projection = np.zeros((dim[0], dim[1]), dtype=np.uint8)

    # Vectorized max projection calculation
    max_projection = np.max(image_array.reshape(dim[0], dim[1], dim[2]), axis=2)

    # Set the max projection data into the new grid
    max_p.cell_data["MaxProjection"] = max_projection.flatten()

    # Write the max projection to a PNG file
    # max_p.plot(cpos="xy")  # Optional: visualize the projection before saving

    # Convert the projection to an image and save as PNG
    pv.save_texture_as_png(file_name, max_projection)

    # Debug Message
    print("File Saved!")

def export_detailed_max_projection(mito_object):

    # =======================================================================================
    #                 |                |                 |                |                 |
    #  Total MaxProj  |      First     |       Top       |       Top      |       Top       |
    # (original tiff) |      Slice     |     8 slices    |     surface    |     skeleton    |
    #                 |                |                 |                |                 |
    # =======================================================================================
    #                 |                |                 |                |                 |
    #  Total MaxProj  |      Last      |      Bottom     |     Bottom     |     Bottom      |
    #    (surface)    |      Slice     |     8 slices    |     surface    |     skeleton    |
    #                 |                |                 |                |                 |
    # =======================================================================================

    print("Saving Detailed Max projection...")

    # Construct file names
    tiff_file = Path(mito_object['FileName'] + ".tif")
    surface_file = Path(mito_object['FileName'] + "_mitosurface.vtk")
    skeleton_file = Path(mito_object['FileName'] + "_skeleton.vtk")

    # Read TIFF file
    try:
        image = io.imread(str(tiff_file))
    except FileNotFoundError:
        print(f"File {tiff_file} cannot be opened.")
        return

    # Convert from 16-bit to 8-bit if necessary
    image = convert_16bit_to_8bit(image)

    # Load surface and skeleton
    surface = pv.read(str(surface_file))
    skeleton = pv.read(str(skeleton_file))

    # Stack Dimensions
    dim = image.shape
    print(f"Dim = [{dim[0]}, {dim[1]}, {dim[2]}]")

    # Surface Bounds
    bounds = surface.bounds
    zi = round(bounds[4] / mito_object['_dz'])
    zi -= (zi > 1)
    zf = round(bounds[5] / mito_object['_dz'])
    zf += (zi < dim[2] - 1)

    print(f"Z = [{zi}, {zf}]")

    # Create Plane
    plane = pv.Plane(i_size=5 * dim[0], j_size=2 * dim[1], j_direction='y')

    # Max Projection Array
    max_p_array = np.zeros((5 * dim[0], 2 * dim[1]), dtype=np.uint8)

    # Max Projection bottom (vectorized)
    max_p_array[2 * dim[0]:3 * dim[0], :dim[1]] = np.max(image[:, :, zi:zi + 8], axis=2)

    # Max Projection top (vectorized)
    max_p_array[2 * dim[0]:3 * dim[0], dim[1]:] = np.max(image[:, :, zf - 8:zf], axis=2)

    # Partial surface Projection (vectorized)
    surface_points = np.round(surface.points / mito_object['_dxy']).astype(int)
    z_coords = np.round(surface.points[:, 2] / mito_object['_dz']).astype(int)

    mask_bottom = (zi <= z_coords) & (z_coords <= zi + 8)
    mask_top = (zf - 8 <= z_coords) & (z_coords <= zf)

    max_p_array[surface_points[mask_bottom][:, 0] + 3 * dim[0], surface_points[mask_bottom][:, 1]] = 255
    max_p_array[surface_points[mask_top][:, 0] + 3 * dim[0], surface_points[mask_top][:, 1] + dim[1]] = 255

    # Complete surface Projection (vectorized)
    max_p_array[surface_points[:, 0], surface_points[:, 1] + dim[1]] = 255

    # Partial skeleton Projection (vectorized)
    skeleton_points = np.round(skeleton.points / [mito_object['_dxy'], mito_object['_dxy'], mito_object['_dz']]).astype(int)
    z_coords_skeleton = skeleton_points[:, 2]

    mask_bottom_skeleton = (zi <= z_coords_skeleton) & (z_coords_skeleton <= zi + 8)
    mask_top_skeleton = (zf - 8 <= z_coords_skeleton) & (z_coords_skeleton <= zf)

    max_p_array[skeleton_points[mask_bottom_skeleton][:, 0] + 4 * dim[0], skeleton_points[mask_bottom_skeleton][:, 1]] = 255
    max_p_array[skeleton_points[mask_top_skeleton][:, 0] + 4 * dim[0], skeleton_points[mask_top_skeleton][:, 1] + dim[1]] = 255

    # Complete max projection (vectorized)
    max_p_array[:dim[0], dim[1]:] = np.max(image, axis=2)

    # First and last slice (vectorized)
    # Check this if dim[0] == dim[1]. Else some problem with logic in code.
    max_p_array[dim[0]:2 * dim[0], :dim[1]] = image[:, :, 0]
    max_p_array[dim[0]:2 * dim[0], dim[1]:] = image[:, :, dim[2] - 1]

    # Save the result as a PNG file
    output_image = (max_p_array / max_p_array.max() * 255).astype(np.uint8)
    io.imsave(str(Path(mito_object['FileName'] + "_detailed.png")), output_image)

    print(f"{mito_object['FileName']} [done]")

def dump_results(mito_object):
    # Open the output file
    with open(f"{mito_object['FileName']}.mitograph", "w") as findv:
        # Write attribute names
        findv.write("\t".join(attr['name'] for attr in mito_object['attributes']) + "\n")
        # Write attribute values
        findv.write("\t".join(f"{attr['value']:.5f}" for attr in mito_object['attributes']) + "\n")
    
    # Print completion message
    print(f"{mito_object['FileName']}\t[done]")

def export_config_file(mito_object, mitograph_version, _dxy, _dz, _rad, _div_threshold):
    # Boolean values formatting
    _t = "[True]"
    _f = "[False]"
    
    # Open config file for writing
    with open(f"{mito_object['Folder']}/mitograph.config", "w") as f:
        # Write the version info, adaptive algorithm if applicable
        if mito_object['_adaptive_threshold']:
            f.write(f"MitoGraph {mitograph_version} [Adaptive Algorithm]\n")
        else:
            f.write(f"MitoGraph {mitograph_version}\n")
        
        # Write folder path
        f.write(f"Folder: {mito_object['Folder']}\n")
        
        # Write block size if adaptive thresholding is enabled
        if mito_object['_adaptive_threshold']:
            f.write(f"NBlocks: {mito_object['_nblks']}\n")
        
        # Write pixel sizes
        f.write(f"Pixel size: -xy {_dxy:.4f}um, -z {_dz:.4f}um\n")
        
        # Write tubule radius
        f.write(f"Average tubule radius: -r {_rad:.4f}um\n")
        
        # Write scales
        f.write(f"Scales: -scales {mito_object['_sigmai']:.2f}")
        sigma = mito_object['_sigmai'] + mito_object['_dsigma']
        while sigma < mito_object['_sigmaf'] + 0.5 * mito_object['_dsigma']:
            f.write(f" {sigma:.2f}")
            sigma += mito_object['_dsigma']
        f.write("\n")
        
        # Write post-divergence threshold
        f.write(f"Post-divergence threshold: -threshold {_div_threshold:.5f}\n")
        
        # Write input type
        f.write(f"Input type: {mito_object['Type']}\n")
        
        # Write analyze and binary input flags
        f.write(f"Analyze: {_t if mito_object['_analyze'] else _f}\n")
        f.write(f"Binary input: {_t if mito_object['_binary_input'] else _f}\n")
        
        # Write current timestamp
        f.write(f"{time.ctime(time.time())}\n")


def convertToNumpyArray(image_data: pv.ImageData):
    # Access the scalars from the ImageData
    keys = image_data.point_data.keys()
    # Check if any scalar array exists
    if not keys:
        raise ValueError("No scalar data found in the ImageData.")
    
    scalars = image_data.point_data[keys[0]]  # Replace 'Scalars' with the actual name of your scalar array

    # Convert to NumPy array
    numpy_array = scalars.reshape(image_data.dimensions)  # Reshape according to the image dimensions

    # Rearrange the axes to convert from (x, y, z) to (z, y, x)
    numpy_array = np.transpose(numpy_array, (2, 1, 0))  # Change axes order

    return numpy_array

def convertToPloyData(image):
    # Step 2: Convert the binary numpy array to a PyVista structured grid
    # Get the indices of the non-zero elements (i.e., where the binary image is True)
    z_indices, y_indices, x_indices = np.nonzero(image)

    # Create a points array from the indices (z, y, x) format
    points = np.vstack((z_indices, y_indices, x_indices)).T
    return pv.PolyData(points)

def scale_polydata(poly_data, mitoObject):
    points = poly_data.points
    scaled_points = points.copy()  # Create a copy of the original points
    scaled_points[:, 0] = _dxy * (points[:, 0] + mitoObject.Ox)  # Scale x-coordinates
    scaled_points[:, 1] = _dxy * (points[:, 1] + mitoObject.Oy)  # Scale y-coordinates
    scaled_points[:, 2] = _dz * (points[:, 2] + mitoObject.Oz)   # Scale z-coordinates
    poly_data.points = scaled_points  # Update points in PolyData

def setOrigin(image_data, mitoObject):
    # Store the original origin
    origin = image_data.origin  # Get the original origin
    mitoObject.Ox, mitoObject.Oy, mitoObject.Oz = origin  # Store the original origin

    # Shift the points to the new origin (0,0,0)
    image_data.origin = (0.0, 0.0, 0.0)

def map_image_intensity(skeleton: pv.PolyData, image_data: pv.ImageData, nneigh: int):
    # Get image dimensions
    dim = image_data.dimensions

    # Get the skeleton points and round them to grid coordinates
    points = skeleton.points
    scaled_points = points / np.array([_dxy, _dxy, _dz])
    rounded_points = np.round(scaled_points).astype(int)

    # Initialize the intensity array
    intensities = np.zeros(len(rounded_points))

    # Neighbors offset arrays (assuming they are defined similarly to the original code)
    # ssdx_sort, ssdy_sort, and ssdz_sort should be defined as 1D NumPy arrays
    offsets = np.array(list(zip(ssdx_sort, ssdy_sort, ssdz_sort)))

    # Calculate intensity for each point in the skeleton
    for idx, (x, y, z) in enumerate(rounded_points):
        # Create an array of neighbor coordinates
        neighbor_coords = offsets + np.array([x, y, z])

        # Filter neighbors that are within bounds
        valid_neighbors = (
            (neighbor_coords[:, 0] >= 0) & (neighbor_coords[:, 0] < dim[0]) &
            (neighbor_coords[:, 1] >= 0) & (neighbor_coords[:, 1] < dim[1]) &
            (neighbor_coords[:, 2] >= 0) & (neighbor_coords[:, 2] < dim[2])
        )

        # Extract valid neighbor coordinates
        valid_neighbor_coords = neighbor_coords[valid_neighbors]

        # Extract intensity values from image data
        if valid_neighbor_coords.size > 0:
            intensities[idx] = np.mean([
                image_data.get_scalar_component_as_double(x, y, z, 0)
                for x, y, z in valid_neighbor_coords
            ])

    # Set the intensity array as a point data array in the skeleton
    skeleton.point_data['Intensity'] = intensities

def write_skeleton_to_txt(skeleton: pv.PolyData, mito_object: MitoObject):
    # Retrieve the point data arrays for Width and Intensity
    width_array = skeleton.point_data["Width"]
    intensity_array = skeleton.point_data["Intensity"]

    # Open a file to write the data
    with open(f"{mito_object.FileName}.txt", "w") as fw:
        # Write the header
        fw.write("line_id\tpoint_id\tx\ty\tz\twidth_(um)\tpixel_intensity\n")

        # Iterate through the cells (lines) and their points
        for edge in range(skeleton.n_cells):
            cell = skeleton.cells[edge]
            for id in range(len(cell)):
                p = cell[id]  # Point ID in the cell
                point = skeleton.points[p]  # Get the point coordinates
                # Write the data for the point
                fw.write(f"{edge}\t{id}\t{point[0]:.5f}\t{point[1]:.5f}\t{point[2]:.5f}\t"
                          f"{width_array[p]:.5f}\t{intensity_array[p]:.5f}\n")


def multiscale_vesselness(mitoObject):
    Image = None
    Dim = None

    if mitoObject.Type == "TIF":
        # Loading multi-paged TIFF file using scikit-image
        try:
            tiff_stack = pv.read(mitoObject.FileName + ".tif")
            setOrigin(tiff_stack, mitoObject)

            tiff_stack = convertToNumpyArray(tiff_stack)
            Dim = tiff_stack.shape

        except Exception as e:
            print(f"File {mitoObject.FileName}.tif cannot be opened. Error: {str(e)}")
            return -1
        
        # Exporting resampled images if required
        if mitoObject.export_image_resampled:
            resampled_stack = resize(tiff_stack, (Dim[0], Dim[1], Dim[2]), preserve_range=True)
            io.imsave(mitoObject.FileName + "_resampled.tif", resampled_stack.astype(np.uint16))

        if Dim[2] == 1:
            avg_bkgrd = sample_background_intensity(tiff_stack)

            print(f"2D Image Detected...")
            print(f"\tAvg Background Intensity: {avg_bkgrd:.3f}")

            sz = 7
            # Initialize the output image with background intensity
            Image = np.full((Dim[0], Dim[1], sz), avg_bkgrd, dtype=np.float32)
            
            # Generate independent Poisson noise for z < 2 or z > sz - 3
            Image[:, :, :2] = avg_bkgrd + 0.1 * np.random.poisson(avg_bkgrd, size=(Dim[0], Dim[1], 2))
            Image[:, :, -2:] = avg_bkgrd + 0.1 * np.random.poisson(avg_bkgrd, size=(Dim[0], Dim[1], 2))
            
            # Copy the 2D TIFF slice to the middle slices (2 ≤ z ≤ sz-3)
            Image[:, :, 2:sz-2] = np.repeat(tiff_stack[:, :, np.newaxis], sz-4, axis=2)

        else:
            if mitoObject.resample > 0:
                resample_factor = mitoObject.resample / mitoObject.dxy
                resampled_stack = resize(tiff_stack, (Dim[0], Dim[1], int(Dim[2] * resample_factor)), preserve_range=True)
                Image = resampled_stack
                mitoObject.dz = mitoObject.dxy
            else:
                Image = tiff_stack

    elif mitoObject.Type == "VTK":
        try:
            # Reading VTK file using PyVista
            Image = pv.read(mitoObject.FileName + "-mitovolume.vtk")
            setOrigin(Image, mitoObject)

            Image = convertToNumpyArray(Image)
        except Exception as e:
            print(f"File {mitoObject.FileName}-mitovolume.vtk cannot be opened. Error: {str(e)}")
            return -1
    else:
        print("Format not recognized.")
        return -1


    # Conversion 16-bit to 8-bit
    Image = convert_16bit_to_8bit(Image)
    Dim = Image.shape

    if not mitoObject._binary_input:
        # Vesselness and Divergence Calculation
        VSSS = np.zeros_like(Image)
        for sigma in np.arange(mitoObject._sigmai, mitoObject._sigmaf + 0.5 * mitoObject._dsigma, mitoObject._dsigma):
            AUX1, _, _ = get_vesselness(sigma, Image, mitoObject)
            VSSS = np.maximum(VSSS, AUX1)  # Updating VSSS with maximum values

        # Apply Divergence Filter and Binarization
        ImageEnhanced = get_divergence_filter(VSSS)
        # Binary = binarize_and_convert_double_to_char(ImageEnhanced, mitoObject._div_threshold)

        # Clean Boundaries, Label Components, and Fill Holes if necessary
        ImageEnhanced = clear_image_boundaries(ImageEnhanced)
        Volume, component_sizes, _ = label_connected_components(ImageEnhanced, _div_threshold)
        # Iterate over the labeled volume and remove small components
        for component_label, size in enumerate(component_sizes):  # Labels start from 1 (0 is background)
            if size <= 5:
                # Set all voxels of this component to 0
                ImageEnhanced[Volume == component_label] = 0
        
        # BINARIZATION
        Binary = binarize_and_convert_double_to_char(ImageEnhanced, _div_threshold)

        if mitoObject._improve_skeleton_quality:
            Binary = fill_holes(Binary)

        # Exporting segmented image
        if mitoObject._export_image_binary:
            io.imsave(mitoObject.FileName+".tif", Binary)
            # export_binary_image(Binary, mitoObject)

        # Max Projection and Surface Extraction
        export_max_projection(Binary, mitoObject)
        # surface = extract_surface_from_image(Binary, mitoObject._div_threshold)

        # Saving the surface as PolyData
        # surface.save(mitoObject.FileName + "_mitosurface.vtk")
        surface = get_iso_counters(ImageEnhanced, _div_threshold)
    else:
        Binary = Image.deep_copy()
        surface = get_iso_counters(Binary, 0.5)
    
    surface = convertToPloyData(surface)
    scale_polydata(surface, mitoObject)
    # savePolyData(surface, mitoObject)
    surface.save(mitoObject.FileName + ".vtk")

    #  Thinning skeleton function directly use scipy skeleton
    skeleton = skeletonize(Binary, method="lee")
    skeleton = convertToPloyData(skeleton)
    
    skeleton = skeleton.clean()
    # For now we avoid the graph analyzer code ----------------->

    scale_polydata(skeleton, mitoObject)

    estimate_tubule_width(skeleton, surface, mitoObject)
    estimate_tubule_length(skeleton)


    if mitoObject.Type == "TIF":
        # Load TIF file
        image_data = pv.read(mitoObject.FileName + ".tif")
    else:
        # Load VTK file
        image_data = pv.read(mitoObject.FileName + "-mitovolume.vtk")
    
    # Shift the origin to (0,0,0)
    image_data.origin = (0, 0, 0)

    map_image_intensity(skeleton, image_data, mitoObject)
    write_skeleton_to_txt(skeleton, mitoObject)

    get_volume_from_skeleton_length_and_width(skeleton, mitoObject)

    skeleton.save(mitoObject.FileName + "_skeleton.vtk")


def parse_arguments():
    parser = argparse.ArgumentParser(description="Process MitoGraph arguments.")
    
    # Parsing with default values from global variables
    parser.add_argument("-vtk", action="store_true", help="Use VTK input")
    parser.add_argument("-path", type=str, default="", help="Folder path")
    parser.add_argument("-xy", type=float, default=_dxy, help="XY pixel size")
    parser.add_argument("-z", type=float, default=_dz, help="Z pixel size")
    parser.add_argument("-rad", type=float, default=_rad, help="Radius")
    parser.add_argument("-scales", nargs=3, type=float, default=[1.00, 1.50, 6], help="Sigmai, Sigmaf, Nsigma values")
    parser.add_argument("-adaptive", type=int, default=None, help="Adaptive threshold with n blocks")
    parser.add_argument("-threshold", type=float, default=_div_threshold, help="Division threshold")
    parser.add_argument("-scale_off", action="store_false", help="Disable scaling polydata", default=_scale_polydata_before_save)
    parser.add_argument("-graph_off", action="store_false", help="Disable graph export", default=_export_graph_files)
    parser.add_argument("-labels_off", action="store_false", help="Disable node labels export", default=_export_nodes_label)
    parser.add_argument("-checkonly", action="store_true", help="Only check without full processing", default=_checkonly)
    parser.add_argument("-precision_off", action="store_false", help="Disable precision skeleton quality", default=_improve_skeleton_quality)
    parser.add_argument("-export_image_resampled", action="store_true", help="Export resampled image", default=_export_image_resampled)
    parser.add_argument("-export_image_binary", action="store_true", help="Export binary image", default=_export_image_binary)
    parser.add_argument("-binary", action="store_true", help="Use binary input")
    parser.add_argument("-resample", type=float, default=_resample, help="Resample value")
    parser.add_argument("-analyze", action="store_true", help="Analyze flag")
    
    return parser.parse_args()

def main():
    # Set most of these in mitobject itself. Will be helpful later
    global _rad, _dxy, _dz, _export_graph_files, _export_image_binary, _export_image_resampled
    global _scale_polydata_before_save, _export_nodes_label, _div_threshold, _checkonly, _resample
    global _improve_skeleton_quality


    args = parse_arguments()

    mitoObject = MitoObject(
        Type="VTK" if args.vtk else "TIF",
        Folder=args.path + "/" if args.path else "",
        _sigmai=args.scales[0],
        _sigmaf=args.scales[1],
        _nsigma=args.scales[2],
        _adaptive_threshold=args.adaptive is not None,
        _nblks=args.adaptive if args.adaptive else 3,
        _binary_input=args.binary,
        _analyze=args.analyze
    )

    # Manually update global variables with parsed arguments
    _rad = args.rad
    _dxy = args.xy
    _dz = args.z
    _export_graph_files = args._export_graph_files
    _export_image_binary = args._export_image_binary
    _export_image_resampled = args._export_image_resampled
    _scale_polydata_before_save = args._scale_polydata_before_save
    _export_nodes_label = args._export_nodes_label
    _div_threshold = args.threshold
    _checkonly = args.checkonly
    _resample = args.resample
    _improve_skeleton_quality = args._improve_skeleton_quality


    # Input validation
    if args.z < 0:
        print("Please, use -xy and -z to provide the pixel size.")
        return

    # List of files to process
    Files = ScanFolderForThisExtension(mitoObject.Folder, "-mitovolume.vtk") if mitoObject.Type == "VTK" else ScanFolderForThisExtension(mitoObject.Folder, ".tif")

    mitoObject._dsigma = (mitoObject._nsigma > 1) * ((mitoObject._sigmaf - mitoObject._sigmai) / (mitoObject._nsigma - 1)) + (mitoObject._nsigma == 1) * mitoObject._sigmaf

    print(f"[Starting MitoGraph...]")
    print(f"{len(Files)} files found. MitoGraph is running...")


    for file in Files:
            mitoObject.attributes.clear()
            mitoObject.FileName = file

            if args.checkonly:
                export_detailed_max_projection(mitoObject)
            else:
                multiscale_vesselness(mitoObject)
                dump_results(mitoObject)
                export_config_file(mitoObject)

            if mitoObject._analyze:
                pass
                #RunGraphAnalysis(file) --->Needs implementation

    print("Process complete. Exiting MitoGraph...")

if __name__ == "__main__":
    main()

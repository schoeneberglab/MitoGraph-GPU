import argparse
import os
import numpy as np
from skimage import io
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

# # Get X, Y, Z from ID in a 3D NumPy array
# def get_coords_from_id(id, dims):
#     z = id // (dims[0] * dims[1])
#     y = (id % (dims[0] * dims[1])) // dims[0]
#     x = id % dims[0]
#     return x, y, z

# # Get ID from X, Y, Z
# def get_id_from_coords(x, y, z, dims):
#     return x + y * dims[0] + z * dims[0] * dims[1]

# def get_reflected_id(x, y, z, dims):
#     rx = np.ceil(0.5 * dims[0])
#     ry = np.ceil(0.5 * dims[1])
#     rz = np.ceil(0.5 * dims[2])
    
#     sx = -rx if x - (rx - 0.5) < 0 else dims[0] - rx
#     sy = -ry if y - (ry - 0.5) < 0 else dims[1] - ry
#     sz = -rz if z - (rz - 0.5) < 0 else dims[2] - rz
    
#     return get_id_from_coords(x - sx, y - sy, z - sz, dims)

def sort_abs(l1, l2, l3):
    arr = sorted([l1, l2, l3], key=lambda x: abs(x))
    return arr

def frobenius_norm(M):
    return np.linalg.norm(M, 'fro')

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

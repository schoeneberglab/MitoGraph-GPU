import argparse
import os
import time
import numpy as np
from skimage import io
from skimage.transform import resize
from mitograph.mito_object import MitoObject
from mitograph.image_transforms import *

# Constants and global defaults
DEBUG = False
CUDA = True
MITOGRAPH_VERSION = "v4.0"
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

def dump_results(mito_object: MitoObject):
    # Saving network attributes in the individual file
    with open(f"{mito_object.FileName}.mitograph", "w") as findv:
        # Write attribute names
        findv.write("\t".join(attr.name for attr in mito_object.attributes) + "\n")
        # Write attribute values with five decimal places
        findv.write("\t".join(f"{attr.value:.5f}" for attr in mito_object.attributes) + "\n")

    # Also printing on the screen
    # print(f"{mito_object.FileName}\t[done]")

def export_config_file(mito_object: MitoObject):
    _t = "[True]"
    _f = "[False]"

    # Open the config file for writing
    with open(f"{mito_object.Folder}/mitograph.config", "w") as f:
        # Write header with version and algorithm info
        if mito_object._adaptive_threshold:
            f.write(f"MitoGraph {MITOGRAPH_VERSION} [Adaptive Algorithm]\n")
        else:
            f.write(f"MitoGraph {MITOGRAPH_VERSION}\n")

        # Write folder info
        f.write(f"Folder: {mito_object.Folder}\n")

        # Conditional writing based on adaptive threshold setting
        if mito_object._adaptive_threshold:
            f.write(f"NBlocks: {mito_object._nblks}\n")

        # Write pixel size, radius, and scales
        f.write(f"Pixel size: -xy {mito_object._dxy:.4f}um, -z {mito_object._dz:.4f}um\n")
        f.write(f"Average tubule radius: -r {mito_object._rad:.4f}um\n")

        # Write scales
        f.write(f"Scales: -scales {mito_object._sigmai:.2f}")
        sigma = mito_object._sigmai + mito_object._dsigma
        while sigma < mito_object._sigmaf + 0.5 * mito_object._dsigma:
            f.write(f" {sigma:.2f}")
            sigma += mito_object._dsigma
        f.write("\n")

        # Write post-divergence threshold
        f.write(f"Post-divergence threshold: -threshold {mito_object._div_threshold:.5f}\n")

        # Write input type, analyze, and binary input flags
        f.write(f"Input type: {mito_object.Type}\n")
        f.write(f"Analyze: {_t if mito_object._analyze else _f}\n")
        f.write(f"Binary input: {_t if mito_object._binary_input else _f}\n")

        # Write the current timestamp
        f.write(f"{time.ctime()}\n")

def ScanFolderForThisExtension(folder, extension):
    """
    Get all the files within a folder with extension provided
    """
    return [os.path.splitext(os.path.join(folder, f))[0] 
            for f in os.listdir(folder)
            if f.endswith(extension) and '_skeleton' not in f and '_surface' not in f ]

def convertToNumpyArray(image_data):
    '''
    Get the numpy array from the pyvista object and flip the y-axis
    '''
    # Access the scalars from the ImageData
    keys = image_data.point_data.keys()
    # Check if any scalar array exists
    if not keys:
        raise ValueError("No scalar data found in the ImageData.")
    
    scalars = image_data.point_data[keys[0]]  # Replace 'Scalars' with the actual name of your scalar array

    # Convert to NumPy array
    numpy_array = scalars.reshape(image_data.dimensions[::-1])  # Reshape according to the image dimensions
    return numpy_array[:, ::-1, :]

def setOrigin(image_data, mito_object):
    # Store the original origin
    origin = image_data.origin  # Get the original origin
    mito_object.Ox, mito_object.Oy, mito_object.Oz = origin  # Store the original origin

    # Shift the points to the new origin (0,0,0)
    image_data.origin = (0.0, 0.0, 0.0)

def multiscale_vesselness(mito_object, gpu_id):
    Image = None
    Dim = None
    print("Reading file : ", mito_object.FileName)
    if mito_object.Type == "TIF":
        # Loading multi-paged TIFF file using scikit-image
        try:
            tiff_stack = pv.read(mito_object.FileName + ".tif")
            setOrigin(tiff_stack, mito_object)

            tiff_stack = convertToNumpyArray(tiff_stack)
            Dim = tiff_stack.shape

        except Exception as e:
            print(f"File {mito_object.FileName}.tif cannot be opened. Error: {str(e)}")
            return -1
        
        # Exporting resampled images if required
        if _export_image_resampled:
            resampled_stack = resize(tiff_stack, (Dim[0], Dim[1], Dim[2]), preserve_range=True)
            io.imsave(mito_object.FileName + "_resampled.tif", resampled_stack.astype(np.uint16))

        if Dim[0] == 1:
            avg_bkgrd = sample_background_intensity(tiff_stack)

            print(f"2D Image Detected...")
            print(f"\tAvg Background Intensity: {avg_bkgrd:.3f}")

            sz = 7
            # Initialize the output image with background intensity
            Image = np.full((Dim[0], Dim[1], sz), avg_bkgrd, dtype=np.float32)
            
            # Generate independent Poisson noise for z < 2 or z > sz - 3
            Image[:2, :, :] = avg_bkgrd + 0.1 * np.random.poisson(avg_bkgrd, size=(Dim[0], Dim[1], 2))
            Image[-2:, :, :] = avg_bkgrd + 0.1 * np.random.poisson(avg_bkgrd, size=(Dim[0], Dim[1], 2))
            
            # Copy the 2D TIFF slice to the middle slices (2 ≤ z ≤ sz-3)
            Image[:, :, 2:sz-2] = np.repeat(tiff_stack[:, :, np.newaxis], sz-4, axis=2)

        else:
            if _resample > 0:
                resample_factor = _resample / mito_object._dxy
                resampled_stack = resize(tiff_stack, (int(Dim[0] * resample_factor), Dim[1], Dim[2]), preserve_range=True)
                Image = resampled_stack
                mito_object._dz = mito_object._dxy
            else:
                Image = tiff_stack

    elif mito_object.Type == "VTK":
        try:
            # Reading VTK file using PyVista
            Image = pv.read(mito_object.FileName + "-mitovolume.vtk")
            setOrigin(Image, mito_object)

            Image = convertToNumpyArray(Image)
        except Exception as e:
            print(f"File {mito_object.FileName}-mitovolume.vtk cannot be opened. Error: {str(e)}")
            return -1
    else:
        print("Format not recognized.")
        return -1
    
    thinning3D(Image, mito_object, gpu_id, _improve_skeleton_quality, _export_image_binary)


def run(
    path="",
    xy=_dxy,
    z=_dz,
    rad=_rad,
    scales=[1.00, 1.50, 6],
    adaptive=None,
    threshold=_div_threshold,
    scale_off=_scale_polydata_before_save,
    graph_off=_export_graph_files,
    labels_off=_export_nodes_label,
    checkonly=_checkonly,
    improve_skeleton_quality=_improve_skeleton_quality,
    export_image_resampled=_export_image_resampled,
    export_image_binary=_export_image_binary,
    vtk=False,
    binary=False,
    resample=_resample,
    analyze=False,
    gpu_id=0):

    """
    Executes the full MitoGraph GPU-based image processing pipeline on a set of
    3D or 2D mitochondrial images within a specified folder.

    This function serves as the core entry point for programmatic execution
    (equivalent to the command-line interface defined in `parse_arguments()`).
    It initializes a `MitoObject`, configures parameters such as voxel size,
    radius, filtering scales, thresholding options, and GPU ID, then iterates
    through all compatible image files in the target folder to perform
    segmentation, skeletonization, and export of analysis results.

    Parameters
    ----------
    path : str, optional
        Folder containing image files to process. If omitted, current directory
        is used.
    xy : float, optional
        Pixel size in the XY plane (µm/pixel).
    z : float, optional
        Pixel size along the Z axis (µm/pixel). Must be positive.
    rad : float, optional
        Average tubule radius (µm) used for vesselness filtering.
    scales : list of float, optional
        Three values defining the multiscale filtering setup:
        `[sigma_i, sigma_f, n_sigma]` for initial scale, final scale, and
        number of scale steps.
    adaptive : int or None, optional
        Enables adaptive thresholding if provided. The integer value specifies
        the number of spatial blocks for adaptive division.
    threshold : float, optional
        Divergence threshold used for filtering and skeleton refinement.
    scale_off : bool, optional
        If False, disables polydata rescaling prior to export.
    graph_off : bool, optional
        If False, disables graph file (.graphml or similar) export.
    labels_off : bool, optional
        If False, disables export of node label files.
    checkonly : bool, optional
        If True, performs only input scanning and metadata export without
        running full vesselness or skeletonization.
    improve_skeleton_quality : bool, optional
        If True, enables post-processing to improve skeleton quality and
        connectivity.
    export_image_resampled : bool, optional
        If True, exports resampled TIFF stacks after resizing.
    export_image_binary : bool, optional
        If True, saves binary (thresholded) versions of processed images.
    vtk : bool, optional
        If True, reads VTK image files (`-mitovolume.vtk`) instead of TIFFs.
    binary : bool, optional
        Indicates that the input files are already binary masks.
    resample : float, optional
        Resampling voxel size (µm) for isotropic scaling. If negative or zero,
        no resampling is performed.
    analyze : bool, optional
        Enables downstream network analysis after skeleton extraction.
    gpu_id : int, optional
        Index of the GPU device to use for CUDA-accelerated computation.
    """

    start_time = time.time()

    # Create the MitoObject instance
    mitoObject = MitoObject(
        Type="VTK" if vtk else "TIF",
        Folder=path + "/" if path else "",
        _sigmai=scales[0],
        _sigmaf=scales[1],
        _nsigma=scales[2],
        _dxy=xy,
        _dz=z,
        _rad=rad,
        _div_threshold=threshold,
        _adaptive_threshold=adaptive is not None,
        _nblks=adaptive if adaptive else 3,
        _binary_input=binary,
        _analyze=analyze,
    )

    # Update global variables
    global _rad, _dxy, _dz, _export_graph_files, _export_image_binary, _export_image_resampled
    global _scale_polydata_before_save, _export_nodes_label, _div_threshold, _checkonly, _resample
    global _improve_skeleton_quality

    _rad = rad
    _dxy = xy
    _dz = z
    _export_graph_files = graph_off
    _export_image_binary = export_image_binary
    _export_image_resampled = export_image_resampled
    _scale_polydata_before_save = scale_off
    _export_nodes_label = labels_off
    _div_threshold = threshold
    _checkonly = checkonly
    _resample = resample
    _improve_skeleton_quality = improve_skeleton_quality

    # Input validation
    if z < 0:
        print("Please, use -xy and -z to provide the pixel size.")
        return

    # List of files to process
    Files = ScanFolderForThisExtension(mitoObject.Folder, "-mitovolume.vtk") if mitoObject.Type == "VTK" else ScanFolderForThisExtension(mitoObject.Folder, ".tif")

    mitoObject._dsigma = (
        (mitoObject._nsigma > 1) * ((mitoObject._sigmaf - mitoObject._sigmai) / (mitoObject._nsigma - 1))
        + (mitoObject._nsigma == 1) * mitoObject._sigmaf
    )

    print(f"[Starting MitoGraph...]")
    print(f"{len(Files)} files found. MitoGraph is running...")

    for file in Files:
        mitoObject.attributes.clear()
        mitoObject.FileName = file
        if checkonly:
            pass
            # export_detailed_max_projection(mitoObject)    --> Needs implementation
        else:
            multiscale_vesselness(mitoObject, gpu_id)
            dump_results(mitoObject)
            export_config_file(mitoObject)

        if mitoObject._analyze:
            pass
            # RunGraphAnalysis(file) ---> Needs implementation

    print("Time taken (seconds):", round((time.time() - start_time), 3))
    print("Process complete. Exiting MitoGraph...")
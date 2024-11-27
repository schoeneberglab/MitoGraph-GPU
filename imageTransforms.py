# Implement all image transform realted functions in this file. Use pyvista, numpy and skimage
import numpy
import cupy as cp
import pyvista as pv
# from scipy.ndimage import label, gaussian_filter, binary_fill_holes
from cupyx.scipy.ndimage import label, gaussian_filter, binary_fill_holes, convolve, labeled_comprehension
# from skimage.measure import marching_cubes
# from skimage.transform import resize
# from numpy.linalg import eigh
from skimage.morphology import skeletonize
from cupy.linalg import eigvalsh
from scipy.spatial import KDTree
from skimage import io, img_as_ubyte
from mitopology.mito_object import MitoObject, Attribute
import time
import igraph as ig
# import torch

IMAGE_SHAPE = None
DEBUG = False

def export_max_projection(image, mitoObject):
    """
    Save the max projection of a 3D image into a PNG file.
    
    Parameters:
    image (cp.ndarray): The icput 3D image in numpy format.
    file_name (str): The output PNG file name.
    """
    
    # Debug Message
    if DEBUG:
        print("Saving Max projection...")

    # Vectorized max projection calculation
    max_projection = numpy.max(image, axis=0)[::-1, :]
    io.imsave(mitoObject.FileName + "_binary_max_projection.png", max_projection)

    # Debug Message
    if DEBUG:
        print("File Saved!")

# Define the CUDA kernel for average intensity calculation
average_intensity_kernel = cp.ElementwiseKernel(
    'raw T image, raw int32 coords, int32 depth, int32 height, int32 width',
    'T output',
    '''
        // Get coordinate indices for current point
        int idx = i * 3;
        int z = coords[idx];
        int y = coords[idx + 1];
        int x = coords[idx + 2];
        
        // Initialize sum and count
        T sum = 0;
        
        // Check 6-connected neighbors
        int dx[6] = {0, 0, 0, 0, 1, -1};
        int dy[6] = {0, 0, 1, -1, 0, 0};
        int dz[6] = {1, -1, 0, 0, 0, 0};
        
        // Process each neighbor
        for (int n = 0; n < 6; n++) {
            int nx = x + dx[n];
            int ny = y + dy[n];
            int nz = z + dz[n];
            
            if (nz >= 0 && nz < depth && 
                ny >= 0 && ny < height && 
                nx >= 0 && nx < width) {
                sum += image[nz * height * width + ny * width + nx];
            }
        }
        
        // Calculate average
        output = sum / 6;
    ''',
    'average_intensity_kernel'
)

# Define the CUDA kernel for smoothing edge coordinates
smoothing_edge_coordinates_kernel = cp.ElementwiseKernel(
    'raw T vol, raw float16 coords, int32 depth, int32 height, int32 width',
    'float16 output_z, float16 output_y, float16 output_x',
    '''
        // Get coordinate indices for current point
        int idx = i * 3;
        int z = (int)round(coords[idx]);
        int y = (int)round(coords[idx + 1]);
        int x = (int)round(coords[idx + 2]);

        // Check 26-neighbors
        int ssdx[26] = {-1, 0, 1,-1, 0, 1,-1, 0, 1,-1, 0, 1,-1, 1,-1, 0, 1,-1, 0, 1,-1, 0, 1,-1, 0, 1};
        int ssdy[26] = {-1,-1,-1,-1,-1,-1,-1,-1,-1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1};
        int ssdz[26] = { 1, 1, 1, 0, 0, 0,-1,-1,-1, 1, 1, 1, 0, 0,-1,-1,-1, 1, 1, 1, 0, 0, 0,-1,-1,-1};

        int curr_val = vol[z*height*width + y*width + x];
        int prev_idx = -1;
        int nxt_idx = -1;
        int neigh = 0;
        
        // Process 26 neighbors and check if we find 2 new neighbor
        for (int n = 0; n < 26 && curr_val > 0; n++) {
            int nx = x + ssdx[n];
            int ny = y + ssdy[n];
            int nz = z + ssdz[n];

            if (nz >= 0 && nz < depth && 
                ny >= 0 && ny < height && 
                nx >= 0 && nx < width) {
                int val = vol[nz*height*width + ny*width + nx];
                if (val == curr_val) {
                    neigh = 0;
                    break;
                }
                if (val > 0) {
                    neigh += 1;
                    if (prev_idx == -1) {
                        prev_idx = val - 1;
                    } else {
                        nxt_idx = val - 1;
                    }
                }
            }
        }

        if (neigh != 2) {
            output_z = coords[idx]; 
            output_y = coords[idx + 1];
            output_x = coords[idx + 2];
        } else {
            prev_idx = 3 * prev_idx;
            nxt_idx = 3 * nxt_idx;
            output_z = (1.0 / 3.0) * (coords[prev_idx] + coords[idx] + coords[nxt_idx]);
            output_y = (1.0 / 8.0) * (coords[prev_idx + 1] + 6*coords[idx + 1] + coords[nxt_idx + 1]);
            output_x = (1.0 / 8.0) * (coords[prev_idx + 2] + 6*coords[idx + 2] + coords[nxt_idx + 2]);
        }
        
    ''',
    'smooth_edge_coordinates_kernel'
)

def scale_polydata(polydata, mito_object, _dxy, _dz):
    points = polydata.points
    points[:, 0] = _dxy * (points[:, 0] + mito_object.Ox)
    points[:, 1] = _dxy * (points[:, 1] + mito_object.Oy)
    points[:, 2] = _dz * (points[:, 2] + mito_object.Oz)
    polydata.points = points  # Update the points in the polydata object

def generate_surface(image, mitoObject, _dxy, _dz, _div_threshold):
    pvUniformGrid = pv.wrap(image.transpose(2, 1, 0))
    surface = pvUniformGrid.contour(isosurfaces=[_div_threshold])
    surface = surface.compute_normals(point_normals=True, cell_normals=False)
    scale_polydata(surface, mitoObject, _dxy, _dz)
    return surface

def sample_background_intensity(scalars, N=1000):
    idx = cp.random.randint(0, scalars.size, size=N)
    return cp.min(scalars[idx])

def poisson_gen(mu):
    return cp.random.poisson(mu)

def clear_image_boundaries(image):
    image[[0, -1], :, :] = 0
    image[:, [0, -1], :] = 0
    image[:, :, [0, -1]] = 0
    return image

def convert_16bit_to_8bit(image):
    # Check if the image is already 8-bit
    # if image.point_data['ImageScalars'].dtype == cp.uint8:
    #     return image
    if image.dtype == cp.uint8:
        return image
    
    if image.dtype == cp.uint16:
        # Compute the range (min, max) of the pixel intensities
        intensity_range = (image.min(), image.max())
        # print(f"\tOriginal intensities range: {intensity_range}")

        # Scale the 16-bit values to 8-bit values
        image8 = ((image - intensity_range[0]) / (intensity_range[1] - intensity_range[0]) * 255.0).astype(cp.uint8)
        return image8

    # If the image is neither 8-bit nor 16-bit, return None
    else:
        return None


def binarize_and_convert_double_to_char(image, threshold):
    """
    Converts double scalars to unsigned char and binarizes based on threshold.
    
    Parameters:
        image (pyvista.UniformGrid): The icput image data.
        threshold (float): The threshold for binarization.
        
    Returns:
        pyvista.UniformGrid: The output image with unsigned char scalars.
    """
    
    if threshold > 0:
        # Binarization based on the threshold
        # scalars_char = cp.where(scalars_double <= threshold, 0, 255).astype(cp.uint8)
        image8 = cp.where(image <= threshold, 0, 255).astype(cp.uint8)
    else:
        # Normalize and convert double to char (0-255 range)
        image8 = (255*(image - image.min()) / (image.max() - image.min())).astype(cp.uint8)
    
    return image8

def label_connected_components(image_data, threshold, connectivity=6):
    """
    Label connected components in a 3D volume using 6-way connectivity.
    
    Parameters:
    - image_data: 3D NumPy array representing the image/volume data
    - threshold: Threshold to binarize the image (consider values above the threshold)
    - connectivity: Number of neighbors for connectivity (default is 6)
    
    Returns:
    - labeled_volume: 3D array with labeled components
    - component_sizes: List of component sizes
    - num_components: Number of connected components
    """
    # Binary volume based on threshold (1 = object, 0 = background)
    binary_volume = (image_data > threshold).astype(cp.int32)
    
    # Define the connectivity for 6-way in 3D (connectivity in x, y, z directions)
    if connectivity == 6:
        # Create the 6-connectivity structure
        structure = cp.array([[[0, 0, 0], [0, 1, 0], [0, 0, 0]],  # z-1 slice
                              [[0, 1, 0], [1, 1, 1], [0, 1, 0]],  # z slice
                              [[0, 0, 0], [0, 1, 0], [0, 0, 0]]]) # z+1 slice
    else:
        # Default to 26-connectivity if a different value is provided
        structure = cp.ones((3, 3, 3), dtype=cp.int32)
    
    # Label connected components
    labeled_volume, num_components = label(binary_volume, structure=structure)
    
    # Calculate the size of each component (bincount returns number of voxels per label)
    component_sizes = cp.bincount(labeled_volume.ravel())
    
    # Return labeled volume, component sizes (ignoring size for label 0), and number of components
    return labeled_volume, component_sizes, num_components

def fill_holes(image_data):
    """
    Fill holes in a 3D image using a connected-component labeling approach, fully vectorized.

    Parameters:
        image_data (pyvista.UniformGrid): The icput 3D image grid.
        
    Returns:
        pyvista.UniformGrid: The output 3D image grid with filled holes.
    """
    
    # Define 6-connectivity offsets for neighbors (shift in x, y, z directions)
    structure = cp.array([[[0, 0, 0], 
                        [0, 1, 0], 
                        [0, 0, 0]], 
                        
                        [[0, 1, 0], 
                        [1, 1, 1], 
                        [0, 1, 0]], 
                        
                        [[0, 0, 0], 
                        [0, 1, 0], 
                        [0, 0, 0]]])

    return binary_fill_holes(image_data, structure)

# ================================================================
#   ROUTINES FOR VESSELNESS CALCUATION VIA DISCRETE APPROCH
# =================================================================
def get_image_derivative_discrete(image, direction):
    """
    Calculate image derivatives using discrete differences.
    
    Parameters:
    - image: NumPy array containing the image/scalar data.
    - dim: Tuple containing the dimensions of the 3D image (x, y, z).
    - direction: 'x', 'y', or 'z' indicating the derivative direction.
    
    Returns:
    - derivative: A NumPy array with the computed derivative.
    """

    # If assumed image data is scalar data only.We need to convert to shape as required 
    
    # Initialize derivative array
    derivative = cp.zeros_like(image)
    
    # Boundary conditions
    if direction == 'z':
        # Forward and backward differencing at boundaries
        derivative[0, :, :] = image[1, :, :] - image[0, :, :]
        derivative[-1, :, :] = image[-1, :, :] - image[-2, :, :]
        # Central differencing inside the volume
        derivative[1:-1, :, :] = (image[2:, :, :] - image[:-2, :, :]) / 2.0

    elif direction == 'y':
        # Forward and backward differencing at boundaries
        derivative[:, 0, :] = image[:, 1, :] - image[:, 0, :]
        derivative[:, -1, :] = image[:, -1, :] - image[:, -2, :]
        # Central differencing inside the volume
        derivative[:, 1:-1, :] = (image[:, 2:, :] - image[:, :-2, :]) / 2.0

    elif direction == 'x':
        # Forward and backward differencing at boundaries
        derivative[:, :, 0] = image[:, :, 1] - image[:, :, 0]
        derivative[:, :, -1] = image[:, :, -1] - image[:, :, -2]
        # Central differencing inside the volume
        derivative[:, :, 1:-1] = (image[:, :, 2:] - image[:, :, :-2]) / 2.0

    return derivative


def compute_hessian_eigenvalues_and_frobenius(image, sigma, adaptive=False):
    """
    Compute the Hessian matrix, eigenvalues, and Frobenius norm for each voxel
    in the image using Gaussian smoothing and get_image_derivative_discrete filters, all in a single
    vectorized function.

    Parameters:
    - image: 3D numpy array representing the image
    - sigma: Standard deviation for Gaussian smoothing

    Returns:
    - L1, L2, L3: Eigenvalues of the Hessian matrix at each point in the image (3D arrays)
    - frobenius_norm: Frobenius norm of the Hessian matrix at each point (3D array)
    """
    
    # Step 1: Apply Gaussian smoothing
    # print("Hessian Eigne Values : ", image.shape, image.dtype)
    # image_smoothed = gaussian_filter(image, sigma=sigma, radius=int(10*sigma))
    image_smoothed = gaussian_filter(image, sigma=sigma)


    # Step 2: Compute first-order derivatives (using get_image_derivative_discrete filter)
    Dx = cp.gradient(image_smoothed, axis=2)
    Dy = cp.gradient(image_smoothed, axis=1)
    Dz = cp.gradient(image_smoothed, axis=0)

    # Step 3: Compute second-order derivatives (Hessian components)
    Dxx = cp.gradient(Dx, axis=2)
    Dyy = cp.gradient(Dy, axis=1)
    Dzz = cp.gradient(Dz, axis=0)
    Dxy = cp.gradient(Dy, axis=2)
    Dxz = cp.gradient(Dz, axis=2)
    Dyz = cp.gradient(Dz, axis=1)
    
    # Step 4: Create a Hessian matrix of shape (p, q, r, 3, 3)
    p, q, r = image.shape
    hessian = cp.zeros((p, q, r, 3, 3))

    # Fill in the Hessian matrix components
    hessian[..., 0, 0] = Dxx
    hessian[..., 1, 1] = Dyy
    hessian[..., 2, 2] = Dzz
    hessian[..., 0, 1] = Dxy
    hessian[..., 1, 0] = Dxy
    hessian[..., 0, 2] = Dxz
    hessian[..., 2, 0] = Dxz
    hessian[..., 1, 2] = Dyz
    hessian[..., 2, 1] = Dyz

    # Step 5: Compute Frobenius norm of the Hessian matrix at each point
    frobenius_norm = cp.sqrt(cp.sum(hessian**2, axis=(-2, -1)))

    diagonal_sums = cp.einsum('...ii->...', hessian)

    # Step 2: Create a mask where diagonal sums are negative
    mask = diagonal_sums < 0
    
    # Step 3: Preallocate space for eigenvalues (shape: (p, q, r, 3))
    eigenvalues = cp.zeros((p, q, r, 3))
    
    # Step 4: Only compute eigenvalues where diagonal sums are negative
    # Flatten the Hessian for easier manipulation of selected matrices
    reshaped_hessian_flat = hessian.reshape(-1, 3, 3)
    mask_flat = mask.flatten()
    
    # Apply mask to get only relevant matrices for eigenvalue computation
    hessian_submatrices = reshaped_hessian_flat[mask_flat]
    
    # computed_eigenvalues, _ = eigh(hessian_submatrices)
    computed_eigenvalues = eigvalsh(hessian_submatrices)
    eigenvalues[mask] = computed_eigenvalues

    eigenvalues = cp.take_along_axis(
                    eigenvalues,
                    cp.abs(eigenvalues).argsort(axis=-1),
                    axis=-1
                )
    is_tie = cp.logical_and(cp.round(cp.abs(eigenvalues[..., 0]), 6) == cp.round(cp.abs(eigenvalues[..., 1]), 6), eigenvalues[..., 0] < 0)
    eigenvalues[..., [0, 1]] = cp.where(is_tie[..., None], eigenvalues[..., [1, 0]], eigenvalues[..., [0, 1]])
    L1, L2, L3 = eigenvalues[..., 0], eigenvalues[..., 1], eigenvalues[..., 2]
    
    # Step 8: Apply Frobenius norm threshold to the eigenvalues
    if not adaptive:
        frob_thresh = cp.sqrt(frobenius_norm.max())
        mask = frobenius_norm < frob_thresh
        L1[mask] = 0.0
        L2[mask] = 0.0
        L3[mask] = 0.0

    return L1, L2, L3, frobenius_norm


def compute_hessian_eigenvalues_and_frobenius_z_threshold(image, sigma, nblks):
    dim = image.shape
    L1, L2, L3, frobenius_norm = compute_hessian_eigenvalues_and_frobenius(image, sigma, adaptive=True)
    
    # Step 7: Create FThresh array
    FThresh = cp.zeros((dim[0], nblks, nblks))

    pad_x = nblks - dim[2] % nblks if dim[2] % nblks > 0 else 0
    pad_y = nblks - dim[1] % nblks if dim[1] % nblks > 0 else 0
    padded_forbeius_norm = cp.pad(frobenius_norm, ((0, 0), (0, pad_y), (0, pad_x)))
    
    dims_norm = padded_forbeius_norm.shape
    padded_forbeius_norm = padded_forbeius_norm.reshape(dims_norm[0], nblks, dims_norm[1] // nblks, nblks, dims_norm[2] // nblks)

    # Update FThresh using Fro value
    FThresh = cp.max(padded_forbeius_norm, axis=(2, 4))

    # Step 9: Normalize FThresh
    FThresh = cp.sqrt(FThresh)

    # Step 10: Region-based thresholding
    # # Create an extended version of Fro for neighbor summation

    # Create the 6-connectivity structure
    structure = cp.array([[[0, 0, 0], [0, 1 / 6, 0], [0, 0, 0]],  # z-1 slice
                            [[0, 1 / 6, 0], [1 / 6, 0, 1 / 6], [0, 1 / 6, 0]],  # z slice
                            [[0, 0, 0], [0, 1 / 6, 0], [0, 0, 0]]]) # z+1 slice
    frobneigh = convolve(frobenius_norm, structure, output=frobenius_norm.dtype, mode="constant")

    # Apply region-based thresholding
    block_x = ((nblks * cp.arange(dim[2]))[None, :] / dim[2]).astype(int)
    block_y = ((nblks * cp.arange(dim[1]))[:, None] / dim[1]).astype(int)
    # print(block_x.shape, block_y.shape)

    # Convert blocks back to a linear index for L1, L2, L3
    threshold_mask = frobneigh < FThresh[:, block_y, block_x]
    
    L1[threshold_mask] = 0.0
    L2[threshold_mask] = 0.0
    L3[threshold_mask] = 0.0

    return L1, L2, L3, FThresh 


# ================================================================
#   VESSELNESS ROUTINE
# ================================================================

def get_vesselness(sigma, image_data, mitoObject):
    # Constants
    c = 500.0
    beta = 0.5
    alpha = 0.5
    std = 2 * c * c
    rbd = 2 * beta * beta
    rad = 2 * alpha * alpha
    
    # Check if adaptive threshold is enabled and compute Hessian eigenvalues
    if mitoObject._adaptive_threshold:
        L1, L2, L3, _ = compute_hessian_eigenvalues_and_frobenius_z_threshold(image_data, sigma, mitoObject._nblks)
    else:
        L1, L2, L3, _ = compute_hessian_eigenvalues_and_frobenius(image_data, sigma)
    
    # Vectorized condition to mask where l2 < 0 and l3 < 0
    mask = (L2 < 0) & (L3 < 0)

    # Initialize result array (vesselness values)
    vesselness = cp.zeros_like(L1)

    # Calculate Ra = |l2| / |l3| and Rb = |l1| / sqrt(l2 * l3) where mask is True
    ra = cp.abs(L2[mask]) / cp.abs(L3[mask])
    ran = -(ra ** 2)

    rb = cp.abs(L1[mask]) / cp.sqrt(L2[mask] * L3[mask])
    rbn = -(rb ** 2)

    # Calculate Frobenius norm: st = sqrt(l1^2 + l2^2 + l3^2) and squared, then negated
    st = cp.sqrt(L1[mask] ** 2 + L2[mask] ** 2 + L3[mask] ** 2)
    stn = -(st ** 2)

    # Calculate vesselness function
    ft_new = (1 - cp.exp(ran / rad)) * cp.exp(rbn / rbd) * (1 - cp.exp(stn / std))

    # Store vesselness values in the masked region
    vesselness[mask] = ft_new
    # print("Remaining vesselnes Time taken for 1 sigma: .......", (time.time() - start_time) * 1000)
    return vesselness, L2, L3


#  ================================================================
#    DIVERGENCE FILTER
# =================================================================

# Optimise it later
def get_divergence_filter(Scalars, s=2):
    p, q, r = Scalars.shape
    V = cp.zeros((p, q, r, 6, 3), dtype="float")
    V[..., 0, :] = cp.stack(cp.gradient(cp.roll(Scalars, shift=-s, axis=0)), axis=-1)
    V[..., 1, :] = cp.stack(cp.gradient(cp.roll(Scalars, shift=s, axis=0)), axis=-1)
    V[..., 2, :] = cp.stack(cp.gradient(cp.roll(Scalars, shift=-s, axis=1)), axis=-1)
    V[..., 3, :] = cp.stack(cp.gradient(cp.roll(Scalars, shift=s, axis=1)), axis=-1)
    V[..., 4, :] = cp.stack(cp.gradient(cp.roll(Scalars, shift=-s, axis=2)), axis=-1)
    V[..., 5, :] = cp.stack(cp.gradient(cp.roll(Scalars, shift=s, axis=2)), axis=-1)

    magnitude = cp.linalg.norm(V, axis=-1, keepdims=True)
    magnitude[magnitude == 0] = 1e-10  # Avoid division by zero
    V = V / magnitude

    divergence = cp.zeros_like(Scalars)
    divergence[s+1:-s-1, s+1:-s-1, s+1:-s-1] = (V[s+1:-s-1, s+1:-s-1, s+1:-s-1, 0, 0] - V[s+1:-s-1, s+1:-s-1, s+1:-s-1, 1, 0]) +\
                                                (V[s+1:-s-1, s+1:-s-1, s+1:-s-1, 2, 1] - V[s+1:-s-1, s+1:-s-1, s+1:-s-1, 3, 1]) +\
                                                 (V[s+1:-s-1, s+1:-s-1, s+1:-s-1, 4, 2] - V[s+1:-s-1, s+1:-s-1, s+1:-s-1, 5, 2])

    mask = cp.logical_or(divergence >= 0, Scalars == 0 )
    divergence[mask] = 0
    divergence = -1 * divergence / 6.0

    return divergence

# /* ================================================================
#    WIDTH ANALYSIS
# =================================================================*/
def estimate_tubule_width(skeleton_points, surface: pv.PolyData, mito_object):
    # print("Calculating tubules width...")

    # Step 1: Extract points from skeleton and surface
    # skeleton_points = skeleton.points
    surface_points = surface.points

    # Step 2: Create a KDTree for fast nearest neighbor searches
    tree = KDTree(surface_points)

    # Parameters
    n = 3  # Number of closest points to consider
    N = len(skeleton_points)  # Number of points in the skeleton

    # Step 3: Find the nearest neighbors for all skeleton points
    distances, _ = tree.query(skeleton_points, k=n)

    # Step 4: Calculate widths based on the distances
    widths = 2.0 * numpy.sum(distances, axis=1) / n  # Average width for each point

    # Step 5: Calculate average width and standard deviation
    av_w = numpy.mean(widths)
    sd_w = numpy.std(widths)

    # Step 6: Assign the calculated widths to the skeleton as point data
    # skeleton.point_data["Width"] = widths

    # Step 7: Store attributes in mito_object
    mito_object.attributes.append(Attribute("Average width (um)", av_w))
    mito_object.attributes.append(Attribute("Std width (um)", sd_w))

    return widths  # Return widths if needed

# # def estimate_tubule_length(skeleton: pv.PolyData):
#     N = skeleton.n_points  # Number of points in the skeleton
#     lengths = cp.zeros(N)  # Initialize length array

#     # Step 1: Extract points from the skeleton
#     points = skeleton.points

#     # Step 2: Initialize the lengths for each edge
#     # Iterate through all cells (edges) of the skeleton
#     for edge in range(skeleton.n_cells):
#         cell = skeleton.get_cell(edge)  # Get the current cell (edge)
#         point_ids = cell.point_ids  # Get point IDs for this edge

#         # Step 3: Calculate lengths for this edge
#         edge_points = points[point_ids]
#         edge_length = cp.sum(cp.sqrt(cp.sum(cp.diff(edge_points, axis=0)**2, axis=1)))

#         # Step 4: Assign length to all points in this edge
#         lengths[point_ids] = edge_length

#     # Step 5: Assign the calculated lengths to the skeleton as point data
#     skeleton.point_data["Length"] = lengths

def get_volume_from_skeleton_length_and_width(edges, distances, widths, mito_object: MitoObject):
    # Retrieve points and width data
    R1 = 0.5 * widths[edges[:, 0]]
    R2 = 0.5 * widths[edges[:, 1]]
    volumes = (numpy.pi / 3.0) * distances * (R1**2 + R1*R2 + R2**2)
    
    # Calculate total length and total volume
    total_length = numpy.sum(distances)
    # total_volume = numpy.sum(volumes)

    # Store attributes in mito_object
    mito_object.attributes.append(Attribute("Total length (um)", total_length))
    mito_object.attributes.append(Attribute("Volume from length (um3)", total_length * (numpy.pi * (mito_object._rad ** 2))
))


def loop_identifications(binary_image, improve_quality=True):
    # Initialize volume array
    volume = cp.zeros_like(binary_image, dtype=cp.int16)
    volume[binary_image > 0] = -1
    self_loops = 0

    if improve_quality:
        # Step 1: Label connected components (26-connected) in the 3D binary image
        labeled_image, _ = label(binary_image, structure=cp.ones((3, 3, 3)))

        # Step 2: Count the neighbors for each voxel by convolving with a 3x3x3 structure (excluding self)
        structure = cp.ones((3, 3, 3), dtype=int)
        structure[1, 1, 1] = 0  # Exclude the center voxel itself
        
        neighbor_count = convolve(binary_image, structure, output=cp.int16, mode='constant')

        # Step 3: Detect junctions where the number of neighbors != 2
        # -1 is used to ignore the center voxel when calculating junction points.
        junctions_mask = cp.logical_and((labeled_image > 0), (neighbor_count != 2))
        # Assuming labeled_image and junctions_mask are already defined
        # Find all unique labels where junctions_mask is True
        unique_labels = cp.unique(labeled_image[junctions_mask])

        # Update junctions_mask to True wherever labeled_image has one of the unique labels
        junctions_mask |= cp.isin(labeled_image, unique_labels)

        # For loop nodes or fixed components, get the junctions with max index value
        _, occurence = cp.unique(cp.where(~junctions_mask, labeled_image, 0), return_index=True)
        volume[cp.unravel_index(occurence[1:], volume.shape)] = cp.arange(1, occurence.shape[0])
        self_loops = len(occurence[1:])
    
    return volume, self_loops

def get_junctions(binary_image):
    # Step 1: Identify all non-zero points in the image
    volume, self_loops = loop_identifications(binary_image)

    # Step 2: Count neighbors by convolving with a 3x3x3 kernel (excluding self)
    structure = cp.ones((3, 3, 3), dtype=bool)
    structure[1, 1, 1] = 0  # Exclude the center voxel itself
    neighbor_count = convolve(binary_image, structure, output=cp.int16, mode='constant')

    # Step 3: Create a junctions mask where the number of neighbors is not equal to 2
    junctions_mask = cp.logical_and((binary_image == 1), (neighbor_count != 2))

    indices = cp.where(junctions_mask)
    volume[indices] = cp.arange(indices[0].shape[0]) + self_loops + 1

    return volume

def merge_fn(val, pos):
    # print("fn says: %s : %s" % (val, pos))
    # indices = cp.unravel_index(pos, IMAGE_SHAPE)
    # print("Index grouped : ",indices)
    return cp.mean(cp.array(cp.unravel_index(pos, IMAGE_SHAPE)), axis=1)

def merge_junction(volume):
    
    junctions_mask = volume > 0
    # Step 1: Label connected components in the junctions mask
    labeled_components, ncc = label(junctions_mask, structure=cp.ones((3, 3, 3)))
    # print("Number of labeled componnests or junctions after merging : ", ncc)
    points = labeled_comprehension(volume, labeled_components, cp.arange(1, ncc+1), func=merge_fn, out_dtype=object, default=None, pass_positions=True)
    # Step 2: Get minimum values for connectivity
    volume[junctions_mask] = labeled_components[junctions_mask]
    # # Step 3: Get all other places where vol = -1, give ascending order of voxel label
    # degree_2_indices = cp.where(volume == -1)
    # volume[degree_2_indices] = cp.arange(degree_2_indices[0].shape[0]) + ncc + 1
    
    # points = cp.concatenate((cp.stack(points, axis=0), cp.vstack(degree_2_indices).T), axis=0).astype(cp.float16)
    return ncc, cp.stack(points, axis=0).astype(cp.float16)

def get_edge_length(vertices, edges):
    """
    Calculate lengths of edges in a 3D mesh using CuPy GPU acceleration.
    
    Parameters:
    vertices: cp.ndarray of shape (N, 3) containing 3D coordinates
    edges: cp.ndarray of shape (M, 2) containing pairs of vertex indices that form edges
    
    Returns:
    cp.ndarray of shape (M,) containing the length of each edge
    """

    # Get start and end points of each edge
    start_points = vertices[edges[:, 0]]  # Shape: (M, 3)
    end_points = vertices[edges[:, 1]]    # Shape: (M, 3)
    
    # Calculate differences between start and end points
    edge_vectors = end_points - start_points      # Shape: (M, 3)
    
    # Calculate squared distances and take square root
    return cp.sqrt(cp.sum(edge_vectors ** 2, axis=1))

def get_average_intensity_gpu(image_gpu, coordinates):
    """
    Calculate average intensity around given coordinates using 6-connectivity in a 3D image using GPU.
    
    Parameters:
    image_3d: 3D numpy array representing the image
    coordinates: Nx3 array of coordinates (x, y, z)
    
    Returns:
    numpy array of average intensities for each coordinate
    """
    
    # Round coordinates and convert to int32
    coords_gpu = cp.round(coordinates).astype(cp.int32)
    
    # Get image dimensions
    depth, height, width = IMAGE_SHAPE
    
    # Initialize output array
    output_gpu = cp.zeros(len(coordinates), dtype=image_gpu.dtype)
    
    # Run the kernel
    average_intensity_kernel(
        image_gpu, 
        coords_gpu, 
        depth, 
        height, 
        width,
        output_gpu
    )
    
    # Return result as numpy array
    return output_gpu

def smooth_edge_coordinates(volume, points):
    """
        1. Smooth all the coordinates wherever neighbour count = 2
        2. Vol label and points index match for us. This will be easy indexing
    """

    # Get image dimensions
    depth, height, width = IMAGE_SHAPE

    # Initialize output array
    output_gpu_z = cp.zeros(len(points), dtype=points.dtype)
    output_gpu_y = cp.zeros(len(points), dtype=points.dtype)
    output_gpu_x = cp.zeros(len(points), dtype=points.dtype)

    # Run the kernel and stack the output later
    smoothing_edge_coordinates_kernel(
        volume,
        points,
        depth,
        height,
        width,
        output_gpu_z,
        output_gpu_y,
        output_gpu_x
    )

    # Return result by stacking them across columns
    return cp.stack((output_gpu_z, output_gpu_y, output_gpu_x), axis=1)

"""
    1. For classical graph generation :
        a. Run label components wherever vol has value -1.
        b. Run the same dist metric in same considering triu and there muse exactly 2 points with 1 neighbour.
        c. Get the sum after scaling with dxy and dz. 
        d. Get those indices where neighbour is 1 and search the neighbourhood of those in vol get the nearest pos values
        e. We got the classical points and total edge distance.
        f. This should give us classical graph.
"""
# def generate_classical_graph(points, volume, _dxy, _dz):
#     """
#         Vol: Contains positive value at junctions and -1 where there is a voxel
#         Points: 3D Coordinates of junctions
#         Most Imp Property: Volume value at junction index - 1 = Index of coordinates in points
#     """
#     degree_2_vol = (volume == -1)
#     labeled_vol, ncc = label(degree_2_vol, structure=cp.ones((3, 3, 3)))
    
#     def get_junction_fn(val, pos):
#         vol_shape = volume.shape
#         indices = cp.array(cp.unravel_index(pos, vol_shape)).T
#         if len(indices) > 1:
#             dist_matrix = cp.sqrt(cp.sum((indices[:, cp.newaxis, :] - indices[cp.newaxis, :, :]) ** 2, axis=-1))
#             threshold = cp.sqrt(3)
#             mask = cp.triu(dist_matrix <= threshold, k=1)  # Consider only the upper triangular matrix for unique pairs
#             unique_pairs = cp.argwhere(mask)
#             # Applying the transformation
#             coords = cp.zeros_like(indices, dtype=cp.float16)
#             coords[:, 2] = indices[:, 2] * _dxy  # Apply dxy to the first dimension
#             coords[:, 1] = indices[:, 1] * _dxy  # Apply dxy to the second dimension
#             coords[:, 2] = indices[:, 0] * _dz   # Apply dz to the third dimension

#             # Step 1: Calculate distances for unique pairs and sum them up
#             first_points = coords[unique_pairs[:, 0]]  # Get the first point in each unique pair
#             second_points = coords[unique_pairs[:, 1]]  # Get the second point in each unique pair
#             total_distance_sum = cp.sum(cp.sqrt(cp.sum((first_points - second_points) ** 2, axis=1)))  # Compute distances

#             flat_unique_pairs = unique_pairs.flatten()
#             unique, counts = cp.unique(flat_unique_pairs, return_counts=True)
#             degree_one_coords_indices = unique[counts == 1]  # Get indices where degree is 1

#             # Retrieve the coordinates from 'indices'
#             degree_one_coords = indices[degree_one_coords_indices]
        
#             assert len(degree_one_coords_indices) == 2 # This assert is just to check we get to as only 2 degree indices there will be a cut point somehwere

#             # Get 26 neighbour hood the index and get the positive value
#             offsets = cp.array([[i, j, k] for i in [-1, 0, 1] for j in [-1, 0, 1] for k in [-1, 0, 1] if not (i == 0 and j == 0 and k == 0)])


#             # Grab the first coordinate and it's corresponding positive junction
#             negihbour_hood = degree_one_coords[0] + offsets
#             valid_neighbourhood = cp.all((negihbour_hood >= 0) & (negihbour_hood < cp.array(vol_shape)), axis=1)
#             valid_neighbourhood = negihbour_hood[valid_neighbourhood]

#             neighborhood_values = volume[valid_neighbourhood[:, 0], valid_neighbourhood[:, 1], valid_neighbourhood[:, 2]]
#             # Get positive values
#             positive_values = cp.unique(neighborhood_values[neighborhood_values > 0])
#             assert len(positive_values) == 1 # This should be true else it should have been a junction

#             junction_coord0 = positive_values[0] - 1 # Directly get the index of points coordinate


#             # Grab the second coordinate and it's corresponding positive junction
#             negihbour_hood = degree_one_coords[1] + offsets
#             valid_neighbourhood = cp.all((negihbour_hood >= 0) & (negihbour_hood < cp.array(vol_shape)), axis=1)
#             valid_neighbourhood = negihbour_hood[valid_neighbourhood]

#             neighborhood_values = volume[valid_neighbourhood[:, 0], valid_neighbourhood[:, 1], valid_neighbourhood[:, 2]]
#             # Get positive values
#             positive_values = cp.unique(neighborhood_values[neighborhood_values > 0])
#             assert len(positive_values) == 1 # This should be true else it should have been a junction
#             junction_coord1 = positive_values[0] - 1 # Directly get the index of points coordinate

#             total_distance_sum += cp.sqrt(cp.sum(((points[junction_coord0] - degree_one_coords[0]) * cp.array([_dxy, _dxy, _dz])) ** 2))
#             total_distance_sum += cp.sqrt(cp.sum(((points[junction_coord1] - degree_one_coords[1]) * cp.array([_dxy, _dxy, _dz])) ** 2))

#             return cp.array([junction_coord0, junction_coord1, total_distance_sum])
#         else:
#             return cp.array([-1, -1, 0])


#     classic_graph_data = labeled_comprehension(labeled_vol, labeled_vol, cp.arange(1, ncc + 1), func=get_junction_fn, out_dtype=object, default=None, pass_positions=True)
#     classic_graph_data = cp.stack(classic_graph_data, axis=0)
#     classic_graph_data = classic_graph_data[classic_graph_data[:, 2] != 0] # Remove self loops or single voxels

#     return classic_graph_data[:, :2], classic_graph_data[:, 2]

def generating_graph(original_img, skeleton, _dxy, _dz, _ox, _oy, _oz):
    vol = get_junctions(skeleton)
    labels, points = merge_junction(volume=vol)

    """
        We will generate classical graph here and then proceed for full graph.
        It's too expensive to work load this approach on GPU. Let's discuss this
    """
    # classical_edges, classical_dist = generate_classical_graph(volume=vol, points=points, _dxy=_dxy, _dz=_dz)
    
    
    # Step 3: Get all other places where vol = -1, give ascending order of voxel label
    degree_2_indices = cp.where(vol == -1)
    vol[degree_2_indices] = cp.arange(degree_2_indices[0].shape[0]) + labels + 1
    
    points = cp.concatenate((points, cp.vstack(degree_2_indices).T), axis=0).astype(cp.float16)

    junctions = cp.argwhere(vol > 0)
    if labels == 0:
            print("Z-stack seems to be empty. Aborting...")
            return None

    dist_matrix = cp.sqrt(cp.sum((junctions[:, cp.newaxis, :] - junctions[cp.newaxis, :, :]) ** 2, axis=-1))
    threshold = cp.sqrt(3)
    mask = cp.triu(dist_matrix <= threshold, k=1)  # Consider only the upper triangular matrix for unique pairs
    unique_pairs = cp.argwhere(mask)


    edges_shape = unique_pairs.shape
    junction_indices = unique_pairs.ravel()
    vol_indices = junctions[junction_indices]
    edges = (vol[vol_indices[:, 0], vol_indices[:, 1], vol_indices[:, 2]] - 1).reshape(edges_shape)

    # Filter out self loops from edges. This can occur as we went for precise junction points
    mask = (edges[:, 0] != edges[:, 1])
    edges = edges[mask]

    # Consider we have an original image, we have to map intensities
    # Get intensities from below using cuda kernel
    for _ in range(3):
        points = smooth_edge_coordinates(vol, points)
    intensities = get_average_intensity_gpu(original_img, points)

    # Get coordinates using mitoObject
    points[:, 2] = _dxy * (points[:, 2] + _ox)
    points[:, 1] = _dxy * (points[:, 1] + _oy)
    points[:, 0] = _dz * (points[:, 0] + _oz)
    points = points[:, ::-1]

    # Remove all edges have same source and target -----> represents the self loops not needed
    edge_weight = get_edge_length(points, edges)
    # return points.get(), edges.get(), edge_weight.get(), intensities.get(), classical_edges.get(), classical_dist.get(), labels
    return points.get(), edges.get(), edge_weight.get(), intensities.get(), None, None, labels


def thinning3D(image_cpu, mitoObject, gpu_id, _dxy, _dz, _div_threshold=0.1666667, _improve_skeleton_quality=True, _export_image_binary=False):
    with cp.cuda.Device(gpu_id):
        global IMAGE_SHAPE
        IMAGE_SHAPE = image_cpu.shape
        original_image = cp.asarray(image_cpu)
        # Conversion 16-bit to 8-bit
        Image = convert_16bit_to_8bit(original_image)
        
        if not mitoObject._binary_input:
            # Vesselness and Divergence Calculation
            VSSS = cp.zeros_like(Image)
            for sigma in cp.arange(mitoObject._sigmai, mitoObject._sigmaf + 0.5 * mitoObject._dsigma, mitoObject._dsigma):
                AUX1, _, _ = get_vesselness(sigma, Image, mitoObject)
                VSSS = cp.maximum(VSSS, AUX1)  # Updating VSSS with maximum values

            ImageEnhanced = get_divergence_filter(VSSS)

            ImageEnhanced = clear_image_boundaries(ImageEnhanced)
            
            Volume, component_sizes, _ = label_connected_components(ImageEnhanced, _div_threshold)
            # Iterate over the labeled volume and remove small components
            for component_label, size in enumerate(component_sizes):  # Labels start from 1 (0 is background)
                if size <= 5:
                    # Set all voxels of this component to 0
                    ImageEnhanced[Volume == component_label] = 0
            
            # print("Number of components : ", ncc, " Total sizes : ", component_sizes)
            
            # BINARIZATION
            Binary = binarize_and_convert_double_to_char(ImageEnhanced, _div_threshold)

            if _improve_skeleton_quality:
                Binary = fill_holes(Binary)

            Binary = Binary.get()
            surface = generate_surface(ImageEnhanced.get(), mitoObject, _dxy, _dz, _div_threshold)
            # Exporting segmented image
            if _export_image_binary:
                io.imsave(mitoObject.FileName+".tif", Binary)
        else:
            Binary = Image.get()
            surface = generate_surface(Binary, mitoObject, _dxy, _dz, 0.5)

        # surface_cpu = Binary.get() #Convert this to polydata later to save the surface
        skeleton_cpu = skeletonize(Binary, method="lee")
        coordinates, edges, edge_weight, intensity, classical_edges, classical_dist, n_junctions = generating_graph(original_image, cp.asarray(skeleton_cpu), _dxy, _dz, mitoObject.Ox, mitoObject.Oy, mitoObject.Oz)

        mitoObject.attributes.append(Attribute("Volume from voxels ", len(numpy.argwhere(Binary > 0)) * _dxy * _dxy * _dz))
        widths = estimate_tubule_width(coordinates, surface, mitoObject)
        get_volume_from_skeleton_length_and_width(edges, edge_weight, widths, mitoObject)
        # classical_g = ig.Graph(n=labels, edges=classical_edges, directed=False)
        #  # Set vertex properties using numpy arrays directly
        # classical_g.vs['coordinate'] = coordinates[:labels]  # Storing the entire 3D coordinates as a numpy array
        # classical_g.vs['intensity'] = intensity[:labels]  # Intensity values
        # classical_g.vs['index'] = numpy.arange(labels)  # Index as a numpy array
        # classical_g.es['distance'] = classical_dist

        g = ig.Graph(n=len(coordinates), edges=edges, directed=False)
        # Set vertex properties using numpy arrays directly
        g.vs['coordinate'] = coordinates  # Storing the entire 3D coordinates as a numpy array
        g.vs['intensity'] = intensity  # Intensity values
        g.vs['index'] = numpy.arange(len(coordinates))  # Index as a numpy array
        g.es['distance'] = edge_weight
        g.vs['width'] = widths
        g.vs["junction"] = [True] * n_junctions + [False] * (len(coordinates) - n_junctions)

        export_max_projection(img_as_ubyte(Binary), mitoObject)
        
        g.write_pickle(mitoObject.FileName + "_full_graph.pkl")
        # classical_g.write_pickle(mitoObject.FileName + "_classical_graph.pkl")
        surface.save(mitoObject.FileName + "_surface.vtk")
        io.imsave(mitoObject.FileName + "_skeleton.tif",img_as_ubyte(skeleton_cpu))
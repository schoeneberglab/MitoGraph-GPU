# Implement all image transform realted functions in this file. Use pyvista, numpy and skimage
import numpy as np
import pyvista as pv
from scipy.ndimage import label, gaussian_filter, binary_fill_holes
from skimage.measure import marching_cubes
from skimage.transform import resize
from numpy.linalg import eigh
from scipy.spatial import KDTree
from skimage import io
from mitopology.mito_object import MitoObject, Attribute
import time
import torch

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

def clear_image_boundaries(image):
    image[[0, -1], :, :] = 0
    image[:, [0, -1], :] = 0
    image[:, :, [0, -1]] = 0
    return image

def convert_16bit_to_8bit(image):
    # Check if the image is already 8-bit
    # if image.point_data['ImageScalars'].dtype == np.uint8:
    #     return image
    if image.dtype == np.uint8:
        return image
    
    # Check if the image is 16-bit
    # if image.point_data['ImageScalars'].dtype == np.uint16:
    if image.dtype == np.uint16:
        # print("Converting from 16-bit to 8-bit...")

        # Create a new image for the 8-bit result
        image8 = image.copy()

        # Get the scalars (pixel values) from the 16-bit image
        # scalars_short = image.point_data['ImageScalars'] # Change the key if needed
        
        # Compute the range (min, max) of the pixel intensities
        intensity_range = (image8.min(), image8.max())
        # print(f"\tOriginal intensities range: {intensity_range}")

        # Scale the 16-bit values to 8-bit values
        image8 = ((image8 - intensity_range[0]) / (intensity_range[1] - intensity_range[0]) * 255.0).astype(np.uint8)

        # Update the 8-bit image with the new scaled scalars
        # image8.point_data['ImageScalars'] = scalars_char
        return image8

    # If the image is neither 8-bit nor 16-bit, return None
    else:
        return None


def binarize_and_convert_double_to_char(image, threshold):
    """
    Converts double scalars to unsigned char and binarizes based on threshold.
    
    Parameters:
        image (pyvista.UniformGrid): The input image data.
        threshold (float): The threshold for binarization.
        
    Returns:
        pyvista.UniformGrid: The output image with unsigned char scalars.
    """
    # Create a shallow copy of the input image
    image8 = image.copy()

    # # Extract 'ImageScalars' from the input image
    # scalars_double = image.point_data['ImageScalars']
    # N = len(scalars_double)
    
    # # Get the intensity range of the scalars
    # range_min, range_max = scalars_double.min(), scalars_double.max()
    
    # # Create an array to hold the unsigned char data
    # scalars_char = np.zeros(N, dtype=np.uint8)
    
    if threshold > 0:
        # Binarization based on the threshold
        # scalars_char = np.where(scalars_double <= threshold, 0, 255).astype(np.uint8)
        image8 = np.where(image8 <= threshold, 0, 255).astype(np.uint8)
    else:
        # Normalize and convert double to char (0-255 range)
        # scalars_char = (255 * (scalars_double - range_min) / (range_max - range_min)).astype(np.uint8)
        image8 = (255*(image8 - image8.min()) / (image8.max() - image8.min()))
    # Set the new scalars in the image, using 'ImageScalars' name
    # image8.point_data['ImageScalars'] = scalars_char
    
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
    binary_volume = (image_data > threshold).astype(np.int32)
    
    # Define the connectivity for 6-way in 3D (connectivity in x, y, z directions)
    if connectivity == 6:
        # Create the 6-connectivity structure
        structure = np.array([[[0, 0, 0], [0, 1, 0], [0, 0, 0]],  # z-1 slice
                              [[0, 1, 0], [1, 1, 1], [0, 1, 0]],  # z slice
                              [[0, 0, 0], [0, 1, 0], [0, 0, 0]]]) # z+1 slice
    else:
        # Default to 26-connectivity if a different value is provided
        structure = np.ones((3, 3, 3), dtype=np.int32)
    
    # Label connected components
    labeled_volume, num_components = label(binary_volume, structure=structure)
    
    # Calculate the size of each component (bincount returns number of voxels per label)
    component_sizes = np.bincount(labeled_volume.ravel())
    
    # Return labeled volume, component sizes (ignoring size for label 0), and number of components
    return labeled_volume, component_sizes[1:], num_components

def fill_holes(image_data):
    """
    Fill holes in a 3D image using a connected-component labeling approach, fully vectorized.

    Parameters:
        image_data (pyvista.UniformGrid): The input 3D image grid.
        
    Returns:
        pyvista.UniformGrid: The output 3D image grid with filled holes.
    """
    # dims = image_data.dimensions

    # Extract scalar data (as a numpy array)
    # scalars = image_data.point_data['ImageScalars']
    
    # Create a binary volume: 1 for holes (where scalar is 0), 0 otherwise
    # volume = np.where(image_data == 0, 1, 0)
    
    # Define 6-connectivity offsets for neighbors (shift in x, y, z directions)
    structure = np.array([[[0, 0, 0], 
                        [0, 1, 0], 
                        [0, 0, 0]], 
                        
                        [[0, 1, 0], 
                        [1, 1, 1], 
                        [0, 1, 0]], 
                        
                        [[0, 0, 0], 
                        [0, 1, 0], 
                        [0, 0, 0]]])

    return binary_fill_holes(image_data, structure)
    
    # Reshape the volume for easier handling
    # volume = volume.reshape(dims)

    # Perform connected component labeling using scipy's label function
   
    # labeled_volume, _ = label(volume, structure=structure)

    # Now, we modify only the scalar data at the points where the label indicates a filled hole
    # mask = labeled_volume < -1  # Find points where label < -1 (i.e., filled holes)
    # Can't use -1 here need to change this
    # image_data[labeled_volume < -1] = 255
    # We only modify the points/scalars that correspond to these points in the original data
    # scalars[mask.ravel()] = 255  # Set the scalar value to 255 for points in filled holes
    # image_data[mask] = 255
    # Update the image data with the modified scalar values
    # image_data.point_data['ImageScalars'] = scalars

    return image_data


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
    derivative = np.zeros_like(image)
    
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


def compute_hessian_eigenvalues_and_frobenius(image, sigma):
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
    image_smoothed = gaussian_filter(image, sigma=sigma)

    # Step 2: Compute first-order derivatives (using get_image_derivative_discrete filter)
    Dx = np.gradient(image_smoothed, axis=2)
    Dy = np.gradient(image_smoothed, axis=1)
    Dz = np.gradient(image_smoothed, axis=0)

    # Step 3: Compute second-order derivatives (Hessian components)
    Dxx = np.gradient(Dx, axis=2)
    Dyy = np.gradient(Dy, axis=1)
    Dzz = np.gradient(Dz, axis=0)
    Dxy = np.gradient(Dy, axis=2)
    Dxz = np.gradient(Dz, axis=2)
    Dyz = np.gradient(Dz, axis=1)
    
    start_time = time.time()
    # Step 4: Create a Hessian matrix of shape (p, q, r, 3, 3)
    p, q, r = image.shape
    hessian = np.zeros((p, q, r, 3, 3))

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
    frobenius_norm = np.sqrt(np.sum(hessian**2, axis=(-2, -1)))


    # print("Hessian after gradients Time taken for 1 sigma: .......", (time.time() - start_time) * 1000)
    
    
    # Step 6: Compute eigenvalues for each Hessian matrix
    # # reshaped_hessian = hessian.reshape(-1, 3, 3)
    # # Check the diagonal sums and set eigenvalues to zero if needed
    # diagonal_sums = np.trace(reshaped_hessian, axis1=1, axis2=2)
    # eigenvalues, _ = eigh(reshaped_hessian)
    # eigenvalues[diagonal_sums >= 0] = 0
    # eigenvalues = eigenvalues.reshape(p, q, r, 3)
    
    
    start_time = time.time()
    # Step 1: Calculate diagonal sums for each 3x3 matrix in the reshaped Hessian
    diagonal_sums = np.einsum('...ii->...', hessian)

    # Step 2: Create a mask where diagonal sums are negative
    mask = diagonal_sums < 0
    
    # Step 3: Preallocate space for eigenvalues (shape: (p, q, r, 3))
    eigenvalues = np.zeros((p, q, r, 3))
    
    # Step 4: Only compute eigenvalues where diagonal sums are negative
    # Flatten the Hessian for easier manipulation of selected matrices
    reshaped_hessian_flat = hessian.reshape(-1, 3, 3)
    mask_flat = mask.flatten()
    
    # Apply mask to get only relevant matrices for eigenvalue computation
    hessian_submatrices = reshaped_hessian_flat[mask_flat]

    # Step 5: Compute eigenvalues for those matrices where diagonal sum is negative
    # if hessian_submatrices.size > 0:
    
    computed_eigenvalues, _ = eigh(hessian_submatrices)
    eigenvalues[mask] = computed_eigenvalues

    # start_time = time.time()

    # # Convert Hessian to PyTorch tensor
    # reshaped_hessian_torch = torch.tensor(hessian)
    
    # # Step 1: Calculate diagonal sums
    # diagonal_sums = reshaped_hessian_torch.diagonal(dim1=-2, dim2=-1).sum(-1)
    
    # # Step 2: Create a mask
    # mask = diagonal_sums < 0

    # # Step 3: Compute eigenvalues for all matrices
    # eigenvalues = torch.linalg.eigh(reshaped_hessian_torch).eigenvalues
    
    # # Step 4: Set eigenvalues to zero where diagonal sums are non-negative
    # eigenvalues[~mask] = 0
    
    # # return eigenvalues.numpy()
    # eigenvalues = eigenvalues.numpy()
    print("Eigen Value Time taken befor sort for 1 sigma: .......", (time.time() - start_time) * 1000)

    start_time = time.time()
    # Step 7: Sort eigenvalues at each point (L1 <= L2 <= L3)
    eigenvalues.sort(axis=-1)
    print("Eigen Value Time taken for sort for 1 sigma: .......", (time.time() - start_time) * 1000)
    start_time = time.time()
    L1, L2, L3 = eigenvalues[..., 0], eigenvalues[..., 1], eigenvalues[..., 2]
    
    # Step 8: Apply Frobenius norm threshold to the eigenvalues
    frob_thresh = np.sqrt(frobenius_norm.max())
    mask = frobenius_norm < frob_thresh
    L1[mask] = 0.0
    L2[mask] = 0.0
    L3[mask] = 0.0
    print("Eigen Value Time taken after sort for 1 sigma: .......", (time.time() - start_time) * 1000)

    return L1, L2, L3, frobenius_norm


def compute_hessian_eigenvalues_and_frobenius_z_threshold(image, sigma, nblks):
    # start_time = time.time()
    dim = image.shape
    L1, L2, L3, frobenius_norm = compute_hessian_eigenvalues_and_frobenius(image, sigma)
    # print("Hessian Eigen Value Time taken for 1 sigma: .......", (time.time() - start_time) * 1000)
    # Step 7: Create FThresh array
    FThresh = np.zeros((dim[0], nblks, nblks))

    pad_x = nblks - dim[2] % nblks if dim[2] % nblks > 0 else 0
    pad_y = nblks - dim[1] % nblks if dim[1] % nblks > 0 else 0
    padded_forbeius_norm = np.pad(frobenius_norm, ((0, 0), (0, pad_y), (0, pad_x)))

    dims_norm = padded_forbeius_norm.shape
    padded_forbeius_norm = padded_forbeius_norm.reshape(dims_norm[0], nblks, dims_norm[1] // nblks, nblks, dims_norm[2] // nblks)

    # Update FThresh using Fro values
    FThresh = np.maximum(padded_forbeius_norm, axis=(2, 4))

    # Step 9: Normalize FThresh
    FThresh = np.sqrt(FThresh)

    Fro = np.zeros(image.shape, dtype="float")
    # Step 10: Region-based thresholding
    # Create an extended version of Fro for neighbor summation
    extended_Fro = np.pad(Fro.reshape(dim), pad_width=1, mode='edge')

    # Collect neighbors and average
    frobneigh = (
        extended_Fro[1:-1, 1:-1, :-2] +
        extended_Fro[1:-1, 1:-1, 2:] +
        extended_Fro[1:-1, :-2, 1:-1] +
        extended_Fro[1:-1, 2:, 1:-1] +
        extended_Fro[:-2, 1:-1, 1:-1] +
        extended_Fro[2:, 1:-1, 1:-1]
    ) / 6.0

    # Apply region-based thresholding
    block_x = (nblks * np.arange(dim[2])[:, None, None] / dim[2]).astype(int)
    block_y = (nblks * np.arange(dim[1])[None, :, None] / dim[1]).astype(int)

    # Convert blocks back to a linear index for L1, L2, L3
    threshold_mask = frobneigh < FThresh[np.arange(dim[2]), block_y, block_x]
    
    L1[threshold_mask] = 0.0
    L2[threshold_mask] = 0.0
    L3[threshold_mask] = 0.0

    return L1, L2, L3, Fro, FThresh 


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
        L1, L2, L3, _, _ = compute_hessian_eigenvalues_and_frobenius_z_threshold(sigma, image_data, mitoObject._nblks)
    else:
        L1, L2, L3, _ = compute_hessian_eigenvalues_and_frobenius(image_data, sigma)
    

    start_time = time.time()
    # Vectorized condition to mask where l2 < 0 and l3 < 0
    mask = (L2 < 0) & (L3 < 0)

    # Initialize result array (vesselness values)
    vesselness = np.zeros_like(L1)

    # Calculate Ra = |l2| / |l3| and Rb = |l1| / sqrt(l2 * l3) where mask is True
    ra = np.abs(L2[mask]) / np.abs(L3[mask])
    ran = -(ra ** 2)

    rb = np.abs(L1[mask]) / np.sqrt(L2[mask] * L3[mask])
    rbn = -(rb ** 2)

    # Calculate Frobenius norm: st = sqrt(l1^2 + l2^2 + l3^2) and squared, then negated
    st = np.sqrt(L1[mask] ** 2 + L2[mask] ** 2 + L3[mask] ** 2)
    stn = -(st ** 2)

    # Calculate vesselness function
    ft_new = (1 - np.exp(ran / rad)) * np.exp(rbn / rbd) * (1 - np.exp(stn / std))

    # Store vesselness values in the masked region
    vesselness[mask] = ft_new
    # print("Remaining vesselnes Time taken for 1 sigma: .......", (time.time() - start_time) * 1000)
    return vesselness, L2, L3


#  ================================================================
#    DIVERGENCE FILTER
# =================================================================

# Optimise it later
def get_divergence_filter(Scalars, s=2):
    # Dim = Scalars.shape
    # Div = np.zeros_like(Scalars)

    # Dx = np.array([1,-1,0,0,0,0])
    # Dy = np.array([0,0,1,-1,0,0])
    # Dz = np.array([0,0,0,0,1,-1])
    # MI = np.array([[1,0,0], [0,1,0], [0,0,1]])
    
    # for z in range(s+1, Dim[2]-s-1):
    #     for y in range(s+1, Dim[1]-s-1):
    #         for x in range(s+1, Dim[0]-s-1):
    #             if Scalars[x, y, z] != 0:
    #                 V = np.zeros((6, 3))
    #                 for i in range(6):
    #                     for j in range(3):
    #                         pos_id = (x+s*Dx[i]+MI[j][0], y+s*Dy[i]+MI[j][1], z+s*Dz[i]+MI[j][2])
    #                         neg_id = (x+s*Dx[i]-MI[j][0], y+s*Dy[i]-MI[j][1], z+s*Dz[i]-MI[j][2])
    #                         V[i, j] = Scalars[pos_id] - Scalars[neg_id]
                        
    #                     # Normalize vector V[i]
    #                     norm = np.sqrt(V[i, 0]**2 + V[i, 1]**2 + V[i, 2]**2)
    #                     if norm != 0:
    #                         V[i] /= norm
                    
    #                 # Divergence calculation
    #                 v = (V[0, 0] - V[1, 0]) + (V[2, 1] - V[3, 1]) + (V[4, 2] - V[5, 2])
    #                 v = -v / 6.0 if v < 0 else 0.0
                    
    #                 Div[x, y, z] = v
    # Step 2: Compute gradients using np.gradient
    grad = np.gradient(Scalars)  # grad is a list of arrays: [grad_x, grad_y, grad_z]
    grad_x, grad_y, grad_z = grad

    # Step 3: Normalize the gradients
    magnitude = np.sqrt(grad_x**2 + grad_y**2 + grad_z**2)
    magnitude[magnitude == 0] = 1e-10  # Avoid division by zero
    norm_grad_x = grad_x / magnitude
    norm_grad_y = grad_y / magnitude
    norm_grad_z = grad_z / magnitude

    # Step 4: Compute divergence using np.gradient
    div_x = np.gradient(norm_grad_x)[0]  # Divergence in x
    div_y = np.gradient(norm_grad_y)[1]  # Divergence in y
    div_z = np.gradient(norm_grad_z)[2]  # Divergence in z
    divergence = div_x + div_y + div_z

    # Step 5: Post-process divergence
    divergence[divergence > 0] = 0  # Set positive values to zero
    divergence = -1 * divergence / 6.0 # Scale values from [2d, 0] to [0, 2d]
    
    return divergence


def get_iso_counters(mesh, threshold):

    # # Step 2: Extract isosurface (contours) using marching cubes
    # verts, faces, normals, values = marching_cubes(image, level=threshold)
    # # Step 3: Round the vertices to the nearest integer and ensure they're within the bounds
    # verts_rounded = np.round(verts).astype(int)

    # # Step 4: Clip the rounded vertices to ensure they stay within the grid bounds
    # # This step is important if some vertices are outside the bounds of the image due to rounding
    # output_shape = image.shape
    # verts_clipped = np.clip(verts_rounded, 0, np.array(output_shape) - 1)

    # # Step 5: Create a binary 3D grid for storing the isosurface using vectorized operations
    # iso_surface_binary = np.zeros(output_shape, dtype=np.uint8)

    # # Use numpy's advanced indexing to set the vertices in the binary grid to True
    # iso_surface_binary[verts_clipped[:, 0], verts_clipped[:, 1], verts_clipped[:, 2]] = 255
    # return iso_surface_binary
    return mesh.contour([threshold])




# /* ================================================================
#    WIDTH ANALYSIS
# =================================================================*/
def estimate_tubule_width(skeleton: pv.PolyData, surface: pv.PolyData, mito_object):
    print("Calculating tubules width...")

    # Step 1: Extract points from skeleton and surface
    skeleton_points = skeleton.points
    surface_points = surface.points

    # Step 2: Create a KDTree for fast nearest neighbor searches
    tree = KDTree(surface_points)

    # Parameters
    n = 3  # Number of closest points to consider
    N = skeleton.n_points  # Number of points in the skeleton

    # Step 3: Find the nearest neighbors for all skeleton points
    distances, indices = tree.query(skeleton_points, k=n)

    # Step 4: Calculate widths based on the distances
    widths = 2.0 * np.sum(distances, axis=1) / n  # Average width for each point

    # Step 5: Calculate average width and standard deviation
    av_w = np.mean(widths)
    sd_w = np.std(widths)

    # Step 6: Assign the calculated widths to the skeleton as point data
    skeleton.point_data["Width"] = widths

    # Step 7: Store attributes in mito_object
    mito_object.attributes.append(Attribute("Average width (um)", av_w))
    mito_object.attributes.append(Attribute("Std width (um)", sd_w))

    # return widths  # Return widths if needed

def estimate_tubule_length(skeleton: pv.PolyData):
    N = skeleton.n_points  # Number of points in the skeleton
    lengths = np.zeros(N)  # Initialize length array

    # Step 1: Extract points from the skeleton
    points = skeleton.points

    # Step 2: Initialize the lengths for each edge
    # Iterate through all cells (edges) of the skeleton
    for edge in range(skeleton.n_cells):
        cell = skeleton.get_cell(edge)  # Get the current cell (edge)
        point_ids = cell.point_ids  # Get point IDs for this edge

        # Step 3: Calculate lengths for this edge
        edge_points = points[point_ids]
        edge_length = np.sum(np.sqrt(np.sum(np.diff(edge_points, axis=0)**2, axis=1)))

        # Step 4: Assign length to all points in this edge
        lengths[point_ids] = edge_length

    # Step 5: Assign the calculated lengths to the skeleton as point data
    skeleton.point_data["Length"] = lengths

def get_volume_from_skeleton_length_and_width(poly_data: pv.PolyData, mito_object: MitoObject):
    # Retrieve points and width data
    points = poly_data.points
    width_array = poly_data.point_data["Width"]
    
    # Retrieve cell connectivity (edges)
    cells = poly_data.cells
    n_cells = poly_data.n_cells

    # Initialize arrays for lengths and volume contributions
    lengths = np.zeros(n_cells)
    volumes = np.zeros(n_cells)

    # Calculate lengths and volumes in a vectorized manner
    for edge in range(n_cells):
        # Get the point indices of the current edge
        cell = cells[edge]
        
        # Extract coordinates of the two endpoints
        r1 = points[cell[0]]
        r2 = points[cell[1]]

        # Calculate the distance between points
        h = np.linalg.norm(r2 - r1)
        
        # Half widths at the two endpoints
        R1 = 0.5 * width_array[cell[0]]
        R2 = 0.5 * width_array[cell[1]]

        # Store the calculated length and volume contribution for this edge
        lengths[edge] = h
        volumes[edge] = (np.pi / 3.0) * h * (R1**2 + R2**2 + R1 * R2)

    # Calculate total length and total volume
    total_length = np.sum(lengths)
    total_volume = np.sum(volumes)

    # Store attributes in mito_object
    mito_object.attributes.append(Attribute("Total length (um)", total_length))
    mito_object.attributes.append(Attribute("Volume from length (um3)", total_volume))
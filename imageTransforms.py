# Implement all image transform realted functions in this file. Use pyvista, numpy and skimage
import numpy as np
import pyvista as pv
from scipy.ndimage import label, gaussian_filter
from skimage.transform import resize
from skimage import io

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
    # if image.point_data['ImageScalars'].dtype == np.uint8:
    #     return image
    if image.dtype == np.uint8:
        return image
    
    # Check if the image is 16-bit
    # if image.point_data['ImageScalars'].dtype == np.uint16:
    if image.dtype == np.uint16:
        print("Converting from 16-bit to 8-bit...")

        # Create a new image for the 8-bit result
        image8 = image.copy(deep=True)

        # Get the scalars (pixel values) from the 16-bit image
        # scalars_short = image.point_data['ImageScalars'] # Change the key if needed
        
        # Compute the range (min, max) of the pixel intensities
        intensity_range = (image8.min(), image8.max())
        print(f"\tOriginal intensities range: {intensity_range}")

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

def fill_holes_vectorized(image_data):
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
    volume = np.where(image_data == 0, 1, 0)
    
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
    
    # Reshape the volume for easier handling
    # volume = volume.reshape(dims)

    # Perform connected component labeling using scipy's label function
   
    labeled_volume, _ = label(volume, structure=structure)

    # Now, we modify only the scalar data at the points where the label indicates a filled hole
    # mask = labeled_volume < -1  # Find points where label < -1 (i.e., filled holes)
    # Can't use -1 here need to change this
    image_data[labeled_volume < -1] = 255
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

    # Step 6: Compute eigenvalues for each Hessian matrix
    reshaped_hessian = hessian.reshape(-1, 3, 3)

    # Check the diagonal sums and set eigenvalues to zero if needed
    diagonal_sums = np.trace(reshaped_hessian, axis1=1, axis2=2)
    eigenvalues, _ = eigh(reshaped_hessian)
    eigenvalues[diagonal_sums >= 0] = 0
    eigenvalues = eigenvalues.reshape(p, q, r, 3)
    

    # Step 7: Sort eigenvalues at each point (L1 <= L2 <= L3)
    eigenvalues.sort(axis=-1)
    L1, L2, L3 = eigenvalues[..., 0], eigenvalues[..., 1], eigenvalues[..., 2]

    # Step 8: Apply Frobenius norm threshold to the eigenvalues
    frob_thresh = np.sqrt(frobenius_norm.max())
    mask = frobenius_norm < frob_thresh
    L1[mask] = 0.0
    L2[mask] = 0.0
    L3[mask] = 0.0

    return L1, L2, L3, frobenius_norm


def compute_hessian_eigenvalues_and_frobenius_z_threshold(image, sigma, nblks):

    dim = image.shape
    L1, L2, L3, frobenius_norm = compute_hessian_eigenvalues_and_frobenius(image, sigma)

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
        L1, L2, L3 = compute_hessian_eigenvalues_and_frobenius_z_threshold(sigma, image_data, mitoObject._nblks)
    else:
        L1, L2, L3 = compute_hessian_eigenvalues_and_frobenius(sigma, image_data)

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

    return vesselness


#  ================================================================
#    DIVERGENCE FILTER
# =================================================================

# Optimise it later
def get_divergence_filter(Scalars, s=2):
    Dim = Scalars.shape
    Div = np.zeros_like(Scalars)

    Dx = np.array([1,-1,0,0,0,0])
    Dy = np.array([0,0,1,-1,0,0])
    Dz = np.array([0,0,0,0,1,-1])
    MI = np.array([[1,0,0], [0,1,0], [0,0,1]])
    
    for z in range(s+1, Dim[2]-s-1):
        for y in range(s+1, Dim[1]-s-1):
            for x in range(s+1, Dim[0]-s-1):
                if Scalars[x, y, z] != 0:
                    V = np.zeros((6, 3))
                    for i in range(6):
                        for j in range(3):
                            pos_id = (x+s*Dx[i]+MI[j][0], y+s*Dy[i]+MI[j][1], z+s*Dz[i]+MI[j][2])
                            neg_id = (x+s*Dx[i]-MI[j][0], y+s*Dy[i]-MI[j][1], z+s*Dz[i]-MI[j][2])
                            V[i, j] = Scalars[pos_id] - Scalars[neg_id]
                        
                        # Normalize vector V[i]
                        norm = np.sqrt(V[i, 0]**2 + V[i, 1]**2 + V[i, 2]**2)
                        if norm != 0:
                            V[i] /= norm
                    
                    # Divergence calculation
                    v = (V[0, 0] - V[1, 0]) + (V[2, 1] - V[3, 1]) + (V[4, 2] - V[5, 2])
                    v = -v / 6.0 if v < 0 else 0.0
                    
                    Div[x, y, z] = v
    
    return Div

def estimate_tubule_width(skeleton: pv.PolyData, surface: pv.PolyData, mito_object: dict, n=3):
    """
    Estimate the width of tubules by calculating the average distance between skeleton points 
    and their nearest neighbors on the surface mesh.
    
    Parameters:
    skeleton (pyvista.PolyData): The skeleton representation of the tubules.
    surface (pyvista.PolyData): The surface mesh of the object.
    mito_object (dict): The mitoObject equivalent, where width attributes will be stored.
    n (int): Number of closest surface points to consider for width calculation (default is 3).
    
    Returns:
    None. The result will be added to the skeleton as a scalar field and to the mito_object dictionary.
    """

    # Get number of points in the skeleton
    N = skeleton.n_points

    # Extract skeleton points as numpy array
    skeleton_points = skeleton.points

    # Extract surface points as numpy array and build KDTree for efficient nearest neighbor search
    surface_points = surface.points
    tree = KDTree(surface_points)

    # Find the n closest surface points for all skeleton points at once
    dists, idxs = tree.query(skeleton_points, k=n)

    # Calculate widths based on distances
    # Width = 2 * mean(distances to closest points)
    widths = 2.0 * np.mean(dists, axis=1)

    # Add the widths as a scalar field to the skeleton
    skeleton['Width'] = widths

    # Calculate average width and standard deviation
    average_width = np.mean(widths)
    stddev_width = np.std(widths)

    # Add these as attributes to mito_object
    mito_object.attributes.append(Attribute(name="Average width (um)", value=average_width))
    mito_object.attributes.append(Attribute(name="Std width (um)", value=stddev_width))

    return skeleton

def multiscale_vesselness(mitoObject):
    Image = None
    Dim = None

    if mitoObject.Type == "TIF":
        # Loading multi-paged TIFF file using scikit-image
        try:
            tiff_stack = io.imread(mitoObject.FileName + ".tif")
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
        except Exception as e:
            print(f"File {mitoObject.FileName}-mitovolume.vtk cannot be opened. Error: {str(e)}")
            return -1
    else:
        print("Format not recognized.")
        return -1

    # Assuming for now we read tif file directly into numpy array
    # // Shifting the Stack to (0,0,0) and storing the
    # // original origin in mitoObject->
    # double *Origin = Image -> GetOrigin();
    # mitoObject->Ox = Origin[0];
    # mitoObject->Oy = Origin[1];
    # mitoObject->Oz = Origin[2];
    # Image -> SetOrigin(0,0,0);

    # Conversion 16-bit to 8-bit
    Image = convert_16bit_to_8bit(Image)
    Dim = Image.shape
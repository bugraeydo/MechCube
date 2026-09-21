import torch
import numpy as np
import os
import glob
import matplotlib.pyplot as plt
import seaborn as sns
import tensorly as tl
from tensorly.decomposition import tucker
import matplotlib
matplotlib.use('Agg')

# Historical script retained for provenance. Paths are configurable so the
# archived implementation does not embed an author's workstation layout.
legacy_root = os.environ.get('MECHCUBE_LEGACY_DATA_ROOT', 'data_external/legacy')
data_directory = os.path.join(legacy_root, 'data')
output_directory = os.path.join(legacy_root, 'tucker-images')

# Ensure the output directory exists
if not os.path.exists(output_directory):
    os.makedirs(output_directory)

# Define Tucker decomposition rank for each mode
tucker_rank = [13, 6, 3]  # Adjust as needed based on tensor dimensions

# Iterate over all .txt files in the data directory
for data_file in glob.glob(os.path.join(data_directory, '*.txt')):
    # Load and reshape data
    new_array = np.loadtxt(data_file)
    tensor = torch.tensor(new_array)
    tensor_reshaped = tensor.view(21, 13, 6)
    print(f"Processing file: {data_file}")
    print("Reshaped Tensor shape:", tensor_reshaped.shape)

    # Convert to a TensorLy tensor for Tucker decomposition
    tl_tensor = tl.tensor(tensor_reshaped.numpy())

    # Apply Tucker decomposition
    core, factors = tucker(tl_tensor, rank=tucker_rank)
    
    # Extract g12 from Tucker decomposition as the first factor matrix
    g12_tucker = factors[0]  # Shape (21, 13)

    # Generate filenames for saving the numpy arrays and images
    base_filename = os.path.splitext(os.path.basename(data_file))[0]
    g12_tucker_npy_filename = os.path.join(output_directory, f'{base_filename}_g12_tucker.npy')
    g12_tucker_image_filename = os.path.join(output_directory, f'{base_filename}_g12_tucker.png')

    # Save g12_tucker as a .npy file
    np.save(g12_tucker_npy_filename, g12_tucker)

    # Plot and save g12_tucker as a heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(g12_tucker, annot=False, cmap='viridis')
    plt.title(f'Heatmap of g12 Tucker for {base_filename}')
    plt.xlabel('Dimension 2')
    plt.ylabel('Dimension 1')
    plt.savefig(g12_tucker_image_filename)
    plt.close()

    print(f"Saved g12 Tucker matrix for {base_filename} to {output_directory}")

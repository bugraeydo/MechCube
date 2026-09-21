import torch
import numpy as np
import os
import glob
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib
matplotlib.use('Agg')

# Import NDHDMRCalculator from the hdmr_calculator module
from hdmr_calculator import NDHDMRCalculator

# The rest of your script
# Example usage
# Define the directory containing the data files and the output directory

legacy_root = os.environ.get('MECHCUBE_LEGACY_DATA_ROOT', 'data_external/legacy')
data_directory = os.path.join(legacy_root, 'Three_cases', 'data_holes_all')
output_directory = os.path.join(legacy_root, 'all_holes_hdmr_three_case')


# Ensure the output directory exists
if not os.path.exists(output_directory):
    os.makedirs(output_directory)

# Iterate over all .txt files in the data directory
for data_file in glob.glob(os.path.join(data_directory, '*.txt')):
    # Load the data
    new_array = np.loadtxt(data_file)

    # Convert the NumPy array to a PyTorch tensor
    tensor = torch.tensor(new_array)

    # Reshape the tensor to (21, 13, 6) (or adjust based on your data)
    tensor_reshaped = tensor.view(11, 10, 6)
    print(f"Processing file: {data_file}")
    print("Reshaped Tensor shape:", tensor_reshaped.shape)

    # Initialize NDHDMRCalculator
    hdmr_calculator = NDHDMRCalculator(tensor_reshaped, weight="average", supports="ones")

    # Calculate g12, g13, and g23 using HDMR
    g12 = hdmr_calculator.g_components["g_1,2"]
    g13 = hdmr_calculator.g_components["g_1,3"]
    g23 = hdmr_calculator.g_components["g_2,3"]

 # Generate filenames for saving the images and numpy arrays
    base_filename = os.path.splitext(os.path.basename(data_file))[0]
    g12_image_filename = os.path.join(output_directory, f'{base_filename}_g12.png')
    g13_image_filename = os.path.join(output_directory, f'{base_filename}_g13.png')
    g23_image_filename = os.path.join(output_directory, f'{base_filename}_g23.png')

    g12_npy_filename = os.path.join(output_directory, f'{base_filename}_g12.npy')
    g13_npy_filename = os.path.join(output_directory, f'{base_filename}_g13.npy')
    g23_npy_filename = os.path.join(output_directory, f'{base_filename}_g23.npy')

    # Save the arrays as .npy files
    np.save(g12_npy_filename, g12.numpy())
    np.save(g13_npy_filename, g13.numpy())
    np.save(g23_npy_filename, g23.numpy())

    # Plot and save g12
    plt.figure(figsize=(10, 8))
    sns.heatmap(g12.numpy(), annot=False, cmap='viridis')
    plt.title(f'Heatmap of g12 for {base_filename}')
    plt.xlabel('Dimension 2')
    plt.ylabel('Dimension 1')
    plt.savefig(g12_image_filename)
    plt.close()

    # Plot and save g13
    plt.figure(figsize=(10, 8))
    sns.heatmap(g13.numpy(), annot=False, cmap='viridis')
    plt.title(f'Heatmap of g13 for {base_filename}')
    plt.xlabel('Dimension 3')
    plt.ylabel('Dimension 1')
    plt.savefig(g13_image_filename)
    plt.close()

    # Plot and save g23
    plt.figure(figsize=(10, 8))
    sns.heatmap(g23.numpy(), annot=False, cmap='viridis')
    plt.title(f'Heatmap of g23 for {base_filename}')
    plt.xlabel('Dimension 3')
    plt.ylabel('Dimension 2')
    plt.savefig(g23_image_filename)
    plt.close()

    print(f"Saved heatmaps for {base_filename} to {output_directory}")

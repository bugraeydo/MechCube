import torch
import numpy as np
import os
import glob
import matplotlib.pyplot as plt
import seaborn as sns
import tensorly as tl
from tensorly.decomposition import parafac
import matplotlib
matplotlib.use('Agg')

# Set data and output directories

legacy_root = os.environ.get('MECHCUBE_LEGACY_DATA_ROOT', 'data_external/legacy')
data_directory = os.path.join(legacy_root, 'Three_cases', 'data_holes_all')
output_directory = os.path.join(legacy_root, 'all_holes_cp_three_case')


# Ensure the output directory exists
if not os.path.exists(output_directory):
    os.makedirs(output_directory)

# Set CP decomposition rank
cp_rank = 15  # Adjust this rank as necessary

# Iterate over all .txt files in the data directory
for data_file in glob.glob(os.path.join(data_directory, '*.txt')):
    # Load and reshape data
    new_array = np.loadtxt(data_file)
    tensor = torch.tensor(new_array)
    tensor_reshaped = tensor.view(11, 10, 6)
    print(f"Processing file: {data_file}")
    print("Reshaped Tensor shape:", tensor_reshaped.shape)


    # Apply CP decomposition
    tl_tensor = tl.tensor(tensor_reshaped.numpy())  # Convert to Tensorly tensor
    factors = parafac(tl_tensor, rank=cp_rank)
    factor_1, factor_2, factor_3 = [torch.tensor(f) for f in factors.factors]
    
    # Calculate CP g12, g13, g23
    g12_cp = torch.matmul(factor_1, factor_2.T)
    g13_cp = torch.matmul(factor_1, factor_3.T)
    g23_cp = torch.matmul(factor_2, factor_3.T)

    # Generate filenames for HDMR and CP .npy files and heatmap images
    base_filename = os.path.splitext(os.path.basename(data_file))[0]
    
    
    # CP filenames
    g12_cp_npy_filename = os.path.join(output_directory, f'{base_filename}_g12_cp.npy')
    g13_cp_npy_filename = os.path.join(output_directory, f'{base_filename}_g13_cp.npy')
    g23_cp_npy_filename = os.path.join(output_directory, f'{base_filename}_g23_cp.npy')

    np.save(g12_cp_npy_filename, g12_cp.numpy())
    np.save(g13_cp_npy_filename, g13_cp.numpy())
    np.save(g23_cp_npy_filename, g23_cp.numpy())

    # Plot HDMR and CP matrices as heatmaps
    matrices = {
        'g12_cp': g12_cp, 'g13_cp': g13_cp, 'g23_cp': g23_cp
    }

    for name, matrix in matrices.items():
        plt.figure(figsize=(10, 8))
        sns.heatmap(matrix.numpy(), annot=False, cmap='viridis')
        plt.title(f'Heatmap of {name} for {base_filename}')
        plt.xlabel('Dimension')
        plt.ylabel('Dimension')
        plt.savefig(os.path.join(output_directory, f'{base_filename}_{name}.png'))
        plt.close()

    print(f"Saved HDMR and CP matrices for {base_filename} to {output_directory}")

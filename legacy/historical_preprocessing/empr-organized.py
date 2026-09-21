import torch
import numpy as np
import os
import glob
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib
matplotlib.use('Agg')

# Define the directory containing the data files and the output directory
# Historical locations are now resolved from MECHCUBE_LEGACY_DATA_ROOT.


# Define the directory containing the data files and the output directory
legacy_root = os.environ.get('MECHCUBE_LEGACY_DATA_ROOT', 'data_external/legacy')
data_directory = os.path.join(legacy_root, 'Three_cases', 'just_stress_data')
output_directory = os.path.join(legacy_root, 'Three_cases', 'just_stress_data_empr')



# Ensure the output directory exists
if not os.path.exists(output_directory):
    os.makedirs(output_directory)

# Define the EMPRCalculator class as provided
class EMPRCalculator:
    def __init__(self, G):
        self.G = G
        self.n1, self.n2, self.n3 = G.shape
        self.s1, self.s2, self.s3 = self.calculate_support_vectors()
        self.w1, self.w2, self.w3 = 1/self.n1, 1/self.n2, 1/self.n3

    def calculate_support_vectors(self):
        s1 = torch.ones(self.n1, 1, dtype=torch.float64)
        s2 = torch.ones(self.n2, 1, dtype=torch.float64)
        s3 = torch.ones(self.n3, 1, dtype=torch.float64)

        l2_norm_s1 = torch.norm(s1, p=2)
        l2_norm_s2 = torch.norm(s2, p=2)
        l2_norm_s3 = torch.norm(s3, p=2)

        s1_modified = (s1 * (self.n1 ** 0.5)) / l2_norm_s1
        s2_modified = (s2 * (self.n2 ** 0.5)) / l2_norm_s2
        s3_modified = (s3 * (self.n3 ** 0.5)) / l2_norm_s3

        return s1_modified, s2_modified, s3_modified

    def calculate_g0(self):
        g0 = torch.tensordot(torch.tensordot(torch.tensordot(self.G, self.s1, dims=([0], [0])), self.s2, dims=([0], [0])), self.s3, dims=([0], [0])) * self.w1 * self.w2 * self.w3    
        return g0

    def calculate_gi(self):
        g0 = self.calculate_g0()[0][0][0]  # Extract scalar value
        g1 = (torch.tensordot(torch.tensordot(self.G, self.s2, dims=([1], [0])), self.s3, dims=([1], [0])) * self.w2 * self.w3).reshape(self.n1, 1) - (g0 * self.s1)
        g2 = (torch.tensordot(torch.tensordot(self.G, self.s1, dims=([0], [0])), self.s3, dims=([1], [0])) * self.w1 * self.w3).reshape(self.n2, 1) - (g0 * self.s2)
        g3 = (torch.tensordot(torch.tensordot(self.G, self.s1, dims=([0], [0])), self.s2, dims=([0], [0])) * self.w1 * self.w2).reshape(self.n3, 1) - (g0 * self.s3)
        return g1, g2, g3

    def calculate_gij(self):
        g0 = self.calculate_g0()[0][0][0]  # Extract scalar value
        g1, g2, g3 = self.calculate_gi()
        g12 = (torch.tensordot(self.G, self.s3, dims=([2], [0])) * self.w3).reshape(self.n1, self.n2) - (g0 * self.s1 * self.s2.T) - (g1 * self.s2.T) - (self.s1 * g2.T)
        g13 = (torch.tensordot(self.G, self.s2, dims=([1], [0])) * self.w2).reshape(self.n1, self.n3) - (g0 * self.s1 * self.s3.T) - (g1 * self.s3.T) - (self.s1 * g3.T)
        g23 = (torch.tensordot(self.G, self.s1, dims=([0], [0])) * self.w1).reshape(self.n2, self.n3) - (g0 * self.s2 * self.s3.T) - (g2 * self.s3.T) - (self.s2 * g3.T)
        return g12, g13, g23

# Iterate over all .txt files in the data directory
for data_file in glob.glob(os.path.join(data_directory, '*.txt')):
    # Load the data
    new_array = np.loadtxt(data_file)

    # Convert the NumPy array to a PyTorch tensor
    tensor = torch.tensor(new_array)

    # Reshape the tensor to (17, 11, 6)
    #tensor_reshaped = tensor.view(11, 10, 6)
    tensor_reshaped = tensor.view(11, 10, 3)
    print(f"Processing file: {data_file}")
    print("Reshaped Tensor shape:", tensor_reshaped.shape)

    # Calculate g12, g13, g23 using EMPRCalculator
    empr_calculator = EMPRCalculator(tensor_reshaped)
    g12, g13, g23 = empr_calculator.calculate_gij()

    # Generate filenames for saving the images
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

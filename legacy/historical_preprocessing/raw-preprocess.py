import numpy as np
import os
import glob

# Directory containing the .npy files (raw data)
legacy_root = os.environ.get('MECHCUBE_LEGACY_DATA_ROOT', 'data_external/legacy')
npy_directory = os.path.join(legacy_root, 'raw_data_three_case')

# Path to the K1_All-combined_results.txt file
sif_file = os.path.join(legacy_root, 'Three_cases', 'All_K1_combined_results.txt')

# Function to load the SIF values from the text file
def load_sif_values(sif_file):
    sif_dict = {}
    with open(sif_file, 'r') as file:
        for line in file:
            parts = line.split()
            job_name = parts[0]  # E.g., Job_L10_TwoLoads
            sif_value = float(parts[4])  # The last column is the SIF value
            cleaned_job_name = job_name.replace('Job_', '').strip()  # Remove 'Job_' and any extra spaces
            sif_dict[cleaned_job_name] = sif_value
            print(f"Loaded SIF value for job: {cleaned_job_name} -> {sif_value}")  # Debug: print loaded job name and SIF
    return sif_dict

# Load the SIF values
sif_values = load_sif_values(sif_file)

# List to store g12 arrays and corresponding SIF labels
g12_arrays = []
sif_labels = []

# Iterate over all .npy files (g12.npy)
for npy_file in glob.glob(os.path.join(npy_directory, '*.npy')):
    # Load g12 array
    g12_array = np.load(npy_file)
    
    # Extract the job name from the file name
    base_filename = os.path.splitext(os.path.basename(npy_file))[0]  # E.g., Data_L10_TwoLoads_g12
    job_name = base_filename.replace('Data_', '').replace('_g12', '').strip()  # Extract job name (e.g., L10_TwoLoads)

    print(f"Matching job name: {job_name}")  # Debug: print the job name we are trying to match

    # Match the job name with the corresponding SIF value
    sif_value = sif_values.get(job_name, None)  # Direct matching without 'Job_'
    if sif_value is not None:
        g12_arrays.append(g12_array)
        sif_labels.append(sif_value)
    else:
        print(f"SIF value not found for {job_name}")  # Debug: print if match not found

# Convert lists to arrays
g12_dataset = np.array(g12_arrays)
sif_labels = np.array(sif_labels)

# Save the combined dataset and labels
np.save(os.path.join(legacy_root, 'Three_cases', 'more_rawdata_combined.npy'), g12_dataset)
np.save(os.path.join(legacy_root, 'Three_cases', 'more-raw_sif_labels.npy'), sif_labels)

print(f"Dataset shape: {g12_dataset.shape}")
print(f"Labels shape: {sif_labels.shape}")

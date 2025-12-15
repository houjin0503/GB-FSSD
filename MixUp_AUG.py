import numpy as np
import random
import torch
import h5py
import matplotlib.pyplot as plt

# ===============================
# 1. Basic settings
# ===============================
# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)
torch.cuda.manual_seed_all(42)

# Select device (GPU if available, otherwise CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.enabled = False

# ===============================
# 2. Data loading
# ===============================
# Load training data
with h5py.File('train_Area.h5', 'r') as hf:
    train_Area = np.array(hf['data'])
train_Area = np.transpose(train_Area, (2, 1, 0))

# Load test data (not used in this script)
with h5py.File('test_Area.h5', 'r') as hf:
    test_Area = np.array(hf['A'])
test_Area = np.transpose(test_Area, (2, 1, 0))

# Load sub-region data
with h5py.File('data_sub.h5', 'r') as hf:
    data_sub = np.array(hf['A'])
data_sub = np.transpose(data_sub, (1, 0))

num_samples, time_steps, num_features = train_Area.shape
real_data = train_Area

# ===============================
# 3. Mixup augmentation
# ===============================
def mixup(data, num_new_samples):
    """
    Perform mixup-based augmentation for time-series data.

    Parameters:
        data (numpy.ndarray):
            Input data with shape (num_samples, time_steps, num_features)
        num_new_samples (int):
            Number of new samples to generate

    Returns:
        numpy.ndarray:
            Newly generated samples with shape
            (num_new_samples, time_steps, num_features)
    """
    n_samples, timesteps, n_features = data.shape
    new_samples = np.zeros((num_new_samples, timesteps, n_features))

    for i in range(num_new_samples):
        # Randomly select two different samples
        idx1, idx2 = random.sample(range(n_samples), 2)

        # Randomly sample a mixup coefficient
        # A wide range is used to allow diverse interpolation patterns
        alpha = random.uniform(0.05, 0.95)

        # Linearly interpolate the two selected samples
        new_sample = alpha * data[idx1] + (1 - alpha) * data[idx2]
        new_samples[i] = new_sample

    return new_samples


# Generate augmented samples
num_generated_samples = 200
generated_samples = mixup(train_Area, num_generated_samples)

# Save generated samples to an HDF5 file
with h5py.File('gen200.h5', 'w') as f:
    f.create_dataset('data', data=generated_samples)

# ===============================
# 4. Visualization
# ===============================
plt.figure(figsize=(10, 5))
plt.scatter(train_Area[:, :, 0], train_Area[:, :, -1],
            alpha=0.5, label='Real')
plt.scatter(generated_samples[:, :, 0], generated_samples[:, :, -1],
            alpha=0.5, label='Generated')
plt.xlabel('Variable 1')
plt.ylabel('Snow Depth')
plt.legend()
plt.show()

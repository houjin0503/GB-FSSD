import h5py
import numpy as np
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.metrics.pairwise import rbf_kernel

# ── Load generated samples from HDF5 ─────────────
# File: 'gen200.h5', dataset: 'data'
with h5py.File('gen200.h5', 'r') as f:
    generated_samples = np.array(f['data'])  # shape: [200, 152, 38]

# ── Prepare data for imputation ─────────────────
n_vars = 38
n_samples = generated_samples.shape[0]

# Flatten 3D data (samples, time, variables) → 2D (samples*time, variables)
data = generated_samples.reshape(-1, n_vars)

# ── Prepare real and generated data for MMD calculation ──
data1 = train_Area                 # Real samples: shape (20, 152, 38)
data2 = generated_samples           # Generated samples

# ── Define Maximum Mean Discrepancy (MMD) function ────
def compute_mmd(X, Y, gamma=None):
    """
    Compute MMD between two datasets using RBF kernel.
    
    Parameters:
    X, Y : ndarray
        Input datasets of shape (n_samples, n_features)
    gamma : float or None
        RBF kernel parameter; if None, use median heuristic
    
    Returns:
    mmd : float
        Maximum Mean Discrepancy (non-negative)
    """
    if gamma is None:
        # Median heuristic for gamma
        all_samples = np.vstack([X, Y])
        distances = np.sum(all_samples**2, axis=1, keepdims=True) \
                    - 2 * np.dot(all_samples, all_samples.T) \
                    + np.sum(all_samples**2, axis=1).reshape(1, -1)
        median_distance = np.median(distances[distances > 0])
        gamma = 1.0 / median_distance if median_distance != 0 else 1.0

    # Compute RBF kernel matrices
    K_XX = rbf_kernel(X, X, gamma=gamma)
    K_YY = rbf_kernel(Y, Y, gamma=gamma)
    K_XY = rbf_kernel(X, Y, gamma=gamma)

    m = X.shape[0]
    n = Y.shape[0]

    # Unbiased MMD estimate
    term_XX = (np.sum(K_XX) - m) / (m * (m - 1)) if m > 1 else 0
    term_YY = (np.sum(K_YY) - n) / (n * (n - 1)) if n > 1 else 0
    term_XY = np.sum(K_XY) / (m * n)

    mmd = term_XX + term_YY - 2 * term_XY
    return max(0, mmd)  # Ensure non-negative

# ── Compute MMD for each variable ───────────────────
all_mmds = np.zeros(38)  # Array to store MMD for each variable
MMD = []                  # List to store results for different generated batches

# List of filtered/generated sample batches (incrementally increasing)
filtered_batches = [
    filtered_generated_samples2,
    filtered_generated_samples3,
    filtered_generated_samples4,
    filtered_generated_samples5,
    filtered_generated_samples6,
    filtered_generated_samples7,
    filtered_generated_samples8,
    filtered_generated_samples9,
    filtered_generated_samples10
]

# Compute MMD for each batch
for batch in filtered_batches:
    all_mmds = np.zeros(38)
    for var_idx in range(38):
        # Flatten each variable's 2D time series to 1D feature vector per sample
        X = data1[:, :, var_idx].reshape(data1.shape[0], -1)  # Real: (20, 152)
        Y = batch[:, :, var_idx].reshape(batch.shape[0], -1)  # Generated: (n_gen, 152)

        # Compute MMD for this variable
        mmd_val = compute_mmd(X, Y)
        all_mmds[var_idx] = mmd_val
    MMD.append(all_mmds)

# Convert list to ndarray: shape = (num_batches, n_vars)
MMD = np.stack(MMD, axis=0)

# ── Save MMD results ─────────────────────────────
np.savetxt("MMD_cWGAN_Area.txt", MMD, delimiter=" ")

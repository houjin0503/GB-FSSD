"""
Shannon Entropy comparison demo for two sample sets
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import entropy
import seaborn as sns
import matplotlib as mpl
import colorsys

# ------------------------------------------------------------------
# 1. Generate example datasets
# ------------------------------------------------------------------
np.random.seed(42)  # For reproducibility

# Real data
data0 = train_Area  

# Data augmented with the first N generated samples (N=10,20,...,100)
data1  = np.concatenate((train_Area, generated_samples[:20]), axis=0)
data2  = np.concatenate((train_Area, generated_samples[:30]), axis=0)
data3  = np.concatenate((train_Area, generated_samples[:40]), axis=0)
data4  = np.concatenate((train_Area, generated_samples[:50]), axis=0)
data5  = np.concatenate((train_Area, generated_samples[:100]), axis=0)
data6  = np.concatenate((train_Area, generated_samples[:120]), axis=0)
data7  = np.concatenate((train_Area, generated_samples[:140]), axis=0)
data8  = np.concatenate((train_Area, generated_samples[:160]), axis=0)
data9  = np.concatenate((train_Area, generated_samples[:180]), axis=0)
data10 = np.concatenate((train_Area, generated_samples[:200]), axis=0)

# ------------------------------------------------------------------
# 2. Shannon entropy function (using histogram estimation)
# ------------------------------------------------------------------
def compute_shannon_entropy(data, num_bins=None):
    """
    Compute Shannon entropy per variable.

    Parameters:
    ----------
    data : ndarray, shape [N, T, D]
        Input dataset with N samples, T timesteps, and D features.
    num_bins : int or None
        Number of histogram bins. If None, sqrt(total samples) is used.

    Returns:
    -------
    entropies : ndarray, shape [D]
        Shannon entropy (in bits) for each variable/feature.
    """
    N, T, D = data.shape
    Ntot = N * T  # total number of observations per variable
    if num_bins is None:
        num_bins = int(np.sqrt(Ntot))  # √N rule
        num_bins = max(num_bins, 10)   # minimum 10 bins

    entropies = []
    for d in range(D):
        vals = data[:, :, d].ravel()  # flatten N*T samples
        hist, _ = np.histogram(vals, bins=num_bins, density=True)
        hist += 1e-8           # avoid log(0)
        hist /= hist.sum()     # convert to probability
        entropies.append(entropy(hist, base=2))

    return np.asarray(entropies)

# ------------------- Compute entropies -------------------
entropy_0  = compute_shannon_entropy(data0)
entropy_1  = compute_shannon_entropy(data1)
entropy_2  = compute_shannon_entropy(data2)
entropy_3  = compute_shannon_entropy(data3)
entropy_4  = compute_shannon_entropy(data4)
entropy_5  = compute_shannon_entropy(data5)
entropy_6  = compute_shannon_entropy(data6)
entropy_7  = compute_shannon_entropy(data7)
entropy_8  = compute_shannon_entropy(data8)
entropy_9  = compute_shannon_entropy(data9)
entropy_10 = compute_shannon_entropy(data10)

# ------------------------------------------------------------------
# 3. Visualization setup
# ------------------------------------------------------------------
# Use Times New Roman font
mpl.rcParams['font.family'] = 'Times New Roman'

var_names = [f"V{i+1}" for i in range(37)] + ["SD"]  # variable names
days = np.arange(1, 39)  # x-axis for plotting (features)

x = entropy_0
y_list = [entropy_1, entropy_2, entropy_3, entropy_4, entropy_5,
          entropy_6, entropy_7, entropy_8, entropy_9, entropy_10]

# Function to lighten a color
def lighten(color, amount=0.5):
    """
    Lighten a given color by a factor 'amount' (0=original, 1=white)
    """
    try:
        c = mpl.colors.cnames[color]
    except:
        c = color
    r, g, b = mpl.colors.to_rgb(c)
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    l = 1 - amount * (1 - l)
    r, g, b = colorsys.hls_to_rgb(h, l, s)
    return (r, g, b)

# Color palette
palette = sns.color_palette("Set2", 10)

# ------------------------------------------------------------------
# 4. Plot Shannon entropy comparison
# ------------------------------------------------------------------
plt.figure(figsize=(12, 6))

# Plot real data entropy
plt.plot(days, x, label="Real", color="black", linewidth=1.5)
plt.scatter(days, x, s=15, facecolor="#dddddd", edgecolor="black", zorder=3, label="_nolegend_")

# Plot generated sample entropies
for i, y in enumerate(y_list):
    line_color = palette[i]
    marker_face = lighten(line_color, 0.6)  # lighter fill color
    marker_shape = '^' if i < 5 else 's'    # top-triangle for first half, square for second half
    
    plt.plot(days, y,
             color=line_color,
             linewidth=1,
             linestyle='--',  # dashed line
             marker=marker_shape,
             markersize=3,
             markerfacecolor=marker_face,
             markeredgecolor=line_color,
             label=f'Generated {i+1}X')

# Beautify plot
plt.xlabel("Variables", fontsize=12)
plt.ylabel("Entropy (bits)", fontsize=12)
plt.title("Shannon Entropy Comparison: Real vs Generated", fontsize=14)
plt.xlim(1, 38)
plt.xticks(days, var_names, rotation=90, fontsize=12)
plt.grid(True, linestyle="--", alpha=0.3)
plt.yticks(fontsize=12)
plt.legend(loc="lower center", fontsize=10, ncol=2)
plt.tight_layout()
plt.show()

# ------------------------------------------------------------------
# 5. Compute and summarize entropy differences (example: Group1 vs Group2)
# ------------------------------------------------------------------
entropy_diff = entropy_1 - entropy_2
df = pd.DataFrame({
    "Variable": var_names,
    "Entropy_Group1": entropy_1,
    "Entropy_Group2": entropy_2,
    "Entropy_Diff (G1 - G2)": entropy_diff
})

# Display the comparison table (optional)
#print(df.to_string(index=False, float_format="%.4f"))

# ------------------------------------------------------------------
# 6. Bar chart comparison
# ------------------------------------------------------------------
plt.figure(figsize=(14, 6))
x = np.arange(len(var_names))
bar_width = 0.35

plt.bar(x - bar_width/2, entropy_1, bar_width, label='Group 1')
plt.bar(x + bar_width/2, entropy_2, bar_w_

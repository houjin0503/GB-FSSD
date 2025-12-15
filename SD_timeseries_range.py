import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
import h5py

# ── Set global plot style ────────────────────────
rcParams["font.family"] = "Times New Roman"
rcParams["font.size"] = 12

# ── Load generated samples ───────────────────────
# Path: 'D:\cWGAN\sub2\gen200.h5'
with h5py.File('gen200.h5', 'r') as f:
    generated_samples = np.array(f['data'])  # shape: [200, 152, 38]

# ── Create subsets of generated samples ─────────
# Take the first N*20 samples incrementally for visualization
generated_samples1  = generated_samples[:1*20]
generated_samples2  = generated_samples[:2*20]
generated_samples3  = generated_samples[:3*20]
generated_samples4  = generated_samples[:4*20]
generated_samples5  = generated_samples[:5*20]
generated_samples6  = generated_samples[:6*20]
generated_samples7  = generated_samples[:7*20]
generated_samples8  = generated_samples[:8*20]
generated_samples9  = generated_samples[:9*20]
generated_samples10 = generated_samples         # all 200 samples

# ── Extract Snow Depth (SD) for plotting ─────────
# Real SD
x = np.squeeze(train_Area[:, :, 37], axis=-1)  # shape: [N_real, T]

# Generated SD for 10 groups
y1  = generated_samples1[:, :, 37]
y2  = generated_samples2[:, :, 37]
y3  = generated_samples3[:, :, 37]
y4  = generated_samples4[:, :, 37]
y5  = generated_samples5[:, :, 37]
y6  = generated_samples6[:, :, 37]
y7  = generated_samples7[:, :, 37]
y8  = generated_samples8[:, :, 37]
y9  = generated_samples9[:, :, 37]
y10 = generated_samples10[:, :, 37]

y_list = [y1, y2, y3, y4, y5, y6, y7, y8, y9, y10]

# ── Define time axis ────────────────────────────
days = np.arange(1, 153)  # 1 to 152
xtick_pos = [1, 31, 61, 91, 121, 151]  # positions for x-ticks
xtick_lab = ['2019-11-01', '2019-12-01', '2020-01-01',
             '2020-02-01', '2020-03-01', '2020-03-31']

# ── Define colors for real vs generated ranges ──
real_fill_color = '#D4F1F9'  # pale sky-blue for real range
real_line_color = '#1E90FF'  # dark blue for real mean
gen_fill_color  = '#FFDDE7'  # pale pink for generated range
gen_line_color  = '#FF6347'  # tomato red for generated mean

# ── Create subplot grid ────────────────────────
fig, axes = plt.subplots(2, 5, figsize=(18, 6), sharex=True, sharey=True)
axes = axes.flatten()

for i, ax in enumerate(axes):
    y = y_list[i]
    
    # Plot real data range and mean
    ax.fill_between(days, x.min(axis=0), x.max(axis=0),
                    color=real_fill_color, alpha=0.3, label='Real range')
    ax.plot(days, x.mean(axis=0), color=real_line_color,
            linewidth=1.5, label='Real mean')
    
    # Plot generated data range and mean
    ax.fill_between(days, y.min(axis=0), y.max(axis=0),
                    color=gen_fill_color, alpha=0.3, label='Gen range')
    ax.plot(days, y.mean(axis=0), color=gen_line_color,
            linewidth=1.5, linestyle='--', label='Gen mean')
    
    # Configure axis limits, ticks, and grid
    ax.set_xlim(1, 152)
    ax.set_ylim(0, 80.5)
    ax.set_xticks(xtick_pos)
    ax.set_xticklabels(xtick_lab, rotation=30, fontsize=12)
    ax.grid(True, linestyle=':', alpha=0.3)
    
    # Add subplot labels (a, b, c, …)
    ax.text(0.03, 0.92, f'({chr(97+i)})', transform=ax.transAxes,
            fontsize=11, fontweight='bold', va='top', ha='left')
    
    # Add y-label for first column, x-label for bottom row
    if i % 5 == 0:
        ax.set_ylabel('SD (cm)', fontsize=12)
    if i >= 5:
        ax.set_xlabel('Days', fontsize=12)

# ── Create legend (only from first subplot) ────
handles, labels = axes[0].get_legend_handles_labels()
if handles:
    legend = axes[0].legend(handles[:4], labels[:4], fontsize=11, frameon=True,
                             loc='upper right', bbox_to_anchor=(0.995, 0.995),
                             facecolor=(1, 1, 1, 0.4))  # semi-transparent legend
    legend.get_frame().set_edgecolor('none')  # remove legend border
else:
    print("Warning: No legend handles found! Check label parameters.")

# ── Save and display figure ─────────────────────
plt.tight_layout()
plt.savefig('timeseries_range_cWGAN_sub.png', dpi=300)
plt.show()

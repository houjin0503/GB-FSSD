import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from matplotlib.patches import Ellipse
import h5py

# ── Global plot settings ───────────────────────
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['xtick.labelsize'] = 12
plt.rcParams['ytick.labelsize'] = 12
plt.rcParams['axes.labelsize']  = 14   # Axis label size
plt.rcParams['legend.fontsize'] = 12
plt.rcParams['figure.titlesize'] = 18  # Figure title size

# ── Load generated samples ─────────────────────
# File path: 'D:\cWGAN\sub2\gen200.h5'
with h5py.File('gen200.h5', 'r') as f:
    generated_samples = np.array(f['data'])  # shape: [200, 152, 38]

# ── Create incremental subsets for visualization ──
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

# ── User-prepared data ─────────────────────────
n_real     = 20                 # Number of real samples
real_data  = train_Area         # shape: (20, 152, 38)
data_gen   = [                  # 10 generated batches for visualization
    generated_samples1, generated_samples2, generated_samples3, generated_samples4, generated_samples5,
    generated_samples6, generated_samples7, generated_samples8, generated_samples9, generated_samples10
]

# ── Helper functions ───────────────────────────
def ellipse_params(points):
    """
    Compute mean, width, height, and angle of the 95% confidence ellipse for given 2D points.
    """
    mu = points.mean(0)
    cov = np.cov(points.T)
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    w, h = 4 * np.sqrt(vals)  # approx 95% CI
    angle = np.degrees(np.arctan2(*vecs[:,0][::-1]))
    return mu, w, h, angle

def create_ellipse(mu, w, h, ang, color, label):
    """
    Return an Ellipse patch for matplotlib plotting.
    """
    return Ellipse(
        xy=mu, width=w, height=h, angle=ang,
        edgecolor=color, facecolor='none',
        lw=1.5, linestyle='--', alpha=0.6, label=label
    )

# ── Flatten data for t-SNE ─────────────────────
real_flat = real_data.reshape(n_real, -1)                # [n_real, features]
gen_flat  = [g.reshape(g.shape[0], -1) for g in data_gen]  # list of [n_gen, features]

# ── t-SNE embedding ────────────────────────────
X_all = np.vstack([real_flat] + gen_flat)  # Combine all data
tsne = TSNE(n_components=2, perplexity=10, random_state=42)
Z_all = tsne.fit_transform(X_all)          # 2D embedding

# Split embeddings into real and generated
Z_real = Z_all[:n_real]
offset = n_real
Z_gen_batches = []
for g in gen_flat:
    Z_gen_batches.append(Z_all[offset:offset+len(g)])
    offset += len(g)

# ── Save fixed Real coordinates for reproducibility ──
fixed_path = "Z_real_fixed.npy"
if not os.path.exists(fixed_path):
    np.save(fixed_path, Z_real)
    print("First run: saved fixed Real t-SNE coordinates → Z_real_fixed.npy")
else:
    Z_real_fixed = np.load(fixed_path)
    Z_all[:n_real] = Z_real_fixed  # override real points
    Z_real = Z_real_fixed
    print("Subsequent run: loaded fixed Real coordinates to ensure consistent distribution")

# ── Compute ellipses for Real and Generated batches ──
mu_real, w_real, h_real, ang_real = ellipse_params(Z_real)
red_params = [ellipse_params(zg) for zg in Z_gen_batches]

# Shared axis limits (Real + Gen)
all_pts = np.vstack([Z_real] + Z_gen_batches)
xmin, xmax = all_pts[:,0].min(), all_pts[:,0].max()
ymin, ymax = all_pts[:,1].min(), all_pts[:,1].max()
padx = 0.1*(xmax-xmin)
pady = 0.1*(ymax-ymin)
xmin, xmax = xmin-padx, xmax+padx
ymin, ymax = ymin-pady, ymax+pady

# ── Plot 2x5 subplots ─────────────────────────
fig, axes = plt.subplots(2,5, figsize=(20,8), constrained_layout=True)
axes = axes.flatten()
tags = ['(a)','(b)','(c)','(d)','(e)','(f)','(g)','(h)','(i)','(j)']

for idx, ax in enumerate(axes):
    Zg = Z_gen_batches[idx]
    mu_g, w_g, h_g, ang_g = red_params[idx]

    # Plot Real points
    ax.scatter(Z_real[:,0], Z_real[:,1], c='dodgerblue', s=28, alpha=0.8, label='Real')
    # Plot Generated points
    ax.scatter(Zg[:,0], Zg[:,1], c='indianred', s=28, alpha=0.8, label='Generated')
    # Add ellipses
    ax.add_patch(create_ellipse(mu_real, w_real, h_real, ang_real, 'blue', 'Real 95% CI'))
    ax.add_patch(create_ellipse(mu_g, w_g, h_g, ang_g, 'red', 'Gen 95% CI'))

    # Fix axis limits and aspect
#    ax.set_xlim(xmin, xmax)
#    ax.set_ylim(ymin, ymax)
    ax.set_xlim(-100, 100)  # manual limits
    ax.set_ylim(-100, 100)
    ax.set_aspect('equal')

    # Labels, grid, subplot tags
    ax.set_xlabel('t-SNE Component 1', fontsize=12)
    ax.set_ylabel('t-SNE Component 2', fontsize=12)
    ax.grid(True, linestyle=':', alpha=0.4)
    ax.text(0.03,0.93, tags[idx], transform=ax.transAxes,
            fontsize=12, fontweight='bold', va='top')

    if idx==0:
        ax.legend(fontsize=9, loc='upper right')

# ── Figure title and save ─────────────────────
fig.suptitle('t-SNE Projection of Real vs. Generated Batches',
             fontsize=17, fontweight='bold', y=0.99)
plt.tight_layout(rect=[0,0,1,0.96])
outfile = "tsne_cWGAN_Area.png"
plt.savefig(outfile, dpi=300, bbox_inches='tight')
plt.show()
#print(f"Figure saved: {outfile}")

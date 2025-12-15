# ============================================================
# Conditional WGAN-GP for time series generation
# Conditioned on external distributional statistics:
# mean / std / min / max / median / 25th / 75th percentiles
# ============================================================

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import h5py
import math
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import PowerTransformer
from sklearn.decomposition import PCA

# ===============================
# 1. Reproducibility
# ===============================
torch.manual_seed(42)
np.random.seed(42)
torch.cuda.manual_seed_all(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.enabled = False

# ===============================
# 2. Data loading
# ===============================
with h5py.File("train_Area.h5", "r") as f:
    train_Area = np.array(f["data"])
train_Area = np.transpose(train_Area, (2, 1, 0))  # (N, T, F)

with h5py.File("data_sub.h5", "r") as f:
    data_sub = np.array(f["A"])
data_sub = np.transpose(data_sub, (2, 1, 0))      # (Ns, T, 37)

real_data = train_Area
N, T, F = real_data.shape
assert F == 38

# ===============================
# 3. External conditional statistics (from data_sub)
# ===============================
ext_min    = np.min(data_sub, axis=(0, 1))
ext_max    = np.max(data_sub, axis=(0, 1))
ext_mean   = np.mean(data_sub, axis=(0, 1))
ext_std    = np.std(data_sub, axis=(0, 1))
ext_median = np.median(data_sub, axis=(0, 1))
ext_p25    = np.percentile(data_sub, 25, axis=(0, 1))
ext_p75    = np.percentile(data_sub, 75, axis=(0, 1))

for arr in [ext_min, ext_max, ext_mean, ext_std, ext_median, ext_p25, ext_p75]:
    assert arr.shape == (37,)
assert np.all(ext_std > 0)

# ===============================
# 4. Normalization
# ===============================
ext_mean_ = ext_mean.reshape(1, 1, 37)
ext_std_  = ext_std.reshape(1, 1, 37)

pred_norm = (real_data[:, :, :37] - ext_mean_) / ext_std_

sd_raw = real_data[:, :, 37:]
sd_raw[sd_raw < 1e-3] = 1e-3

pt = PowerTransformer(method="box-cox", standardize=True)
sd_norm = pt.fit_transform(sd_raw.reshape(-1, 1)).reshape(N, T, 1)

real_norm = np.concatenate([pred_norm, sd_norm], axis=2)
real_tensor = torch.tensor(real_norm, dtype=torch.float32, device=device)

# ===============================
# 5. Snow depth statistics
# ===============================
sd_min    = sd_raw.min()
sd_max    = sd_raw.max() * 1.5
sd_mean   = sd_raw.mean()
sd_std    = sd_raw.std()
sd_median = np.median(sd_raw)
sd_p25    = np.percentile(sd_raw, 25)
sd_p75    = np.percentile(sd_raw, 75)

# ===============================
# 6. Full conditional vector
# ===============================
cond_min    = np.concatenate([ext_min,    [sd_min]])
cond_max    = np.concatenate([ext_max,    [sd_max]])
cond_mean   = np.concatenate([ext_mean,   [sd_mean]])
cond_std    = np.concatenate([ext_std,    [sd_std]])
cond_median = np.concatenate([ext_median, [sd_median]])
cond_p25    = np.concatenate([ext_p25,    [sd_p25]])
cond_p75    = np.concatenate([ext_p75,    [sd_p75]])

cond_all = np.concatenate([
    cond_min, cond_max, cond_mean, cond_std,
    cond_median, cond_p25, cond_p75
], axis=0)  # (266,)

cond_static = torch.tensor(
    cond_all, dtype=torch.float32, device=device
).view(1, 1, -1).repeat(1, T, 1)  # (1, T, 266)

# ===============================
# 7. PCA latent prior
# ===============================
pca = PCA(n_components=0.99).fit(real_norm.reshape(-1, 38))
Zdim = pca.n_components_

def sample_z(bs):
    std = np.sqrt(pca.explained_variance_).reshape(1, 1, Zdim)
    z = np.random.normal(0, std, size=(bs, T, Zdim))
    return torch.tensor(z, dtype=torch.float32, device=device)

# ===============================
# 8. Models
# ===============================
class Generator(nn.Module):
    def __init__(self, in_dim, hid, out_dim):
        super().__init__()
        self.gru1 = nn.GRU(in_dim, hid, batch_first=True, bidirectional=True)
        self.gru2 = nn.GRU(hid * 2, hid * 2, batch_first=True, bidirectional=True)
        self.gru3 = nn.GRU(hid * 4, hid, batch_first=True)
        self.fc = nn.Linear(hid, out_dim)

    def forward(self, x, vmin, vmax):
        h, _ = self.gru1(x)
        h, _ = self.gru2(h)
        h, _ = self.gru3(h)
        y = torch.tanh(self.fc(h))
        return (y + 1) / 2 * (vmax - vmin) + vmin

class Discriminator(nn.Module):
    def __init__(self, in_dim, hid):
        super().__init__()
        self.gru1 = nn.GRU(in_dim, hid, batch_first=True, bidirectional=True)
        self.gru2 = nn.GRU(hid * 2, hid, batch_first=True, bidirectional=True)
        self.gru3 = nn.GRU(hid * 2, hid, batch_first=True)
        self.fc = nn.Linear(hid, 1)

    def forward(self, x):
        h, _ = self.gru1(x)
        h, _ = self.gru2(h)
        h, _ = self.gru3(h)
        return self.fc(h.mean(1))

    def feats(self, x):
        h0, _ = self.gru1(x)
        h1, _ = self.gru2(h0)
        h2, _ = self.gru3(h1)
        return [h0, h1, h2]

# ===============================
# 9. Losses
# ===============================
def grad_penalty(D, real, fake):
    alpha = torch.rand(real.size(0), 1, 1, device=device)
    inter = (alpha * real + (1 - alpha) * fake).requires_grad_(True)
    out = D(inter)
    grad = torch.autograd.grad(out, inter, torch.ones_like(out),
                               create_graph=True, retain_graph=True)[0]
    return ((grad.view(grad.size(0), -1).norm(2, 1) - 1) ** 2).mean()

def feat_match(rf, ff):
    return sum(
        (r.mean(0) - f.mean(0)).abs().mean() +
        (r.std(0) - f.std(0)).abs().mean()
        for r, f in zip(rf, ff)
    )

def temporal_consistency(x):
    return (x[:, 1:, -1] - x[:, :-1, -1]).abs().mean()

# ===============================
# 10. Training
# ===============================
hid = 512
COND_DIM = 7 * 38
Gnet = Generator(Zdim + COND_DIM, hid, 38).to(device)
Dnet = Discriminator(38, hid).to(device)

optG = optim.Adam(Gnet.parameters(), 1e-4, betas=(0.5, 0.999))
optD = optim.Adam(Dnet.parameters(), 5e-5, betas=(0.5, 0.999))

dl = DataLoader(TensorDataset(real_tensor), batch_size=16, shuffle=True)

lam_gp, lam_fm, lam_tc = 10.0, 0.5, 0.5
epochs = 2000

bound_min = torch.tensor(np.concatenate([ext_min, [sd_min]]),
                         device=device).view(1, 1, 38)
bound_max = torch.tensor(np.concatenate([ext_max, [sd_max]]),
                         device=device).view(1, 1, 38)

for ep in range(epochs):
    for (real_batch,) in dl:
        bs = real_batch.size(0)

        # Discriminator
        z = sample_z(bs)
        fake = Gnet(torch.cat([z, cond_static.repeat(bs, 1, 1)], 2),
                    bound_min, bound_max).detach()
        d_loss = -(Dnet(real_batch).mean() - Dnet(fake).mean()) \
                 + lam_gp * grad_penalty(Dnet, real_batch, fake)
        optD.zero_grad()
        d_loss.backward()
        optD.step()

        # Generator
        z = sample_z(bs)
        fake = Gnet(torch.cat([z, cond_static.repeat(bs, 1, 1)], 2),
                    bound_min, bound_max)
        g_loss = -Dnet(fake).mean() \
                 + lam_fm * feat_match(Dnet.feats(real_batch), Dnet.feats(fake)) \
                 + lam_tc * temporal_consistency(fake)
        optG.zero_grad()
        g_loss.backward()
        optG.step()

    if ep % 10 == 0:
        print(f"[{ep:04d}] D={d_loss.item():.3f} G={g_loss.item():.3f}")

# ===============================
# 11. Generation & denormalization
# ===============================
with torch.no_grad():
    gen = Gnet(
        torch.cat([sample_z(200), cond_static.repeat(200, 1, 1)], 2),
        bound_min, bound_max
    ).cpu().numpy()

pred_denorm = gen[:, :, :37] * ext_std_ + ext_mean_
sd_denorm = pt.inverse_transform(gen[:, :, -1].reshape(-1, 1)).reshape(-1, T, 1)

out = np.concatenate([pred_denorm, sd_denorm], axis=2)
out[:, :, :37] = np.clip(out[:, :, :37], ext_min, ext_max)
out[:, :, 37] = np.clip(out[:, :, 37], 0, sd_max)

with h5py.File("gen200.h5", "w") as f:
    f.create_dataset("data", data=out)

print("Generation finished.")


# 保存完整的生成器模型
torch.save(Gnet, 'generator_full.pth')
# 保存完整的判别器模型
torch.save(Dnet, 'discriminator_full.pth')



# 加载完整的生成器模型
generator = torch.load('generator_full.pth')

# 加载完整的判别器模型
discriminator = torch.load('discriminator_full.pth')

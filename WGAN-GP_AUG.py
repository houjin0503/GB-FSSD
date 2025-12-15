import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import QuantileTransformer
import h5py

# ===============================
# Set random seeds for reproducibility
# ===============================
torch.manual_seed(42)
np.random.seed(42)
torch.cuda.manual_seed(42)
torch.cuda.manual_seed_all(42)

# ===============================
# Check GPU availability
# ===============================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ===============================
# Data loading
# ===============================
# Load HDF5 training samples
with h5py.File('train_Area.h5', 'r') as hf:
    train_Area = np.array(hf['data'])

# Adjust dimension order to (samples, time, features)
train_Area = np.transpose(train_Area, (2, 1, 0))

# Load HDF5 test samples (not used in training here)
with h5py.File('test_Area.h5', 'r') as hf:
    test_Area = np.array(hf['A'])
test_Area = np.transpose(test_Area, (2, 1, 0))

# Load sub-region HDF5 file (not used in this version)
with h5py.File('data_sub.h5', 'r') as hf:
    data_sub = np.array(hf['A'])
data_sub = np.transpose(data_sub, (1, 0))

# Example: forest sub-region data
# Real data shape: (20, 152, 38)
# First 37 variables are predictors, the last variable is snow depth
num_samples = 20
time_steps = 152
num_features = 38
real_data = train_Area

# ===============================
# Data normalization
# ===============================
real_data_np = real_data.numpy() if torch.is_tensor(real_data) else real_data
real_data_reshaped = real_data_np.reshape(-1, num_features)

qt = QuantileTransformer(output_distribution='normal')
real_data_normalized = qt.fit_transform(real_data_reshaped)
real_data_normalized = real_data_normalized.reshape(
    num_samples, time_steps, num_features
)

# Convert to PyTorch tensor
real_data_tensor = torch.FloatTensor(real_data_normalized).to(device)

# ===============================
# Generator network
# ===============================
class Generator(nn.Module):
    def __init__(self, latent_dim, hidden_dim, output_dim):
        super(Generator, self).__init__()
        self.hidden_dim = hidden_dim

        # Deep stacked GRU architecture
        self.gru1 = nn.GRU(latent_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.gru2 = nn.GRU(hidden_dim * 2, hidden_dim * 2, batch_first=True, bidirectional=True)
        self.gru3 = nn.GRU(hidden_dim * 4, hidden_dim, batch_first=True)

        # Fully connected output layers
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.LeakyReLU(0.2),
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, output_dim),
            nn.Tanh()
        )

        # Residual connection
        self.residual = nn.Linear(latent_dim, output_dim)

        self.dropout = nn.Dropout(0.4)

    def forward(self, z):
        # Residual branch
        residual = self.residual(z)

        # First GRU layer
        h0 = torch.zeros(2, z.size(0), self.hidden_dim).to(device)
        out, _ = self.gru1(z, h0)
        out = self.dropout(out)

        # Second GRU layer
        h0 = torch.zeros(2, z.size(0), self.hidden_dim * 2).to(device)
        out, _ = self.gru2(out, h0)
        out = self.dropout(out)

        # Third GRU layer
        h0 = torch.zeros(1, z.size(0), self.hidden_dim).to(device)
        out, _ = self.gru3(out, h0)

        # Output projection with residual addition
        out = self.fc(out)
        out = out + residual

        return out

# ===============================
# Discriminator network
# ===============================
class Discriminator(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super(Discriminator, self).__init__()
        self.hidden_dim = hidden_dim

        # Deep stacked GRU architecture
        self.gru1 = nn.GRU(input_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.gru2 = nn.GRU(hidden_dim * 2, hidden_dim, batch_first=True, bidirectional=True)
        self.gru3 = nn.GRU(hidden_dim * 2, hidden_dim, batch_first=True)

        # Temporal attention mechanism
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, 1),
            nn.Softmax(dim=1)
        )

        # Fully connected classifier
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 1)
        )

        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        # First GRU layer
        h0 = torch.zeros(2, x.size(0), self.hidden_dim).to(device)
        out, _ = self.gru1(x, h0)
        out = self.dropout(out)

        # Second GRU layer
        h0 = torch.zeros(2, x.size(0), self.hidden_dim).to(device)
        out, _ = self.gru2(out, h0)
        out = self.dropout(out)

        # Third GRU layer
        h0 = torch.zeros(1, x.size(0), self.hidden_dim).to(device)
        out, _ = self.gru3(out, h0)

        # Attention pooling
        attn_weights = self.attention(out)
        context = torch.sum(attn_weights * out, dim=1)

        return self.fc(context)

    def get_features(self, x):
        # Extract intermediate features for feature matching loss
        features = []

        h0 = torch.zeros(2, x.size(0), self.hidden_dim).to(device)
        out, _ = self.gru1(x, h0)
        features.append(out)

        h0 = torch.zeros(2, x.size(0), self.hidden_dim).to(device)
        out, _ = self.gru2(out, h0)
        features.append(out)

        h0 = torch.zeros(1, x.size(0), self.hidden_dim).to(device)
        out, _ = self.gru3(out, h0)
        features.append(out)

        return features

# ===============================
# Temporal continuity loss
# ===============================
def temporal_continuity_loss(fake_samples, alpha=0.1):
    """
    Temporal smoothness loss encouraging continuity
    between adjacent time steps (snow depth channel).
    """
    diff = fake_samples[:, 1:, :] - fake_samples[:, :-1, :]
    sd_diff = diff[:, :, -1]
    loss = torch.mean(torch.abs(sd_diff))
    return alpha * loss

# ===============================
# Feature matching loss
# ===============================
def feature_matching_loss(real_features, fake_features):
    loss = 0
    for rf, ff in zip(real_features, fake_features):
        loss += torch.mean(torch.abs(rf.mean(0) - ff.mean(0)))
        loss += torch.mean(torch.abs(rf.std(0) - ff.std(0)))

        real_autocorr = torch.mean(rf[:, 1:, :] * rf[:, :-1, :], dim=1)
        fake_autocorr = torch.mean(ff[:, 1:, :] * ff[:, :-1, :], dim=1)
        loss += torch.mean(torch.abs(real_autocorr - fake_autocorr))
    return loss

# ===============================
# Gradient penalty for WGAN-GP
# ===============================
def compute_gradient_penalty(discriminator, real_samples, fake_samples):
    alpha = torch.rand(real_samples.size(0), 1, 1).to(device)
    interpolates = (alpha * real_samples + (1 - alpha) * fake_samples).requires_grad_(True)

    d_interpolates = discriminator(interpolates)
    fake = torch.ones(d_interpolates.size()).to(device)

    gradients = torch.autograd.grad(
        outputs=d_interpolates,
        inputs=interpolates,
        grad_outputs=fake,
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]

    gradients = gradients.reshape(gradients.size(0), -1)
    return ((gradients.norm(2, dim=1) - 1) ** 2).mean()

# ===============================
# Hyperparameters
# ===============================
latent_dim = 128
hidden_dim = 256
output_dim = num_features
batch_size = 16
epochs = 2000
lambda_gp = 10
lambda_fm = 0.1
lambda_tc = 0.5
lr = 1e-4

# ===============================
# Model initialization
# ===============================
generator = Generator(latent_dim, hidden_dim, output_dim).to(device)
discriminator = Discriminator(output_dim, hidden_dim).to(device)

optimizer_G = optim.Adam(generator.parameters(), lr=lr, betas=(0.5, 0.999))
optimizer_D = optim.Adam(discriminator.parameters(), lr=lr, betas=(0.5, 0.999))

scheduler_G = optim.lr_scheduler.StepLR(optimizer_G, step_size=500, gamma=0.5)
scheduler_D = optim.lr_scheduler.StepLR(optimizer_D, step_size=500, gamma=0.5)

# ===============================
# Data loader
# ===============================
dataset = TensorDataset(real_data_tensor)
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

best_d_loss = float('inf')
best_g_loss = float('inf')

# ===============================
# Training loop
# ===============================
for epoch in range(epochs):
    for i, real_samples in enumerate(dataloader):
        real_samples = real_samples[0].to(device)

        # ---- Train Discriminator ----
        optimizer_D.zero_grad()

        z = torch.randn(real_samples.size(0), time_steps, latent_dim).to(device)
        fake_samples = generator(z)

        real_validity = discriminator(real_samples)
        fake_validity = discriminator(fake_samples.detach())
        gp = compute_gradient_penalty(discriminator, real_samples.data, fake_samples.data)

        d_loss = -torch.mean(real_validity) + torch.mean(fake_validity) + lambda_gp * gp
        d_loss.backward()
        optimizer_D.step()

        # ---- Train Generator ----
        if i % 5 == 0:
            optimizer_G.zero_grad()

            z = torch.randn(real_samples.size(0), time_steps, latent_dim).to(device)
            fake_samples = generator(z)

            fake_validity = discriminator(fake_samples)

            real_features = discriminator.get_features(real_samples)
            fake_features = discriminator.get_features(fake_samples)
            fm_loss = feature_matching_loss(real_features, fake_features)

            tc_loss = temporal_continuity_loss(fake_samples)

            g_loss = (
                -torch.mean(fake_validity) +
                lambda_fm * fm_loss +
                lambda_tc * tc_loss
            )

            g_loss.backward()
            optimizer_G.step()

    scheduler_G.step()
    scheduler_D.step()

    if epoch % 10 == 0:
        print(f"Epoch [{epoch}/{epochs}]  D_loss: {d_loss.item():.4f}  G_loss: {g_loss.item():.4f}")

    # Save best model
    if d_loss.item() < best_d_loss and g_loss.item() < best_g_loss:
        best_d_loss = d_loss.item()
        best_g_loss = g_loss.item()
        torch.save({
            'epoch': epoch,
            'generator_state_dict': generator.state_dict(),
            'discriminator_state_dict': discriminator.state_dict(),
            'optimizer_G_state_dict': optimizer_G.state_dict(),
            'optimizer_D_state_dict': optimizer_D.state_dict(),
            'd_loss': d_loss.item(),
            'g_loss': g_loss.item(),
        }, 'best_model.pth')

# ===============================
# Load best model
# ===============================
checkpoint = torch.load('best_model.pth')
generator.load_state_dict(checkpoint['generator_state_dict'])
discriminator.load_state_dict(checkpoint['discriminator_state_dict'])

# ===============================
# Sample generation
# ===============================
num_generated_samples = 200
z = torch.randn(num_generated_samples, time_steps, latent_dim).to(device)
generated_samples = generator(z)

# Inverse normalization
generated_samples_reshaped = generated_samples.reshape(-1, num_features)
generated_samples_denorm = qt.inverse_transform(
    generated_samples_reshaped.cpu().detach().numpy()
).reshape(num_generated_samples, time_steps, num_features)

# Save generated samples
with h5py.File('gen200.h5', 'w') as f:
    f.create_dataset('data', data=generated_samples_denorm)

import os, random, numpy as np, torch, torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, random_split
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
import matplotlib.pyplot as plt
import h5py

# ============================================================
# 1. Fix random seeds for reproducibility
# ============================================================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True

set_seed(42)

# ============================================================
# 2. Data preprocessing
# ============================================================
def preprocess_data(data):
    """
    Normalize predictor variables and separate snow depth target.

    Args:
        data (np.ndarray): shape (N, T, 38),
                           last channel corresponds to snow depth

    Returns:
        X (torch.Tensor): normalized predictors, shape (N, T, 37)
        y (torch.Tensor): target snow depth, shape (N, T, 1)
        X_mean, X_std: normalization statistics
    """
    X = data[:, :, :-1]
    y = data[:, :, -1:]

    X_mean = X.mean((0, 1), keepdims=True)
    X_std  = X.std((0, 1), keepdims=True) + 1e-6

    X = (X - X_mean) / X_std

    return (
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(y, dtype=torch.float32),
        X_mean,
        X_std
    )

# ============================================================
# 3. Bayesian Linear Layer
# ============================================================
class BayesianLinear(nn.Module):
    def __init__(self, in_f, out_f, prior_sigma=1.0):
        super().__init__()
        self.mu_w  = nn.Parameter(torch.Tensor(out_f, in_f))
        self.rho_w = nn.Parameter(torch.Tensor(out_f, in_f))
        self.mu_b  = nn.Parameter(torch.Tensor(out_f))
        self.rho_b = nn.Parameter(torch.Tensor(out_f))
        self.register_buffer("prior_sigma", torch.tensor(prior_sigma))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_normal_(self.mu_w)
        nn.init.constant_(self.mu_b, 0.)
        nn.init.constant_(self.rho_w, -3.)
        nn.init.constant_(self.rho_b, -3.)

    def _sample(self, mu, rho):
        sigma = torch.log1p(torch.exp(rho))
        eps   = torch.randn_like(mu)
        return mu + sigma * eps

    def forward(self, x):
        w = self._sample(self.mu_w, self.rho_w)
        b = self._sample(self.mu_b, self.rho_b)
        return F.linear(x, w, b)

    def kl_divergence(self):
        w_sigma = torch.log1p(torch.exp(self.rho_w))
        b_sigma = torch.log1p(torch.exp(self.rho_b))
        ps = self.prior_sigma

        kl_w = torch.sum(
            torch.log(ps / w_sigma) +
            (w_sigma**2 + self.mu_w**2) / (2 * ps**2) - 0.5
        )
        kl_b = torch.sum(
            torch.log(ps / b_sigma) +
            (b_sigma**2 + self.mu_b**2) / (2 * ps**2) - 0.5
        )
        return kl_w + kl_b

# ============================================================
# 4. Bayesian GRU model for snow depth prediction
# ============================================================
class BayesianSnowDepthGRU(nn.Module):
    def __init__(self, in_size=37, hid=256, layers=3, out_size=1, dropout=0.5):
        super().__init__()

        self.gru = nn.GRU(
            in_size,
            hid,
            layers,
            batch_first=True,
            bidirectional=True
        )

        self.norm = nn.LayerNorm(hid * 2)
        self.fc1  = BayesianLinear(hid * 2, hid * 2)
        self.fc2  = BayesianLinear(hid * 2, hid)
        self.fc3  = BayesianLinear(hid, out_size)

        self.relu = nn.ReLU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h0 = torch.zeros(
            self.gru.num_layers * 2,
            x.size(0),
            self.gru.hidden_size,
            device=x.device
        )

        out, _ = self.gru(x, h0)
        out = self.drop(self.norm(out))
        out = self.drop(self.relu(self.fc1(out)))
        out = self.relu(self.fc2(out))
        out = self.relu(self.fc3(out))

        return out

    def kl_divergence(self):
        return sum(
            m.kl_divergence()
            for m in self.modules()
            if isinstance(m, BayesianLinear)
        )

# ============================================================
# 5. Bayesian loss function
# ============================================================
def bayesian_loss(y_hat, y, model, beta=1e-2):
    """
    Mean squared error + KL divergence regularization.
    """
    mse = F.mse_loss(y_hat, y, reduction='mean')
    return mse + beta * model.kl_divergence()

# ============================================================
# 6. Training function
# ============================================================
def train_with_gen(
    model,
    train_loader,
    gen_X,
    gen_y,
    val_loader,
    epochs=500,
    patience=30,
    beta=1e-2,
    r=0.3
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    optimizer = AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    scheduler = ReduceLROnPlateau(
        optimizer, mode='min', factor=0.1, patience=10
    )

    n_real = len(train_loader.dataset)
    n_gen  = len(gen_X)
    sample_rate = 0.5
    n_gen_per_batch = max(1, int(n_gen * sample_rate))
    w_gen = r * n_real / n_gen_per_batch

    best_val = float('inf')
    counter = 0

    for epoch in range(1, epochs + 1):
        # ---------------- Training ----------------
        model.train()
        train_loss = 0.0

        for Xr, yr in train_loader:
            idx = torch.randperm(n_gen)[:n_gen_per_batch]
            Xg, yg = gen_X[idx], gen_y[idx]

            Xr, yr = Xr.to(device), yr.to(device)
            Xg, yg = Xg.to(device), yg.to(device)

            optimizer.zero_grad()

            loss_real = bayesian_loss(model(Xr), yr, model, beta)
            loss_gen  = bayesian_loss(model(Xg), yg, model, beta)

            loss = loss_real + w_gen * loss_gen
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        # ---------------- Validation ----------------
        model.eval()
        val_loss = 0.0

        with torch.no_grad():
            for Xv, yv in val_loader:
                Xv, yv = Xv.to(device), yv.to(device)
                val_loss += bayesian_loss(model(Xv), yv, model, beta).item()

        val_loss /= len(val_loader)
        scheduler.step(val_loss)

        print(
            f"Epoch {epoch:4d} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f}"
        )

        # ---------------- Early stopping ----------------
        if val_loss < best_val:
            best_val = val_loss
            counter = 0
            torch.save(model.state_dict(), "best_model.pth")
        else:
            counter += 1
            if counter >= patience:
                print("Early stopping triggered.")
                break

# ============================================================
# 7. Example entry point
# ============================================================
# real_data: (N_real, T, 38)
# gen_data : (N_gen,  T, 38)

train_data = np.concatenate([real_data, gen_data], axis=0)

X_all, y_all, X_mean, X_std = preprocess_data(train_data)

dataset = TensorDataset(X_all, y_all)

# ------------------------------------------------------------
# Train / validation split (80% / 20%)
# ------------------------------------------------------------
total_size = len(dataset)
train_size = int(0.8 * total_size)
val_size   = total_size - train_size

train_dataset, val_dataset = random_split(
    dataset,
    [train_size, val_size],
    generator=torch.Generator().manual_seed(42)
)

train_loader = DataLoader(
    train_dataset,
    batch_size=8,
    shuffle=True,
    drop_last=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=8,
    shuffle=False
)

# ============================================================
# 8. Model training
# ============================================================
model = BayesianSnowDepthGRU()
train_with_gen(
    model,
    train_loader,
    X_all,
    y_all,
    val_loader
)

# ============================================================
# 9. Monte Carlo prediction (uncertainty estimation)
# ============================================================
def mc_predict(model, X, mc=100):
    """
    Monte Carlo prediction using Bayesian sampling.

    Args:
        model (nn.Module): trained Bayesian model
        X (torch.Tensor): input predictors, shape (N, T, 37)
        mc (int): number of MC samples

    Returns:
        mean_pred (np.ndarray): predictive mean
        std_pred  (np.ndarray): predictive standard deviation
    """
    model.train()  # keep dropout & Bayesian sampling active
    preds = []

    with torch.no_grad():
        for _ in range(mc):
            preds.append(model(X).cpu().numpy())

    preds = np.asarray(preds)
    return preds.mean(axis=0), preds.std(axis=0)


# ============================================================
# 10. Load best model and run prediction
# ============================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load the best model checkpoint
model.load_state_dict(torch.load("best_model.pth", map_location=device))
model.to(device)

# ------------------------------------------------------------
# X_real: predictors of real samples only
# ------------------------------------------------------------
# If you want predictions on real observations,
# simply use the corresponding normalized predictors
X_real = X_all.to(device)

# Monte Carlo prediction
mean_pred, std_pred = mc_predict(model, X_real, mc=100)

print("Prediction mean shape:", mean_pred.shape)
print("Prediction std  shape:", std_pred.shape)

# Remove the last singleton dimension (T, 1) -> (T)
mean_pred = np.squeeze(mean_pred, axis=-1)
std_pred  = np.squeeze(std_pred, axis=-1)

# Save results
np.savetxt("mean_pred.txt", mean_pred, delimiter=" ")
np.savetxt("std_pred.txt",  std_pred,  delimiter=" ")

# ============================================================
# 11. Prediction on sub-region data (data_sub)
# ============================================================

# 1. Prepare data_sub predictors and snow depth
X_sub, y_sub, X_mean, X_std = preprocess_data(data_sub)  # same preprocessing as training
X_sub = X_sub.to(device)

# 2. Load best model
model.load_state_dict(torch.load("best_model.pth", map_location=device))
model.to(device)

# 3. Monte Carlo prediction (Bayesian uncertainty)
mean_sub, std_sub = mc_predict(model, X_sub, mc=100)

print("Sub-region prediction mean shape:", mean_sub.shape)
print("Sub-region prediction std shape: ", std_sub.shape)

# 4. Remove last singleton dimension
mean_sub = np.squeeze(mean_sub, axis=-1)
std_sub  = np.squeeze(std_sub, axis=-1)

# 5. Save predictions
np.savetxt("sub_mean_pred.txt", mean_sub, delimiter=" ")
np.savetxt("sub_std_pred.txt",  std_sub,  delimiter=" ")

# 6. Optional: quick scatter plot (first feature vs snow depth)
import matplotlib.pyplot as plt
plt.figure(figsize=(6,4))
plt.scatter(data_sub[:,:,0], data_sub[:,:,-1], alpha=0.4, label='Observed')
plt.scatter(data_sub[:,:,0], mean_sub, alpha=0.4, label='Predicted mean')
plt.xlabel("Variable 1")
plt.ylabel("Snow Depth")
plt.legend()
plt.tight_layout()
plt.show()

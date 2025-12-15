# ============================================================
# Bayesian GRU for Snow Depth Prediction (Train_Area only)
# ============================================================

import os, random, numpy as np, torch, torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
import matplotlib.pyplot as plt
import h5py

# ==================== 1. Set random seed for reproducibility ====================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
set_seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==================== 2. Load training data ====================
with h5py.File('train_Area.h5', 'r') as f:
    train_Area = np.array(f['data'])
train_Area = np.transpose(train_Area, (2,1,0))  # (N, T, F)
N, T, F = train_Area.shape

# ==================== 3. Preprocess data ====================
def preprocess_data(data):
    X = data[:, :, :-1]  # predictors
    y = data[:, :, -1:]  # snow depth
    X_mean = X.mean((0,1), keepdims=True)
    X_std  = X.std((0,1), keepdims=True) + 1e-6
    X = (X - X_mean) / X_std
    return torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32), X_mean, X_std

X_all, y_all, X_mean, X_std = preprocess_data(train_Area)

# Split 80% train / 20% val
split_idx = int(0.8 * N)
X_train, X_val = X_all[:split_idx], X_all[split_idx:]
y_train, y_val = y_all[:split_idx], y_all[split_idx:]

train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=8, shuffle=True)
val_loader   = DataLoader(TensorDataset(X_val, y_val), batch_size=8, shuffle=False)

# ==================== 4. Bayesian Linear Layer ====================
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
        return mu + sigma * eps, sigma

    def forward(self, x):
        w, _ = self._sample(self.mu_w, self.rho_w)
        b, _ = self._sample(self.mu_b, self.rho_b)
        return F.linear(x, w, b)

    def kl_divergence(self):
        w_sigma = torch.log1p(torch.exp(self.rho_w))
        b_sigma = torch.log1p(torch.exp(self.rho_b))
        prior_s = self.prior_sigma
        kl_w = torch.sum(torch.log(prior_s/w_sigma) + (w_sigma**2 + self.mu_w**2)/(2*prior_s**2) - .5)
        kl_b = torch.sum(torch.log(prior_s/b_sigma) + (b_sigma**2 + self.mu_b**2)/(2*prior_s**2) - .5)
        return kl_w + kl_b

# ==================== 5. Bayesian GRU Model ====================
class BayesianSnowDepthGRU(nn.Module):
    def __init__(self, in_size=37, hid=256, layers=3, out_size=1, dropout=0.5):
        super().__init__()
        self.gru = nn.GRU(in_size, hid, layers, batch_first=True, bidirectional=True)
        self.norm = nn.LayerNorm(hid*2)
        self.fc1  = BayesianLinear(hid*2, hid*2)
        self.fc2  = BayesianLinear(hid*2, hid)
        self.fc3  = BayesianLinear(hid, out_size)
        self.relu, self.drop = nn.ReLU(), nn.Dropout(dropout)

    def forward(self, x):
        h0 = torch.zeros(self.gru.num_layers*2, x.size(0), self.gru.hidden_size, device=x.device)
        out,_ = self.gru(x, h0)
        out = self.drop(self.norm(out))
        out = self.drop(self.relu(self.fc1(out)))
        out = self.relu(self.fc2(out))
        out = self.relu(self.fc3(out))
        return out

    def kl_divergence(self):
        return sum(m.kl_divergence() for m in self.modules() if isinstance(m, BayesianLinear))

# ==================== 6. Loss function ====================
def bayesian_loss(y_hat, y, model, beta=1e-2):
    nll = F.mse_loss(y_hat, y, reduction='mean')
    return nll + beta * model.kl_divergence()

# ==================== 7. Training function ====================
def train_model(model, train_loader, val_loader, epochs=500, patience=30, beta=1e-2):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    opt = AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    sched = ReduceLROnPlateau(opt, 'min', factor=0.1, patience=10)

    best_val, counter = float('inf'), 0
    for epoch in range(1, epochs+1):
        model.train(); train_loss = 0
        for Xr, yr in train_loader:
            Xr, yr = Xr.to(device), yr.to(device)
            opt.zero_grad()
            loss = bayesian_loss(model(Xr), yr, model, beta)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)

        # Validation
        model.eval(); val_loss = 0
        with torch.no_grad():
            for Xv, yv in val_loader:
                Xv, yv = Xv.to(device), yv.to(device)
                val_loss += bayesian_loss(model(Xv), yv, model, beta).item()
        val_loss /= len(val_loader)
        sched.step(val_loss)

        print(f"Epoch {epoch:4d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

        if val_loss < best_val:
            best_val, counter = val_loss, 0
            torch.save(model.state_dict(), "best_model.pth")
        else:
            counter += 1
            if counter >= patience:
                print("Early stopping")
                break

# ==================== 8. Monte Carlo prediction ====================
def mc_predict(model, X, mc=100):
    model.train(); preds=[]
    with torch.no_grad():
        for _ in range(mc):
            preds.append(model(X).cpu().numpy())
    preds = np.asarray(preds)
    return preds.mean(0), preds.std(0)

# ==================== 9. Train model ====================
model = BayesianSnowDepthGRU()
train_model(model, train_loader, val_loader, epochs=500, patience=30)

# ==================== 10. Predict on data_sub ====================
# Assuming data_sub has shape (N,T,F)
with h5py.File('data_sub.h5', 'r') as f:
    data_sub = np.array(f['A'])
data_sub = np.transpose(data_sub, (1,0))  # match shape (N,T,F)

X_sub, y_sub, _, _ = preprocess_data(data_sub)
X_sub = X_sub.to(device)

# Load best model
model.load_state_dict(torch.load("best_model.pth", map_location=device))
model.to(device)

# MC prediction
mean_sub, std_sub = mc_predict(model, X_sub, mc=100)
mean_sub = np.squeeze(mean_sub, axis=-1)
std_sub  = np.squeeze(std_sub, axis=-1)

# Save predictions
np.savetxt("sub_mean_pred.txt", mean_sub, delimiter=" ")
np.savetxt("sub_std_pred.txt",  std_sub,  delimiter=" ")

# Optional visualization
plt.figure(figsize=(6,4))
plt.scatter(data_sub[:,:,0], data_sub[:,:,-1], alpha=0.4, label='Observed')
plt.scatter(data_sub[:,:,0], mean_sub, alpha=0.4, label='Predicted mean')
plt.xlabel("Variable 1")
plt.ylabel("Snow Depth")
plt.legend()
plt.tight_layout()
plt.show()

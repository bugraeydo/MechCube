# =========================
# Unified 4-Model Trainer & Comparator
# =========================
import os
import io
import sys
import argparse
import random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, TensorDataset, random_split
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from datetime import datetime

# -------------------------
# 0) Paths & logging
# -------------------------
parser = argparse.ArgumentParser(description="Train MechCube CNN models locally.")
parser.add_argument("--models", nargs="+", default=["EMPR", "HDMR", "TUCKER", "CP", "RAW"])
parser.add_argument("--epochs", type=int, default=200)
parser.add_argument("--patience", type=int, default=10)
parser.add_argument("--batch-size", type=int, default=32)
parser.add_argument("--smoke", action="store_true",
                    help="Run a fast GPU pipeline check with 2048 samples and 2 epochs.")
parser.add_argument("--allow-cpu", action="store_true")
args = parser.parse_args()

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "FINAL-AUTO-DATA"
BASE_SAVE = SCRIPT_DIR / "training_outputs"
os.makedirs(BASE_SAVE, exist_ok=True)

class Tee(io.TextIOBase):
    def __init__(self, *files):
        self.files = files
    def write(self, data):
        for f in self.files:
            f.write(data)
            f.flush()
    def flush(self):
        for f in self.files:
            f.flush()

run_tag = "smoke" if args.smoke else "full"
_log_fp = open(os.path.join(BASE_SAVE, f"AUTO_FINAL_{run_tag}_output.txt"), "w", buffering=1)
_orig_stdout = sys.stdout
sys.stdout = Tee(_orig_stdout, _log_fp)

# -------------------------
# 1) Reproducibility
# -------------------------
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)
if device.type != "cuda" and not args.allow_cpu:
    raise RuntimeError("CUDA is not available. Use --allow-cpu only for an intentional CPU run.")
if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch CUDA build:", torch.version.cuda)

# -------------------------
# 2) Define datasets here
#    Edit only these paths
# -------------------------
DATASETS = [
    {
        "name": "EMPR",
        "X_path": DATA_DIR / "Combined_Auto_ALL_3cases_empr_g_tensor.npy",
        "y_path": DATA_DIR / "Combined_Auto_ALL_3cases_empr_sif_labels.npy",
        "expected": "C11x10"  # (C=3,H=11,W=10)
    },
    {
        "name": "HDMR",
        "X_path": DATA_DIR / "Combined_Auto_ALL_3cases_hdmr_g_tensor.npy",
        "y_path": DATA_DIR / "Combined_Auto_ALL_3cases_hdmr_sif_labels.npy",
        "expected": "C11x10"
    },
    {
        "name": "TUCKER",
        "X_path": DATA_DIR / "Combined_Auto_ALL_3cases_tucker_g_tensor.npy",
        "y_path": DATA_DIR / "Combined_Auto_ALL_3cases_tucker_sif_labels.npy",
        "expected": "C11x10"
    },
    {
        "name": "CP",
        "X_path": DATA_DIR / "Combined_ALL_CP.npy",
        "y_path": DATA_DIR / "Combined_ALL_CP_sif.npy",
        "expected": "C11x10"
    },
    {
        "name": "RAW",
        "X_path": DATA_DIR / "combined_ALL_RAW.npy",
        "y_path": DATA_DIR / "combined_ALL_RAW_sif.npy",
        "expected": "H110x6"  # (H=110,W=6) -> will be reshaped to (1,110,6)
    },
]

# -------------------------
# 3) Helpers: normalization, loaders, plots
# -------------------------
eps = 1e-12

def normalize_global(X, y):
    x_min = float(np.min(X)); x_max = float(np.max(X))
    Xn = (X - x_min) / (x_max - x_min + eps)
    y_min = float(np.min(y)); y_max = float(np.max(y))
    yn = (y - y_min) / (y_max - y_min + eps)
    return Xn, yn, (x_min, x_max), (y_min, y_max)

def make_loaders(X, y, batch_size=32):
    X_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.float32).reshape(-1, 1)
    ds = TensorDataset(X_tensor, y_tensor)
    n = len(ds)
    n_train = int(0.7 * n)
    n_val   = int(0.15 * n)
    n_test  = n - n_train - n_val
    train_ds, val_ds, test_ds = random_split(
        ds, [n_train, n_val, n_test],
        generator=torch.Generator().manual_seed(42)
    )
    loader_kwargs = {"batch_size": batch_size, "drop_last": False,
                     "pin_memory": device.type == "cuda", "num_workers": 0}
    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    val_loader   = DataLoader(val_ds,   shuffle=False, **loader_kwargs)
    test_loader  = DataLoader(test_ds,  shuffle=False, **loader_kwargs)
    return train_loader, val_loader, test_loader, (len(train_ds), len(val_ds), len(test_ds))

def denorm(v, vmin, vmax):
    return v * (vmax - vmin) + vmin

def save_loss_plots(train_losses, val_losses, out_path, title_prefix):
    plt.figure(figsize=(12,5))
    plt.subplot(1,2,1)
    plt.plot(train_losses, label="Training Loss", linewidth=2)
    plt.title(f"{title_prefix} - Training Loss")
    plt.xlabel("Epoch"); plt.ylabel("MSE"); plt.grid(True, alpha=0.3); plt.legend()
    plt.subplot(1,2,2)
    plt.plot(val_losses, label="Validation Loss", linewidth=2)
    plt.title(f"{title_prefix} - Validation Loss")
    plt.xlabel("Epoch"); plt.ylabel("MSE"); plt.grid(True, alpha=0.3); plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()

def save_scatter_and_hists(y_true_den, y_pred_den, out_dir, name):
    # Scatter
    plt.figure(figsize=(8,6))
    plt.scatter(y_true_den, y_pred_den, alpha=0.6, s=18)
    lo, hi = float(np.min(y_true_den)), float(np.max(y_true_den))
    plt.plot([lo, hi], [lo, hi], 'r--', linewidth=2)
    plt.title(f"{name}: Pred vs Actual (denorm)")
    plt.xlabel("Actual"); plt.ylabel("Predicted")
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(out_dir, f"{name}_pred_vs_actual.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # Percentage error histogram
    pct_err = np.abs((y_pred_den - y_true_den) / (y_true_den + 1e-12)) * 100.0
    plt.figure(figsize=(8,6))
    plt.hist(pct_err, bins=25, alpha=0.8, edgecolor='black')
    plt.title(f"{name}: Percentage Error Distribution")
    plt.xlabel("Percentage Error (%)"); plt.ylabel("Frequency")
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(out_dir, f"{name}_percentage_error_hist.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # Error (pred-actual) histogram
    err = y_pred_den - y_true_den
    plt.figure(figsize=(8,6))
    plt.hist(err, bins=25, alpha=0.8, edgecolor='black')
    plt.title(f"{name}: Error Distribution (pred - actual)")
    plt.xlabel("Error"); plt.ylabel("Frequency")
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(out_dir, f"{name}_error_hist.png"), dpi=300, bbox_inches="tight")
    plt.close()

# -------------------------
# 4) Model
# -------------------------
class SimpleCNN(nn.Module):
    """
    Works for any (C, H, W). Flattens automatically to get FC in_features.
    """
    def __init__(self, in_channels: int, H: int, W: int, hidden=128):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.relu  = nn.ReLU()

        with torch.no_grad():
            x = torch.zeros(1, in_channels, H, W)
            x = self.relu(self.conv1(x))
            x = self.relu(self.conv2(x))
            flat = x.view(1, -1).shape[1]

        self.fc1 = nn.Linear(flat, hidden)
        self.fc2 = nn.Linear(hidden, 1)

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# -------------------------
# 5) Train & Eval
# -------------------------
def train_one(model, train_loader, val_loader, lr=1e-3, epochs=200, patience=10, save_dir="."):
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5, min_lr=1e-6)

    best_state = None
    best_val = float("inf")
    best_epoch = 0
    wait = 0
    train_losses, val_losses = [], []

    for epoch in range(1, epochs+1):
        model.train()
        tr_loss = 0.0
        for Xb, yb in train_loader:
            Xb, yb = Xb.to(device), yb.to(device)
            optimizer.zero_grad()
            pred = model(Xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
            tr_loss += loss.item()
        tr_loss /= max(1, len(train_loader))
        train_losses.append(tr_loss)

        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for Xv, yv in val_loader:
                Xv, yv = Xv.to(device), yv.to(device)
                pv = model(Xv)
                lv = criterion(pv, yv)
                va_loss += lv.item()
        va_loss /= max(1, len(val_loader))
        val_losses.append(va_loss)

        scheduler.step(va_loss)
        lr_now = optimizer.param_groups[0]["lr"]
        print(f"Epoch [{epoch:03d}/{epochs}] - train: {tr_loss:.6f} | val: {va_loss:.6f} | lr: {lr_now:.6g}")

        if va_loss < best_val - 1e-12:
            best_val = va_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                print(f"Early stopping at epoch {epoch} (best @ {best_epoch})")
                break

    # restore best
    if best_state is not None:
        model.load_state_dict(best_state)
        torch.save(best_state, os.path.join(save_dir, "best_model.pth"))
        print("Best model saved at:", os.path.join(save_dir, "best_model.pth"))

    # save curves
    save_loss_plots(train_losses, val_losses, os.path.join(save_dir, "loss_curves.png"), "Training")

    return {
        "best_val": float(best_val),
        "best_epoch": int(best_epoch),
        "train_losses": train_losses,
        "val_losses": val_losses
    }

def evaluate(model, test_loader, y_min, y_max, save_dir, tag):
    model.eval()
    preds, targs = [], []
    with torch.no_grad():
        for Xb, yb in test_loader:
            Xb = Xb.to(device)
            out = model(Xb).cpu().numpy().reshape(-1)
            preds.append(out)
            targs.append(yb.numpy().reshape(-1))
    preds = np.concatenate(preds, axis=0)
    targs = np.concatenate(targs, axis=0)

    preds_den = denorm(preds, y_min, y_max)
    targs_den = denorm(targs, y_min, y_max)

    mse = mean_squared_error(targs_den, preds_den)
    mae = mean_absolute_error(targs_den, preds_den)
    r2  = r2_score(targs_den, preds_den)
    pct_err = np.abs((preds_den - targs_den) / (targs_den + 1e-12)) * 100.0
    mape = float(np.mean(pct_err))
    median_pct = float(np.median(pct_err))

    save_scatter_and_hists(targs_den, preds_den, save_dir, tag)

    with open(os.path.join(save_dir, "metrics.txt"), "w") as f:
        f.write(f"Denormalized metrics for {tag}\n")
        f.write(f"MSE: {mse:.6f}\nMAE: {mae:.6f}\nR2: {r2:.6f}\n")
        f.write(f"Mean % Error (MAPE): {mape:.6f}\nMedian % Error: {median_pct:.6f}\n")

    return {
        "mse": float(mse),
        "mae": float(mae),
        "r2": float(r2),
        "mape": mape,
        "median_pct_err": median_pct
    }

# -------------------------
# 6) Run all datasets
# -------------------------
results = []
for spec in DATASETS:
    name = spec["name"]
    if name.upper() not in {m.upper() for m in args.models}:
        continue
    if not Path(spec["X_path"]).is_file() or not Path(spec["y_path"]).is_file():
        print(f"Skipping {name}: dataset files are missing ({spec['X_path']}, {spec['y_path']})")
        continue
    save_dir = os.path.join(BASE_SAVE, f"{name}_{datetime.now().strftime('%Y%m%d-%H%M%S')}")
    os.makedirs(save_dir, exist_ok=True)
    print("\n" + "="*60)
    print(f"Processing dataset: {name}")
    print("="*60)

    X = np.load(spec["X_path"])
    y = np.load(spec["y_path"])
    if args.smoke:
        X = X[:2048]
        y = y[:2048]
    print(f"{name} raw shapes -> X: {X.shape}, y: {y.shape}")

    # Ensure (N, C, H, W)
    if spec["expected"] == "C11x10":
        # Expecting (N, 3, 11, 10)
        assert X.ndim == 4 and X.shape[1:] == (3, 11, 10), f"{name} expected (N,3,11,10)"
        X_shaped = X
        in_channels, H, W = 3, 11, 10
    elif spec["expected"] == "H110x6":
        # Expecting (N, 110, 6) -> reshape to (N, 1, 110, 6)
        assert X.ndim == 3 and X.shape[1:] == (110, 6), f"{name} expected (N,110,6)"
        X_shaped = X[:, None, :, :]
        in_channels, H, W = 1, 110, 6
    else:
        raise ValueError("Unknown 'expected' type.")

    # Normalize per-dataset
    Xn, yn, (x_min, x_max), (y_min, y_max) = normalize_global(X_shaped, y)
    print(f"{name} normalization -> X[{x_min:.4g}, {x_max:.4g}]  y[{y_min:.4g}, {y_max:.4g}]")

    # Loaders
    train_loader, val_loader, test_loader, sizes = make_loaders(Xn, yn, batch_size=args.batch_size)
    print(f"{name} splits -> Train/Val/Test: {sizes}")

    # Model
    model = SimpleCNN(in_channels=in_channels, H=H, W=W, hidden=128).to(device)
    print(model)
    print("Params:", sum(p.numel() for p in model.parameters()),
          "Trainable:", sum(p.numel() for p in model.parameters() if p.requires_grad))

    # Train
    run_epochs = 2 if args.smoke else args.epochs
    run_patience = 2 if args.smoke else args.patience
    train_info = train_one(model, train_loader, val_loader, lr=1e-3, epochs=run_epochs,
                           patience=run_patience, save_dir=save_dir)
    print(f"{name} best val: {train_info['best_val']:.6f} @ epoch {train_info['best_epoch']}")

    # Evaluate (denormalized)
    metrics = evaluate(model, test_loader, y_min, y_max, save_dir, name)
    print(f"{name} TEST -> MSE: {metrics['mse']:.6f} | MAE: {metrics['mae']:.6f} | R2: {metrics['r2']:.6f} | MAPE: {metrics['mape']:.6f}")

    # Persist summary
    results.append({
        "name": name,
        "best_val": train_info["best_val"],
        "best_epoch": train_info["best_epoch"],
        **metrics,
        "save_dir": save_dir,
        "in_shape": f"({in_channels},{H},{W})"
    })

# -------------------------
# 7) Compare and Save CSV
# -------------------------
import csv
cmp_csv = os.path.join(BASE_SAVE, f"comparison_{run_tag}.csv")
with open(cmp_csv, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["Model", "Input Shape", "Best Val (MSE)", "Best Epoch", "Test MSE", "Test MAE", "Test R2", "Test MAPE (%)", "Median % Err", "Artifacts Dir"])
    for r in results:
        w.writerow([
            r["name"], r["in_shape"], f"{r['best_val']:.6f}", r["best_epoch"],
            f"{r['mse']:.6f}", f"{r['mae']:.6f}", f"{r['r2']:.6f}",
            f"{r['mape']:.6f}", f"{r['median_pct_err']:.6f}", r["save_dir"]
        ])

print("\n=== SUMMARY COMPARISON ===")
for r in results:
    print(f"{r['name']:7s} | in {r['in_shape']:>12s} | Val* {r['best_val']:.6f} @ {r['best_epoch']:3d} | "
          f"Test -> MSE {r['mse']:.6f}, MAE {r['mae']:.6f}, R2 {r['r2']:.6f}, MAPE {r['mape']:.4f}%")

print("\nComparison CSV saved to:", cmp_csv)

# -------------------------
# 8) Cleanup logging
# -------------------------
try:
    sys.stdout.flush()
finally:
    sys.stdout = _orig_stdout
    _log_fp.close()

print("Logging complete. See:", os.path.join(BASE_SAVE, f"AUTO_FINAL_{run_tag}_output.txt"))
print("All artifacts stored under:", BASE_SAVE)

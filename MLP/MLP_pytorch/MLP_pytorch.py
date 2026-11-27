import sys
import copy
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))
from common import run_any_model
from plot_helpers import pred_vs_actual, cv_curve

device = "cuda" if torch.cuda.is_available() else "cpu"

class MLP(nn.Module):
    def __init__(self, n_in):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, 32), nn.ReLU(),
            nn.Linear(32, 16), nn.ReLU(),
            nn.Linear(16, 1))
    def forward(self, x):
        return self.net(x)

def train_model(X_train, y_train, weight_decay, seed=0):
    MAX_EPOCHS = 1000
    torch.manual_seed(seed)
    X_fit, X_val, y_fit, y_val = train_test_split(X_train, y_train, test_size=0.1, random_state=seed)
    scaler = StandardScaler().fit(X_fit)
    X_fit_scale = scaler.transform(X_fit)
    X_val_scale = scaler.transform(X_val)
    X_fit_scale_tensor = torch.tensor(X_fit_scale, dtype = torch.float32)
    X_val_scale_tensor = torch.tensor(X_val_scale, dtype = torch.float32)
    y_fit_tensor = torch.tensor(y_fit.reshape(-1, 1), dtype=torch.float32)
    y_val_tensor = torch.tensor(y_val.reshape(-1, 1), dtype=torch.float32)
    trainloader = DataLoader(TensorDataset(X_fit_scale_tensor, y_fit_tensor), batch_size=32, shuffle=True)
    model = MLP(X_train.shape[1])
    model.net[-1].bias.data.fill_(float(y_fit.mean()))
    loss_function = nn.MSELoss()
    opt = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=weight_decay)
    best_loss = float("inf")
    best_state = None
    count = 0
    train_loss = []
    val_loss = []
    for epoch in range(MAX_EPOCHS):
        model.train()
        total = 0
        for xb, yb in trainloader:
            opt.zero_grad()
            pred = model(xb)
            loss = loss_function(pred, yb)
            total += loss.item() * len(xb)
            loss.backward()
            opt.step()
        train_loss.append(total / len(X_fit_scale_tensor))
        model.eval()
        with torch.no_grad():
            val = loss_function(model(X_val_scale_tensor), y_val_tensor).item()
        val_loss.append(val)
        if val < best_loss:
            best_loss = val
            best_state = copy.deepcopy(model.state_dict())
            count = 0
        else:
            count += 1
            if count >= 20:
                break
    model.load_state_dict(best_state)
    return model, scaler, train_loss, val_loss

def predict(model, scaler, X):
    model.eval()
    with torch.no_grad():
        x = scaler.transform(X)
        X_tensor = torch.tensor(x, dtype=torch.float32)
        return model(X_tensor).numpy().ravel()

def MLP_pytorch(X_train, X_test, y_train, y_test, cv, base_mae, cols):
    weight_decays = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
    results = [] 

    for wd in weight_decays:
        fold_mae = []
        fold_r2 = []
        for train_idx, val_idx in cv.split(X_train):
            model, scaler, _, _ = train_model(X_train[train_idx], y_train[train_idx], wd)
            pred = predict(model, scaler, X_train[val_idx])
            fold_mae.append(mean_absolute_error(y_train[val_idx], pred))
            fold_r2.append(r2_score(y_train[val_idx], pred))
        results.append((wd, np.mean(fold_mae), np.std(fold_mae), np.mean(fold_r2)))
        print(f"weight_decay={wd}  CV MAE={np.mean(fold_mae):.3f} +- {np.std(fold_mae):.3f}" f"  CV R2={np.mean(fold_r2):.3f}")
    # pick the best weight decay
    best_wd, cv_mae, cv_std, cv_r2 = min(results, key=lambda r: r[1])
    print("best weight_decay:", best_wd)
    print("CV MAE:", cv_mae, "+-", cv_std)
    print("CV R2: ", cv_r2)
    # final model on all of X_train, scored once on the test set
    model, scaler, train_loss, val_loss = train_model(X_train, y_train, best_wd)
    y_pred = predict(model, scaler, X_test)
    print("Test MAE: ", mean_absolute_error(y_test, y_pred))
    print("Test R2: ", r2_score(y_test, y_pred))
    print("epochs run:", len(train_loss))

    # graphs
    pred_vs_actual(y_test, y_pred)
    cv_curve([r[0] for r in results], [r[1] for r in results], [r[2] for r in results],
            param_name="weight_decay", baseline=base_mae, reference=0.500, reference_label="sklearn MLP")
    out = Path(__file__).parent / "outputs"
    out.mkdir(exist_ok=True)
    plt.figure()
    plt.plot(train_loss, label="training MSE")
    plt.plot(val_loss, label="validation MSE")
    plt.xlabel("epoch")
    plt.ylabel("MSE")
    plt.title(f"PyTorch MLP training (stopped at epoch {len(train_loss)})")
    plt.legend()
    plt.savefig(out / "loss_curve.png", dpi=150)
    plt.close()
    return {"model": "MLP (PyTorch)", "cv_mae": cv_mae, "cv_mae_std": cv_std, "cv_r2": cv_r2}

        
if __name__ == "__main__":
    print(run_any_model(MLP_pytorch))







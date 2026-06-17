# ============================================================
# evaluation/multi_seed_eval.py — R2.6
# Multi-seed evaluation + confidence intervals
# À exécuter dans Google Colab
# ============================================================

from google.colab import drive
drive.mount('/content/drive')

!pip install -q sentence-transformers datasets scikit-learn scipy

import os, sys, time, pickle, warnings
warnings.filterwarnings("ignore")
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import mean_squared_error, r2_score
from scipy.stats import pearsonr, spearmanr, ttest_1samp
import joblib
import pandas as pd

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"✅ Device : {DEVICE}")

DRIVE_ROOT = "/content/drive/MyDrive/thesis_v2"
MODEL_DIR  = f"{DRIVE_ROOT}/models"
RESULT_DIR = f"{DRIVE_ROOT}/results"

def save_pkl(obj, path):
    with open(path, "wb") as f: pickle.dump(obj, f)
def load_pkl(path):
    with open(path, "rb") as f: return pickle.load(f)
def log(msg): print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

# ── Install pykan ──
os.system("rm -rf pykan && git clone https://github.com/KindXiaoming/pykan.git")
sys.path.insert(0, '/content/pykan')
from kan import KAN

class TinyKANDistilled(nn.Module):
    def __init__(self, input_dim=128, grid=2):
        super().__init__()
        self.kan_main = KAN(
            width=[[input_dim,0],[16,0],[8,0],[1,0]], grid=grid)
        self.linear_branch = nn.Sequential(
            nn.Linear(input_dim,8), nn.GELU(), nn.Linear(8,1))
        self.gate = nn.Sequential(
            nn.Linear(input_dim,8), nn.ReLU(),
            nn.Linear(8,2), nn.Softmax(dim=1))
        self.skip = nn.Linear(input_dim, 1)

    def forward(self, x):
        kan_out    = self.kan_main(x)
        linear_out = self.linear_branch(x)
        stacked    = torch.cat([kan_out, linear_out], dim=1)
        gate_w     = self.gate(x)
        combined   = (gate_w * stacked).sum(dim=1, keepdim=True)
        return combined + 0.05 * self.skip(x)

class ImprovedMLP(nn.Module):
    def __init__(self, d=128, hidden=[256,128,64], dropout=0.3):
        super().__init__()
        layers, in_dim = [], d
        for h in hidden:
            layers += [nn.Linear(in_dim,h), nn.BatchNorm1d(h),
                       nn.GELU(), nn.Dropout(dropout)]
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.net  = nn.Sequential(*layers)
        self.skip = nn.Linear(d, 1)
    def forward(self, x):
        return self.net(x) + 0.1 * self.skip(x)

def distillation_loss(s, t, y, alpha=0.7, T=3.0):
    kd  = F.mse_loss(torch.sigmoid(s/T), torch.sigmoid(t/T)) * T**2
    sup = F.mse_loss(torch.sigmoid(s), y)
    return alpha * kd + (1-alpha) * sup

def train_one_seed(seed, X_tr, y_tr, X_val, y_val,
                   mlp_teacher, use_distil=True,
                   epochs=30, patience=6, batch=64):
    """Train TinyKAN with a given seed."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = TinyKANDistilled(128, 2).to(DEVICE)
    opt   = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    Xtr_t = torch.tensor(X_tr).float().to(DEVICE)
    Ytr_t = torch.tensor(y_tr).float().unsqueeze(1)
    Xvl_t = torch.tensor(X_val).float().to(DEVICE)
    Yvl_t = torch.tensor(y_val).float().unsqueeze(1).to(DEVICE)

    if use_distil:
        with torch.no_grad():
            soft_tr = mlp_teacher(Xtr_t).cpu()
        loader = DataLoader(
            TensorDataset(Xtr_t.cpu(), soft_tr, Ytr_t),
            batch_size=batch, shuffle=True)
    else:
        loader = DataLoader(
            TensorDataset(Xtr_t.cpu(), Ytr_t),
            batch_size=batch, shuffle=True)

    best_val, best_state, wait = 1e9, None, 0

    for ep in range(epochs):
        model.train()
        for batch_data in loader:
            if use_distil:
                xb, sb, yb = [b.to(DEVICE) for b in batch_data]
                loss = distillation_loss(model(xb), sb, yb)
            else:
                xb, yb = [b.to(DEVICE) for b in batch_data]
                loss = F.mse_loss(torch.sigmoid(model(xb)), yb)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            vl = F.mse_loss(torch.sigmoid(model(Xvl_t)), Yvl_t).item()

        if vl < best_val:
            best_val  = vl
            best_state = {k:v.clone() for k,v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
        if wait >= patience:
            break

    model.load_state_dict(best_state)
    return model

def evaluate(model, X, y):
    model.eval()
    with torch.no_grad():
        preds = torch.sigmoid(
            model(torch.tensor(X).float().to(DEVICE))
        ).cpu().numpy().reshape(-1)
    pr, _ = pearsonr(y.reshape(-1), preds)
    sp, _ = spearmanr(y.reshape(-1), preds)

    # Bootstrap CI
    n = len(y.reshape(-1))
    bp = []
    for _ in range(1000):
        idx = np.random.randint(0, n, n)
        r, _ = pearsonr(y.reshape(-1)[idx], preds[idx])
        bp.append(r)
    ci_low  = np.percentile(bp, 2.5)
    ci_high = np.percentile(bp, 97.5)

    return {
        "Pearson":  round(float(pr), 4),
        "Spearman": round(float(sp), 4),
        "CI_low":   round(float(ci_low),  4),
        "CI_high":  round(float(ci_high), 4),
    }

# ============================================================
# ÉTAPE 1 — Charger données
# ============================================================
log("="*60)
log("ÉTAPE 1 — Chargement données")
log("="*60)

fdata = load_pkl(f"{DRIVE_ROOT}/features.pkl")
X_tr  = fdata["X_tr"];  y_tr  = fdata["y_tr"].reshape(-1)
X_val = fdata["X_val"]; y_val = fdata["y_val"].reshape(-1)
X_te  = fdata["X_te"];  y_te  = fdata["y_te"].reshape(-1)
log(f"  Train={len(y_tr)} | Val={len(y_val)} | Test={len(y_te)} ✅")

# Charger MLP teacher
mlp_teacher = ImprovedMLP().to(DEVICE)
mlp_teacher.load_state_dict(torch.load(
    f"{MODEL_DIR}/mlp_combined.pth",
    map_location=DEVICE, weights_only=False))
mlp_teacher.eval()
log("  MLP teacher chargé ✅")

# ============================================================
# ÉTAPE 2 — Multi-seed (3 seeds)
# ============================================================
log("="*60)
log("ÉTAPE 2 — Multi-seed evaluation (seeds: 42, 123, 456)")
log("="*60)

SEEDS = [42, 123, 456]
multi_results = {"distilled": [], "no_distil": []}

for seed in SEEDS:
    log(f"\n  Seed {seed}:")

    # Distilled
    save_path_d = f"{MODEL_DIR}/tinykan_distilled_seed{seed}.pth"
    if os.path.exists(save_path_d):
        m = TinyKANDistilled(128,2).to(DEVICE)
        m.load_state_dict(torch.load(save_path_d, map_location=DEVICE, weights_only=False))
        m.eval()
    else:
        m = train_one_seed(seed, X_tr, y_tr, X_val, y_val,
                           mlp_teacher, use_distil=True)
        torch.save(m.state_dict(), save_path_d)

    r = evaluate(m, X_te, y_te)
    multi_results["distilled"].append(r["Pearson"])
    log(f"    Distilled  : Pearson={r['Pearson']:.4f} [{r['CI_low']:.4f},{r['CI_high']:.4f}]")

    # No distillation
    save_path_nd = f"{MODEL_DIR}/tinykan_nodist_seed{seed}.pth"
    if os.path.exists(save_path_nd):
        m_nd = TinyKANDistilled(128,2).to(DEVICE)
        m_nd.load_state_dict(torch.load(save_path_nd, map_location=DEVICE, weights_only=False))
        m_nd.eval()
    else:
        m_nd = train_one_seed(seed, X_tr, y_tr, X_val, y_val,
                              mlp_teacher, use_distil=False)
        torch.save(m_nd.state_dict(), save_path_nd)

    r_nd = evaluate(m_nd, X_te, y_te)
    multi_results["no_distil"].append(r_nd["Pearson"])
    log(f"    No-Distil  : Pearson={r_nd['Pearson']:.4f} [{r_nd['CI_low']:.4f},{r_nd['CI_high']:.4f}]")

# ============================================================
# ÉTAPE 3 — Bootstrap CI sur modèle original
# ============================================================
log("="*60)
log("ÉTAPE 3 — Bootstrap CI (modèle original seed=42)")
log("="*60)

orig_kan = TinyKANDistilled(128,2).to(DEVICE)
orig_kan.load_state_dict(torch.load(
    f"{MODEL_DIR}/tinykan_distilled.pth",
    map_location=DEVICE, weights_only=False))
orig_kan.eval()

r_orig = evaluate(orig_kan, X_te, y_te)
log(f"  Original TinyKAN-D: Pearson={r_orig['Pearson']:.4f} "
    f"[{r_orig['CI_low']:.4f},{r_orig['CI_high']:.4f}]")

# ============================================================
# RÉSULTATS FINAUX
# ============================================================
log("="*60)
log("RÉSULTATS FINAUX")
log("="*60)

d_scores  = multi_results["distilled"]
nd_scores = multi_results["no_distil"]
deltas    = [d-nd for d,nd in zip(d_scores, nd_scores)]

t_stat, p_val = ttest_1samp(deltas, 0)

print(f"""
Multi-Seed Results (seeds: {SEEDS})
{'='*50}
TinyKAN-Distilled:
  Scores : {d_scores}
  Mean   : {np.mean(d_scores):.4f}
  Std    : {np.std(d_scores):.4f}

TinyKAN-No-Distillation:
  Scores : {nd_scores}
  Mean   : {np.mean(nd_scores):.4f}
  Std    : {np.std(nd_scores):.4f}

Distillation gain:
  Deltas : {[round(d,4) for d in deltas]}
  Mean Δ : {np.mean(deltas):.4f}
  t-test : t={t_stat:.3f}, p={p_val:.4f}

Original model (seed=42) with 95% CI:
  Pearson = {r_orig['Pearson']:.4f} [{r_orig['CI_low']:.4f}, {r_orig['CI_high']:.4f}]
  Spearman= {r_orig['Spearman']:.4f}
{'='*50}
""")

# Sauvegarder
results_dict = {
    "multi_seed_distilled":  d_scores,
    "multi_seed_nodistil":   nd_scores,
    "multi_seed_deltas":     deltas,
    "t_stat":                t_stat,
    "p_val":                 p_val,
    "original_pearson":      r_orig["Pearson"],
    "original_ci_low":       r_orig["CI_low"],
    "original_ci_high":      r_orig["CI_high"],
    "seeds":                 SEEDS,
}
save_pkl(results_dict, f"{RESULT_DIR}/multi_seed_ci.pkl")
log(f"✅ Sauvegardé : {RESULT_DIR}/multi_seed_ci.pkl")
log("Copiez ces résultats dans la Section 4.4 de l'article")

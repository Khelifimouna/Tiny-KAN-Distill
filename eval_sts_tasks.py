# ============================================================
# evaluation/eval_sts_tasks.py — R2.5
# Evaluation sur STS12–STS17 + SICK-R
# À exécuter dans Google Colab après le pipeline principal
# ============================================================

from google.colab import drive
drive.mount('/content/drive')

!pip install -q sentence-transformers datasets scikit-learn scipy

import os, sys, time, pickle, warnings
warnings.filterwarnings("ignore")
import numpy as np
import torch
import torch.nn as nn
from sentence_transformers import SentenceTransformer
from sklearn.metrics import mean_squared_error, r2_score
from scipy.stats import pearsonr, spearmanr
from datasets import load_dataset
import joblib
import pandas as pd

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"✅ Device : {DEVICE}")

DRIVE_ROOT = "/content/drive/MyDrive/thesis_v2"
MODEL_DIR  = f"{DRIVE_ROOT}/models"
RESULT_DIR = f"{DRIVE_ROOT}/results"
CACHE_DIR  = f"{DRIVE_ROOT}/cache"
EMB_DIR    = f"{DRIVE_ROOT}/embeddings_eval"
os.makedirs(EMB_DIR, exist_ok=True)

def save_pkl(obj, path):
    with open(path, "wb") as f: pickle.dump(obj, f)
def load_pkl(path):
    with open(path, "rb") as f: return pickle.load(f)
def log(msg): print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

# ── Install pykan ──
os.system("rm -rf pykan && git clone https://github.com/KindXiaoming/pykan.git")
sys.path.insert(0, '/content/pykan')
from kan import KAN

# ── TinyKAN architecture ──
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

# ── Load TinyKAN ──
tinykan = TinyKANDistilled(128, 2).to(DEVICE)
tinykan.load_state_dict(torch.load(
    f"{MODEL_DIR}/tinykan_distilled.pth",
    map_location=DEVICE, weights_only=False))
tinykan.eval()
log("TinyKAN chargé ✅")

# ── Load PCA ──
pca = joblib.load(f"{MODEL_DIR}/pca.pkl")
log(f"PCA chargé ✅ (attend {pca.n_features_in_} features)")

# ── Encoder paths ──
ENCODER_PATHS = {
    "MiniLM":  "sentence-transformers/all-MiniLM-L6-v2",
    "MPNet":   "sentence-transformers/all-mpnet-base-v2",
    "RoBERTa": "sentence-transformers/stsb-roberta-base",
}

def encode_for_tinykan(s1, s2, cache_name):
    """Encode sentence pairs using the same pipeline as training."""
    cache_file = f"{EMB_DIR}/{cache_name}.pkl"
    if os.path.exists(cache_file):
        log(f"  Cache {cache_name} ✅")
        return load_pkl(cache_file)

    raw_feats = []
    for name, path in ENCODER_PATHS.items():
        log(f"    Encodage {name}...")
        enc = SentenceTransformer(path, device=DEVICE)
        e1  = enc.encode(s1, batch_size=128, convert_to_numpy=True,
                         show_progress_bar=False)
        e2  = enc.encode(s2, batch_size=128, convert_to_numpy=True,
                         show_progress_bar=False)
        e1  = e1 / np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), 1e-8)
        e2  = e2 / np.maximum(np.linalg.norm(e2, axis=1, keepdims=True), 1e-8)
        raw_feats.append(np.concatenate([e1, e2], axis=1).astype(np.float32))
        del enc; torch.cuda.empty_cache()

    feat = np.concatenate(raw_feats, axis=1)
    X    = pca.transform(feat).astype(np.float32)
    save_pkl(X, cache_file)
    log(f"  {cache_name}: {X.shape} ✅")
    return X

def eval_tinykan(X, y_true, dataset_name):
    """Evaluate TinyKAN on given features and labels."""
    tinykan.eval()
    with torch.no_grad():
        preds = torch.sigmoid(
            tinykan(torch.tensor(X).float().to(DEVICE))
        ).cpu().numpy().reshape(-1)
    pr, _ = pearsonr(y_true, preds)
    sp, _ = spearmanr(y_true, preds)
    r2    = r2_score(y_true, preds)
    mse   = mean_squared_error(y_true, preds)

    # Bootstrap 95% CI
    n = len(y_true)
    bp = []
    np.random.seed(42)
    for _ in range(1000):
        idx = np.random.randint(0, n, n)
        r, _ = pearsonr(y_true[idx], preds[idx])
        bp.append(r)
    ci_low  = np.percentile(bp, 2.5)
    ci_high = np.percentile(bp, 97.5)

    log(f"  {dataset_name}: Pearson={pr:.4f} [{ci_low:.4f},{ci_high:.4f}] | "
        f"Spearman={sp:.4f} | R²={r2:.4f}")
    return {
        "Dataset":      dataset_name,
        "Pearson":      round(pr, 4),
        "CI_low":       round(ci_low, 4),
        "CI_high":      round(ci_high, 4),
        "Spearman":     round(sp, 4),
        "R2":           round(r2, 4),
        "MSE":          round(mse, 6),
        "n_pairs":      len(y_true),
    }

# ============================================================
# ÉTAPE 1 — Charger les datasets STS12-STS17
# ============================================================
log("="*60)
log("CHARGEMENT DES DATASETS STS12-STS17")
log("="*60)

results = []

# STS-Benchmark (référence)
stsb = load_dataset("sentence-transformers/stsb")
fdata = load_pkl(f"{DRIVE_ROOT}/features.pkl")
X_te_orig = fdata["X_te"]
y_te      = fdata["y_te"].reshape(-1)
results.append({
    "Dataset":  "STS-Benchmark",
    "Pearson":  None, "CI_low": None, "CI_high": None,
    "Spearman": None, "R2": None, "MSE": None,
    "n_pairs":  len(y_te)
})
r = eval_tinykan(X_te_orig, y_te, "STS-Benchmark")
results[-1].update(r)

# ── STS 2012 ──
try:
    log("\nChargement STS-2012...")
    sts12 = load_dataset("mteb/sts12-sts", split="test")
    s1 = [r["sentence1"] for r in sts12]
    s2 = [r["sentence2"] for r in sts12]
    y  = np.array([r["score"]/5.0 for r in sts12], dtype=np.float32)
    X  = encode_for_tinykan(s1, s2, "sts12")
    results.append(eval_tinykan(X, y, "STS-2012"))
except Exception as e:
    log(f"  STS-2012 non disponible: {e}")

# ── STS 2013 ──
try:
    log("\nChargement STS-2013...")
    sts13 = load_dataset("mteb/sts13-sts", split="test")
    s1 = [r["sentence1"] for r in sts13]
    s2 = [r["sentence2"] for r in sts13]
    y  = np.array([r["score"]/5.0 for r in sts13], dtype=np.float32)
    X  = encode_for_tinykan(s1, s2, "sts13")
    results.append(eval_tinykan(X, y, "STS-2013"))
except Exception as e:
    log(f"  STS-2013 non disponible: {e}")

# ── STS 2014 ──
try:
    log("\nChargement STS-2014...")
    sts14 = load_dataset("mteb/sts14-sts", split="test")
    s1 = [r["sentence1"] for r in sts14]
    s2 = [r["sentence2"] for r in sts14]
    y  = np.array([r["score"]/5.0 for r in sts14], dtype=np.float32)
    X  = encode_for_tinykan(s1, s2, "sts14")
    results.append(eval_tinykan(X, y, "STS-2014"))
except Exception as e:
    log(f"  STS-2014 non disponible: {e}")

# ── STS 2015 ──
try:
    log("\nChargement STS-2015...")
    sts15 = load_dataset("mteb/sts15-sts", split="test")
    s1 = [r["sentence1"] for r in sts15]
    s2 = [r["sentence2"] for r in sts15]
    y  = np.array([r["score"]/5.0 for r in sts15], dtype=np.float32)
    X  = encode_for_tinykan(s1, s2, "sts15")
    results.append(eval_tinykan(X, y, "STS-2015"))
except Exception as e:
    log(f"  STS-2015 non disponible: {e}")

# ── STS 2016 ──
try:
    log("\nChargement STS-2016...")
    sts16 = load_dataset("mteb/sts16-sts", split="test")
    s1 = [r["sentence1"] for r in sts16]
    s2 = [r["sentence2"] for r in sts16]
    y  = np.array([r["score"]/5.0 for r in sts16], dtype=np.float32)
    X  = encode_for_tinykan(s1, s2, "sts16")
    results.append(eval_tinykan(X, y, "STS-2016"))
except Exception as e:
    log(f"  STS-2016 non disponible: {e}")

# ── STS 2017 ──
try:
    log("\nChargement STS-2017...")
    sts17 = load_dataset("mteb/sts17-crosslingual-sts", "en-en", split="test")
    s1 = [r["sentence1"] for r in sts17]
    s2 = [r["sentence2"] for r in sts17]
    y  = np.array([r["score"]/5.0 for r in sts17], dtype=np.float32)
    X  = encode_for_tinykan(s1, s2, "sts17")
    results.append(eval_tinykan(X, y, "STS-2017 (en-en)"))
except Exception as e:
    log(f"  STS-2017 non disponible: {e}")

# ── SICK-R ──
try:
    log("\nChargement SICK-R...")
    for src, s1k, s2k, sk, norm in [
        ("mteb/sickr-sts", "sentence1","sentence2","score", False),
        ("yangwang825/sick","sentence_A","sentence_B","relatedness_score", True),
    ]:
        try:
            sick = load_dataset(src, split="test")
            s1 = [r[s1k] for r in sick]
            s2 = [r[s2k] for r in sick]
            y  = np.array([
                (float(r[sk])-1)/4 if norm else float(r[sk])
                for r in sick], dtype=np.float32)
            if len(np.unique(y)) > 10:
                X  = encode_for_tinykan(s1, s2, "sickr")
                results.append(eval_tinykan(X, y, "SICK-R"))
                break
        except:
            continue
except Exception as e:
    log(f"  SICK-R non disponible: {e}")

# ============================================================
# RÉSULTATS FINAUX
# ============================================================
log("="*60)
log("RÉSULTATS FINAUX — TinyKAN-Distilled sur STS12-STS17")
log("="*60)

df = pd.DataFrame(results)
df.to_csv(f"{RESULT_DIR}/sts_tasks_evaluation.csv", index=False)

print("\n" + "="*70)
print(df[["Dataset","Pearson","CI_low","CI_high","Spearman","R2","n_pairs"]].to_string(index=False))
print("="*70)
log(f"\n✅ Sauvegardé : {RESULT_DIR}/sts_tasks_evaluation.csv")
log("Copiez ces résultats dans le Tableau de l'article (Section 4.4)")

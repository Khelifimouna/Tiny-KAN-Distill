# ============================================================
# config.py — All hyperparameters and paths for Tiny-KAN-Distill
# ============================================================

import os
import torch
import numpy as np
import random

# ── Reproducibility ──────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# ── Device ───────────────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ── Paths ─────────────────────────────────────────────────────
ROOT_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(ROOT_DIR, "data")
EMB_DIR    = os.path.join(ROOT_DIR, "embeddings_cache")
MODEL_DIR  = os.path.join(ROOT_DIR, "saved_models")
RESULT_DIR = os.path.join(ROOT_DIR, "results")

for d in [DATA_DIR, EMB_DIR, MODEL_DIR, RESULT_DIR]:
    os.makedirs(d, exist_ok=True)

# ── Teacher encoders ──────────────────────────────────────────
ENCODER_PATHS = {
    "MiniLM":  "sentence-transformers/all-MiniLM-L6-v2",
    "MPNet":   "sentence-transformers/all-mpnet-base-v2",
    "RoBERTa": "sentence-transformers/stsb-roberta-base",
}

ENCODER_PARAMS = {
    "MiniLM":  22_000_000,
    "MPNet":  110_000_000,
    "RoBERTa":125_000_000,
}

# ── Feature extraction ────────────────────────────────────────
PCA_DIM         = 128        # PCA output dimensions
BATCH_ENCODE    = 128        # Encoding batch size

# ── MLP Teacher architecture ──────────────────────────────────
MLP_HIDDEN      = [256, 128, 64]
MLP_DROPOUT     = 0.3
MLP_LR          = 1e-3
MLP_WEIGHT_DECAY= 1e-4
MLP_EPOCHS      = 40
MLP_PATIENCE    = 10
MLP_BATCH       = 256

# ── TinyKAN architecture ──────────────────────────────────────
KAN_WIDTH       = [128, 16, 8, 1]  # [input→hidden1→hidden2→output]
KAN_GRID        = 2                 # B-spline grid size
KAN_ORDER       = 3                 # Spline order (cubic)

# ── Distillation ──────────────────────────────────────────────
DISTIL_ALPHA    = 0.7    # Weight: 0.7 * KD_loss + 0.3 * supervised_loss
DISTIL_TEMP     = 3.0    # Temperature for soft labels
DISTIL_LR       = 1e-3
DISTIL_WD       = 1e-4
DISTIL_EPOCHS   = 30
DISTIL_PATIENCE = 6
DISTIL_BATCH    = 64

# ── Hard negative mining ──────────────────────────────────────
HN_RATIO        = 0.20   # 20% hard negatives per batch
HN_RANGE        = (0.35, 0.65)  # Intermediate similarity range
HN_OVERSAMPLE   = 1.5    # Oversample factor for intermediate pairs

# ── Cross-validation ──────────────────────────────────────────
K_FOLDS         = 5
CV_EPOCHS       = 30
CV_PATIENCE     = 6

# ── Evaluation ────────────────────────────────────────────────
N_BOOTSTRAP     = 1000   # Bootstrap samples for confidence intervals
BOOTSTRAP_CI    = 0.95   # 95% confidence interval
MULTI_SEEDS     = [42, 123, 456]  # Seeds for multi-seed evaluation

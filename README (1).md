# Tiny-KAN-Distill

**Ensemble Knowledge Distillation into Spline-Based Kolmogorov–Arnold Networks for Efficient Semantic Textual Similarity**

*Mouna Khlifi, Samar Bouazizi, Hela Ltifi*  
*Research Groups in Intelligent Machines Lab, University of Kairouan, Tunisia*

---

## Overview

Tiny-KAN-Distill is the first framework to use a Kolmogorov–Arnold Network (KAN) as the student in knowledge distillation for Semantic Textual Similarity (STS). A heterogeneous ensemble of three Sentence-BERT teachers provides soft labels via inverse-variance weighting. The student — a 32,080-parameter hybrid KAN with linear bypass and gating — achieves Pearson r = 0.8707 on STS-Benchmark.

## Repository Structure

```
├── README.md
├── requirements.txt
├── config.py                  # All hyperparameters and paths
├── data/
│   └── load_data.py           # STS-Benchmark loading
├── embeddings/
│   └── encode.py              # Teacher embedding extraction + PCA
├── models/
│   ├── tinykan.py             # TinyKAN-Distilled architecture
│   └── mlp_teacher.py         # MLP teacher architecture
├── training/
│   ├── train_teachers.py      # Train MLP teachers
│   ├── distill.py             # Distillation pipeline
│   └── hard_negatives.py      # Hard negative mining
├── evaluation/
│   ├── evaluate.py            # Main evaluation script
│   ├── cross_validation.py    # 5-fold CV
│   └── confidence_intervals.py # Bootstrap CI
└── notebooks/
    └── Tiny_KAN_Distill.ipynb # Full Colab notebook
```

## Requirements

```bash
pip install -r requirements.txt
```

## Quick Start

```python
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run full pipeline
python training/train_teachers.py
python training/distill.py
python evaluation/evaluate.py
```

## Reproducibility

All random seeds are fixed at **seed=42** throughout.

| Component | Seed |
|---|---|
| NumPy | `np.random.seed(42)` |
| PyTorch | `torch.manual_seed(42)` |
| PCA | `PCA(random_state=42)` |
| KFold | `KFold(shuffle=True, random_state=42)` |

## Key Hyperparameters

| Hyperparameter | Value |
|---|---|
| KAN architecture | [128→16→8→1] |
| KAN grid size (G) | 2 |
| Spline order (k) | 3 (cubic) |
| Distillation weight (α) | 0.7 |
| Temperature (T) | 3.0 |
| Learning rate | 1×10⁻³ (Adam) |
| Batch size | 64 |
| Max epochs | 30 |
| Early stopping patience | 6 |
| Hard negative ratio | 20% |
| PCA dimensions | 128 |

## Teacher Models

| Teacher | HuggingFace ID | Parameters | Embedding dim |
|---|---|---|---|
| MiniLM | `sentence-transformers/all-MiniLM-L6-v2` | 22M | 384 |
| MPNet | `sentence-transformers/all-mpnet-base-v2` | 110M | 768 |
| RoBERTa-STS | `sentence-transformers/stsb-roberta-base` | 125M | 768 |

## Results on STS-Benchmark

| Model | Pearson | Spearman | R² | Params |
|---|---|---|---|---|
| TinyKAN-No-Distillation | 0.8649 | 0.8528 | 0.7470 | 32,080 |
| **TinyKAN-Distilled** | **0.8707** | **0.8601** | **0.7557** | **32,080** |
| BGE-small-en-v1.5 | 0.8761 | 0.8716 | — | 33M |
| E5-small-v2 | 0.8677 | 0.8674 | — | 33M |
| MLP-Teacher-MiniLM | 0.8904 | 0.8881 | 0.7786 | 75,266 |
| MLP-Combined-Ensemble | 0.9146 | 0.9180 | 0.8363 | 75,266 |
| SimCSE-RoBERTa (sup.) | 0.8680 | — | — | 125M |

## Important Note on Efficiency

The 32,080-parameter count refers to the **regression head only**. The full pipeline requires three Sentence-BERT encoders (~257M parameters) for feature extraction. When embeddings are precomputed and cached, only the 32k-parameter head runs at inference time (<1 ms latency).

## Demo

The model is deployed on HuggingFace Spaces:  
🔗 https://huggingface.co/spaces/mounam/english-learning-tinykan

## Citation

```bibtex
@article{khlifi2026tinykan,
  title={Tiny-KAN-Distill: Ensemble Knowledge Distillation into Spline-Based 
         Kolmogorov–Arnold Networks for Efficient Semantic Textual Similarity},
  author={Khlifi, Mouna and Bouazizi, Samar and Ltifi, Hela},
  journal={International Journal of Intelligent Engineering and Systems},
  year={2026}
}
```

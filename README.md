# MoA Drug Prediction — Deep Learning System

**IILM University, Greater Noida | BTP2CSE280 | Session 2025-26**
**Guide:** Dr. Jaswinder Singh
**Team:** Sneha Singh, Nainika, Vishal Mansuriya, Simarpreet Kaur, Rudranill Chaterjee

> **Status: ALL 5 MODELS TRAINED. Dashboard live at `http://localhost:8050` with full model selector + SHAP + EDA gallery.**

---

## What it does (in one line)
Predicts the **Mechanism of Action (MoA)** of any drug from its biological feature vector — 879 numbers in, 206 MoA probabilities out — across 5 different deep-learning architectures.

---

## Quick start (the only commands you really need)

```bash
# 1. install dependencies
pip install -r requirements.txt

# 2. start the dashboard
python app/dashboard.py

# 3. open in your browser
http://localhost:8050
```

That's it. All 5 trained checkpoints auto-load; pick any model from the dropdown and click **"Run Sample Prediction"**.

---

## The 5 models

| # | Model | What it adds | AUROC |
|---|-------|-------------|-------|
| 1 | MLP Baseline | A plain 6-layer neural network | **0.7525** |
| 2 | Multi-modal MLP | Splits genes / cells / metadata into 3 separate encoders | **0.7779** |
| 3 | GAT (Graph Attention) | Learns from a drug→MoA graph using attention | encoder, used in Fused |
| 4 | RotatE | Embeds the same graph in math space with rotation relations | encoder, used in Fused |
| 5 | **Fused (MLP + GAT + RotatE)** | Combines all three signal sources | live in dashboard |

---

## Dataset (verified)
| Item | Value |
|------|-------|
| Source | Kaggle "MoA Prediction" competition (lish-moa) |
| Training compounds | 23,814 |
| Test compounds | 3,982 |
| Input features | **879** = 772 gene-expression + 100 cell-viability + 7 one-hot metadata |
| MoA classes | **206** (binary multi-label) |
| Knowledge-graph nodes / edges | 24,020 / 33,688 |

---

## Project structure
```
DEEP-LEARNING-APPROACH-TO-PREDICT-MOA-OF-DRUGS/
├── app/
│   └── dashboard.py            <- Dash dashboard (run this)
├── data/
│   ├── raw/                    <- Original Kaggle CSVs
│   ├── processed/              <- Preprocessed .npy arrays
│   ├── preprocess.py           <- Preprocessing pipeline (z-score, one-hot, kNN impute)
│   ├── build_kg.py             <- Bipartite compound-MoA graph builder (Phase 3)
│   ├── dataset.py              <- PyTorch Dataset wrapper
│   └── download_data.py        <- Kaggle API downloader
├── models/
│   ├── mlp_baseline.py         <- Model 1: 6-layer MLP + Focal Loss
│   ├── multimodal_mlp.py       <- Models 2 (MultiModalMLP) + 5 (FusedModel)
│   ├── gat_model.py            <- Model 3: 2-layer GAT (custom, no torch_geometric)
│   └── rotate.py               <- Model 4: RotatE KG embeddings
├── train/
│   ├── train_mlp.py
│   ├── train_multimodal.py
│   ├── train_gat.py
│   ├── train_rotate.py
│   ├── train_fused.py
│   └── evaluate.py             <- AUROC / AUPRC / F1
├── checkpoints/
│   ├── mlp_baseline_best.pth
│   ├── multimodal_mlp_best.pth
│   ├── gat_best.pth
│   ├── rotate_best.pth
│   └── fused_best.pth
├── outputs/
│   ├── figures/                <- 6 EDA PNGs (auto-generated)
│   ├── shap_multimodal_*.npy   <- Cached SHAP explanations
│   ├── gat_compound_embeddings.npy
│   └── rotate_embeddings.npy
├── utils/
│   ├── config.py               <- ALL hyperparameters live here
│   ├── seed.py                 <- Reproducibility helper (seed=42)
│   └── shap_explain.py         <- SHAP utility
├── notebooks/
│   └── eda.py                  <- Regenerates the EDA figures
├── docs/
│   ├── PROJECT_PRESENTATION.md <- Plain-English viva prep guide (read this for the demo)
│   ├── HANDOVER.md             <- Onboarding for the next developer
│   ├── project_context.md      <- Static scope document
│   └── project_logs.md         <- Session-by-session history
├── requirements.txt
└── README.md
```

---

## Dashboard panels
1. **Drug Input** — pick a model and either upload a CSV or click the button.
2. **Top Predicted MoAs** — bar chart of the top 10 with confidence colours.
3. **Model Performance Comparison** — AUROC / AUPRC / F1 across all 5 models.
4. **Explainability (SHAP)** — which features pushed the top prediction up or down.
5. **Stat cards** — headline numbers.
6. **EDA Gallery** — the 6 pre-generated figures from `notebooks/eda.py`.

---

## All run commands (in case you need to retrain or rebuild)

### Re-train any model
```bash
python train/train_mlp.py --dry-run         # 1-epoch sanity check
python train/train_mlp.py                   # full training (early stops ~ epoch 37)
python train/train_multimodal.py            # Phase 2
python data/build_kg.py                     # build the KG (Phase 3)
python train/train_gat.py                   # ~100 epochs
python train/train_rotate.py                # ~50 epochs
python train/train_fused.py                 # combines MultiModal + GAT + RotatE
```

### Re-run preprocessing
```bash
python data/preprocess.py
# Reads data/raw/*.csv -> writes data/processed/*.npy
```

### Recompute SHAP (a few minutes on CPU)
```bash
python utils/shap_explain.py --n_samples 50
```

### Regenerate EDA figures
```bash
python notebooks/eda.py
# Saves to outputs/figures/
```

---

## Key configuration (everything is in `utils/config.py`)
- `N_TOTAL_FEATURES = 879` (verified from the real data)
- `N_MOA_CLASSES = 206`
- `MLP_HIDDEN_DIMS = [4096, 2048, 1024, 512, 256]`
- `BATCH_SIZE = 256` | `MAX_EPOCHS = 200` | `EARLY_STOP_PATIENCE = 15`
- `FOCAL_GAMMA = 2.0` | `LEARNING_RATE = 1e-3` | `RANDOM_SEED = 42`
- `DASH_PORT = 8050` | `DASH_DEBUG = False` (must stay False — Dash 4's autoreload breaks JS chunks)

---

## For the viva
**Read `docs/PROJECT_PRESENTATION.md`** — plain-English explanation of every component plus a Q&A bank for examiner questions.

---

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| Browser shows "Loading chunk failed" or "server did not respond" | Make sure `DASH_DEBUG = False` in `utils/config.py`, restart the dashboard, and hard-refresh the browser (Ctrl+Shift+R) |
| `ModuleNotFoundError: dash` | `pip install -r requirements.txt` |
| `FileNotFoundError: data/processed/X_train.npy` | Run `python data/preprocess.py` (raw CSVs in `data/raw/` must exist first) |
| Port 8050 busy | Kill the previous Python process or change `DASH_PORT` in `utils/config.py` |

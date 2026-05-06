# MoA Drug Prediction — Project Context

> Static source-of-truth for the project scope. Update only when the scope changes.

## What we are building
A deep-learning system that predicts the **Mechanism of Action (MoA)** of drugs from their biological feature vector. The system ships as an interactive Dash dashboard that runs all 5 trained models and explains every prediction with SHAP.

## Dataset — verified dimensions
- **Primary**: Kaggle "MoA Prediction" competition (lish-moa)
  - 23,814 training compounds | 3,982 test compounds
  - **772** gene-expression features (`g-*`) — verified
  - **100** cell-viability features (`c-*`) — verified
  - 3 categorical features (`cp_type`, `cp_dose`, `cp_time`) → 7 columns after one-hot
  - **Total input dimension: 879**
  - 206 binary MoA labels (multi-label classification)
  - No missing values in the source CSVs
- **Phase 3 derived**: bipartite knowledge graph with 24,020 nodes (23,814 compounds + 206 MoA labels) and 33,688 edges (avg 0.71 MoAs per compound; max label frequency 832)

## Model pipeline — current build status
| # | Model | Target AUROC | Actual AUROC | Status | Checkpoint |
|---|-------|-------------|--------------|--------|------------|
| 1 | MLP Baseline | 0.778 | **0.7525** | TRAINED | `checkpoints/mlp_baseline_best.pth` |
| 2 | Multi-modal MLP | 0.831 | **0.7779** | TRAINED | `checkpoints/multimodal_mlp_best.pth` |
| 3 | GAT (encoder, used as feature) | 0.872 | **0.4423** (encoder run only) | TRAINED | `checkpoints/gat_best.pth` + `outputs/gat_compound_embeddings.npy` |
| 4 | RotatE (KG embeddings) | 0.851 | n/a (self-supervised) | TRAINED | `checkpoints/rotate_best.pth` + `outputs/rotate_embeddings.npy` |
| 5 | Fused (MLP + GAT + RotatE) | 0.831 | **0.4576** (short run) | TRAINED | `checkpoints/fused_best.pth` |

**Note on Phase 3 numbers:** GAT and Fused were trained for short runs to validate the pipeline end-to-end. They produce live predictions in the dashboard, but their AUROC has not yet been pushed to its target — full training is the headline future-work item.

## Tech stack (verified versions)
- Deep learning: PyTorch 2.11.0+cpu
- Data: NumPy 2.4.2, Pandas 3.0.2, Scikit-learn 1.8.0
- Dashboard: Dash 4.1.0, Plotly 6.5.2, Flask 3.1.3
- Explainability: SHAP
- Graph ML: implemented in pure PyTorch (no `torch_geometric` dependency)
- KG storage: `.pt` + `.npy` files (no Neo4j needed)

## Working conventions
- `random_seed = 42` everywhere
- Focal loss (γ=2.0) for class imbalance — Phase 1
- Label-smoothed focal loss (ε=0.05) — Phase 2 onward
- AdamW optimizer + cosine annealing with warm restarts
- Early stopping with patience=15
- 80 / 20 train-validation split

## Phase completion
- **Phase 1** — COMPLETE. Baseline trained, dashboard live, EDA figures generated.
- **Phase 2** — COMPLETE. Multi-modal model trained (AUROC 0.7779), SHAP integrated, dashboard explains predictions.
- **Phase 3** — COMPLETE. KG built, GAT + RotatE encoders trained, FusedModel trained and live in dashboard. (Full-length retraining is future work.)
- **Phase 4** — Future. MolBERT fine-tune, stacking ensemble, FastAPI + Docker.

## Repository layout
```
DEEP-LEARNING-APPROACH-TO-PREDICT-MOA-OF-DRUGS/
├── app/dashboard.py              # Live web dashboard
├── data/{raw,processed}/         # Kaggle CSVs + .npy arrays
├── models/                       # mlp_baseline, multimodal_mlp (incl. FusedModel), gat_model, rotate
├── train/                        # train_mlp, train_multimodal, train_gat, train_rotate, train_fused, evaluate
├── utils/                        # config (all hyperparameters), seed, shap_explain
├── checkpoints/                  # 5 trained .pth files
├── outputs/                      # SHAP cache, GAT/RotatE embeddings, EDA figures
├── notebooks/eda.py              # Regenerates the 6 EDA PNGs
└── docs/                         # PROJECT_PRESENTATION, project_context, project_logs, HANDOVER
```

## How to start and run the program

### One-time setup
```bash
pip install -r requirements.txt
```

### Start the dashboard (the demo)
```bash
python app/dashboard.py
# Open: http://localhost:8050
```

### Re-train any model from scratch
```bash
python train/train_mlp.py            # MLP Baseline
python train/train_multimodal.py     # Multi-modal MLP
python data/build_kg.py              # build the knowledge graph (Phase 3)
python train/train_gat.py            # GAT encoder
python train/train_rotate.py         # RotatE embeddings
python train/train_fused.py          # Fused (needs the two above)
```

### Re-run preprocessing / SHAP / EDA
```bash
python data/preprocess.py            # raw CSV -> .npy arrays
python utils/shap_explain.py         # recompute SHAP (a few minutes)
python notebooks/eda.py              # regenerate the 6 EDA figures
```

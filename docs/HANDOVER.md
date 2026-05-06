# Project Handover Guide — MoA Drug Prediction

> Read this first if you're picking up the project. It covers what's done, where things live, and how to run everything.

---

## 1. Project overview
This system predicts the **Mechanism of Action (MoA)** of drugs using deep learning. The pipeline takes a 879-dimensional biological feature vector and outputs probabilities for **206 MoA classes** simultaneously. All five models are trained, the dashboard is live, and SHAP explanations are cached and ready.

**Current state — everything that needs to run for a demo is in place:**
- 5 trained checkpoints in `checkpoints/`
- 4 SHAP arrays in `outputs/`
- GAT + RotatE compound embeddings in `outputs/`
- 6 EDA PNGs in `outputs/figures/`
- Raw Kaggle CSVs in `data/raw/` and processed `.npy` arrays in `data/processed/`

**Performance summary:**
| Model | AUROC | Notes |
|-------|-------|-------|
| MLP Baseline | **0.7525** | Phase 1 |
| Multi-modal MLP | **0.7779** | Phase 2 — best single model on this dataset shape |
| GAT (encoder) | 0.4423 | Phase 3 — short training; embeddings used by Fused |
| RotatE (encoder) | self-supervised | Phase 3 — embeddings used by Fused |
| Fused (MLP + GAT + RotatE) | 0.4576 | Phase 3 — needs full-length retraining |

---

## 2. Environment & setup
- **OS**: Developed on Windows 11
- **Python**: 3.10+
- **Core libraries**: PyTorch 2.11, Dash 4.1, Plotly 6.5, Scikit-learn 1.8, Pandas 3.0, SHAP

```bash
pip install -r requirements.txt
```

---

## 3. How to start the program (the 30-second version)

```bash
# 1. install dependencies (one-time)
pip install -r requirements.txt

# 2. start the dashboard
python app/dashboard.py

# 3. open in browser
http://localhost:8050
```

That's it. All models load on startup; pick one from the dropdown and click **"Run Sample Prediction."**

---

## 4. All other run commands

### A. Dashboard (the main interface)
```bash
python app/dashboard.py
# Opens on: http://localhost:8050
```
- The dashboard auto-loads every checkpoint it finds in `checkpoints/`.
- Use the dropdown to switch between Baseline, Multi-modal, GAT, RotatE, and Fused.
- Click **"Run Sample Prediction"** to cycle through built-in compounds.
- Drag a CSV into the upload box to predict on a custom compound (Baseline / Multi-modal only — Phase 3 models need cached graph embeddings).

### B. Re-train models from scratch
```bash
# Phase 1 — Baseline (~10 min CPU)
python train/train_mlp.py --dry-run        # 1-epoch sanity check
python train/train_mlp.py                  # full training (early stops ~ epoch 37)

# Phase 2 — Multi-modal MLP
python train/train_multimodal.py --dry-run
python train/train_multimodal.py

# Phase 3 — Knowledge graph + GAT + RotatE + Fused
python data/build_kg.py                    # build the bipartite KG
python train/train_gat.py --dry-run
python train/train_gat.py                  # ~100 epochs
python train/train_rotate.py               # ~50 epochs
python train/train_fused.py --dry-run
python train/train_fused.py                # needs the two above to finish
```

### C. Re-run preprocessing
```bash
python data/preprocess.py
# Reads data/raw/*.csv -> writes data/processed/*.npy
```

### D. Recompute SHAP values (a few minutes on CPU)
```bash
python utils/shap_explain.py --n_samples 50
```

### E. Regenerate EDA figures
```bash
python notebooks/eda.py
# Saves to outputs/figures/
```

---

## 5. Key file map
| File | Purpose |
|------|---------|
| `utils/config.py` | All hyperparameters and paths — change here, see effect everywhere |
| `app/dashboard.py` | Dash frontend + callbacks |
| `models/mlp_baseline.py` | Model 1 |
| `models/multimodal_mlp.py` | Models 2 (`MultiModalMLP`) and 5 (`FusedModel`) |
| `models/gat_model.py` | Model 3 (custom GAT, no `torch_geometric` dependency) |
| `models/rotate.py` | Model 4 (RotatE KG embeddings) |
| `train/train_*.py` | Training scripts, one per model |
| `train/evaluate.py` | AUROC / AUPRC / F1 metric functions |
| `data/preprocess.py` | Pipeline: z-score + one-hot + kNN impute |
| `data/build_kg.py` | Bipartite compound → MoA graph builder |
| `utils/shap_explain.py` | SHAP KernelExplainer + cache writer |
| `docs/PROJECT_PRESENTATION.md` | The viva prep doc — read this for explanations |
| `docs/project_logs.md` | Session-by-session history |

---

## 6. Future work (Phase 4 ideas)
1. **Full-length retraining of Phase 3 models** — Fused/GAT were trained for short runs; longer training should push their AUROC closer to the targets.
2. **MolBERT** — fine-tune a chemistry transformer on SMILES strings (`models/molbert.py`).
3. **Stacking ensemble** — meta-learner that blends all 5 model outputs (`models/ensemble.py`).
4. **FastAPI + Docker deployment** — wrap the inference path in a REST API so other services can hit it.
5. **ECFP4 chemical fingerprints** — add 2,048-bit molecular fingerprints as another input modality.

---

## 7. Quick troubleshooting
| Symptom | Fix |
|---------|-----|
| "Loading chunk failed" or "server did not respond" in browser | Make sure `DASH_DEBUG = False` in `utils/config.py`. Restart the dashboard. |
| `ModuleNotFoundError: dash` | `pip install -r requirements.txt` |
| `FileNotFoundError: data/processed/X_train.npy` | Run `python data/preprocess.py` (raw CSVs in `data/raw/` must exist first) |
| Checkpoint missing | Either re-train the relevant model or copy from a teammate; the dashboard skips missing models cleanly |
| Port 8050 busy | Either kill the previous Python process, or change `DASH_PORT` in `utils/config.py` |

---
*Foundations are solid: 5 models trained, dashboard live, explanations cached, EDA generated.*

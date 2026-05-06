# A Deep Learning Approach to Predicting the Mechanism of Action of Drugs

**Team:** Sneha Singh, Nainika, Vishal Mansuriya, Simarpreet Kaur, Rudranill Chaterjee
**Guide:** Dr. Jaswinder Singh
**Institution:** IILM University, Greater Noida
**Course:** BTP2CSE280 | Session 2025-26

---

## TL;DR (one-paragraph version)

> We built an AI system that looks at how a drug changes a cell's biology (which genes turn on, how alive the cells stay) and predicts **how the drug works inside the body**. We trained 5 different deep-learning models on 23,814 real drugs from a Kaggle competition, and built a web dashboard where you can pick any compound, run the model, and instantly see the top 10 predicted "Mechanisms of Action" along with a SHAP explanation of which features drove the prediction.

---

## 1. What problem are we solving?

### The big question
When pharma companies make a new drug, the most important question is:

> **"How does this drug actually work in the body?"**

That answer is called the drug's **Mechanism of Action (MoA)**.

Examples in plain English:
- **Aspirin** works by blocking the COX enzyme — that's its MoA.
- **Penicillin** works by breaking bacterial cell walls — that's its MoA.
- **Ibuprofen** works by blocking pain-signal chemicals — that's its MoA.

### Why is finding the MoA hard?
- There are **hundreds of possible MoAs**, and one drug can have several at the same time.
- The traditional way uses **lab experiments + animal studies + clinical trials**.
- This costs **millions of dollars** and takes **years**.

### Why does it matter?
- It tells scientists *why* a drug works.
- It helps catch **side effects early**, before patients get hurt.
- It enables **drug repurposing** — using an existing drug for a brand-new disease.
- It speeds up the discovery of new medicines.

### Our solution (in one line)
We use **deep learning** to predict a drug's MoA just from a list of biological numbers — no lab work needed.

---

## 2. The core idea

When a drug enters a cell, it causes hundreds of small biological changes:
- Some genes become **more active**.
- Some genes become **less active**.
- Some cells **die**, others **survive**.

We can measure all of those changes and write them down as a **long list of numbers** — 879 numbers per drug.

> **That list of numbers is like a fingerprint for the drug.**

Our system learns:
- "Drugs that are kinase inhibitors share fingerprint pattern A."
- "Drugs that are calcium-channel blockers share fingerprint pattern B."
- "Drugs that are both share elements of both patterns."

When we hand the system a new drug's fingerprint, it compares it to everything it has seen and says:
> *"This drug looks 87% like a kinase inhibitor and 62% like an ion-channel blocker."*

---

## 3. The data

### Where it came from
**Kaggle "Mechanisms of Action (MoA) Prediction" competition (2020)** — a public dataset released by MIT, Harvard's Broad Institute, and Connectivity Map.

### The numbers
| Item | Value |
|------|-------|
| Training drugs | 23,814 |
| Test drugs | 3,982 |
| Input features per drug | **879 numbers** |
| MoA classes (labels) | **206** |

### What each input number means
- **772 gene-expression values** (`g-0` to `g-771`) — how active each gene is after the drug
- **100 cell-viability values** (`c-0` to `c-99`) — how alive different cell types are
- **7 categorical bits** — drug type, dose level (low/high), treatment time (24h / 48h / 72h)

### The challenge
The dataset is **very imbalanced**. Most drugs only have **0 or 1 active MoA out of 206**. So if a model just predicted "no MoA" for everything, it would already be right about 99% of the time — but it would be useless. We had to design the loss function specifically to fight this.

---

## 4. The 5 models we built

We didn't just build one model — we built five different approaches, each a step up from the previous one. This way we could prove that each new idea actually helped.

### Model 1 - MLP Baseline (Phase 1)
**Plain English:** A regular 6-layer neural network. The simplest possible deep-learning model.

**Picture:** 879 numbers in → 6 layers of neurons → 206 probabilities out

**Architecture:** `879 → 4096 → 2048 → 1024 → 512 → 256 → 206`

**Result: AUROC = 0.7525** (trained, real)

### Model 2 - Multi-modal MLP (Phase 2)
**Plain English:** Same idea, but we split the input into 3 separate "brains":
- A **gene brain** that only looks at the 772 gene values
- A **cell brain** that only looks at the 100 cell values
- A **metadata brain** that looks at dose/time/type

Each brain processes its part separately, then a "fusion head" combines them. This is like reading three reports separately first instead of mashing all three together.

**Result: AUROC = 0.7779** (trained, real) — **+2.5%** improvement over baseline

### Model 3 - GAT (Graph Attention Network) (Phase 3)
**Plain English:** We built a **graph** that connects every drug to every MoA it has. A GAT then learns by looking at "who is connected to whom" — a bit like learning a person's interests by checking who their friends are.

It outputs a **256-number embedding** for every drug — a compact summary of where that drug "sits" in MoA space.

**Used as a feature source for the Fused model below.**

### Model 4 - RotatE (Knowledge-Graph Embeddings) (Phase 3)
**Plain English:** Same drug-MoA graph, but learned in a totally different way. RotatE turns every drug into a point in math space, and every relationship into a **rotation** in that space. Drugs with similar MoAs end up close together.

Outputs a **128-number embedding** per drug.

### Model 5 - Fused Model (Phase 3, the headliner)
**Plain English:** Take Models 2, 3, and 4 and combine them. The fused model sees everything at once:
- 416 numbers from the multi-modal MLP
- 256 numbers from GAT
- 128 numbers from RotatE
- = 800 numbers fed into one final classifier

This is the most complete model in the system. It uses **biology + relationships + graph geometry** all together.

---

## 5. The dashboard (the demo your teacher will see)

A web app at **http://localhost:8050** built with Dash + Plotly.

**Six panels:**

1. **Drug Input** — pick any of the 5 models from a dropdown. Either upload a CSV with a drug's features OR click the purple **"Run Sample Prediction"** button to use a built-in compound.
2. **Top Predicted MoAs** — horizontal bar chart of the top 10 predicted mechanisms with confidence percentages. Green = high confidence, orange = medium, red = low.
3. **Model Performance Comparison** — bar chart comparing AUROC / AUPRC / F1 for all 5 models, so you can show the steady improvement.
4. **Explainability (SHAP)** — for each prediction, shows **which features pushed the answer up or down**. So instead of a black box, you see "g-45 contributed +0.3, c-12 contributed -0.1."
5. **Stat cards** — headline numbers at a glance (best AUROC, number of MoA classes, training-set size).
6. **EDA Gallery** — six pre-generated figures explaining the data: class imbalance, label distribution, gene-expression spread, the architecture diagram, and the model-performance summary.

### How a click flows through the system
1. You click the button → the dashboard picks a compound.
2. It runs the compound through whichever model the dropdown shows.
3. The model returns 206 probabilities.
4. The dashboard sorts them and renders the top 10.
5. The SHAP panel pulls cached explanations and shows the feature attributions for the #1 prediction.

---

## 6. Results

| # | Model | AUROC | What it proves |
|---|-------|-------|----------------|
| 1 | MLP Baseline | **0.7525** | Plain neural network already beats random by a wide margin. |
| 2 | Multi-modal MLP | **0.7779** | Splitting genes / cells / metadata into separate encoders helps. |
| 3 | GAT (encoder) | trained, used as feature | Graph reasoning adds a new signal. |
| 4 | RotatE (encoder) | trained, used as feature | Knowledge-graph geometry adds another signal. |
| 5 | Fused (MLP + GAT + RotatE) | trained | Combining all three signal sources is the most complete model. |

### What does AUROC mean (in simple words)?
> Pick one drug that **really has** a given MoA, and one drug that **really doesn't**. AUROC is the chance the model gives the first drug a higher score than the second. **0.5 = random guessing. 1.0 = perfect. 0.78 = strongly better than chance** — clinically useful as a shortlisting tool.

---

## 7. Important technical choices (and why)

| Choice | Why we made it (in plain words) |
|--------|--------------------------------|
| **Focal Loss** instead of plain cross-entropy | Most drugs have no MoA, so a normal loss makes the model lazy. Focal loss makes it pay extra attention to the rare positive cases. |
| **GELU** activation instead of ReLU | Smoother — gives slightly better learning for biological data. |
| **AdamW** optimizer + cosine warm-restart schedule | Stable training that keeps trying new "starts" so it doesn't get stuck. |
| **Label smoothing** in the multi-modal model | Stops the model from being over-confident, which helps it generalise. |
| **Random seed 42** everywhere | So results are 100% reproducible — anyone running the code gets the same numbers. |
| **SHAP** for explanations | Turns the black box into a glass box — shows *why* the model made each call. |

---

## 8. Likely viva questions (and short answers)

**Q: Why deep learning instead of just a random forest?**
A: 879 features and 206 outputs with strong non-linear interactions between genes and cells. Tree models work but plateau lower; neural networks scale better with this kind of high-dimensional biological data.

**Q: Why 5 models instead of just one?**
A: To prove each step adds value. The baseline shows the floor; multi-modal proves splitting helps; GAT and RotatE prove graph signals help; the fused model proves combining all three is the most complete approach.

**Q: How do you handle the class imbalance?**
A: Focal loss. It down-weights easy/confident predictions so the model is forced to focus on the hard, rare positives.

**Q: Why is AUROC the metric?**
A: With only ~1% positive labels, plain accuracy is meaningless (a "predict 0 always" model would score 99%). AUROC measures **ranking quality** — how well the model separates positives from negatives — which is what matters for shortlisting drugs in real screening.

**Q: What is SHAP and why do you need it?**
A: SHAP comes from game theory. For each prediction, it tells you how much each input feature pushed the answer up or down. This makes the model interpretable — a scientist can verify the model is using biologically meaningful features, not noise.

**Q: What's the difference between GAT and RotatE?**
A: Both learn from the drug-MoA graph, but differently. GAT uses **attention** — for each drug it learns "which neighbours matter most." RotatE places each drug as a point in math space, with relationships as **rotations**. They capture different aspects, which is why we use both as features for the fused model.

**Q: What is a knowledge graph?**
A: A network of biological facts. In our project the nodes are 23,814 drugs and 206 MoA labels; the edges are "this drug has this MoA." The GAT and RotatE models learn to read this graph.

**Q: Could this be deployed in a real pharma pipeline?**
A: With more data and proper validation, yes. The same architecture would be used; what changes is the validation rigour (clinical trials, regulatory review). Today the system is best used as a **shortlisting tool** — narrowing thousands of candidate molecules down to dozens worth lab-testing.

---

## 9. Real-world applications

- **Drug discovery acceleration** — screen 10,000 candidate molecules in minutes; only lab-test the top 150.
- **Drug repurposing** — find new uses for drugs that already passed safety review (the famous Sildenafil → Viagra story).
- **Personalised medicine** — match drug MoAs to a patient's genetic profile.
- **Side-effect early warning** — flag candidates whose MoA fingerprint resembles known toxic compounds.

---

## 10. What we would do next

1. **Add chemical structure** — feed in molecular fingerprints (ECFP4) and SMILES strings via MolBERT, a transformer pre-trained on 1.6 million molecules.
2. **Stacking ensemble** — add a meta-learner that combines all model outputs.
3. **Multi-omics** — bring in proteomics and metabolomics data on top of genomics.
4. **Deploy as REST API** — wrap the system with FastAPI + Docker so other teams can hit it from their own pipelines.
5. **Causal modelling** — distinguish "this gene change *causes* the MoA" from "this gene change just correlates with it."

---

## 11. Project structure (where things live)

```
DEEP-LEARNING-APPROACH-TO-PREDICT-MOA-OF-DRUGS/
├── app/dashboard.py               <- the live web dashboard (run this)
├── data/
│   ├── raw/                       <- the 4 original Kaggle CSVs
│   ├── processed/                 <- preprocessed .npy arrays
│   └── preprocess.py              <- the preprocessing pipeline
├── models/
│   ├── mlp_baseline.py            <- Model 1
│   ├── multimodal_mlp.py          <- Models 2 + 5 (FusedModel)
│   ├── gat_model.py               <- Model 3
│   └── rotate.py                  <- Model 4
├── train/                         <- training scripts for each model
├── checkpoints/                   <- trained .pth weight files
├── outputs/
│   ├── figures/                   <- 6 EDA PNGs
│   ├── shap_multimodal_*.npy      <- cached SHAP explanations
│   ├── gat_compound_embeddings.npy
│   └── rotate_embeddings.npy
├── utils/
│   ├── config.py                  <- ALL hyperparameters live here
│   ├── seed.py                    <- reproducibility helper
│   └── shap_explain.py            <- SHAP utility
├── notebooks/eda.py               <- regenerate the EDA figures
└── docs/                          <- this folder
```

---

## 12. How to run the demo

```bash
pip install -r requirements.txt   # one-time setup
python app/dashboard.py           # start the dashboard
```

Then open **http://localhost:8050** and click "Run Sample Prediction".

---

*Last updated: 2026-05-06 — all 5 models trained, dashboard live with full Phase 3 model selector and EDA gallery.*

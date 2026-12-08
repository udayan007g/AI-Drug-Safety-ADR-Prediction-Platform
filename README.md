# Explainable AI-Based Drug Safety & Adverse Drug Reaction (ADR) Prediction Platform

An end-to-end machine learning pipeline and FastAPI web application for predicting individual-drug and drug-combination adverse drug reactions (ADRs) from RDKit Morgan fingerprints, with TreeSHAP structural explanations and leakage-free evaluation.

> **Responsible-Use Notice:** Model outputs represent computational association scores learned from historical pharmacovigilance data (OFFSIDES / TWOSIDES) and molecular fingerprints. They are **not** clinical risk probabilities, medical diagnoses, or prescribing advice. SHAP values quantify model feature attribution over hashed 1,024-bit chemical substructures (subject to bit folding/collisions), not biological causality.

## Architecture

- **Molecular Validation & Featurization (`src/features.py`):**
  - RDKit SMILES parsing and canonicalization (`Chem.MolFromSmiles`).
  - 1,024-bit Morgan fingerprints (`radius=2`, `fpSize=1024`) for individual drugs.
  - Preserved-order 2,048-bit concatenated fingerprints $z = [x_A \parallel x_B]$ (`0–1023` = Drug A, `1024–2047` = Drug B) for drug combinations.
  - RDKit `AdditionalOutput` bit-environment and candidate substructure extraction with collision/folding notes.
- **Preprocessing (`src/preprocess.py`):**
  - OFFSIDES single-drug pathway (`offside.csv.gz`) and TWOSIDES drug-combination pathway (`twosides.csv.gz`).
  - Maps drug identifiers to RDKit-verified SMILES, deduplicates records, excludes missing/invalid SMILES, and builds `data/processed/drug_catalog.json`.
- **Modeling & Explainability (`src/train.py`, `src/explain.py`, `src/metrics.py`, `src/evaluate.py`):**
  - **Individual-Drug & Cold-Start Pathway:** `MultiOutputClassifier(LogisticRegression(C=0.1, solver="liblinear", class_weight="balanced"))` trained on 1,024-bit Morgan fingerprints (`80/20` drug-held-out split).
  - **Drug-Combination Pathway:** `MultiOutputClassifier(RandomForestClassifier(n_estimators=100, max_depth=16, min_samples_leaf=2, class_weight="balanced_subsample"))` trained on 2,048-bit pair fingerprints (`80/20` pair-disjoint split where `(A, B)` and `(B, A)` stay in the same fold, plus a `15%` drug-held-out cold-start benchmark).
  - **SHAP Explainability:** `shap.TreeExplainer` attributions split into Drug A (`0–1023`) and Drug B (`1024–2047`).
  - **Verified Evaluation Metrics:** Dynamically computed and saved to `results/evaluation_metrics.json`.
- **Backend & Frontend (`backend/main.py`, `frontend/`):**
  - FastAPI endpoints: `GET /api/drugs`, `POST /api/predict/single`, `POST /api/predict/combination`, `POST /api/predict/cold-start`, `POST /api/explain/combination`, `GET /api/metrics`.
  - 4-tab responsive dashboard (`frontend/index.html`, `styles.css`, `app.js`).

## Quickstart

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Place offside.csv.gz and twosides.csv.gz in data/raw/
python -m src.preprocess
python -m src.train
python -m src.evaluate

# Run automated tests
pytest tests -v

# Start the web application
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

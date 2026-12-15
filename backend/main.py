"""FastAPI application serving ADR predictions, TreeSHAP explanations, and verified metrics."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.explain import explain_combination_pair
from src.explain_gnn import explain_combination_gnn_pair
from src.features import (
    MORGAN_NBITS,
    PAIR_NBITS,
    canonicalize_smiles,
    pair_smiles_to_morgan_fp,
    render_molecule_svg,
    smiles_to_morgan_fp,
    validate_and_parse_smiles,
)
from src.gnn_model import CombinationGNN, IndividualGNN
from src.graph_features import smiles_to_graph
from src.multidrug import analyze_multidrug_regimen, load_clinical_knowledge
from src.train import extract_proba_matrix
from src.train_gnn import predict_combination_gnn_probs, predict_individual_gnn_probs

ROOT = Path(__file__).resolve().parents[1]
DATA_PROC = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
FRONTEND_DIR = ROOT / "frontend"

app = FastAPI(
    title="Explainable AI Drug Safety & ADR Prediction Platform",
    description=(
        "Research and decision-support platform for multi-label individual and drug-combination "
        "ADR association modelling with RDKit Morgan fingerprints and TreeSHAP explainability. "
        "Not for clinical diagnosis or prescribing."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

_SHAP_EXPLAINER_CACHE: dict[int, Any] = {}


@lru_cache(maxsize=1)
def _load_catalog() -> list[dict[str, Any]]:
    path = DATA_PROC / "drug_catalog.json"
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def _catalog_lookup() -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    by_id: dict[str, dict[str, Any]] = {}
    by_name: dict[str, dict[str, Any]] = {}
    for rec in _load_catalog():
        did = str(rec["drug_id"]).strip()
        dname = str(rec["drug_name"]).strip().lower()
        by_id[did] = rec
        by_name[dname] = rec
    return by_id, by_name


@lru_cache(maxsize=1)
def _load_individual_artifacts() -> tuple[Any, list[str]]:
    model_path = MODELS_DIR / "individual_logreg.joblib"
    meta_path = DATA_PROC / "individual_meta.json"
    if not model_path.exists() or not meta_path.exists():
        raise FileNotFoundError("Individual model artifacts not found. Run preprocessing and training first.")
    model = joblib.load(model_path)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return model, meta["labels"]


@lru_cache(maxsize=1)
def _load_combination_artifacts() -> tuple[Any, list[str]]:
    model_path = MODELS_DIR / "combination_rf.joblib"
    meta_path = DATA_PROC / "pair_meta.json"
    if not model_path.exists() or not meta_path.exists():
        raise FileNotFoundError("Combination model artifacts not found. Run preprocessing and training first.")
    model = joblib.load(model_path)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return model, meta["labels"]


@lru_cache(maxsize=1)
def _load_individual_gnn_artifacts() -> tuple[IndividualGNN, list[str]]:
    ckpt_path = MODELS_DIR / "individual_gnn.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError("Individual GNN checkpoint not found. Run `python -m src.train_gnn` first.")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    hp = ckpt["hyperparameters"]
    model = IndividualGNN(
        num_labels=len(ckpt["labels"]),
        node_dim=ckpt["node_dim"],
        edge_dim=ckpt["edge_dim"],
        hidden_dim=hp["hidden_dim"],
        num_layers=hp["num_layers"],
        dropout=hp["dropout"],
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt["labels"]


@lru_cache(maxsize=1)
def _load_combination_gnn_artifacts() -> tuple[CombinationGNN, list[str]]:
    ckpt_path = MODELS_DIR / "combination_gnn.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError("Combination GNN checkpoint not found. Run `python -m src.train_gnn` first.")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    hp = ckpt["hyperparameters"]
    model = CombinationGNN(
        num_labels=len(ckpt["labels"]),
        node_dim=ckpt["node_dim"],
        edge_dim=ckpt["edge_dim"],
        hidden_dim=hp["hidden_dim"],
        num_layers=hp["num_layers"],
        dropout=hp["dropout"],
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt["labels"]


def _resolve_drug(
    identifier: str | None = None,
    drug_id: str | None = None,
    drug_name: str | None = None,
    smiles: str | None = None,
    role: str = "drug",
) -> dict[str, Any]:
    by_id, by_name = _catalog_lookup()

    if smiles and not (identifier or drug_id or drug_name):
        canon = canonicalize_smiles(smiles)
        return {"drug_id": f"smiles:{canon[:16]}", "drug_name": drug_name or "Custom SMILES", "smiles": canon}

    candidates = [c for c in [drug_id, identifier, drug_name] if c is not None and str(c).strip()]
    if not candidates:
        raise ValueError(f"Missing {role} identifier, name, or SMILES.")

    for cand in candidates:
        key = str(cand).strip()
        if key in by_id:
            return by_id[key]
        if key.lower() in by_name:
            return by_name[key.lower()]

    raise KeyError(f"Unknown {role}: '{candidates[0]}' was not found in the verified drug catalog.")


def _format_predictions(
    labels: list[str],
    scores: np.ndarray,
    threshold: float,
    top_n: int | None,
) -> list[dict[str, Any]]:
    ranked = sorted(
        [
            {
                "adr": label,
                "score": round(float(score), 6),
                "predicted": bool(float(score) >= threshold),
            }
            for label, score in zip(labels, scores)
        ],
        key=lambda item: item["score"],
        reverse=True,
    )
    if top_n is not None and top_n > 0:
        return ranked[:top_n]
    return ranked


class SinglePredictRequest(BaseModel):
    drug: str | None = Field(default=None, description="Drug RxNorm ID or name")
    drug_id: str | None = None
    drug_name: str | None = None
    model_type: Literal["baseline", "gnn"] = "baseline"
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    top_n: int | None = Field(default=None, ge=1, le=200)


class ColdStartRequest(BaseModel):
    smiles: str = Field(..., description="Raw SMILES string to validate with RDKit")
    model_type: Literal["baseline", "gnn"] = "baseline"
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    top_n: int | None = Field(default=None, ge=1, le=200)


class CombinationPredictRequest(BaseModel):
    drug_a: str | None = Field(default=None, description="Drug A RxNorm ID or name")
    drug_b: str | None = Field(default=None, description="Drug B RxNorm ID or name")
    drug_a_id: str | None = None
    drug_b_id: str | None = None
    drug_a_name: str | None = None
    drug_b_name: str | None = None
    smiles_a: str | None = None
    smiles_b: str | None = None
    model_type: Literal["baseline", "gnn"] = "baseline"
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    top_n: int | None = Field(default=None, ge=1, le=200)


class ExplainCombinationRequest(BaseModel):
    drug_a: str | None = None
    drug_b: str | None = None
    drug_a_id: str | None = None
    drug_b_id: str | None = None
    drug_a_name: str | None = None
    drug_b_name: str | None = None
    smiles_a: str | None = None
    smiles_b: str | None = None
    target_adr: str | None = None
    adr: str | None = None
    model_type: Literal["baseline", "gnn"] = "baseline"
    top_k: int = Field(default=10, ge=1, le=50)


class PatientContextInput(BaseModel):
    age: int | None = Field(default=None, ge=0, le=120)
    renal_function: str | None = Field(default=None, description="normal | impaired")
    hepatic_function: str | None = Field(default=None, description="normal | impaired")
    conditions: list[str] = Field(default_factory=list)
    allergies: list[str] = Field(default_factory=list)
    other_meds: str | None = None


class RegimenAnalysisRequest(BaseModel):
    drugs: list[str] = Field(..., min_length=2, max_length=10, description="List of 2-10 drug RxNorm IDs or names")
    patient_context: PatientContextInput | None = None


@app.get("/")
def serve_frontend():
    index_path = FRONTEND_DIR / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path))
    return {"message": "Explainable AI Drug Safety & ADR Prediction Platform API", "docs": "/docs"}


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "catalog_drugs": len(_load_catalog()),
        "individual_model_ready": (MODELS_DIR / "individual_logreg.joblib").exists(),
        "combination_model_ready": (MODELS_DIR / "combination_rf.joblib").exists(),
        "individual_gnn_ready": (MODELS_DIR / "individual_gnn.pt").exists(),
        "combination_gnn_ready": (MODELS_DIR / "combination_gnn.pt").exists(),
        "evidence_db_ready": (DATA_PROC / "ddi_evidence.db").exists(),
        "metrics_ready": (RESULTS_DIR / "evaluation_metrics.json").exists(),
    }


@app.get("/api/drugs")
def list_drugs(
    q: str = Query(default="", description="Optional search substring for drug name, RxNorm ID, or SMILES"),
    limit: int = Query(default=200, ge=1, le=2000),
) -> dict[str, Any]:
    catalog = _load_catalog()
    query = q.strip().lower()
    if query:
        filtered = [
            d
            for d in catalog
            if query in d["drug_name"].lower()
            or query in str(d["drug_id"]).lower()
            or query in d["smiles"].lower()
        ]
    else:
        filtered = catalog

    return {
        "total_catalog_count": len(catalog),
        "matched_count": len(filtered),
        "drugs": filtered[:limit],
    }


@app.post("/api/predict/single")
def predict_single(req: SinglePredictRequest) -> dict[str, Any]:
    try:
        drug = _resolve_drug(
            identifier=req.drug,
            drug_id=req.drug_id,
            drug_name=req.drug_name,
            role="drug",
        )
        fp = smiles_to_morgan_fp(drug["smiles"], dtype=np.float32)
        if req.model_type == "gnn":
            gnn_model, labels = _load_individual_gnn_artifacts()
            scores = predict_individual_gnn_probs(gnn_model, [smiles_to_graph(drug["smiles"])])[0]
            model_name = "OFFSIDES Edge-MPNN Graph Neural Network (Molecular Graph)"
        else:
            model, labels = _load_individual_artifacts()
            scores = extract_proba_matrix(model, fp.reshape(1, -1))[0]
            model_name = "OFFSIDES Multi-label Logistic Regression (1,024-bit Morgan r=2)"
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return {
        "drug_id": drug["drug_id"],
        "drug_name": drug["drug_name"],
        "smiles": drug["smiles"],
        "molecule_svg": render_molecule_svg(drug["smiles"]),
        "model_type": req.model_type,
        "fingerprint_bits": MORGAN_NBITS,
        "active_bits": int(fp.sum()),
        "model_name": model_name,
        "threshold": req.threshold,
        "predictions": _format_predictions(labels, scores, req.threshold, req.top_n),
        "disclaimer": (
            "Computational model association scores for research/decision-support only; "
            "not clinical risk probabilities or medical advice."
        ),
    }


@app.post("/api/predict/cold-start")
def predict_cold_start(req: ColdStartRequest) -> dict[str, Any]:
    try:
        validate_and_parse_smiles(req.smiles)
        canon = canonicalize_smiles(req.smiles)
        fp = smiles_to_morgan_fp(canon, dtype=np.float32)
        if req.model_type == "gnn":
            gnn_model, labels = _load_individual_gnn_artifacts()
            scores = predict_individual_gnn_probs(gnn_model, [smiles_to_graph(canon)])[0]
            model_name = "OFFSIDES Cold-Start Edge-MPNN GNN (Molecular Graph)"
        else:
            model, labels = _load_individual_artifacts()
            scores = extract_proba_matrix(model, fp.reshape(1, -1))[0]
            model_name = "OFFSIDES Cold-Start Logistic Regression (1,024-bit Morgan r=2)"
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return {
        "input_smiles": req.smiles,
        "canonical_smiles": canon,
        "valid_smiles": True,
        "molecule_svg": render_molecule_svg(canon),
        "model_type": req.model_type,
        "fingerprint_bits": MORGAN_NBITS,
        "active_bits": int(fp.sum()),
        "model_name": model_name,
        "threshold": req.threshold,
        "predictions": _format_predictions(labels, scores, req.threshold, req.top_n),
        "disclaimer": (
            "Computational model association scores for research/decision-support only; "
            "not clinical risk probabilities or medical advice."
        ),
    }


@app.post("/api/predict/combination")
def predict_combination(req: CombinationPredictRequest) -> dict[str, Any]:
    try:
        drug_a = _resolve_drug(
            identifier=req.drug_a,
            drug_id=req.drug_a_id,
            drug_name=req.drug_a_name,
            smiles=req.smiles_a,
            role="Drug A",
        )
        drug_b = _resolve_drug(
            identifier=req.drug_b,
            drug_id=req.drug_b_id,
            drug_name=req.drug_b_name,
            smiles=req.smiles_b,
            role="Drug B",
        )
        if drug_a["drug_id"] == drug_b["drug_id"] or drug_a["smiles"] == drug_b["smiles"]:
            raise ValueError("Drug A and Drug B must be two distinct drugs/structures.")

        fp_pair = pair_smiles_to_morgan_fp(drug_a["smiles"], drug_b["smiles"], dtype=np.float32)
        if req.model_type == "gnn":
            gnn_model, labels = _load_combination_gnn_artifacts()
            scores = predict_combination_gnn_probs(
                gnn_model,
                [smiles_to_graph(drug_a["smiles"])],
                [smiles_to_graph(drug_b["smiles"])],
            )[0]
            model_name = "TWOSIDES Dual Edge-MPNN GNN ([h_A || h_B] Molecular Graphs)"
        else:
            model, labels = _load_combination_artifacts()
            scores = extract_proba_matrix(model, fp_pair.reshape(1, -1))[0]
            model_name = "TWOSIDES Multi-output Random Forest (2,048-bit [x_A || x_B] Morgan r=2)"
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return {
        "drug_a": drug_a,
        "drug_b": drug_b,
        "model_type": req.model_type,
        "fingerprint_bits": PAIR_NBITS,
        "drug_a_active_bits": int(fp_pair[:MORGAN_NBITS].sum()),
        "drug_b_active_bits": int(fp_pair[MORGAN_NBITS:].sum()),
        "model_name": model_name,
        "threshold": req.threshold,
        "predictions": _format_predictions(labels, scores, req.threshold, req.top_n),
        "disclaimer": (
            "Computational model association scores for research/decision-support only; "
            "not clinical risk probabilities or medical advice."
        ),
    }


@app.post("/api/explain/combination")
def explain_combination(req: ExplainCombinationRequest) -> dict[str, Any]:
    try:
        drug_a = _resolve_drug(
            identifier=req.drug_a,
            drug_id=req.drug_a_id,
            drug_name=req.drug_a_name,
            smiles=req.smiles_a,
            role="Drug A",
        )
        drug_b = _resolve_drug(
            identifier=req.drug_b,
            drug_id=req.drug_b_id,
            drug_name=req.drug_b_name,
            smiles=req.smiles_b,
            role="Drug B",
        )
        if drug_a["drug_id"] == drug_b["drug_id"] or drug_a["smiles"] == drug_b["smiles"]:
            raise ValueError("Drug A and Drug B must be two distinct drugs/structures.")

        requested_adr = req.target_adr or req.adr
        if req.model_type == "gnn":
            gnn_model, labels = _load_combination_gnn_artifacts()
            if not requested_adr:
                scores = predict_combination_gnn_probs(
                    gnn_model,
                    [smiles_to_graph(drug_a["smiles"])],
                    [smiles_to_graph(drug_b["smiles"])],
                )[0]
                requested_adr = labels[int(np.argmax(scores))]
            explanation = explain_combination_gnn_pair(
                model=gnn_model,
                label_names=labels,
                target_adr=requested_adr,
                smiles_a=drug_a["smiles"],
                smiles_b=drug_b["smiles"],
                top_k=req.top_k,
            )
        else:
            model, labels = _load_combination_artifacts()
            if not requested_adr:
                fp_pair = pair_smiles_to_morgan_fp(drug_a["smiles"], drug_b["smiles"], dtype=np.float32)
                scores = extract_proba_matrix(model, fp_pair.reshape(1, -1))[0]
                requested_adr = labels[int(np.argmax(scores))]

            explanation = explain_combination_pair(
                model=model,
                label_names=labels,
                target_adr=requested_adr,
                smiles_a=drug_a["smiles"],
                smiles_b=drug_b["smiles"],
                top_k=req.top_k,
                explainer_cache=_SHAP_EXPLAINER_CACHE,
            )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    atom_scores_a: dict[int, float] = {}
    atom_scores_b: dict[int, float] = {}
    if req.model_type == "gnn":
        for item in explanation.get("drug_a_top_atoms", []):
            atom_scores_a[int(item["atom_index"])] = float(item["attribution"])
        for item in explanation.get("drug_b_top_atoms", []):
            atom_scores_b[int(item["atom_index"])] = float(item["attribution"])
    else:
        for bit_item in explanation.get("drug_a_top_bits", []):
            val = float(bit_item["shap_value"])
            for sub in bit_item.get("candidate_substructures", []):
                a_idx = int(sub["atom_idx"])
                if abs(val) > abs(atom_scores_a.get(a_idx, 0.0)):
                    atom_scores_a[a_idx] = val
        for bit_item in explanation.get("drug_b_top_bits", []):
            val = float(bit_item["shap_value"])
            for sub in bit_item.get("candidate_substructures", []):
                a_idx = int(sub["atom_idx"])
                if abs(val) > abs(atom_scores_b.get(a_idx, 0.0)):
                    atom_scores_b[a_idx] = val

    return {
        "drug_a": drug_a,
        "drug_b": drug_b,
        "model_type": req.model_type,
        "drug_a_svg": render_molecule_svg(drug_a["smiles"], atom_scores=atom_scores_a),
        "drug_b_svg": render_molecule_svg(drug_b["smiles"], atom_scores=atom_scores_b),
        "explanation": explanation,
    }


@app.post("/api/analyze/regimen")
def analyze_regimen(req: RegimenAnalysisRequest) -> dict[str, Any]:
    try:
        resolved: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for raw_drug in req.drugs:
            d = _resolve_drug(identifier=raw_drug, role="regimen drug")
            if d["drug_id"] not in seen_ids:
                seen_ids.add(d["drug_id"])
                resolved.append(d)

        if len(resolved) < 2:
            raise ValueError("Regimen analysis requires at least two distinct catalogued drugs.")

        rf_model, rf_labels = _load_combination_artifacts()
        ind_lr_model, ind_lr_labels = _load_individual_artifacts()
        try:
            gnn_combo_model, gnn_combo_labels = _load_combination_gnn_artifacts()
        except FileNotFoundError:
            gnn_combo_model, gnn_combo_labels = None, None
        try:
            ind_gnn_model, ind_gnn_labels = _load_individual_gnn_artifacts()
        except FileNotFoundError:
            ind_gnn_model, ind_gnn_labels = None, None

        return analyze_multidrug_regimen(
            drugs=resolved,
            rf_model=rf_model,
            rf_labels=rf_labels,
            gnn_combo_model=gnn_combo_model,
            gnn_combo_labels=gnn_combo_labels,
            ind_lr_model=ind_lr_model,
            ind_lr_labels=ind_lr_labels,
            ind_gnn_model=ind_gnn_model,
            ind_gnn_labels=ind_gnn_labels,
            patient_context=req.patient_context.model_dump() if req.patient_context else None,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/case-studies")
def list_case_studies(category: str = Query(default="", description="Optional category filter")) -> dict[str, Any]:
    knowledge = load_clinical_knowledge()
    studies = knowledge.get("case_studies", [])
    categories = sorted({cs["category"] for cs in studies})
    cat_filter = category.strip().lower()
    if cat_filter:
        studies = [cs for cs in studies if cs["category"].lower() == cat_filter]
    return {
        "categories": categories,
        "count": len(studies),
        "case_studies": studies,
    }


@app.get("/api/metrics")
def get_metrics() -> dict[str, Any]:
    metrics_path = RESULTS_DIR / "evaluation_metrics.json"
    if not metrics_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Evaluation metrics not found. Run `python -m src.evaluate` first.",
        )
    with open(metrics_path, "r", encoding="utf-8") as f:
        return json.load(f)

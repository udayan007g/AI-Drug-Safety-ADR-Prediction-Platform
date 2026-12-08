"""Data preprocessing pipeline for OFFSIDES (single-drug) and TWOSIDES (drug-combination)."""

from __future__ import annotations

import json
import logging
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem
from sklearn.preprocessing import MultiLabelBinarizer

from src.features import (
    MORGAN_NBITS,
    MORGAN_RADIUS,
    pair_smiles_to_morgan_fp,
    smiles_to_morgan_fp,
)

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
LOGGER = logging.getLogger("preprocess")

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"

OFFSIDES_PATH = DATA_RAW / "offside.csv.gz"
TWOSIDES_PATH = DATA_RAW / "twosides.csv.gz"
PUBCHEM_CACHE_PATH = DATA_RAW / "pubchem_cid_cache.json"
CATALOG_CACHE_PATH = DATA_RAW / "drug_catalog_cache.json"
DRUG_SMILES_CACHE_PATH = DATA_RAW / "drug_smiles_cache.json"

OFFSIDES_MIN_PRR = 2.0
OFFSIDES_MIN_A = 3
INDIVIDUAL_TOP_ADRS = 30
INDIVIDUAL_MIN_DRUG_SUPPORT = 50

TWOSIDES_MIN_PRR = 2.0
TWOSIDES_MIN_A = 5
COMBINATION_TOP_ADRS = 15
MAX_COMBINATION_PAIRS = 12_000
RANDOM_SEED = 42


def _load_json(path: Path, default: Any) -> Any:
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return default


def _save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def build_verified_name_to_smiles() -> dict[str, str]:
    """Load local drug SMILES caches and keep only RDKit-valid canonical SMILES."""
    raw_name_map: dict[str, str] = {}
    canonical_cache: dict[str, str] = {}

    def _register(name: Any, smiles: Any) -> None:
        if not isinstance(name, str) or not isinstance(smiles, str):
            return
        n_key = name.strip().lower()
        s_clean = smiles.strip()
        if not n_key or not s_clean or n_key in raw_name_map:
            return
        if s_clean not in canonical_cache:
            mol = Chem.MolFromSmiles(s_clean)
            canonical_cache[s_clean] = Chem.MolToSmiles(mol, canonical=True) if mol is not None else ""
        if canonical_cache[s_clean]:
            raw_name_map[n_key] = canonical_cache[s_clean]

    pubchem = _load_json(PUBCHEM_CACHE_PATH, {})
    for rec in pubchem.values():
        if not isinstance(rec, dict):
            continue
        sm = rec.get("smiles") or ""
        _register(rec.get("title"), sm)
        for syn in rec.get("synonyms") or []:
            _register(syn, sm)

    catalog_cache = _load_json(CATALOG_CACHE_PATH, [])
    for rec in catalog_cache:
        if not isinstance(rec, dict):
            continue
        sm = rec.get("smiles") or ""
        _register(rec.get("name"), sm)
        for syn in rec.get("synonyms") or []:
            _register(syn, sm)

    name_smiles = _load_json(DRUG_SMILES_CACHE_PATH, {})
    for name, sm in name_smiles.items():
        _register(name, sm)

    LOGGER.info("Verified name-to-SMILES entries loaded: %d", len(raw_name_map))
    return raw_name_map


def _standardize_adr(term: Any) -> str:
    return " ".join(str(term).strip().split())


def preprocess_offsides(name_to_smiles: dict[str, str]) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Process OFFSIDES into deduplicated 1,024-bit Morgan fingerprints and ADR labels."""
    if not OFFSIDES_PATH.exists():
        raise FileNotFoundError(f"Missing OFFSIDES dataset at {OFFSIDES_PATH}")

    LOGGER.info("Reading OFFSIDES from %s...", OFFSIDES_PATH)
    df = pd.read_csv(
        OFFSIDES_PATH,
        compression="gzip",
        usecols=["drug_rxnorn_id", "drug_concept_name", "condition_concept_name", "A", "PRR"],
        low_memory=False,
    )
    raw_row_count = int(len(df))
    raw_unique_drugs = int(df["drug_rxnorn_id"].nunique())

    df["A"] = pd.to_numeric(df["A"], errors="coerce")
    df["PRR"] = pd.to_numeric(df["PRR"], errors="coerce")
    df = df.dropna(subset=["drug_rxnorn_id", "drug_concept_name", "condition_concept_name", "A", "PRR"])
    df = df[(df["PRR"] >= OFFSIDES_MIN_PRR) & (df["A"] >= OFFSIDES_MIN_A)].copy()
    filtered_row_count = int(len(df))

    df["rxnorm_id"] = df["drug_rxnorn_id"].astype(int).astype(str)
    df["drug_name"] = df["drug_concept_name"].astype(str).str.strip()
    df["name_key"] = df["drug_name"].str.lower()
    df["adr_label"] = df["condition_concept_name"].map(_standardize_adr)
    df["smiles"] = df["name_key"].map(name_to_smiles)

    valid_mask = df["smiles"].notna() & (df["smiles"] != "")
    excluded_missing_smiles_rows = int((~valid_mask).sum())
    df_valid = df[valid_mask].copy()
    mapped_valid_rows = int(len(df_valid))

    # Deduplicate (rxnorm_id, adr_label)
    df_dedup = df_valid[["rxnorm_id", "drug_name", "smiles", "adr_label"]].drop_duplicates(
        subset=["rxnorm_id", "adr_label"]
    )
    dedup_record_count = int(len(df_dedup))

    # Select top standardized ADR target labels meeting minimum drug support
    adr_support = df_dedup.groupby("adr_label")["rxnorm_id"].nunique().sort_values(ascending=False)
    eligible_adrs = adr_support[adr_support >= INDIVIDUAL_MIN_DRUG_SUPPORT]
    labels = list(eligible_adrs.head(INDIVIDUAL_TOP_ADRS).index)
    if not labels:
        labels = list(adr_support.head(INDIVIDUAL_TOP_ADRS).index)

    df_labeled = df_dedup[df_dedup["adr_label"].isin(labels)].copy()

    # Build per-drug records sorted deterministically by RxNorm ID
    drug_info: dict[str, dict[str, Any]] = {}
    drug_adrs: dict[str, set[str]] = defaultdict(set)
    for rx_id, d_name, sm, adr in zip(
        df_labeled["rxnorm_id"],
        df_labeled["drug_name"],
        df_labeled["smiles"],
        df_labeled["adr_label"],
    ):
        if rx_id not in drug_info:
            drug_info[rx_id] = {"drug_id": rx_id, "drug_name": d_name, "smiles": sm}
        drug_adrs[rx_id].add(adr)

    sorted_ids = sorted(drug_info.keys(), key=lambda x: int(x) if x.isdigit() else x)
    fps = [smiles_to_morgan_fp(drug_info[d]["smiles"], dtype=np.uint8) for d in sorted_ids]
    X = np.stack(fps).astype(np.uint8)

    mlb = MultiLabelBinarizer(classes=labels)
    Y = mlb.fit_transform([sorted(drug_adrs[d]) for d in sorted_ids]).astype(np.uint8)

    meta = {
        "source": "OFFSIDES (offside.csv.gz)",
        "filters": {"min_PRR": OFFSIDES_MIN_PRR, "min_A": OFFSIDES_MIN_A},
        "counts": {
            "raw_rows": raw_row_count,
            "raw_unique_rxnorm_drugs": raw_unique_drugs,
            "signal_filtered_rows": filtered_row_count,
            "excluded_missing_or_invalid_smiles_rows": excluded_missing_smiles_rows,
            "valid_smiles_rows": mapped_valid_rows,
            "deduplicated_drug_adr_pairs": dedup_record_count,
            "final_drugs": int(X.shape[0]),
            "final_adr_labels": int(Y.shape[1]),
            "positive_label_assignments": int(Y.sum()),
        },
        "fingerprint": {"type": "Morgan", "radius": MORGAN_RADIUS, "n_bits": MORGAN_NBITS},
        "drug_ids": sorted_ids,
        "drug_names": [drug_info[d]["drug_name"] for d in sorted_ids],
        "smiles": [drug_info[d]["smiles"] for d in sorted_ids],
        "labels": labels,
    }

    np.save(DATA_PROC / "individual_X.npy", X)
    np.save(DATA_PROC / "individual_Y.npy", Y)
    _save_json(DATA_PROC / "individual_meta.json", meta)
    LOGGER.info("OFFSIDES processed: %d drugs x %d bits -> %d ADR labels", X.shape[0], X.shape[1], Y.shape[1])
    return meta, drug_info


def preprocess_twosides(name_to_smiles: dict[str, str]) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Process TWOSIDES into deduplicated 2,048-bit [x_A || x_B] pair fingerprints."""
    if not TWOSIDES_PATH.exists():
        raise FileNotFoundError(f"Missing TWOSIDES dataset at {TWOSIDES_PATH}")

    usecols = [
        "drug_1_rxnorn_id",
        "drug_1_concept_name",
        "drug_2_rxnorm_id",
        "drug_2_concept_name",
        "condition_concept_name",
        "A",
        "PRR",
    ]

    LOGGER.info("TWOSIDES pass 1: counting standardized ADRs and valid-SMILES coverage...")
    raw_rows = 0
    filtered_rows = 0
    excluded_missing_smiles_rows = 0
    valid_mapped_rows = 0
    adr_pair_sets: dict[str, set[tuple[str, str]]] = defaultdict(set)

    for chunk in pd.read_csv(TWOSIDES_PATH, compression="gzip", usecols=usecols, chunksize=250_000, low_memory=False):
        raw_rows += len(chunk)
        chunk["A"] = pd.to_numeric(chunk["A"], errors="coerce")
        chunk["PRR"] = pd.to_numeric(chunk["PRR"], errors="coerce")
        chunk = chunk.dropna(
            subset=[
                "drug_1_rxnorn_id",
                "drug_1_concept_name",
                "drug_2_rxnorm_id",
                "drug_2_concept_name",
                "condition_concept_name",
                "A",
                "PRR",
            ]
        )
        sig = chunk[(chunk["PRR"] >= TWOSIDES_MIN_PRR) & (chunk["A"] >= TWOSIDES_MIN_A)]
        filtered_rows += len(sig)

        k1 = sig["drug_1_concept_name"].astype(str).str.strip().str.lower()
        k2 = sig["drug_2_concept_name"].astype(str).str.strip().str.lower()
        s1 = k1.map(name_to_smiles)
        s2 = k2.map(name_to_smiles)
        valid_mask = s1.notna() & s2.notna() & (sig["drug_1_rxnorn_id"].astype(int) != sig["drug_2_rxnorm_id"].astype(int))
        excluded_missing_smiles_rows += int((~valid_mask).sum())

        sub = sig[valid_mask]
        valid_mapped_rows += len(sub)
        for r1, r2, cond in zip(
            sub["drug_1_rxnorn_id"].astype(int).astype(str),
            sub["drug_2_rxnorm_id"].astype(int).astype(str),
            sub["condition_concept_name"],
        ):
            pair_key = (r1, r2) if int(r1) <= int(r2) else (r2, r1)
            adr_pair_sets[_standardize_adr(cond)].add(pair_key)

    adr_counts = Counter({adr: len(pset) for adr, pset in adr_pair_sets.items()})
    labels = [adr for adr, _ in adr_counts.most_common(COMBINATION_TOP_ADRS)]
    label_set = set(labels)
    LOGGER.info("TWOSIDES selected top %d ADR labels", len(labels))

    LOGGER.info("TWOSIDES pass 2: deduplicating unordered drug pairs and labels...")
    pair_adrs: dict[tuple[str, str], set[str]] = defaultdict(set)
    drug_info: dict[str, dict[str, Any]] = {}

    for chunk in pd.read_csv(TWOSIDES_PATH, compression="gzip", usecols=usecols, chunksize=250_000, low_memory=False):
        chunk["A"] = pd.to_numeric(chunk["A"], errors="coerce")
        chunk["PRR"] = pd.to_numeric(chunk["PRR"], errors="coerce")
        chunk = chunk.dropna(
            subset=[
                "drug_1_rxnorn_id",
                "drug_1_concept_name",
                "drug_2_rxnorm_id",
                "drug_2_concept_name",
                "condition_concept_name",
                "A",
                "PRR",
            ]
        )
        sig = chunk[(chunk["PRR"] >= TWOSIDES_MIN_PRR) & (chunk["A"] >= TWOSIDES_MIN_A)].copy()
        sig["adr_label"] = sig["condition_concept_name"].map(_standardize_adr)
        sig = sig[sig["adr_label"].isin(label_set)]
        if sig.empty:
            continue

        k1 = sig["drug_1_concept_name"].astype(str).str.strip().str.lower()
        k2 = sig["drug_2_concept_name"].astype(str).str.strip().str.lower()
        sig["smiles_1"] = k1.map(name_to_smiles)
        sig["smiles_2"] = k2.map(name_to_smiles)
        sig = sig[
            sig["smiles_1"].notna()
            & sig["smiles_2"].notna()
            & (sig["drug_1_rxnorn_id"].astype(int) != sig["drug_2_rxnorm_id"].astype(int))
        ]

        for r1, n1, sm1, r2, n2, sm2, adr in zip(
            sig["drug_1_rxnorn_id"].astype(int).astype(str),
            sig["drug_1_concept_name"].astype(str).str.strip(),
            sig["smiles_1"],
            sig["drug_2_rxnorm_id"].astype(int).astype(str),
            sig["drug_2_concept_name"].astype(str).str.strip(),
            sig["smiles_2"],
            sig["adr_label"],
        ):
            if r1 not in drug_info:
                drug_info[r1] = {"drug_id": r1, "drug_name": n1, "smiles": sm1}
            if r2 not in drug_info:
                drug_info[r2] = {"drug_id": r2, "drug_name": n2, "smiles": sm2}
            pair_key = (r1, r2) if int(r1) <= int(r2) else (r2, r1)
            pair_adrs[pair_key].add(adr)

    all_pairs_sorted = sorted(pair_adrs.keys(), key=lambda p: (int(p[0]), int(p[1])))
    dedup_unique_pairs = len(all_pairs_sorted)

    rng = np.random.RandomState(RANDOM_SEED)
    if len(all_pairs_sorted) > MAX_COMBINATION_PAIRS:
        selected_idx = sorted(rng.choice(len(all_pairs_sorted), size=MAX_COMBINATION_PAIRS, replace=False).tolist())
        selected_pairs = [all_pairs_sorted[i] for i in selected_idx]
    else:
        selected_pairs = all_pairs_sorted

    # Cache single-drug 1024-bit fingerprints before building 2048-bit [x_A || x_B]
    fp_cache: dict[str, np.ndarray] = {}
    for pair_key in selected_pairs:
        for rx in pair_key:
            if rx not in fp_cache:
                fp_cache[rx] = smiles_to_morgan_fp(drug_info[rx]["smiles"], dtype=np.uint8)

    X_rows = [np.concatenate([fp_cache[a], fp_cache[b]], axis=0) for a, b in selected_pairs]
    X = np.stack(X_rows).astype(np.uint8)

    mlb = MultiLabelBinarizer(classes=labels)
    Y = mlb.fit_transform([sorted(pair_adrs[p]) for p in selected_pairs]).astype(np.uint8)

    pair_records = [
        {
            "pair_id": f"{a}||{b}",
            "drug_a_id": a,
            "drug_b_id": b,
            "drug_a_name": drug_info[a]["drug_name"],
            "drug_b_name": drug_info[b]["drug_name"],
            "smiles_a": drug_info[a]["smiles"],
            "smiles_b": drug_info[b]["smiles"],
        }
        for a, b in selected_pairs
    ]

    meta = {
        "source": "TWOSIDES (twosides.csv.gz)",
        "filters": {"min_PRR": TWOSIDES_MIN_PRR, "min_A": TWOSIDES_MIN_A},
        "counts": {
            "raw_rows": int(raw_rows),
            "signal_filtered_rows": int(filtered_rows),
            "excluded_missing_or_invalid_smiles_rows": int(excluded_missing_smiles_rows),
            "valid_smiles_rows": int(valid_mapped_rows),
            "deduplicated_unique_pairs_labeled": int(dedup_unique_pairs),
            "sampled_pairs_cap": MAX_COMBINATION_PAIRS,
            "final_pairs": int(X.shape[0]),
            "final_adr_labels": int(Y.shape[1]),
            "positive_label_assignments": int(Y.sum()),
        },
        "fingerprint": {
            "type": "Morgan preserved-order concatenation [x_A || x_B]",
            "radius": MORGAN_RADIUS,
            "n_bits_per_drug": MORGAN_NBITS,
            "total_bits": MORGAN_NBITS * 2,
        },
        "pairs": pair_records,
        "labels": labels,
    }

    np.save(DATA_PROC / "pair_X.npy", X)
    np.save(DATA_PROC / "pair_Y.npy", Y)
    _save_json(DATA_PROC / "pair_meta.json", meta)
    LOGGER.info("TWOSIDES processed: %d pairs x %d bits -> %d ADR labels", X.shape[0], X.shape[1], Y.shape[1])
    return meta, drug_info


def build_drug_catalog(
    off_drugs: dict[str, dict[str, Any]],
    two_drugs: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Create unified RxNorm-indexed catalog of drugs with valid RDKit SMILES."""
    merged: dict[str, dict[str, Any]] = {}
    for rx_id, rec in off_drugs.items():
        merged[rx_id] = {
            "drug_id": rx_id,
            "drug_name": rec["drug_name"],
            "smiles": rec["smiles"],
            "in_offsides": True,
            "in_twosides": rx_id in two_drugs,
        }
    for rx_id, rec in two_drugs.items():
        if rx_id not in merged:
            merged[rx_id] = {
                "drug_id": rx_id,
                "drug_name": rec["drug_name"],
                "smiles": rec["smiles"],
                "in_offsides": False,
                "in_twosides": True,
            }
    catalog = sorted(merged.values(), key=lambda r: r["drug_name"].lower())
    _save_json(DATA_PROC / "drug_catalog.json", catalog)
    LOGGER.info("Saved unified drug catalog: %d drugs", len(catalog))
    return catalog


def run_preprocessing() -> dict[str, Any]:
    """Run full OFFSIDES + TWOSIDES preprocessing and return dataset summary."""
    DATA_PROC.mkdir(parents=True, exist_ok=True)
    name_to_smiles = build_verified_name_to_smiles()
    ind_meta, off_drugs = preprocess_offsides(name_to_smiles)
    pair_meta, two_drugs = preprocess_twosides(name_to_smiles)
    catalog = build_drug_catalog(off_drugs, two_drugs)
    summary = {
        "offsides": ind_meta["counts"],
        "twosides": pair_meta["counts"],
        "catalog_drug_count": len(catalog),
    }
    _save_json(DATA_PROC / "preprocessing_summary.json", summary)
    return summary


if __name__ == "__main__":
    run_preprocessing()

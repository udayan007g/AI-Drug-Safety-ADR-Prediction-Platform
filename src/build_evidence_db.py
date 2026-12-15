"""Build an indexed SQLite pharmacovigilance evidence database from OFFSIDES and TWOSIDES."""

from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
LOGGER = logging.getLogger("build_evidence_db")

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"

OFFSIDES_PATH = DATA_RAW / "offside.csv.gz"
TWOSIDES_PATH = DATA_RAW / "twosides.csv.gz"
CATALOG_PATH = DATA_PROC / "drug_catalog.json"
DB_PATH = DATA_PROC / "ddi_evidence.db"


def build_evidence_database() -> dict[str, int]:
    """Index verified OFFSIDES and TWOSIDES disproportionality signals into SQLite."""
    with open(CATALOG_PATH, "r", encoding="utf-8") as f:
        catalog = json.load(f)

    catalog_ids = {str(d["drug_id"]) for d in catalog}
    LOGGER.info("Indexing evidence for %d catalogued RxNorm drugs...", len(catalog_ids))

    tmp_db = DB_PATH.with_suffix(".db.tmp")
    if tmp_db.exists():
        tmp_db.unlink()

    conn = sqlite3.connect(str(tmp_db))
    cur = conn.cursor()
    cur.executescript(
        """
        PRAGMA journal_mode = OFF;
        PRAGMA synchronous = OFF;
        CREATE TABLE drugs (
            rxnorm_id TEXT PRIMARY KEY,
            drug_name TEXT NOT NULL,
            smiles TEXT NOT NULL
        );
        CREATE TABLE offsides_signals (
            rxnorm_id TEXT NOT NULL,
            adr_term TEXT NOT NULL,
            a_count INTEGER NOT NULL,
            prr REAL NOT NULL,
            mean_reporting_frequency REAL
        );
        CREATE TABLE twosides_signals (
            drug_1_id TEXT NOT NULL,
            drug_2_id TEXT NOT NULL,
            adr_term TEXT NOT NULL,
            a_count INTEGER NOT NULL,
            prr REAL NOT NULL,
            mean_reporting_frequency REAL
        );
        """
    )

    cur.executemany(
        "INSERT INTO drugs (rxnorm_id, drug_name, smiles) VALUES (?, ?, ?)",
        [(str(d["drug_id"]), d["drug_name"], d["smiles"]) for d in catalog],
    )

    # 1. Load OFFSIDES signals (PRR >= 2.0, A >= 3) for catalogued drugs
    LOGGER.info("Scanning OFFSIDES (%s)...", OFFSIDES_PATH)
    off = pd.read_csv(
        OFFSIDES_PATH,
        compression="gzip",
        usecols=["drug_rxnorn_id", "condition_concept_name", "A", "PRR", "mean_reporting_frequency"],
        low_memory=False,
    )
    off["A"] = pd.to_numeric(off["A"], errors="coerce")
    off["PRR"] = pd.to_numeric(off["PRR"], errors="coerce")
    off["mean_reporting_frequency"] = pd.to_numeric(off["mean_reporting_frequency"], errors="coerce")
    off = off.dropna(subset=["drug_rxnorn_id", "condition_concept_name", "A", "PRR"])
    off["rxnorm_id"] = off["drug_rxnorn_id"].astype(int).astype(str)
    off = off[off["rxnorm_id"].isin(catalog_ids) & (off["PRR"] >= 2.0) & (off["A"] >= 3)].copy()
    off["adr_term"] = off["condition_concept_name"].astype(str).str.strip()
    off = off.sort_values(["rxnorm_id", "PRR", "A"], ascending=[True, False, False])
    off = off.drop_duplicates(subset=["rxnorm_id", "adr_term"])

    off_rows = list(
        zip(
            off["rxnorm_id"].tolist(),
            off["adr_term"].tolist(),
            off["A"].astype(int).tolist(),
            off["PRR"].astype(float).tolist(),
            off["mean_reporting_frequency"].fillna(0.0).astype(float).tolist(),
        )
    )
    cur.executemany(
        "INSERT INTO offsides_signals (rxnorm_id, adr_term, a_count, prr, mean_reporting_frequency) VALUES (?, ?, ?, ?, ?)",
        off_rows,
    )
    LOGGER.info("Inserted %d OFFSIDES signal rows", len(off_rows))

    # 2. Stream TWOSIDES signals (PRR >= 2.0, A >= 5) for pairs within catalogued drugs
    LOGGER.info("Streaming TWOSIDES (%s)...", TWOSIDES_PATH)
    usecols = [
        "drug_1_rxnorn_id",
        "drug_2_rxnorm_id",
        "condition_concept_name",
        "A",
        "PRR",
        "mean_reporting_frequency",
    ]
    two_count = 0
    for chunk in pd.read_csv(TWOSIDES_PATH, compression="gzip", usecols=usecols, chunksize=500_000, low_memory=False):
        chunk["A"] = pd.to_numeric(chunk["A"], errors="coerce")
        chunk["PRR"] = pd.to_numeric(chunk["PRR"], errors="coerce")
        chunk["mean_reporting_frequency"] = pd.to_numeric(chunk["mean_reporting_frequency"], errors="coerce")
        chunk = chunk.dropna(subset=["drug_1_rxnorn_id", "drug_2_rxnorm_id", "condition_concept_name", "A", "PRR"])
        r1 = chunk["drug_1_rxnorn_id"].astype(int)
        r2 = chunk["drug_2_rxnorm_id"].astype(int)
        s1 = r1.astype(str)
        s2 = r2.astype(str)
        mask = (
            s1.isin(catalog_ids)
            & s2.isin(catalog_ids)
            & (r1 != r2)
            & (chunk["PRR"] >= 2.0)
            & (chunk["A"] >= 5)
        )
        sub = chunk[mask]
        if sub.empty:
            continue

        r1_sub = r1[mask].tolist()
        r2_sub = r2[mask].tolist()
        terms = sub["condition_concept_name"].astype(str).str.strip().tolist()
        a_vals = sub["A"].astype(int).tolist()
        prr_vals = sub["PRR"].astype(float).tolist()
        freq_vals = sub["mean_reporting_frequency"].fillna(0.0).astype(float).tolist()

        batch = []
        for id1, id2, term, a_val, prr_val, freq_val in zip(r1_sub, r2_sub, terms, a_vals, prr_vals, freq_vals):
            d1, d2 = (str(id1), str(id2)) if id1 <= id2 else (str(id2), str(id1))
            batch.append((d1, d2, term, a_val, prr_val, freq_val))
        cur.executemany(
            "INSERT INTO twosides_signals (drug_1_id, drug_2_id, adr_term, a_count, prr, mean_reporting_frequency) VALUES (?, ?, ?, ?, ?, ?)",
            batch,
        )
        two_count += len(batch)

    LOGGER.info("Inserted %d TWOSIDES signal rows; creating indexes...", two_count)
    cur.executescript(
        """
        CREATE INDEX idx_off_drug ON offsides_signals (rxnorm_id, prr DESC);
        CREATE INDEX idx_two_pair ON twosides_signals (drug_1_id, drug_2_id, prr DESC);
        """
    )
    conn.commit()
    conn.close()
    tmp_db.replace(DB_PATH)
    LOGGER.info("SQLite evidence database built at %s", DB_PATH)
    return {"catalog_drugs": len(catalog), "offsides_rows": len(off_rows), "twosides_rows": two_count}


if __name__ == "__main__":
    build_evidence_database()

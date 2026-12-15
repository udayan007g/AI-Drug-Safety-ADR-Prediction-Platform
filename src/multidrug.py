"""Multi-drug interaction analysis, network graph builder, and clinical evidence integration."""

from __future__ import annotations

import json
import sqlite3
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

from src.features import pair_smiles_to_morgan_fp, smiles_to_morgan_fp
from src.graph_features import smiles_to_graph
from src.train import extract_proba_matrix
from src.train_gnn import predict_combination_gnn_probs, predict_individual_gnn_probs

ROOT = Path(__file__).resolve().parents[1]
DATA_PROC = ROOT / "data" / "processed"
KNOWLEDGE_PATH = ROOT / "data" / "curated" / "clinical_ddi_knowledge.json"
EVIDENCE_DB_PATH = DATA_PROC / "ddi_evidence.db"

SEVERITY_RANK = {
    "Severe": 4,
    "Major": 3,
    "Moderate": 2,
    "No Known Significant Interaction": 1,
    "Insufficient Evidence": 0,
}

CONDITION_OVERLAP_TERMS = {
    "Pain": "May overlap with baseline pain, arthritis, migraine, or inflammatory conditions.",
    "Headache": "May overlap with primary migraine/tension headache or febrile illness.",
    "Nausea": "May overlap with gastrointestinal illness, infection, or post-operative/migraine symptoms.",
    "Dizziness": "May overlap with dehydration, orthostatic hypotension, vestibular issues, or fever.",
    "Dyspnoea": "May overlap with underlying asthma, COPD, pneumonia, or heart failure.",
    "Anxiety": "May overlap with pre-existing anxiety disorder or acute medical distress.",
    "Depression": "May overlap with baseline mood disorder.",
    "Hypertension": "May overlap with pre-existing hypertension.",
    "Hypotension": "May overlap with volume depletion, sepsis, or baseline cardiovascular disease.",
    "Pneumonia": "May reflect underlying respiratory infection rather than direct drug causality.",
    "Anaemia": "May reflect chronic disease or occult GI blood loss.",
}


def load_clinical_knowledge() -> dict[str, Any]:
    """Load curated, reference-verified DDI case studies and multi-drug patterns."""
    if not KNOWLEDGE_PATH.exists():
        return {"case_studies": [], "multi_drug_patterns": []}
    with open(KNOWLEDGE_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _get_db_connection() -> sqlite3.Connection | None:
    if not EVIDENCE_DB_PATH.exists():
        return None
    conn = sqlite3.connect(str(EVIDENCE_DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def query_offsides_signals(rxnorm_id: str, limit: int = 12) -> list[dict[str, Any]]:
    """Fetch observed OFFSIDES disproportionality signals for a single RxNorm drug."""
    conn = _get_db_connection()
    if conn is None:
        return []
    try:
        rows = conn.execute(
            """
            SELECT adr_term, a_count, prr, mean_reporting_frequency
            FROM offsides_signals
            WHERE rxnorm_id = ?
            ORDER BY prr DESC, a_count DESC
            LIMIT ?
            """,
            (str(rxnorm_id), int(limit)),
        ).fetchall()
        return [
            {
                "adr": row["adr_term"],
                "a_count": int(row["a_count"]),
                "prr": round(float(row["prr"]), 3),
                "mean_reporting_frequency": round(float(row["mean_reporting_frequency"] or 0.0), 4),
            }
            for row in rows
        ]
    finally:
        conn.close()


def query_twosides_signals(drug_id_a: str, drug_id_b: str, limit: int = 15) -> tuple[list[dict[str, Any]], int]:
    """Fetch observed TWOSIDES disproportionality signals for an unordered RxNorm pair."""
    conn = _get_db_connection()
    if conn is None:
        return [], 0
    try:
        try:
            d1, d2 = (str(drug_id_a), str(drug_id_b)) if int(drug_id_a) <= int(drug_id_b) else (str(drug_id_b), str(drug_id_a))
        except ValueError:
            d1, d2 = sorted((str(drug_id_a), str(drug_id_b)))

        count_row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM twosides_signals WHERE drug_1_id = ? AND drug_2_id = ?",
            (d1, d2),
        ).fetchone()
        total_cnt = int(count_row["cnt"]) if count_row else 0

        rows = conn.execute(
            """
            SELECT adr_term, a_count, prr, mean_reporting_frequency
            FROM twosides_signals
            WHERE drug_1_id = ? AND drug_2_id = ?
            ORDER BY a_count DESC, prr DESC
            LIMIT ?
            """,
            (d1, d2, int(limit)),
        ).fetchall()
        signals = [
            {
                "adr": row["adr_term"],
                "a_count": int(row["a_count"]),
                "prr": round(float(row["prr"]), 3),
                "mean_reporting_frequency": round(float(row["mean_reporting_frequency"] or 0.0), 4),
            }
            for row in rows
        ]
        return signals, total_cnt
    finally:
        conn.close()


def _find_matching_case_studies(name_a: str, name_b: str, knowledge: dict[str, Any]) -> list[dict[str, Any]]:
    na = name_a.strip().lower()
    nb = name_b.strip().lower()
    matches = []
    for cs in knowledge.get("case_studies", []):
        for p1, p2 in cs.get("pairs", []):
            k1, k2 = p1.lower(), p2.lower()
            if (k1 in na and k2 in nb) or (k2 in na and k1 in nb):
                matches.append(cs)
                break
    return matches


def _evaluate_patient_context(
    drugs: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    patient_context: dict[str, Any] | None,
) -> list[dict[str, str]]:
    """Generate transparent contextual advisories explaining how patient factors modify risk."""
    if not patient_context:
        return []
    advisories: list[dict[str, str]] = []
    names_lower = [d["drug_name"].lower() for d in drugs]

    age = patient_context.get("age")
    if age is not None and int(age) >= 65:
        advisories.append(
            {
                "factor": f"Age ({int(age)} yrs — Older Adult)",
                "impact": "Higher susceptibility",
                "explanation": (
                    "Age >= 65 is associated with reduced renal clearance, altered hepatic phase I metabolism, "
                    "and heightened sensitivity to hypotension, CNS sedation, GI bleeding, and acute kidney injury."
                ),
            }
        )

    renal = str(patient_context.get("renal_function", "")).strip().lower()
    if renal in {"impaired", "mild_moderate", "severe", "ckd"}:
        advisories.append(
            {
                "factor": f"Renal Function ({renal})",
                "impact": "Elimination & AKI Risk Modifier",
                "explanation": (
                    "Impaired renal function slows clearance of renally excreted drugs/metabolites and narrows "
                    "renal autoregulation reserve (especially critical with NSAID, ACEi/ARB, or diuretic combinations)."
                ),
            }
        )

    hepatic = str(patient_context.get("hepatic_function", "")).strip().lower()
    if hepatic in {"impaired", "mild_moderate", "severe", "cirrhosis"}:
        advisories.append(
            {
                "factor": f"Hepatic Function ({hepatic})",
                "impact": "Metabolic & Coagulation Modifier",
                "explanation": (
                    "Impaired liver function reduces CYP450 metabolic capacity, alters clotting factor synthesis, "
                    "and lowers glutathione buffer for reactive metabolites such as acetaminophen NAPQI."
                ),
            }
        )

    conditions = [str(c).strip().lower() for c in (patient_context.get("conditions") or []) if str(c).strip()]
    if any(k in c for c in conditions for k in ["ulcer", "bleed", "gastritis", "gerd"]):
        if any(any(nsaid in n for nsaid in ["aspirin", "ibuprofen", "naproxen", "warfarin"]) for n in names_lower):
            advisories.append(
                {
                    "factor": "History of GI Ulcer / Bleeding",
                    "impact": "Elevated Hemorrhage Sensitivity",
                    "explanation": (
                        "Pre-existing mucosal vulnerability compounds COX-1 prostaglandin suppression and/or "
                        "anticoagulant-mediated bleeding risk."
                    ),
                }
            )

    if any(k in c for c in conditions for k in ["kidney", "renal", "hypertension", "heart failure"]):
        advisories.append(
            {
                "factor": "Cardiorenal Comorbidity",
                "impact": "Hemodynamic Sensitivity",
                "explanation": (
                    "Baseline cardiovascular or renal disease narrows tolerance to fluid shifts, blood pressure drops, "
                    "electrolyte changes, and NSAID-induced afferent arteriolar constriction."
                ),
            }
        )

    allergies = [str(a).strip().lower() for a in (patient_context.get("allergies") or []) if str(a).strip()]
    for alg in allergies:
        for d in drugs:
            if alg in d["drug_name"].lower() or ("sulfa" in alg and "sulfamethoxazole" in d["drug_name"].lower()) or (
                "nsaid" in alg and any(k in d["drug_name"].lower() for k in ["aspirin", "ibuprofen", "naproxen"])
            ):
                advisories.append(
                    {
                        "factor": f"Reported Allergy ({alg})",
                        "impact": "Direct Hypersensitivity Alert",
                        "explanation": f"Selected regimen includes '{d['drug_name']}', which matches or cross-reacts with reported allergy '{alg}'.",
                    }
                )

    other_meds = str(patient_context.get("other_meds", "")).strip()
    if other_meds:
        advisories.append(
            {
                "factor": f"Additional Co-Medications ({other_meds})",
                "impact": "Unmodeled Polypharmacy Caveat",
                "explanation": (
                    "Additional unlisted medicines may introduce further CYP enzyme competition, additive QT/sedation, "
                    "or bleeding effects; add them directly to the Drug Input list above for pairwise graph analysis."
                ),
            }
        )

    return advisories


def analyze_multidrug_regimen(
    drugs: list[dict[str, Any]],
    rf_model: Any,
    rf_labels: list[str],
    gnn_combo_model: Any | None,
    gnn_combo_labels: list[str] | None,
    ind_lr_model: Any,
    ind_lr_labels: list[str],
    ind_gnn_model: Any | None,
    ind_gnn_labels: list[str] | None,
    patient_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Perform full pairwise + multi-drug interaction analysis and network graph assembly."""
    if len(drugs) < 2:
        raise ValueError("Please provide at least two distinct drugs for interaction analysis.")

    knowledge = load_clinical_knowledge()

    # 1. Analyze each individual drug (OFFSIDES evidence + single-drug ML baseline & GNN)
    node_profiles: list[dict[str, Any]] = []
    node_symptom_sets: dict[str, set[str]] = {}
    for d in drugs:
        off_signals = query_offsides_signals(d["drug_id"], limit=10)
        fp_single = smiles_to_morgan_fp(d["smiles"], dtype=np.float32).reshape(1, -1)
        lr_scores = extract_proba_matrix(ind_lr_model, fp_single)[0]
        lr_top = sorted(
            [{"adr": lbl, "score": round(float(sc), 4)} for lbl, sc in zip(ind_lr_labels, lr_scores)],
            key=lambda x: x["score"],
            reverse=True,
        )[:6]

        gnn_top: list[dict[str, Any]] = []
        if ind_gnn_model is not None and ind_gnn_labels is not None:
            g_single = smiles_to_graph(d["smiles"])
            gnn_scores = predict_individual_gnn_probs(ind_gnn_model, [g_single])[0]
            gnn_top = sorted(
                [{"adr": lbl, "score": round(float(sc), 4)} for lbl, sc in zip(ind_gnn_labels, gnn_scores)],
                key=lambda x: x["score"],
                reverse=True,
            )[:6]

        indiv_syms = {s["adr"] for s in off_signals[:6]}
        node_symptom_sets[d["drug_id"]] = indiv_syms
        node_profiles.append(
            {
                "id": d["drug_id"],
                "drug_id": d["drug_id"],
                "drug_name": d["drug_name"],
                "smiles": d["smiles"],
                "observed_offsides_signals": off_signals,
                "ml_individual_logreg_top": lr_top,
                "ml_individual_gnn_top": gnn_top,
                "max_edge_severity": "Insufficient Evidence",
                "max_edge_color": "grey",
                "attention_edge_count": 0,
            }
        )

    # 2. Analyze every pair (A, B)
    edges: list[dict[str, Any]] = []
    symptom_to_pairs: dict[str, list[str]] = defaultdict(list)

    for d_a, d_b in combinations(drugs, 2):
        pair_label = f"{d_a['drug_name']} + {d_b['drug_name']}"
        twosides_signals, twosides_total = query_twosides_signals(d_a["drug_id"], d_b["drug_id"], limit=12)
        case_matches = _find_matching_case_studies(d_a["drug_name"], d_b["drug_name"], knowledge)

        # ML Pair Predictions (Random Forest + Edge-MPNN GNN)
        fp_pair = pair_smiles_to_morgan_fp(d_a["smiles"], d_b["smiles"], dtype=np.float32).reshape(1, -1)
        rf_scores = extract_proba_matrix(rf_model, fp_pair)[0]
        rf_ranked = sorted(
            [{"adr": lbl, "score": round(float(sc), 4)} for lbl, sc in zip(rf_labels, rf_scores)],
            key=lambda x: x["score"],
            reverse=True,
        )

        gnn_ranked: list[dict[str, Any]] = []
        if gnn_combo_model is not None and gnn_combo_labels is not None:
            g_a = smiles_to_graph(d_a["smiles"])
            g_b = smiles_to_graph(d_b["smiles"])
            gnn_scores = predict_combination_gnn_probs(gnn_combo_model, [g_a], [g_b])[0]
            gnn_ranked = sorted(
                [{"adr": lbl, "score": round(float(sc), 4)} for lbl, sc in zip(gnn_combo_labels, gnn_scores)],
                key=lambda x: x["score"],
                reverse=True,
            )

        top_rf_score = rf_ranked[0]["score"] if rf_ranked else 0.0
        top_gnn_score = gnn_ranked[0]["score"] if gnn_ranked else 0.0
        max_ml_score = max(top_rf_score, top_gnn_score)

        # Determine Severity, Color, Evidence Tier, Mechanism, Symptoms, and References
        if case_matches:
            primary = max(case_matches, key=lambda c: SEVERITY_RANK.get(c["severity"], 0))
            severity = primary["severity"]
            color = primary["severity_color"]
            evidence_status = primary["evidence_status"]
            interaction_type = primary["interaction_type"]
            scientific_explanation = primary["documented_interaction"]
            molecular_mechanism = primary["molecular_mechanism"]
            symptoms = list(primary["symptoms"])
            references = list(primary["references"])
            knowledge_gaps = primary["knowledge_gaps"]
            emergency_warning = primary.get("emergency_warning")
            edge_weight = 4.5 if color == "red" else (3.6 if color == "orange" else 2.8)
        elif twosides_total > 0:
            max_prr = max(s["prr"] for s in twosides_signals)
            max_a = max(s["a_count"] for s in twosides_signals)
            if max_prr >= 8.0 and max_a >= 15 and max_ml_score >= 0.60:
                severity = "Major"
                color = "orange"
                evidence_status = "Potential Interaction (FAERS/TWOSIDES + ML Consensus)"
                edge_weight = 3.4
            elif max_prr >= 2.0:
                severity = "Moderate"
                color = "yellow"
                evidence_status = "FAERS/TWOSIDES Statistical Disproportionality Signal"
                edge_weight = 2.5
            else:
                severity = "No Known Significant Interaction"
                color = "green"
                evidence_status = "Low Disproportionality in TWOSIDES"
                edge_weight = 1.6

            interaction_type = "Observational Pharmacovigilance Signal (TWOSIDES) + Molecular ML Screening"
            scientific_explanation = (
                f"Observed {twosides_total} disproportionate pair-level ADR signal(s) in TWOSIDES "
                f"(highest PRR = {max_prr:.2f}, co-report count A = {max_a}). "
                "TWOSIDES reflects aggregated FAERS reporting rather than proven clinical causality; "
                "specific PK/PD mechanism is not established in the curated clinical library."
            )
            molecular_mechanism = {
                "adme_stage": "Unestablished in Curated Clinical Library",
                "enzyme_pathway": "Mechanistic CYP/transporter pathway not confirmed from curated case studies.",
                "pharmacodynamics": "Use Pairwise TreeSHAP / GNN Atom Attribution (Tab 04) to inspect structural features driving ML score.",
                "covalent_bond_formed": False,
                "mechanism_note": "Do not assume chemical bonding between co-administered drugs; statistical disproportionality does not prove molecular mechanism.",
            }
            symptoms = [s["adr"] for s in twosides_signals[:6]]
            references = [
                {
                    "source": "Tatonetti Lab TWOSIDES (FAERS)",
                    "citation": f"Local indexed TWOSIDES disproportionality table ({twosides_total} signals with PRR >= 2.0 and A >= 5 for this pair).",
                }
            ]
            knowledge_gaps = (
                "No curated clinical PK/PD mechanism matched this specific pair; prospective controlled clinical evidence "
                "is needed to separate confounding by indication from true drug-drug interaction."
            )
            emergency_warning = (
                "If unexpected severe symptoms (e.g., breathing difficulty, chest pain, severe dizziness, or bleeding) occur, seek urgent medical care."
                if color == "orange"
                else None
            )
        else:
            # No curated study and no TWOSIDES signals -> Insufficient Evidence (grey) or Low ML Signal (green)
            if max_ml_score >= 0.65:
                severity = "Insufficient Evidence"
                color = "grey"
                evidence_status = "Insufficient Clinical/FAERS Evidence (ML Flagged for Research)"
                edge_weight = 2.0
                scientific_explanation = (
                    f"No documented clinical case study or qualifying TWOSIDES signal was found for {pair_label}. "
                    f"Computational models flagged elevated structural association (RF max={top_rf_score:.2f}, GNN max={top_gnn_score:.2f}); "
                    "treated as an unverified research gap rather than an established interaction."
                )
            else:
                severity = "No Known Significant Interaction"
                color = "green"
                evidence_status = "No Significant Documented or Model Signal (Absence of Evidence != Safety)"
                edge_weight = 1.4
                scientific_explanation = (
                    f"No documented clinical interaction or qualifying TWOSIDES disproportionality signal was identified for {pair_label}, "
                    f"and ML combination scores are below high-concern thresholds (RF max={top_rf_score:.2f}, GNN max={top_gnn_score:.2f})."
                )
            molecular_mechanism = {
                "adme_stage": "Unknown / Unestablished",
                "enzyme_pathway": "No documented CYP, transporter, or PD mechanism in curated library.",
                "pharmacodynamics": "Insufficient empirical evidence.",
                "covalent_bond_formed": False,
                "mechanism_note": "No chemical interaction assumed without published evidence.",
            }
            interaction_type = "Insufficient Empirical Evidence / Computational Screening Only"
            symptoms = [p["adr"] for p in (gnn_ranked[:4] if gnn_ranked else rf_ranked[:4])]
            references = [
                {
                    "source": "Local TWOSIDES & Curated Clinical DDI Library",
                    "citation": "0 qualifying TWOSIDES signals (PRR >= 2.0, A >= 5) and no matched curated clinical case study.",
                }
            ]
            knowledge_gaps = (
                f"Clinical and post-marketing evidence for {pair_label} is limited or absent in the local dataset; "
                "pharmacovigilance studies are needed before ruling out rare or patient-specific risks."
            )
            emergency_warning = None

        # Separate symptoms: Individual vs Combination vs Underlying Condition overlap
        indiv_union = node_symptom_sets[d_a["drug_id"]] | node_symptom_sets[d_b["drug_id"]]
        combo_only_symptoms = [s for s in symptoms if s not in indiv_union]
        shared_with_indiv = [s for s in symptoms if s in indiv_union]
        condition_notes = [
            {"symptom": s, "note": CONDITION_OVERLAP_TERMS[s]}
            for s in symptoms
            if s in CONDITION_OVERLAP_TERMS
        ]

        for sym in symptoms:
            symptom_to_pairs[sym].append(pair_label)

        edges.append(
            {
                "id": f"{d_a['drug_id']}--{d_b['drug_id']}",
                "source": d_a["drug_id"],
                "target": d_b["drug_id"],
                "drug_a": {"drug_id": d_a["drug_id"], "drug_name": d_a["drug_name"], "smiles": d_a["smiles"]},
                "drug_b": {"drug_id": d_b["drug_id"], "drug_name": d_b["drug_name"], "smiles": d_b["smiles"]},
                "severity": severity,
                "color": color,
                "weight": edge_weight,
                "evidence_status": evidence_status,
                "interaction_type": interaction_type,
                "scientific_explanation": scientific_explanation,
                "molecular_mechanism": molecular_mechanism,
                "symptoms": symptoms,
                "symptom_breakdown": {
                    "combination_associated": combo_only_symptoms if combo_only_symptoms else symptoms,
                    "also_seen_individually": shared_with_indiv,
                    "underlying_condition_overlap": condition_notes,
                    "individual_variability_note": "Not every patient experiences these symptoms; onset and severity depend on dose, timing, genetics, and organ function.",
                },
                "twosides_observed_count": twosides_total,
                "twosides_top_signals": twosides_signals[:8],
                "ml_predictions": {
                    "random_forest_top": rf_ranked[:8],
                    "gnn_top": gnn_ranked[:8],
                },
                "references": references,
                "knowledge_gaps": knowledge_gaps,
                "emergency_warning": emergency_warning,
            }
        )

    # Update node severity summaries from incident edges
    node_by_id = {n["id"]: n for n in node_profiles}
    for edge in edges:
        rank = SEVERITY_RANK.get(edge["severity"], 0)
        for nid in (edge["source"], edge["target"]):
            node = node_by_id[nid]
            if rank > SEVERITY_RANK.get(node["max_edge_severity"], -1):
                node["max_edge_severity"] = edge["severity"]
                node["max_edge_color"] = edge["color"]
            if edge["color"] in {"red", "orange", "yellow"}:
                node["attention_edge_count"] += 1

    # 3. Multi-drug (3+ drugs) compounding pattern detection
    names_lower = [d["drug_name"].lower() for d in drugs]
    multi_drug_alerts: list[dict[str, Any]] = []
    for pat in knowledge.get("multi_drug_patterns", []):
        if "required_groups" in pat:
            matched_drugs = []
            all_groups_hit = True
            for grp in pat["required_groups"]:
                hit = next((d["drug_name"] for d in drugs if any(g in d["drug_name"].lower() for g in grp)), None)
                if hit:
                    matched_drugs.append(hit)
                else:
                    all_groups_hit = False
                    break
            if all_groups_hit:
                multi_drug_alerts.append(
                    {
                        "name": pat["name"],
                        "matched_drugs": matched_drugs,
                        "severity": pat["severity"],
                        "color": pat["severity_color"],
                        "mechanism": pat["mechanism"],
                        "symptoms": pat["symptoms"],
                    }
                )
        elif "drug_pool" in pat:
            matched_drugs = [d["drug_name"] for d in drugs if any(k in d["drug_name"].lower() for k in pat["drug_pool"])]
            min_m = int(pat.get("min_matches", 2))
            if len(matched_drugs) >= min_m and len(drugs) >= 3:
                multi_drug_alerts.append(
                    {
                        "name": pat["name"],
                        "matched_drugs": matched_drugs,
                        "severity": pat["severity"],
                        "color": pat["severity_color"],
                        "mechanism": pat["mechanism"],
                        "symptoms": pat["symptoms"],
                    }
                )

    compounding_symptoms = [
        {"symptom": sym, "pair_count": len(pair_list), "pairs": pair_list}
        for sym, pair_list in sorted(symptom_to_pairs.items(), key=lambda kv: len(kv[1]), reverse=True)
        if len(pair_list) >= 2
    ]

    highest_edge = max(edges, key=lambda e: SEVERITY_RANK.get(e["severity"], 0))
    patient_advisories = _evaluate_patient_context(drugs, edges, patient_context)

    severity_counts = Counter(e["severity"] for e in edges)
    return {
        "drug_count": len(drugs),
        "pair_count": len(edges),
        "highest_severity_pair": {
            "pair": f"{highest_edge['drug_a']['drug_name']} + {highest_edge['drug_b']['drug_name']}",
            "severity": highest_edge["severity"],
            "color": highest_edge["color"],
            "emergency_warning": highest_edge["emergency_warning"],
        },
        "severity_distribution": dict(severity_counts),
        "network": {
            "nodes": node_profiles,
            "edges": edges,
        },
        "multi_drug_analysis": {
            "is_multi_drug": len(drugs) >= 3,
            "compounding_patterns": multi_drug_alerts,
            "overlapping_symptoms_across_pairs": compounding_symptoms,
            "summary": (
                f"Evaluated {len(edges)} pairwise interactions across {len(drugs)} medicines; "
                f"detected {len(multi_drug_alerts)} multi-drug compounding pattern(s) and "
                f"{len(compounding_symptoms)} overlapping symptom cluster(s)."
                if len(drugs) >= 3
                else f"Evaluated pairwise interaction between {drugs[0]['drug_name']} and {drugs[1]['drug_name']}."
            ),
        },
        "patient_context_advisories": patient_advisories,
        "patient_uncertainty_notice": (
            "Individual drug response varies with age, genetics, organ function, comorbidities, and co-medications. "
            "Aggregated FAERS/TWOSIDES signals and ML predictions are decision-support indicators, not guaranteed patient outcomes."
        ),
        "safety_disclaimer": (
            "Research & educational decision-support only. Never start, stop, or change prescribed medications without "
            "consulting a qualified physician or pharmacist. Absence of a recorded interaction does not prove safety."
        ),
    }

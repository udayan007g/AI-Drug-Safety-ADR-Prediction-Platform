"""Unit tests for RDKit molecular validation and Morgan fingerprint featurization."""

import numpy as np
import pytest

from src.features import (
    MORGAN_NBITS,
    PAIR_NBITS,
    canonicalize_smiles,
    get_morgan_bit_environments,
    is_valid_smiles,
    pair_smiles_to_morgan_fp,
    smiles_to_morgan_fp,
    validate_and_parse_smiles,
)

ASPIRIN_SMILES = "CC(=O)OC1=CC=CC=C1C(=O)O"
CAFFEINE_SMILES = "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"


def test_smiles_validation():
    mol = validate_and_parse_smiles(ASPIRIN_SMILES)
    assert mol.GetNumAtoms() > 0
    assert is_valid_smiles(ASPIRIN_SMILES)
    assert canonicalize_smiles("O=C(O)c1ccccc1OC(C)=O") == canonicalize_smiles(ASPIRIN_SMILES)

    for bad in ["", "   ", "INVALID_SMILES_123", "C(C)(C", None]:
        assert not is_valid_smiles(bad)
        with pytest.raises(ValueError):
            validate_and_parse_smiles(bad)  # type: ignore[arg-type]


def test_morgan_1024_and_pair_2048_order_preserved():
    fp_a = smiles_to_morgan_fp(ASPIRIN_SMILES)
    fp_b = smiles_to_morgan_fp(CAFFEINE_SMILES)
    assert fp_a.shape == (MORGAN_NBITS,)
    assert fp_b.shape == (MORGAN_NBITS,)
    assert set(np.unique(fp_a)).issubset({0, 1})

    pair_ab = pair_smiles_to_morgan_fp(ASPIRIN_SMILES, CAFFEINE_SMILES)
    pair_ba = pair_smiles_to_morgan_fp(CAFFEINE_SMILES, ASPIRIN_SMILES)
    assert pair_ab.shape == (PAIR_NBITS,)
    assert np.array_equal(pair_ab[:MORGAN_NBITS], fp_a)
    assert np.array_equal(pair_ab[MORGAN_NBITS:], fp_b)
    assert np.array_equal(pair_ba[:MORGAN_NBITS], fp_b)
    assert np.array_equal(pair_ba[MORGAN_NBITS:], fp_a)


def test_bit_environment_extraction():
    envs = get_morgan_bit_environments(ASPIRIN_SMILES, [11, 0])
    assert envs[11]["bit_present"] is True
    assert len(envs[11]["candidate_substructures"]) >= 1
    assert "note" in envs[11]
    assert envs[0]["bit_present"] is False
    assert envs[0]["candidate_substructures"] == []

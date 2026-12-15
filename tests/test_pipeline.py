"""pytest suite for the Zero-Day Severity pipeline.

Run from the repo root:
    pytest tests/ -v

Requires that the notebook has been executed at least once so that
`outputs/severity_predictor.joblib` and the frozen split CSVs exist.
"""
import json
import joblib
import numpy as np
import pandas as pd
import pytest
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "outputs"


# ── Module-level fixtures (loaded once per test session) ────────────────────
@pytest.fixture(scope="session")
def predictor():
    return joblib.load(OUT / "severity_predictor.joblib")


@pytest.fixture(scope="session")
def test_df():
    return pd.read_csv(OUT / "zdi_test.csv")


@pytest.fixture(scope="session")
def classes(predictor):
    return list(predictor.label_encoder.classes_)


# ── Cleaning function ──────────────────────────────────────────────────────
def test_clean_text_lowercases_and_strips_ids(predictor):
    out = predictor._clean_text("Vendor pushed CVE-2024-12345 fix for ZDI-24-100!!!")
    assert out == out.lower()
    assert "cve-2024-12345" not in out
    assert "zdi-24-100" not in out
    assert "!!!" not in out


def test_clean_text_handles_none(predictor):
    assert predictor._clean_text(None) == ""
    assert predictor._clean_text(np.nan) == ""


# ── Predictor contract ─────────────────────────────────────────────────────
def test_predict_returns_string_label(predictor, classes):
    out = predictor.predict([{
        "Description":        "Stack buffer overflow lets remote attacker execute code.",
        "AFFECTED VENDOR(S)": "Cisco",
        "PUBLISHED":          "2024-01-01",
    }])
    assert isinstance(out[0], str)
    assert out[0] in classes


def test_predict_proba_rows_sum_to_one(predictor, test_df):
    proba = predictor.predict_proba(test_df.head(5).to_dict(orient="records"))
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)


def test_predictor_is_idempotent(predictor):
    inp = [{
        "Description":        "SQL injection in login endpoint allows authentication bypass.",
        "AFFECTED VENDOR(S)": "Oracle",
        "PUBLISHED":          "2024-06-01",
    }]
    a = predictor.predict(inp)[0]
    b = predictor.predict(inp)[0]
    assert a == b


def test_batch_prediction_shape(predictor, test_df):
    n = 10
    out = predictor.predict(test_df.head(n).to_dict(orient="records"))
    assert len(out) == n


def test_explanation_returns_top_features(predictor):
    expl = predictor.explain([{
        "Description":        "Use-after-free allows remote code execution.",
        "AFFECTED VENDOR(S)": "Adobe",
        "PUBLISHED":          "2024-08-15",
    }], top_k=5)[0]
    assert "prediction" in expl
    assert "confidence" in expl
    assert "top_features" in expl
    assert len(expl["top_features"]) == 5


def test_explanation_depends_on_the_advisory(predictor):
    # Regression: a single advisory used to be its own SHAP background, so every
    # value was 0 and all advisories got the same alphabetical "top features".
    xss, overread = (predictor.explain([{
        "Description":        text,
        "AFFECTED VENDOR(S)": "Adobe",
        "PUBLISHED":          "2024-03-15",
    }], top_k=5)[0]["top_features"] for text in (
        "Cross-Site Scripting Vulnerability",
        "Out-Of-Bounds Read Information Disclosure Vulnerability",
    ))
    assert xss != overread
    assert any("xss" in f or "scripting" in f or "site" in f for f in xss)


# ── Saved artifacts ────────────────────────────────────────────────────────
def test_no_description_is_shared_between_splits():
    # Regression: identical descriptions in train and test inflated the scores.
    train, val, test = (set(pd.read_csv(OUT / f"zdi_{s}.csv")["description_clean"])
                        for s in ("train", "val", "test"))
    assert not (train & val or train & test or val & test)


def test_phase4_summary_exists():
    p = OUT / "phase4_summary.json"
    assert p.exists()
    summary = json.loads(p.read_text())
    assert "best_model" in summary
    assert "test" in summary
    assert "f1_macro_ci95" in summary["test"]
# Zero-Day Vulnerability Severity Prediction

**Authors:** Mohamed Ali Azouzi · Omar Allani
**Supervisor:** Prof. Salem Trabelsi

End-to-end machine-learning pipeline that predicts the **CVSS severity class**
(Critical / High / Medium / Low) of a vulnerability advisory **from its
description and metadata only** — i.e., before the official CVSS score has been
assigned. Built on the ZDI 2024 disclosure dataset.

---

## 1. Headline results

| Stage | Test Accuracy | Macro F1 |
|---|---|---|
| Text-only TF-IDF (Exp 3) | ~0.83 | ~0.55 |
| **Dual-input** (text + metadata, Exp 2) | **~0.91** | **~0.73** |
| Full features (with CVSS — leakage upper bound, Exp 1) | ~1.00 | ~1.00 |

Bootstrap 95 % CI on test (no-CVSS, tuned model) reported in
`outputs/phase4_summary.json`.

## 2. What's inside

- `notebook.ipynb` — single notebook covering Phases 0 → 9 of the project plan.
- `severity_predictor.py` — `SeverityPredictor` class (cleaning + preprocessor
  + model + label encoder bundled into one `joblib`-able object).
- `app.py` — Streamlit demo. Paste an advisory → predicted severity +
  probabilities + top SHAP features.
- `tests/test_pipeline.py` — `pytest` test suite for the cleaning function,
  preprocessor shape contract, model output, and predictor idempotency.
- `outputs/` — every saved model, every metric, every plot.

## 3. Quickstart

```bash
git clone <repo-url>
cd zdi-severity-predictor
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Drop your CSV here:
mkdir -p data && cp <path>/zdi_2024.csv data/

# Run the full pipeline end-to-end:
jupyter nbconvert --to notebook --execute notebook.ipynb \
    --output notebook_executed.ipynb

# Launch the demo:
streamlit run app.py
```

## 4. Pipeline at a glance

```text
raw CSV  →  EDA / cleaning  →  feature engineering  →  stratified 70/15/15 split
        →  ColumnTransformer (TF-IDF + OneHot + RobustScaler)
        →  benchmark 9 sklearn models (3 experiments)
        →  RandomizedSearchCV + Optuna tuning  →  pick winner on validation
        →  bootstrap 95 % CIs on test
        →  XAI: SHAP + LIME + PDP + Permutation Importance
        →  bundle into SeverityPredictor → save artifacts
        →  Streamlit demo  →  this README
```

## 5. Reproducibility

- Global seed `RNG = 42` propagated through every split, CV fold, and search.
- All splits are saved as CSVs in `outputs/` so the **exact** train/val/test
  rows can be replayed in any future analysis.
- The `severity_predictor.joblib` contains the preprocessor *and* the model in
  one object — no risk of mixing versions.

## 6. Running the tests

```bash
pytest tests/ -v
```

## 7. Citation

```bibtex
@misc{zdi-severity-2024,
  author = {Azouzi, Mohamed Ali and Allani, Omar},
  title  = {Zero-Day Vulnerability Severity Prediction with a Dual-Input Architecture},
  year   = {2024},
  note   = {Supervisor: Prof. Salem Trabelsi}
}
```

## 8. License

For academic use. See `LICENSE` (TBD).

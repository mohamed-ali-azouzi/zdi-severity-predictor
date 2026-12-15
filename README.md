# Zero-Day Vulnerability Severity Prediction

**Live demo:** https://zdi-severity-predictor.streamlit.app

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
| Text-only TF-IDF (Exp 3, best: Gradient Boosting) | 0.898 | 0.783 |
| **Dual-input** (text + metadata, Exp 2, best: linear SVM) | **0.932** | **0.849** |
| Dual-input, tuned on validation — the model in the demo | 0.898 | 0.748 |
| Full features (with CVSS — leakage upper bound, Exp 1) | 1.000 | 1.000 |

Always answering *High* would already score 0.729 accuracy, so macro F1 is the
number to watch. The test set has only 59 advisories, so the uncertainty is
wide: the demo model's bootstrap 95 % CI is 0.81–0.97 for accuracy and
0.47–0.92 for macro F1 (`outputs/phase4_summary.json`). It finds only 2 of the
5 *Critical* test advisories, so do not rely on it alone for triage.

ZDI often reuses the same description for several advisories. The split keeps
identical descriptions together, so no test description was seen in training.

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
git clone https://github.com/mohamed-ali-azouzi/zdi-severity-predictor.git
cd zdi-severity-predictor
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Launch the demo (the trained model is included):
streamlit run app.py

# Optional: re-run the full pipeline (the dataset is included in data/).
# This regenerates everything in outputs/.
jupyter nbconvert --to notebook --execute notebook.ipynb \
    --output notebook_executed.ipynb
```

## 4. Pipeline at a glance

```text
raw CSV  →  EDA / cleaning  →  feature engineering  →  stratified, grouped ~70/15/15 split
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

"""
SeverityPredictor — end-to-end inference object for the ZDI pipeline.

Bundles cleaning, feature engineering, the fitted preprocessor, the trained
model, and the label encoder behind a single sklearn-compatible API:

    >>> import joblib
    >>> p = joblib.load("outputs/severity_predictor.joblib")
    >>> p.predict([{"Description": "...", "AFFECTED VENDOR(S)": "Adobe", "PUBLISHED": "2024-08-15"}])
    array(['Critical'], dtype=object)
    >>> p.predict_proba([...])           # rows sum to 1
    >>> p.explain([...], top_k=5)        # top SHAP contributors

This file lives at the repo root so pickle can resolve the class from any
process — pytest, Streamlit, or an external script.
"""
import re
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin


class SeverityPredictor(BaseEstimator, ClassifierMixin):
    """End-to-end inference: raw advisory dict → severity label + SHAP rationale."""

    def __init__(self, preprocessor, model, label_encoder, keywords):
        self.preprocessor = preprocessor
        self.model = model
        self.label_encoder = label_encoder
        self.keywords = keywords

    # ── Text cleaning (must mirror notebook §6 exactly) ─────────────────────
    @staticmethod
    def _clean_text(s):
        if pd.isna(s) or s is None:
            return ""
        s = str(s).lower()
        s = re.sub(r"\bzdi-\d{2}-\d+\b", " ", s)
        s = re.sub(r"\bzdi-can-\d+\b", " ", s)
        s = re.sub(r"\bcve-\d{4}-\d+\b", " ", s)
        s = re.sub(r"[^a-z0-9]+", " ", s)
        return re.sub(r"\s+", " ", s).strip()

    # ── Feature engineering (must mirror notebook §6 exactly) ───────────────
    def _engineer(self, df):
        df = df.copy()
        df["description_clean"] = df["Description"].apply(self._clean_text)
        df["vendor_norm"] = df["AFFECTED VENDOR(S)"].astype(str).str.strip().str.lower()
        df["PUBLISHED"] = pd.to_datetime(df["PUBLISHED"], errors="coerce")
        df["published_year"] = df["PUBLISHED"].dt.year
        df["published_month"] = df["PUBLISHED"].dt.month
        df["description_len_words"] = df["description_clean"].str.split().str.len()
        for col, pattern in self.keywords.items():
            df[col] = df["description_clean"].str.contains(pattern, regex=True).astype(int)
        return df

    def fit(self, X, y=None):
        # Pipeline is fitted in the notebook; nothing to fit at inference time.
        return self

    def predict(self, X_raw):
        X = self._engineer(pd.DataFrame(X_raw))
        Xt = self.preprocessor.transform(X)
        return self.label_encoder.inverse_transform(self.model.predict(Xt))

    def predict_proba(self, X_raw):
        X = self._engineer(pd.DataFrame(X_raw))
        Xt = self.preprocessor.transform(X)
        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(Xt)
        # Fallback for SVC without probability=True: softmax over decision_function
        df = self.model.decision_function(Xt)
        e = np.exp(df - df.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    def explain(self, X_raw, top_k=5):
        """Return the top-k SHAP-magnitude contributors per record."""
        import shap   # imported lazily so plain prediction has no SHAP cost
        from sklearn.ensemble import GradientBoostingClassifier

        X = self._engineer(pd.DataFrame(X_raw))
        Xt = self.preprocessor.transform(X).toarray()
        proba = self.predict_proba(X_raw)
        labels = self.label_encoder.inverse_transform(proba.argmax(axis=1))
        top_class = proba.argmax(axis=1)
        if isinstance(self.model, GradientBoostingClassifier) and self.model.estimators_.shape[1] > 1:
            # TreeExplainer rejects multiclass GBMs, but each class score is just a
            # sum of regression trees, so exact SHAP values are the sum over them.
            sv = np.zeros((*Xt.shape, proba.shape[1]))
            for k in np.unique(top_class):
                sv[:, :, k] = self.model.learning_rate * sum(
                    shap.TreeExplainer(tree).shap_values(Xt)
                    for tree in self.model.estimators_[:, k]
                )
        elif hasattr(self.model, "feature_importances_"):
            sv = shap.TreeExplainer(self.model).shap_values(Xt)
        else:
            # Baseline = no tokens, no vendor, median metadata. Never use Xt itself:
            # a record compared with itself has all-zero SHAP values.
            sv = shap.KernelExplainer(
                self.model.predict_proba, np.zeros((1, Xt.shape[1]))
            ).shap_values(Xt)
        feature_names = self.preprocessor.get_feature_names_out()

        out = []
        for i, lbl in enumerate(labels):
            cls_idx = int(top_class[i])
            sv_i = sv[cls_idx][i] if isinstance(sv, list) else sv[i, :, cls_idx]
            top = (pd.Series(sv_i, index=feature_names)
                     .abs().sort_values(ascending=False).head(top_k).index.tolist())
            out.append({"prediction": lbl,
                        "confidence": float(proba[i].max()),
                        "top_features": top})
        return out
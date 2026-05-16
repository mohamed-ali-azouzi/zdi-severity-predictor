
"""Streamlit demo for the Zero-Day Severity Predictor.

Run locally:
    streamlit run app.py

Loads:
    outputs/severity_predictor.joblib   (the SeverityPredictor from §32)
    outputs/zdi_train.csv               (vendor list for the dropdown)
"""
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from severity_predictor import SeverityPredictor   # noqa: F401  (pickle resolution)

# ── Page config ───────────────────────────────────────────────────────────
st.set_page_config(page_title="ZDI Severity Predictor", page_icon="🛡️", layout="wide")

# ── Load artifacts (cached) ───────────────────────────────────────────────
@st.cache_resource
def load_predictor():
    return joblib.load("outputs/severity_predictor.joblib")

@st.cache_data
def load_vendor_list():
    df = pd.read_csv("outputs/zdi_train.csv")
    return sorted(df["vendor_norm"].dropna().unique().tolist())

predictor = load_predictor()
vendors   = load_vendor_list()

PALETTE = {"Critical": "#d32f2f", "High": "#f57c00",
           "Medium":   "#fbc02d", "Low":  "#388e3c"}

# ── Header ────────────────────────────────────────────────────────────────
st.title("🛡️ Zero-Day Vulnerability Severity Predictor")
st.caption("Mohamed Ali Azouzi & Omar Allani — supervised by Prof. Salem Trabelsi")
st.markdown(
    "Paste a vulnerability description below and the model will predict its "
    "**CVSS severity class** *without* needing the CVSS score itself — exactly "
    "the situation a security analyst faces when triaging a fresh disclosure."
)

# ── Input form ────────────────────────────────────────────────────────────
left, right = st.columns([2, 1])

with left:
    description = st.text_area(
        "Vulnerability description",
        height=180,
        value=("Use-after-free vulnerability in the rendering engine allows "
               "a remote unauthenticated attacker to execute arbitrary code "
               "by convincing a user to visit a crafted page."),
    )

with right:
    vendor = st.selectbox("Affected vendor", options=vendors,
                          index=vendors.index("adobe") if "adobe" in vendors else 0)
    published = st.date_input("Published date", value=pd.Timestamp("2024-08-15"))
    top_k = st.slider("Top features to display", 3, 10, 5)

# ── Predict ───────────────────────────────────────────────────────────────
if st.button("🔍 Predict severity", type="primary", use_container_width=True):
    advisory = [{
        "Description":        description,
        "AFFECTED VENDOR(S)": vendor,
        "PUBLISHED":          str(published),
    }]

    pred  = predictor.predict(advisory)[0]
    proba = predictor.predict_proba(advisory)[0]
    expl  = predictor.explain(advisory, top_k=top_k)[0]
    classes = list(predictor.label_encoder.classes_)

    # ── Headline severity badge ──
    color = PALETTE.get(pred, "#607d8b")
    st.markdown(
        f"<div style='padding:1rem;border-radius:8px;background:{color};"
        f"color:white;text-align:center;font-size:1.6rem;font-weight:700;'>"
        f"Predicted severity: {pred}<br>"
        f"<span style='font-size:1rem;font-weight:400;'>"
        f"confidence: {proba.max():.1%}</span></div>",
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Class probabilities")
        proba_df = pd.DataFrame({"class": classes, "probability": proba})
        proba_df["colour"] = proba_df["class"].map(PALETTE)
        st.bar_chart(proba_df.set_index("class")["probability"])

    with c2:
        st.subheader("Top contributing features")
        st.markdown("<br>".join(
            f"<code>{f}</code>" for f in expl["top_features"]
        ), unsafe_allow_html=True)
        st.caption("Computed via SHAP (TreeExplainer) on the predicted class.")

    with st.expander("Show raw JSON output"):
        st.json({
            "prediction":   pred,
            "confidence":   float(proba.max()),
            "probabilities": dict(zip(classes, [float(x) for x in proba])),
            "top_features":  expl["top_features"],
        })

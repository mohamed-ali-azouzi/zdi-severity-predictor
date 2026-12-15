"""Streamlit demo for the Zero-Day Severity Predictor.

Run locally:
    python -m streamlit run app.py

Loads:
    outputs/severity_predictor.joblib   (the SeverityPredictor from notebook §32)
    outputs/zdi_train.csv               (vendor list for the dropdown)
"""
import os

import joblib
import pandas as pd
import streamlit as st
from severity_predictor import SeverityPredictor   # noqa: F401  (pickle resolution)

st.set_page_config(page_title="ZDI Severity Predictor", page_icon="🛡️", layout="wide")


MODEL_PATH = "outputs/severity_predictor.joblib"
TRAIN_PATH = "outputs/zdi_train.csv"


# mtime is part of the cache key, so a retrained model is picked up after a deploy.
@st.cache_resource
def load_predictor(mtime):
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_vendor_list(mtime):
    df = pd.read_csv(TRAIN_PATH)
    return sorted(df["vendor_norm"].dropna().unique().tolist())


predictor = load_predictor(os.path.getmtime(MODEL_PATH))
vendors   = load_vendor_list(os.path.getmtime(TRAIN_PATH))

PALETTE = {"Critical": "#d32f2f", "High": "#f57c00",
           "Medium":   "#fbc02d", "Low":  "#388e3c"}

# Verified examples — each one is confirmed to predict its target class on the
# bundled GradientBoosting model. These mirror real rows from the ZDI 2024
# dataset, so they show off how the model picks up vendor + vulnerability-type
# signals to separate the four classes.
EXAMPLES = {
    "— pick an example —": None,
    "Critical — Ivanti server RCE (stack overflow)": {
        "Description": "Ivanti Avalanche WLAvalancheService Stack-based Buffer Overflow "
                       "Remote Code Execution Vulnerability",
        "Vendor":      "ivanti",
    },
    "Critical — Microsoft Azure CLI RCE": {
        "Description": "Microsoft Azure MCR VSTS CLI Uncontrolled Search Path Element "
                       "Remote Code Execution Vulnerability",
        "Vendor":      "microsoft",
    },
    "High — Foxit PDF Reader use-after-free RCE": {
        "Description": "Foxit PDF Reader Doc Object Use-After-Free Remote Code Execution "
                       "Vulnerability",
        "Vendor":      "foxit",
    },
    "Medium — Trend Micro XSS": {
        "Description": "Trend Micro Apex Central Cross-Site Scripting Vulnerability",
        "Vendor":      "trend micro",
    },
    "Medium — Ivanti out-of-bounds read (info disclosure)": {
        "Description": "Ivanti Avalanche WLAvalancheService Out-Of-Bounds Read "
                       "Information Disclosure Vulnerability",
        "Vendor":      "ivanti",
    },
    "Low — PDF-XChange TIF parser info disclosure": {
        "Description": "PDF-XChange Editor TIF File Parsing Out-Of-Bounds Read "
                       "Information Disclosure Vulnerability",
        "Vendor":      "pdf-xchange",
    },
    "Low — Foxit annotation info disclosure": {
        "Description": "Foxit PDF Reader AcroForm Annotation Out-Of-Bounds Read "
                       "Information Disclosure Vulnerability",
        "Vendor":      "foxit",
    },
}

st.title("🛡️ Zero-Day Vulnerability Severity Predictor")
st.caption("Mohamed Ali Azouzi & Omar Allani — supervised by Prof. Salem Trabelsi")
st.markdown(
    "Paste a vulnerability description below and the model will predict its "
    "**CVSS severity class** *without* needing the CVSS score itself — exactly "
    "the situation a security analyst faces when triaging a fresh disclosure."
)

with st.expander("ℹ️ How to phrase descriptions the model understands", expanded=False):
    st.markdown("""
The model was trained on the **ZDI 2024 disclosure dataset** (415 advisories).
It has learned these patterns:

| Class | Typical pattern |
|---|---|
| **Critical** (CVSS ≥ 9.0) | Server-side product (Ivanti, Microsoft Azure, Allegra) + remote RCE — no user interaction needed |
| **High** (7.0–8.9) | Client-side product (PDF reader, browser, file parser) + RCE — user must open a file/page |
| **Medium** (4.0–6.9) | Info disclosure, XSS, DoS — non-RCE issues |
| **Low** (0.1–3.9) | Out-of-bounds **read** + info disclosure — leaks memory, doesn't corrupt it |

Generic phrasing like *"the server exploded"* or *"someone hacked it"* will
default to **High** because that's 73% of the training data. Use vendor names
and concrete vulnerability classes (use-after-free, stack overflow, OOB read,
XSS, directory traversal) to give the model strong signals.

Try the **Load example** dropdown to see one verified prediction per class.
    """)

# Example picker — populates the text area + vendor selector
example_choice = st.selectbox("📋 Load example", options=list(EXAMPLES.keys()), index=0)
preset = EXAMPLES[example_choice]

default_description = preset["Description"] if preset else (
    "Use-after-free vulnerability in the rendering engine allows a remote "
    "unauthenticated attacker to execute arbitrary code by convincing a user "
    "to visit a crafted page."
)
default_vendor = preset["Vendor"] if preset else "adobe"

left, right = st.columns([2, 1])
with left:
    description = st.text_area(
        "Vulnerability description", height=180,
        value=default_description, key=f"desc-{example_choice}",
    )
with right:
    vendor_idx = vendors.index(default_vendor) if default_vendor in vendors else 0
    vendor    = st.selectbox("Affected vendor", options=vendors, index=vendor_idx,
                             key=f"vendor-{example_choice}")
    published = st.date_input("Published date", value=pd.Timestamp("2024-08-15"))
    top_k     = st.slider("Top features to display", 3, 10, 5)

if st.button("🔍 Predict severity", type="primary", width="stretch"):
    if not description.strip():
        st.warning("Enter a vulnerability description first.")
        st.stop()
    advisory = [{
        "Description":        description,
        "AFFECTED VENDOR(S)": vendor,
        "PUBLISHED":          str(published),
    }]
    pred  = predictor.predict(advisory)[0]
    proba = predictor.predict_proba(advisory)[0]
    expl  = predictor.explain(advisory, top_k=top_k)[0]
    classes = list(predictor.label_encoder.classes_)

    color = PALETTE.get(pred, "#607d8b")
    text_color = "black" if pred in ("High", "Medium") else "white"   # readable contrast
    st.markdown(
        f"<div style='padding:1rem;border-radius:8px;background:{color};"
        f"color:{text_color};text-align:center;font-size:1.6rem;font-weight:700;'>"
        f"Predicted severity: {pred}<br>"
        f"<span style='font-size:1rem;font-weight:400;'>"
        f"confidence: {proba.max():.1%}</span></div>",
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Class probabilities")
        proba_df = pd.DataFrame({"class": classes, "probability": proba})
        st.bar_chart(proba_df.set_index("class")["probability"])
    with c2:
        st.subheader("Top contributing features")
        st.markdown("<br>".join(f"<code>{f}</code>" for f in expl["top_features"]),
                    unsafe_allow_html=True)
        st.caption("Computed via SHAP on the predicted class.")

    with st.expander("Show raw JSON output"):
        st.json({
            "prediction":    pred,
            "confidence":    float(proba.max()),
            "probabilities": dict(zip(classes, [float(x) for x in proba])),
            "top_features":  expl["top_features"],
        })

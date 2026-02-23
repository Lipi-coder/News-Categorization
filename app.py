import os
import streamlit as st
import pandas as pd
import joblib
import numpy as np
import tempfile
from gtts import gTTS
import pyttsx3


# -------------------------
# SPEECH FUNCTIONS
# -------------------------
def speak_text(text):
    try:
        tts = gTTS(text=text, lang='en', slow=True)
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as fp:
            tts.save(fp.name)
            audio_file = fp.name

        with open(audio_file, "rb") as f:
            audio_bytes = f.read()
        st.audio(audio_bytes, format="audio/mp3")
    except Exception:
        engine = pyttsx3.init()
        engine.say(text)
        engine.runAndWait()


# -------------------------
# CATEGORY MAP
# -------------------------
CATEGORY_MAP = {
    1: "Lifestyle/Society",
    2: "Sports",
    3: "Politics",
    4: "Science/Space",
    5: "Technology",
    6: "Entertainment",
    7: "Business/Finance",
    8: "Health",
    9: "Education",
    10: "Environment"
}

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
TFIDF_PATH = os.path.join(BASE_DIR, "tfidf.pkl")
MLB_PATH = os.path.join(BASE_DIR, "mlb.pkl")


# -------------------------
# STREAMLIT SETUP
# -------------------------
st.set_page_config(page_title="🗞️ Smart Article Classifier", layout="wide")

if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = False

toggle_col, _ = st.columns([1, 5])
with toggle_col:
    st.session_state.dark_mode = st.toggle("🌗 Theme", value=st.session_state.dark_mode)

# Inject body class for theming
if st.session_state.dark_mode:
    st.markdown("<script>document.body.classList.add('dark-mode');</script>", unsafe_allow_html=True)
else:
    st.markdown("<script>document.body.classList.remove('dark-mode');</script>", unsafe_allow_html=True)


# Colors
if st.session_state.dark_mode:
    bg_color = "#101a2f"
    text_color = "#ffffff"
    card_bg = "#1b2028"
else:
    bg_color = "#f2e5ec"
    text_color = "#2c3e50"
    card_bg = "#e2ccdb"


# -------------------------
# GLOBAL CSS (Uploader + Download Button + Expander + Everything)
# -------------------------
st.markdown(
    f"""
    <style>

    .stApp {{
        background-color: {bg_color};
        color: {text_color};
    }}

    h1, h2, h3, h4, h5, h6, p, div, span, label {{
        color: {text_color} !important;
    }}

    .stTextArea textarea {{
        background-color: {card_bg} !important;
        color: {text_color} !important;
        border-radius: 10px;
    }}

    .stTabs [data-baseweb="tab"] {{
        background-color: {card_bg} !important;
        color: {text_color} !important;
        border-radius: 8px;
        padding: 10px;
        font-weight: 600;
    }}

    .stTabs [aria-selected="true"] {{
        background-color: #4D96FF !important;
        color: white !important;
    }}

    .stButton>button {{
        background-color: #4D96FF !important;
        color: white !important;
        border-radius: 10px !important;
        padding: 10px 20px !important;
        font-weight: 600 !important;
    }}

    /* --------------------------------------- */
    /* FILE UPLOADER DROPZONE (light/dark fix) */
    /* --------------------------------------- */

    [data-testid="stFileUploaderDropzone"] {{
        border-radius: 16px !important;
        padding: 20px !important;
        transition: 0.3s ease;
    }}

    /* LIGHT MODE */
    body:not(.dark-mode) [data-testid="stFileUploaderDropzone"] {{
        background-color: #ffffff !important;
        border: 2px dashed #4D96FF !important;
        color: #1a73e8 !important;
    }}

    body:not(.dark-mode) [data-testid="stFileUploaderDropzone"] * {{
        color: #1a73e8 !important;
    }}

    /* DARK MODE */
    body.dark-mode [data-testid="stFileUploaderDropzone"] {{
        background-color: #1b1f27 !important;
        border: 2px dashed #4D96FF55 !important;
        color: #9bb8d4 !important;
    }}

    body.dark-mode [data-testid="stFileUploaderDropzone"] * {{
        color: #9bb8d4 !important;
    }}

    /* ------------------------------------------ */
    /* BROWSE BUTTON (inside uploader)            */
    /* ------------------------------------------ */

    /* LIGHT MODE */
    body:not(.dark-mode) [data-testid="stFileUploaderDropzone"] button {{
        background-color: #4D96FF !important;
        color: white !important;
        padding: 8px 16px !important;
        border-radius: 10px !important;
        border: none !important;
        font-weight: 600 !important;
    }}

    body:not(.dark-mode) [data-testid="stFileUploaderDropzone"] button:hover {{
        background-color: #1a73e8 !important;
    }}

    /* DARK MODE */
    body.dark-mode [data-testid="stFileUploaderDropzone"] button {{
        background-color: #2a2f3c !important;
        color: #9bb8d4 !important;
        padding: 8px 16px !important;
        border-radius: 10px !important;
        border: 1px solid #4D96FF55 !important;
        font-weight: 600 !important;
    }}

    body.dark-mode [data-testid="stFileUploaderDropzone"] button:hover {{
        background-color: #3a4254 !important;
    }}

    /* ------------------------------------------ */
    /* DOWNLOAD BUTTON (Matches Browse Button)    */
    /* ------------------------------------------ */

    /* LIGHT MODE */
    body:not(.dark-mode) [data-testid="stDownloadButton"] button {{
        background-color: #4D96FF !important;
        color: white !important;
        border-radius: 10px !important;
        padding: 10px 20px !important;
        border: none !important;
        font-weight: 600 !important;
    }}

    body:not(.dark-mode) [data-testid="stDownloadButton"] button:hover {{
        background-color: #1a73e8 !important;
    }}

    /* DARK MODE */
    body.dark-mode [data-testid="stDownloadButton"] button {{
        background-color: #2a2f3c !important;
        color: #9bb8d4 !important;
        border-radius: 10px !important;
        border: 1px solid #4D96FF55 !important;
        padding: 10px 20px !important;
        font-weight: 600 !important;
    }}

    body.dark-mode [data-testid="stDownloadButton"] button:hover {{
        background-color: #3a4254 !important;
    }}

    /* ------------------------------------------ */
    /* EXPANDER HEADER STYLE                      */
    /* ------------------------------------------ */

    /* LIGHT MODE */
    body:not(.dark-mode) .streamlit-expanderHeader {{
        background-color: #ffffff !important;
        border: 2px solid #4D96FF !important;
        color: #1a73e8 !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
    }}

    /* DARK MODE */
    body.dark-mode .streamlit-expanderHeader {{
        background-color: #1b1f27 !important;
        border: 1px solid #4D96FF55 !important;
        color: #9bb8d4 !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
    }}

    </style>
    """,
    unsafe_allow_html=True
)


# -------------------------
# UI
# -------------------------
st.title("📰 Smart Article Classifier")
st.caption("Predict article categories using NLP — with visuals & voice output.")


# -------------------------
# LOAD MODEL
# -------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    tfidf = joblib.load(TFIDF_PATH)
    mlb = joblib.load(MLB_PATH) if os.path.exists(MLB_PATH) else None
    return model, tfidf, mlb


model, tfidf, mlb = load_artifacts()
multilabel = mlb is not None


def label_to_index_single(label):
    try:
        return list(model.classes_).index(label) + 1
    except:
        return ""


def labels_to_indices_multilabel(lbls):
    try:
        classes = list(mlb.classes_)
        return ";".join(str(classes.index(l) + 1) for l in lbls)
    except:
        return ""


# -------------------------
# TABS
# -------------------------
tab1, tab2 = st.tabs(["📝 Single Prediction", "📂 Batch Prediction"])


# -------------------------
# TAB 1 — SINGLE
# -------------------------
with tab1:
    st.subheader("Classify a Single Article")

    text = st.text_area("Enter your article text here:", height=180)

    if st.button("🔍 Predict Category", use_container_width=True):
        if not text.strip():
            st.warning("Please enter text.")
        else:
            X = tfidf.transform([text])

            if multilabel:
                pred_bin = model.predict(X)
                labels = mlb.inverse_transform(pred_bin)
                readable = ", ".join(labels[0])
                st.success(f"Labels: {readable}")
            else:
                pred_label = model.predict(X)[0]
                idx = label_to_index_single(pred_label)
                cat = CATEGORY_MAP.get(idx, "Unknown")

                st.success(f"Predicted Label: {pred_label}")
                st.info(f"Category: {cat}")

                speak_text(f"The predicted category is {cat}")


# -------------------------
# TAB 2 — BATCH
# -------------------------
with tab2:
    st.subheader("Batch Prediction From CSV")
    st.markdown("Upload a CSV containing a **Description** column:")

    uploaded = st.file_uploader("Upload your CSV file", type=["csv"])

    if uploaded:
        df = pd.read_csv(uploaded)
        st.write("Preview:")
        st.dataframe(df.head())

        if "Description" not in df.columns:
            st.error("Your CSV must include a column named 'Description'.")
        else:
            if st.button("🚀 Run Batch Prediction", use_container_width=True):
                texts = df["Description"].astype(str).tolist()
                X = tfidf.transform(texts)

                if multilabel:
                    preds = model.predict(X)
                    labels = mlb.inverse_transform(preds)
                    df["Predicted_Label"] = [";".join(l) for l in labels]
                    df["Class_Index"] = [labels_to_indices_multilabel(l) for l in labels]
                else:
                    preds = model.predict(X)
                    df["Predicted_Label"] = preds
                    classes = list(model.classes_)
                    class_map = {label: i + 1 for i, label in enumerate(classes)}
                    df["Class_Index"] = df["Predicted_Label"].map(class_map)

                df["Category_Name"] = df["Class_Index"].map(CATEGORY_MAP)

                st.success("Batch prediction completed!")

                # Expander with custom theme
                with st.expander("📊 View First 100 Rows"):
                    st.dataframe(df.head(100))

                # Styled download button
                st.download_button(
                    "💾 Download Predictions CSV",
                    df.to_csv(index=False),
                    "article_predictions.csv",
                    "text/csv",
                    use_container_width=True
                )


# -------------------------
# FOOTER
# -------------------------
st.markdown("---")
st.markdown(
    "<div style='text-align:center; color:grey;'>🧠 Smart Article Classifier — Streamlit + ML</div>",
    unsafe_allow_html=True,
)







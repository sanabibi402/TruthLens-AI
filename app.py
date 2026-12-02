import streamlit as st
import pandas as pd
import re
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

st.set_page_config(page_title="TruthLens AI", page_icon="🔎", layout="wide")

st.markdown("""
<style>
.main {background-color:#f7f9fc;}
.hero {padding:1.4rem 1.6rem;border-radius:18px;background:linear-gradient(120deg,#102a43,#245b83);color:white;margin-bottom:1rem}
.hero h1 {color:white;margin:0;font-size:2.2rem}
.hero p {color:#e2edf7;margin:.45rem 0 0}
.small-note {font-size:.85rem;color:#65758b}
.result {padding:1rem;border-radius:14px;background:#eef4fa;border:1px solid #d7e3ef}
</style>
""", unsafe_allow_html=True)

DATA_PATH = Path(__file__).parent / "data" / "sample_training_data.csv"

@st.cache_resource
def train_demo_model():
    df = pd.read_csv(DATA_PATH)
    model = Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=1, sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))
    ])
    model.fit(df["text"].astype(str), df["label"].astype(str))
    return model, df

model, training_df = train_demo_model()

def simple_signals(text):
    t = text.lower()
    patterns = {
        "Urgency or pressure": r"\b(urgent|immediately|today only|last chance| فوراً|جلدی)\b",
        "Prize or guaranteed reward": r"\b(won|winner|free prize|guaranteed profit|claim reward|انعام|لاٹری)\b",
        "Credential or payment request": r"\b(password|pin|otp|bank details|send money|account number|پاس ورڈ|او ٹی پی)\b",
        "Suspicious link language": r"\b(click here|open this link|verify your account|لنک پر کلک)\b",
    }
    return [name for name, pattern in patterns.items() if re.search(pattern, t)]

st.markdown("""
<div class="hero">
  <h1>🔎 TruthLens AI</h1>
  <p>Multilingual misinformation & online scam screening — BSCS Final Year Project prototype</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("TruthLens AI")
    page = st.radio("Navigate", ["Analyze text", "About & limitations", "Demo dataset"])
    st.divider()
    st.caption("Prototype build 0.1 • Educational research project")
    st.caption("No text is sent to an external AI service by this demo.")

if page == "Analyze text":
    st.subheader("Analyze a message or news claim")
    mode = st.radio("What are you checking?", ["Scam / suspicious message", "News / information claim"], horizontal=True)
    default = ("Congratulations! You won a free prize. Click here now and send your bank password to claim it."
               if mode.startswith("Scam") else
               "A new public university policy has been announced for students.")
    text = st.text_area("Paste text here (English, Urdu or Roman Urdu)", value=default, height=160,
                        placeholder="Paste a message, headline or claim...")
    c1, c2 = st.columns([1, 3])
    with c1:
        analyze = st.button("🔍 Analyze text", type="primary", use_container_width=True)
    with c2:
        st.caption("Tip: Try the example first, then replace it with your own text.")

    if analyze:
        if len(text.strip()) < 8:
            st.warning("Please enter a longer text (at least 8 characters).")
        else:
            pred = model.predict([text])[0]
            probs = model.predict_proba([text])[0]
            confidence = float(max(probs))
            signals = simple_signals(text)
            st.divider()
            st.subheader("Analysis result")
            left, right = st.columns([1, 1])
            with left:
                if pred == "suspicious":
                    st.error("⚠️ Model result: Suspicious pattern")
                else:
                    st.success("✓ Model result: No strong suspicious pattern in this demo model")
                st.metric("Demo model confidence", f"{confidence*100:.1f}%")
            with right:
                st.markdown('<div class="result"><b>What this means</b><br>This is a machine-learning prediction from a tiny demonstration dataset. It is not a fact-check and does not prove that a claim is true or false.</div>', unsafe_allow_html=True)
            st.markdown("**Rule-based indicators**")
            if signals:
                for item in signals:
                    st.write("•", item)
            else:
                st.write("No indicator from the small built-in keyword list was found.")
            st.info("For news claims, verify the claim with multiple reputable independent sources. This prototype does not yet retrieve live evidence.")
            st.caption("The score is model confidence, not the probability that the message is actually false or fraudulent.")

elif page == "About & limitations":
    st.subheader("About this project")
    st.write("TruthLens AI is a prototype for screening suspicious messages and text claims using a TF-IDF character n-gram model and Logistic Regression.")
    st.markdown("""
**Current prototype includes**
- Text input for English, Urdu and Roman Urdu experiments.
- Character n-gram TF-IDF features.
- Logistic Regression classifier.
- Simple keyword indicators.
- Confidence display and clear limitations.

**Not yet implemented**
- A properly validated multilingual research model.
- Screenshot OCR.
- Live fact-checking / evidence retrieval.
- User accounts and persistent database.
- Robust Urdu and Roman Urdu evaluation.

**Research integrity:** The included training examples are hand-written demonstration examples, not a representative research dataset. Do not report their performance as FYP results. Replace them with properly sourced, licensed, labeled datasets and evaluate on a held-out test set.
""")
    st.markdown("**Suggested evaluation:** precision, recall, F1-score, confusion matrix, language-wise results and error analysis.")

else:
    st.subheader("Included demonstration dataset")
    st.warning("These are illustrative training examples created for testing the interface. They are not real verified news records.")
    st.dataframe(training_df, use_container_width=True, hide_index=True)
    st.write(f"Rows: **{len(training_df)}** • Labels: **{', '.join(sorted(training_df['label'].unique()))}**")

st.divider()
st.caption("TruthLens AI • Academic prototype • Always verify important information independently.")

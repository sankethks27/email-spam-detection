from pathlib import Path
import re

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Email Spam Detection",
    page_icon="📧",
    layout="wide",
)

TEXT_ALIASES = {
    "text", "message", "email", "emailtext", "emailcontent",
    "body", "content", "v2", "sms", "mail"
}
LABEL_ALIASES = {
    "label", "category", "type", "class", "target", "spam",
    "v1", "is_spam", "isspam"
}

def norm_name(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())

def find_dataset():
    preferred = [
        ROOT / "data" / "spam.csv",
        ROOT / "data" / "email_spam.csv",
        ROOT / "spam.csv",
        ROOT / "emails.csv",
        ROOT / "data" / "emails.csv",
    ]
    for path in preferred:
        if path.is_file():
            return path

    ignored = {".git", ".venv", "venv", "__pycache__", ".streamlit"}
    for path in ROOT.rglob("*.csv"):
        if any(part in ignored for part in path.parts):
            continue
        if path.name.lower() not in {"sample_submission.csv", "submission.csv"}:
            return path
    return None

def read_csv_robust(path_or_buffer):
    try:
        return pd.read_csv(path_or_buffer, encoding="utf-8")
    except UnicodeDecodeError:
        if hasattr(path_or_buffer, "seek"):
            path_or_buffer.seek(0)
        return pd.read_csv(path_or_buffer, encoding="latin-1")

def find_columns(df):
    normalized = {norm_name(c): c for c in df.columns}
    text_col = next((normalized[x] for x in TEXT_ALIASES if x in normalized), None)
    label_col = next((normalized[x] for x in LABEL_ALIASES if x in normalized and normalized[x] != text_col), None)

    # Fallback: choose the most text-like object column and a different low-cardinality column.
    if text_col is None:
        candidates = [c for c in df.columns if df[c].dtype == "object"]
        if candidates:
            text_col = max(candidates, key=lambda c: df[c].fillna("").astype(str).str.len().mean())

    if label_col is None:
        candidates = [
            c for c in df.columns
            if c != text_col and df[c].nunique(dropna=True) <= 20
        ]
        if candidates:
            label_col = candidates[0]
    return text_col, label_col

def normalize_label(value):
    if pd.isna(value):
        return None
    value_str = str(value).strip().lower()
    spam_values = {"spam", "junk", "1", "true", "yes", "phishing", "malicious"}
    ham_values = {"ham", "not spam", "not_spam", "legitimate", "0", "false", "no", "normal", "safe"}
    if value_str in spam_values:
        return 1
    if value_str in ham_values:
        return 0
    return None

@st.cache_resource(show_spinner="Training the TF-IDF spam classifier...")
def train_model(csv_bytes):
    from io import BytesIO
    data = read_csv_robust(BytesIO(csv_bytes))
    text_col, label_col = find_columns(data)
    if not text_col or not label_col:
        raise ValueError(
            "Could not identify the email-text and spam-label columns. "
            "Expected columns such as 'text'/'label', 'message'/'category', or 'v2'/'v1'."
        )

    frame = data[[text_col, label_col]].copy()
    frame.columns = ["text", "raw_label"]
    frame["text"] = frame["text"].fillna("").astype(str).str.strip()
    frame["label"] = frame["raw_label"].map(normalize_label)
    frame = frame[(frame["text"] != "") & frame["label"].notna()]
    frame["label"] = frame["label"].astype(int)

    if frame["label"].nunique() != 2 or len(frame) < 20:
        raise ValueError(
            "The selected CSV must contain at least 20 usable rows and both classes "
            "(spam and ham/not-spam)."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        frame["text"], frame["label"],
        test_size=0.2, random_state=42, stratify=frame["label"]
    )
    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True, stop_words="english",
            ngram_range=(1, 2), max_features=50000,
            sublinear_tf=True
        )),
        ("classifier", LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        )),
    ])
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "matrix": confusion_matrix(y_test, predictions).tolist(),
        "rows": len(frame),
        "text_column": text_col,
        "label_column": label_col,
    }
    return model, metrics

st.title("📧 Email Spam Detection")
st.caption("TF-IDF + Logistic Regression | Interactive NLP portfolio demonstration")

st.info(
    "This app trains a reproducible demonstration classifier from the CSV dataset "
    "included in this repository. Results are a fresh 80/20 hold-out evaluation, "
    "not a claim about a previously trained model."
)

dataset_path = find_dataset()
uploaded = st.file_uploader("Or upload a labelled CSV dataset", type=["csv"])

if uploaded is not None:
    csv_bytes = uploaded.getvalue()
    source_name = uploaded.name
elif dataset_path is not None:
    csv_bytes = dataset_path.read_bytes()
    source_name = str(dataset_path.relative_to(ROOT))
else:
    csv_bytes = None
    source_name = None

if csv_bytes is None:
    st.warning(
        "No CSV dataset was found. Add your project dataset to the repository "
        "(for example, data/spam.csv) or upload a labelled CSV above."
    )
    st.markdown("Expected column pairs include `text` + `label`, `message` + `category`, or `v2` + `v1`.")
    st.stop()

st.caption(f"Dataset source: `{source_name}`")

try:
    model, metrics = train_model(csv_bytes)
except Exception as exc:
    st.error(f"Dataset/model setup error: {exc}")
    st.stop()

st.subheader("Model evaluation")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Accuracy", f"{metrics['accuracy']:.1%}")
c2.metric("Precision", f"{metrics['precision']:.1%}")
c3.metric("Recall", f"{metrics['recall']:.1%}")
c4.metric("F1 score", f"{metrics['f1']:.1%}")

with st.expander("Evaluation details"):
    st.write(f"Usable records: {metrics['rows']:,}")
    st.write(f"Detected text column: `{metrics['text_column']}`")
    st.write(f"Detected label column: `{metrics['label_column']}`")
    st.write("Confusion matrix (rows = actual [ham, spam], columns = predicted [ham, spam]):")
    st.dataframe(
        pd.DataFrame(metrics["matrix"], index=["Actual ham", "Actual spam"],
                     columns=["Predicted ham", "Predicted spam"]),
        use_container_width=True
    )

st.divider()
st.subheader("Try an email")
email_text = st.text_area(
    "Paste email or message content",
    height=180,
    placeholder="Example: Congratulations! You have won a prize. Click here to claim..."
)

if st.button("Classify email", type="primary", disabled=not email_text.strip()):
    prediction = int(model.predict([email_text])[0])
    probabilities = model.predict_proba([email_text])[0]
    spam_probability = float(probabilities[list(model.classes_).index(1)])

    left, right = st.columns(2)
    left.metric("Predicted class", "SPAM 🚨" if prediction == 1 else "NOT SPAM ✅")
    right.metric("Model spam score", f"{spam_probability:.1%}")
    st.caption(
        "The score is the classifier's estimated probability, not a guarantee. "
        "Do not use this demonstration as the sole basis for security decisions."
    )

with st.expander("About this project"):
    st.markdown("""
    - Text preprocessing and TF-IDF feature extraction
    - Unigram and bigram features
    - Logistic Regression classification
    - Stratified train/test split
    - Accuracy, precision, recall and F1 evaluation

    This is an educational portfolio demo. Dataset quality, class balance,
    leakage, and generalization should be reviewed before real-world use.
    """)

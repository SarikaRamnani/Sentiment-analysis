import streamlit as st
import pandas as pd
import pickle
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "Models" / "sentiment_model.pkl"
DATA_PATH = BASE_DIR / "Data" / "reviews.csv"
METRICS_PATH = BASE_DIR / "Models" / "metrics.json"

st.set_page_config(page_title="Movie Review Sentiment Analyzer", page_icon="🎬", layout="wide")

@st.cache_resource
def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Run train_model.py first."
        )
    with open(MODEL_PATH, "rb") as file:
        return pickle.load(file)

@st.cache_data
def load_dataset():
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}.")
    return pd.read_csv(DATA_PATH)

@st.cache_data
def load_metrics():
    if not METRICS_PATH.is_file():
        raise FileNotFoundError(
            f"Metrics not found at {METRICS_PATH}. Run train_model.py first."
        )
    with open(METRICS_PATH, "r", encoding="utf-8") as file:
        return json.load(file)

model = load_model()
df = load_dataset()
metrics = load_metrics()

st.title("🎬 Movie Review Sentiment Analyzer")
st.write("Enter a movie review and let the NLP model predict its sentiment.")
st.caption("Built with Python, TF-IDF, Logistic Regression and Streamlit")

# Sidebar
st.sidebar.header("📌 Project Information")
st.sidebar.write("**Model:** Logistic Regression")
st.sidebar.write("**Text Vectorization:** TF-IDF")
st.sidebar.write("**Dataset:** Movie reviews")
st.sidebar.write(f"**Dataset size:** {len(df)} reviews")
st.sidebar.info("This is an educational NLP project. Predictions may be incorrect.")

# Dataset overview
st.subheader("📊 Dataset Overview")
col1, col2, col3 = st.columns(3)
col1.metric("Total Reviews", len(df))
col2.metric("Positive Reviews", int((df["sentiment"].str.lower() == "positive").sum()))
col3.metric("Negative Reviews", int((df["sentiment"].str.lower() == "negative").sum()))

with st.expander("View dataset sample"):
    st.dataframe(df.head(10), use_container_width=True)

st.divider()

# Single review prediction
st.subheader("🔍 Analyze a Movie Review")
review_text = st.text_area(
    "Enter your review:",
    placeholder="Example: This movie was amazing. The acting and story were excellent!",
    height=130
)

if st.button("Analyze Review", type="primary"):
    if not review_text.strip():
        st.warning("Please enter a review first.")
    else:
        prediction = model.predict([review_text])[0]
        probabilities = model.predict_proba([review_text])[0]
        classes = model.classes_
        confidence = float(max(probabilities)) * 100

        if prediction == "positive":
            st.success(f"😊 Sentiment: {prediction.upper()}")
        elif prediction == "negative":
            st.error(f"☹️ Sentiment: {prediction.upper()}")
        else:
            st.info(f"Sentiment: {prediction.upper()}")

        st.metric("Model confidence", f"{confidence:.2f}%")
        probability_df = pd.DataFrame({
            "Sentiment": classes,
            "Probability (%)": (probabilities * 100).round(2)
        })
        st.bar_chart(probability_df.set_index("Sentiment"))

st.divider()

# Batch prediction
st.subheader("📁 Analyze Multiple Reviews (CSV)")
st.write("Upload a CSV file containing a column named `review`.")
uploaded_file = st.file_uploader("Choose CSV file", type=["csv"])

if uploaded_file is not None:
    batch_df = pd.read_csv(uploaded_file)
    if "review" not in batch_df.columns:
        st.error("CSV file must contain a 'review' column.")
    else:
        valid_reviews = batch_df["review"].fillna("").astype(str)
        batch_df["predicted_sentiment"] = [
            model.predict([review])[0] if review.strip() else "empty"
            for review in valid_reviews
        ]
        st.dataframe(batch_df, use_container_width=True)
        st.download_button(
            "Download Predictions",
            data=batch_df.to_csv(index=False).encode("utf-8"),
            file_name="sentiment_predictions.csv",
            mime="text/csv"
        )

st.divider()

# Model evaluation
st.subheader("🧪 Model Evaluation")
st.metric("Test Accuracy (80/20 split)", f"{metrics['accuracy'] * 100:.2f}%")
st.write(
    f"Evaluation used {metrics['testing_records']} test reviews. "
    "The final model was then retrained on all available records for this app."
)
st.caption("Note: The dataset contains only 210 reviews, so this score is an initial classroom result, not a guarantee of real-world performance.")

st.subheader("📈 Sentiment Distribution")
sentiment_counts = df["sentiment"].value_counts()
st.bar_chart(sentiment_counts)

st.caption("NLP Learning Project | Movie Review Sentiment Analysis")

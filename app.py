
import streamlit as st
import joblib
from pathlib import Path

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="NewsGuard-ML",
    page_icon="📰",
    layout="centered"
)

# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

MODEL_PATH = (
    Path(__file__).parent
    / "models"
    / "welfake_svm_metadata_cleaned.joblib"
)


@st.cache_resource
def load_model():
    artifact = joblib.load(MODEL_PATH)

    model = artifact["model"]
    vectorizer = artifact["vectorizer"]

    return model, vectorizer


model, vectorizer = load_model()

# --------------------------------------------------
# APPLICATION INTERFACE
# --------------------------------------------------

st.title("📰 NewsGuard-ML")

st.subheader("Fake News Classification System")

st.write(
    "Analyse a news article using a machine learning "
    "model trained on the WELFake dataset."
)

st.divider()

# Input fields

headline = st.text_input(
    "News Headline",
    placeholder="Enter the news headline..."
)

article = st.text_area(
    "News Article",
    placeholder="Paste the complete news article here...",
    height=250
)

# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

if st.button("Analyse News", type="primary", use_container_width=True):

    if not headline.strip() and not article.strip():

        st.warning("Please enter a headline or article.")

    else:

        # Combine text exactly as in model training
        combined_text = headline.strip() + " " + article.strip()

        # Convert text into TF-IDF features
        transformed_text = vectorizer.transform([combined_text])

        # Generate prediction
        prediction = model.predict(transformed_text)[0]

        st.divider()

        st.subheader("Analysis Result")

        if prediction == 0:

            st.error("Prediction: Fake News")

        elif prediction == 1:

            st.success("Prediction: Real News")

        st.caption(
            "Prediction generated using the "
            "NewsGuard-ML metadata-cleaned Linear SVM model."
        )

# --------------------------------------------------
# DISCLAIMER
# --------------------------------------------------

st.divider()

st.caption(
    "Disclaimer: NewsGuard-ML is an experimental text "
    "classification system. It identifies patterns learned "
    "from its training data and does not independently "
    "verify the factual accuracy of news articles. "
    "Predictions should not be treated as definitive "
    "fact-checking results."
)

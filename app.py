
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import re
import unicodedata
import contractions
import nltk

from nltk.corpus import stopwords

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="P728 - Sentiment Analysis",
    page_icon="📊",
    layout="wide"
)

# --------------------------------------------------
# 2. LOAD CALIBRATED MODEL AND VECTORIZER
# --------------------------------------------------

@st.cache_resource
def load_model():

    artifacts = joblib.load(
        "calibrated_linear_svm_sentiment_model.pkl"
    )

    model = artifacts["model"]
    tfidf = artifacts["tfidf"]

    return model, tfidf


try:
    model, tfidf = load_model()

except Exception as e:
    st.error(f"Unable to load calibrated model: {e}")
    st.stop()


# --------------------------------------------------
# 3. LOAD STOPWORDS
# --------------------------------------------------

@st.cache_resource
def load_stopwords():

    nltk.download("stopwords", quiet=True)

    words = set(stopwords.words("english"))

    # Preserve important negation words
    keep_words = {"not", "no", "nor", "never"}

    words = words - keep_words

    return words


english_stopwords = load_stopwords()


# --------------------------------------------------
# 4. TEXT PREPROCESSING
# --------------------------------------------------

def clean_punctuation(text):

    text = unicodedata.normalize("NFC", str(text).lower())

    result = []

    for i, char in enumerate(text):

        category = unicodedata.category(char)

        if category[0] in ["L", "M", "N"] or char.isspace():
            result.append(char)

        elif char in ["'", "’"]:
            result.append("'")

        elif (
            char == "."
            and i > 0
            and i < len(text) - 1
            and text[i - 1].isdigit()
            and text[i + 1].isdigit()
        ):
            result.append(".")

        else:
            result.append(" ")

    text = "".join(result)

    text = re.sub(r"\s+", " ", text).strip()

    return text


def preprocess_text(text):

    # Step 1: Clean text
    cleaned_text = clean_punctuation(text)

    # Step 2: Expand contractions
    expanded_text = contractions.fix(cleaned_text)

    # Step 3: Remove English stopwords
    words = expanded_text.split()

    filtered_words = [
        word for word in words
        if word not in english_stopwords
    ]

    processed_text = " ".join(filtered_words)

    return processed_text


# --------------------------------------------------
# 5. SENTIMENT PREDICTION WITH PROBABILITIES
# --------------------------------------------------

def predict_sentiment(text):

    processed_text = preprocess_text(text)

    if not processed_text.strip():

        return {
            "Predicted Sentiment": None,
            "Negative Probability (%)": np.nan,
            "Neutral Probability (%)": np.nan,
            "Positive Probability (%)": np.nan
        }

    transformed_text = tfidf.transform([processed_text])

    # Predicted sentiment
    prediction = model.predict(transformed_text)[0]

    # Probability estimates
    probabilities = model.predict_proba(transformed_text)[0]

    probability_dict = dict(
        zip(model.classes_, probabilities)
    )

    return {
        "Predicted Sentiment": prediction,
        "Negative Probability (%)": round(
            probability_dict.get("Negative", 0) * 100, 2
        ),
        "Neutral Probability (%)": round(
            probability_dict.get("Neutral", 0) * 100, 2
        ),
        "Positive Probability (%)": round(
            probability_dict.get("Positive", 0) * 100, 2
        )
    }


# --------------------------------------------------
# 6. APPLICATION HEADER
# --------------------------------------------------

st.title("📊 Customer Review Sentiment Analysis")

st.write(
    "An NLP-based application to analyse customer reviews "
    "using TF-IDF and Calibrated Linear Support Vector Machine."
)

st.markdown("---")


# --------------------------------------------------
# 7. SINGLE REVIEW PREDICTION
# --------------------------------------------------

st.header("📝 Single Review Sentiment Analysis")

review = st.text_area(
    "Enter Customer Review:",
    placeholder="Example: The camera quality is excellent and battery life is good.",
    height=120
)

if st.button("Analyse Sentiment", key="single_prediction"):

    if review.strip():

        result = predict_sentiment(review)

        sentiment = result["Predicted Sentiment"]

        if sentiment is None:

            st.warning("Please enter a valid review.")

        else:

            st.subheader("Prediction Result")

            if sentiment == "Positive":
                st.success("😊 Positive Sentiment")

            elif sentiment == "Negative":
                st.error("😞 Negative Sentiment")

            else:
                st.info("😐 Neutral Sentiment")

            st.write("### Sentiment Probability Distribution")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Negative",
                f'{result["Negative Probability (%)"]:.2f}%'
            )

            col2.metric(
                "Neutral",
                f'{result["Neutral Probability (%)"]:.2f}%'
            )

            col3.metric(
                "Positive",
                f'{result["Positive Probability (%)"]:.2f}%'
            )

            st.write("### Probability Chart")

            probability_chart = pd.DataFrame(
                {
                    "Probability (%)": [
                        result["Negative Probability (%)"],
                        result["Neutral Probability (%)"],
                        result["Positive Probability (%)"]
                    ]
                },
                index=["Negative", "Neutral", "Positive"]
            )

            st.bar_chart(probability_chart)

            st.caption(
                "Probabilities are calibrated model estimates, "
                "not guarantees of prediction correctness."
            )

    else:
        st.warning("Please enter a customer review.")


st.markdown("---")


# --------------------------------------------------
# 8. BULK REVIEW UPLOAD
# --------------------------------------------------

st.header("📁 Bulk Review Sentiment Analysis")

uploaded_file = st.file_uploader(
    "Upload CSV or Excel file",
    type=["csv", "xlsx"]
)

if uploaded_file is not None:

    try:

        if uploaded_file.name.endswith(".csv"):
            uploaded_data = pd.read_csv(uploaded_file)

        else:
            uploaded_data = pd.read_excel(uploaded_file)

        st.subheader("Uploaded Dataset")

        st.dataframe(
            uploaded_data.head(10),
            use_container_width=True
        )

        text_column = st.selectbox(
            "Select the customer review column:",
            uploaded_data.columns
        )

        if st.button("Analyse All Reviews"):

            results = uploaded_data.copy()

            # Generate predictions and probabilities
            prediction_details = results[text_column].apply(
                lambda x: predict_sentiment(
                    "" if pd.isna(x) else str(x)
                )
            )

            prediction_df = pd.DataFrame(
                prediction_details.tolist(),
                index=results.index
            )

            results = pd.concat(
                [results, prediction_df],
                axis=1
            )

            st.session_state["results"] = results

            st.success(
                "Sentiment analysis completed successfully!"
            )

    except Exception as e:
        st.error(f"Error processing uploaded file: {e}")


# --------------------------------------------------
# 9. RESULTS AND DASHBOARD
# --------------------------------------------------

if "results" in st.session_state:

    results = st.session_state["results"]

    valid_results = results[
        results["Predicted Sentiment"].notna()
    ]

    st.subheader("📊 Sentiment Analysis Dashboard")

    sentiment_counts = (
        valid_results["Predicted Sentiment"]
        .value_counts()
        .reindex(
            ["Positive", "Neutral", "Negative"],
            fill_value=0
        )
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Reviews",
        len(results)
    )

    col2.metric(
        "Positive Reviews",
        int(sentiment_counts["Positive"])
    )

    col3.metric(
        "Negative Reviews",
        int(sentiment_counts["Negative"])
    )

    st.write("### Sentiment Distribution")

    st.bar_chart(sentiment_counts)

    st.write("### Prediction Results")

    st.dataframe(
        results,
        use_container_width=True
    )

    # Download report
    csv_data = results.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="⬇️ Download Sentiment Report",
        data=csv_data,
        file_name="sentiment_analysis_report.csv",
        mime="text/csv"
    )


# --------------------------------------------------
# 10. FOOTER
# --------------------------------------------------

st.markdown("---")

st.caption(
    "P728 | NLP Sentiment Analysis Project | "
    "TF-IDF + Calibrated Linear SVM"
)

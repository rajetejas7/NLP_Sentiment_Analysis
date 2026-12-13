
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import re
import unicodedata
import contractions
import nltk

from nltk.corpus import stopwords


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="ReviewIQ | Customer Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# 2. CUSTOM DESIGN
# =========================================================

st.markdown("""
<style>
.stApp {
    background-color: #F3F6FC;
}

[data-testid="stSidebar"] {
    background-color: #101D36;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.hero {
    background: linear-gradient(115deg, #101D36, #1D355B);
    padding: 35px;
    border-radius: 18px;
    color: white;
    margin-bottom: 28px;
    box-shadow: 0 8px 25px rgba(15, 30, 55, 0.12);
}

.hero h1 {
    color: white;
    font-size: 36px;
    margin-bottom: 10px;
}

.hero p {
    color: #D8E5FA;
    font-size: 16px;
}

.metric-card {
    background: white;
    border: 1px solid #E1E8F3;
    border-radius: 14px;
    padding: 20px;
    box-shadow: 0 3px 12px rgba(20, 40, 70, 0.05);
}

.result-card {
    background: white;
    border-radius: 14px;
    padding: 22px;
    border-left: 6px solid #2563EB;
    box-shadow: 0 3px 12px rgba(20, 40, 70, 0.06);
    margin: 12px 0 22px 0;
}

.small-muted {
    color: #64748B;
    font-size: 13px;
}

div.stButton > button {
    border-radius: 9px;
    min-height: 42px;
    font-weight: 600;
}

h1, h2, h3 {
    color: #142746;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. LOAD CALIBRATED MODEL
# =========================================================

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
    st.info(
        "Check that calibrated_linear_svm_sentiment_model.pkl "
        "is present in your GitHub repository."
    )
    st.stop()


# =========================================================
# 4. LOAD STOPWORDS
# =========================================================

@st.cache_resource
def load_stopwords():

    nltk.download("stopwords", quiet=True)

    words = set(stopwords.words("english"))

    # Preserve negation words
    keep_words = {"not", "no", "nor", "never"}

    return words - keep_words


try:
    english_stopwords = load_stopwords()

except Exception as e:
    st.error(f"Unable to load English stopwords: {e}")
    st.stop()


# =========================================================
# 5. TEXT PREPROCESSING
# =========================================================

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

    return re.sub(r"\s+", " ", text).strip()


def preprocess_text(text):

    cleaned_text = clean_punctuation(text)

    expanded_text = contractions.fix(cleaned_text)

    words = expanded_text.split()

    filtered_words = [
        word for word in words
        if word not in english_stopwords
    ]

    return " ".join(filtered_words)


# =========================================================
# 6. SENTIMENT PREDICTION + PROBABILITIES
# =========================================================

SENTIMENT_ORDER = ["Negative", "Neutral", "Positive"]


def predict_sentiment(text):

    processed_text = preprocess_text(text)

    if not processed_text.strip():
        return None

    transformed_text = tfidf.transform([processed_text])

    prediction = model.predict(transformed_text)[0]

    probabilities = model.predict_proba(transformed_text)[0]

    probability_dict = {
        label: float(probability) * 100
        for label, probability in zip(model.classes_, probabilities)
    }

    return prediction, probability_dict


def sentiment_emoji(sentiment):

    return {
        "Positive": "😊",
        "Negative": "😞",
        "Neutral": "😐"
    }.get(sentiment, "📊")


def sentiment_color(sentiment):

    return {
        "Positive": "#16A34A",
        "Negative": "#DC2626",
        "Neutral": "#D97706"
    }.get(sentiment, "#2563EB")


def show_probability_chart(probabilities):

    chart_data = pd.DataFrame({
        "Sentiment": SENTIMENT_ORDER,
        "Probability (%)": [
            probabilities.get(label, 0)
            for label in SENTIMENT_ORDER
        ]
    })

    st.bar_chart(
        chart_data.set_index("Sentiment"),
        y="Probability (%)",
        use_container_width=True
    )


def show_prediction_result(sentiment, probabilities):

    color = sentiment_color(sentiment)
    emoji = sentiment_emoji(sentiment)

    highest_probability = probabilities.get(sentiment, 0)

    st.markdown(
        f"""
        <div class="result-card" style="border-left-color:{color};">
            <div class="small-muted">PREDICTED SENTIMENT</div>
            <h2 style="margin:8px 0;color:{color};">
                {emoji} {sentiment}
            </h2>
            <div class="small-muted">
                Highest estimated class probability:
                <b>{highest_probability:.2f}%</b>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.subheader("Sentiment probability distribution")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "😞 Negative",
        f"{probabilities.get('Negative', 0):.2f}%"
    )

    c2.metric(
        "😐 Neutral",
        f"{probabilities.get('Neutral', 0):.2f}%"
    )

    c3.metric(
        "😊 Positive",
        f"{probabilities.get('Positive', 0):.2f}%"
    )

    st.subheader("Probability chart")

    show_probability_chart(probabilities)

    st.caption(
        "Probabilities are calibrated model estimates, "
        "not guarantees of prediction correctness."
    )


# =========================================================
# 7. SIDEBAR NAVIGATION
# =========================================================

st.sidebar.markdown(
    """
    <h2>📊 ReviewIQ</h2>
    <p style="color:#AAB8CC !important;">
    Customer Sentiment Intelligence
    </p>
    <hr>
    """,
    unsafe_allow_html=True
)

pages = ["Overview", "Single Review", "Bulk Analysis"]

current_page = st.query_params.get("page", "Overview")

if current_page not in pages:
    current_page = "Overview"

selected_page = st.sidebar.radio(
    "NAVIGATION",
    pages,
    index=pages.index(current_page)
)

if selected_page != current_page:
    st.query_params["page"] = selected_page
    st.rerun()


st.sidebar.markdown("---")

st.sidebar.markdown("### MODEL INFORMATION")
st.sidebar.caption("Calibrated Linear SVM")
st.sidebar.caption("TF-IDF feature extraction")
st.sidebar.caption("Three sentiment classes")

st.sidebar.markdown("---")
st.sidebar.caption("P728 · NLP Sentiment Analysis")


# =========================================================
# 8. COMMON HEADER
# =========================================================

st.markdown(
    """
    <div class="hero">
        <p><b>AI-POWERED CUSTOMER INTELLIGENCE</b></p>
        <h1>Understand what your customers feel.</h1>
        <p>
        Turn customer feedback into clear, actionable sentiment insights.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)


# =========================================================
# 9. OVERVIEW PAGE
# =========================================================

if selected_page == "Overview":

    st.header("Your sentiment workspace")

    st.write(
        "Analyse individual feedback or upload a dataset "
        "to discover customer sentiment patterns."
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown(
            """
            <div class="metric-card">
                <h2>📝</h2>
                <h3>Single review analysis</h3>
                <p>
                Predict Positive, Neutral or Negative sentiment
                and view the calibrated probability distribution.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

        if st.button(
            "Analyse a review →",
            use_container_width=True
        ):
            st.query_params["page"] = "Single Review"
            st.rerun()

    with col2:

        st.markdown(
            """
            <div class="metric-card">
                <h2>📁</h2>
                <h3>Bulk review analysis</h3>
                <p>
                Upload CSV or Excel reviews, explore sentiment
                trends and download the prediction report.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

        if st.button(
            "Analyse a dataset →",
            use_container_width=True
        ):
            st.query_params["page"] = "Bulk Analysis"
            st.rerun()

    st.markdown("---")

    st.header("How ReviewIQ works")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown(
            """
            <div class="metric-card">
            <h3>01 · Input reviews</h3>
            <p>Enter a customer review or upload a CSV / Excel file.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with c2:
        st.markdown(
            """
            <div class="metric-card">
            <h3>02 · AI prediction</h3>
            <p>The existing calibrated Linear SVM analyses the review.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with c3:
        st.markdown(
            """
            <div class="metric-card">
            <h3>03 · Explore insights</h3>
            <p>Review sentiment probabilities, patterns and reports.</p>
            </div>
            """,
            unsafe_allow_html=True
        )


# =========================================================
# 10. SINGLE REVIEW PAGE
# =========================================================

elif selected_page == "Single Review":

    st.header("📝 Analyse a customer review")

    st.write(
        "Enter an English-language customer review "
        "to estimate its sentiment."
    )

    review = st.text_area(
        "Customer review",
        placeholder=(
            "Example: The camera quality is excellent "
            "and the battery lasts all day."
        ),
        height=140,
        key="single_review_input"
    )

    if st.button(
        "✨ Analyse sentiment",
        type="primary",
        key="single_analyse_button"
    ):

        if not review.strip():

            st.warning("Please enter a customer review.")

        else:

            with st.spinner("Analysing customer sentiment..."):

                result = predict_sentiment(review)

            if result is None:

                st.warning("Please enter a valid review.")

            else:

                sentiment, probabilities = result

                st.subheader("Prediction result")

                show_prediction_result(
                    sentiment,
                    probabilities
                )


# =========================================================
# 11. BULK REVIEW PAGE
# =========================================================

elif selected_page == "Bulk Analysis":

    st.header("📁 Bulk review analysis")

    st.write(
        "Upload a CSV or Excel file containing customer reviews."
    )

    uploaded_file = st.file_uploader(
        "Upload review dataset",
        type=["csv", "xlsx"],
        key="bulk_file_upload"
    )

    if uploaded_file is not None:

        try:

            if uploaded_file.name.lower().endswith(".csv"):

                uploaded_data = pd.read_csv(uploaded_file)

            else:

                uploaded_data = pd.read_excel(uploaded_file)

            if uploaded_data.empty:
                st.warning("The uploaded file is empty.")
                st.stop()

            st.subheader("Dataset preview")

            st.dataframe(
                uploaded_data.head(10),
                use_container_width=True
            )

            text_column = st.selectbox(
                "Select the customer review column:",
                uploaded_data.columns,
                key="bulk_text_column"
            )

            if st.button(
                "Analyse all reviews",
                type="primary",
                key="bulk_analyse_button"
            ):

                results = uploaded_data.copy()

                predictions = []
                probability_results = []

                progress = st.progress(0)

                total = len(results)

                for i, review_text in enumerate(
                    results[text_column].fillna("").astype(str)
                ):

                    prediction_result = predict_sentiment(review_text)

                    if prediction_result is None:

                        predictions.append("Not Available")
                        probability_results.append({
                            "Negative Probability (%)": np.nan,
                            "Neutral Probability (%)": np.nan,
                            "Positive Probability (%)": np.nan
                        })

                    else:

                        sentiment, probabilities = prediction_result

                        predictions.append(sentiment)

                        probability_results.append({
                            "Negative Probability (%)":
                                round(probabilities.get("Negative", 0), 2),

                            "Neutral Probability (%)":
                                round(probabilities.get("Neutral", 0), 2),

                            "Positive Probability (%)":
                                round(probabilities.get("Positive", 0), 2)
                        })

                    progress.progress((i + 1) / total)

                results["Predicted Sentiment"] = predictions

                probability_df = pd.DataFrame(probability_results)

                results = pd.concat(
                    [
                        results.reset_index(drop=True),
                        probability_df.reset_index(drop=True)
                    ],
                    axis=1
                )

                st.session_state["bulk_results"] = results

                st.success("Sentiment analysis completed successfully!")

        except Exception as e:

            st.error(f"Error processing uploaded file: {e}")


    # -----------------------------------------------------
    # BULK RESULTS DASHBOARD
    # -----------------------------------------------------

    if "bulk_results" in st.session_state:

        results = st.session_state["bulk_results"]

        valid_results = results[
            results["Predicted Sentiment"].isin(SENTIMENT_ORDER)
        ]

        sentiment_counts = (
            valid_results["Predicted Sentiment"]
            .value_counts()
            .reindex(SENTIMENT_ORDER, fill_value=0)
        )

        total_reviews = len(results)
        analysed_reviews = len(valid_results)

        positive_count = int(sentiment_counts["Positive"])
        neutral_count = int(sentiment_counts["Neutral"])
        negative_count = int(sentiment_counts["Negative"])

        st.markdown("---")

        st.header("📊 Sentiment intelligence dashboard")

        m1, m2, m3, m4 = st.columns(4)

        m1.metric("Total reviews", total_reviews)
        m2.metric("Positive", positive_count)
        m3.metric("Neutral", neutral_count)
        m4.metric("Negative", negative_count)

        if analysed_reviews > 0:

            st.subheader("Sentiment distribution")

            distribution = pd.DataFrame({
                "Sentiment": SENTIMENT_ORDER,
                "Number of reviews": [
                    negative_count,
                    neutral_count,
                    positive_count
                ]
            })

            st.bar_chart(
                distribution.set_index("Sentiment"),
                y="Number of reviews"
            )

            st.subheader("Sentiment share")

            share = (
                sentiment_counts / analysed_reviews * 100
            ).round(2)

            p1, p2, p3 = st.columns(3)

            p1.metric("Negative share", f"{share['Negative']:.2f}%")
            p2.metric("Neutral share", f"{share['Neutral']:.2f}%")
            p3.metric("Positive share", f"{share['Positive']:.2f}%")

            st.subheader("Average estimated probabilities")

            probability_columns = [
                "Negative Probability (%)",
                "Neutral Probability (%)",
                "Positive Probability (%)"
            ]

            average_probabilities = (
                valid_results[probability_columns].mean()
            )

            a1, a2, a3 = st.columns(3)

            a1.metric(
                "Negative probability",
                f"{average_probabilities.iloc[0]:.2f}%"
            )

            a2.metric(
                "Neutral probability",
                f"{average_probabilities.iloc[1]:.2f}%"
            )

            a3.metric(
                "Positive probability",
                f"{average_probabilities.iloc[2]:.2f}%"
            )

        else:

            st.warning("No valid reviews were available for analysis.")

        st.subheader("Prediction results")

        st.dataframe(
            results,
            use_container_width=True
        )

        csv_data = results.to_csv(
            index=False
        ).encode("utf-8-sig")

        st.download_button(
            label="⬇️ Download sentiment report",
            data=csv_data,
            file_name="ReviewIQ_Sentiment_Report.csv",
            mime="text/csv",
            key="download_report"
        )

        if st.button(
            "Clear analysis results",
            key="clear_bulk_results"
        ):

            del st.session_state["bulk_results"]
            st.rerun()


# =========================================================
# 12. FOOTER
# =========================================================

st.markdown("---")

st.caption(
    "ReviewIQ | P728 NLP Sentiment Analysis | "
    "TF-IDF + Calibrated Linear SVM"
)


import streamlit as st
import pandas as pd
import numpy as np
import joblib
import re
import unicodedata
import contractions
import nltk

from nltk.corpus import stopwords


# ==========================================================
# 1. PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="ReviewIQ | Customer Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================================
# 2. CUSTOM CSS
# ==========================================================

st.markdown("""
<style>

.stApp {
    background-color: #f3f6fb;
}

[data-testid="stSidebar"] {
    background-color: #101d36;
}

[data-testid="stSidebar"] * {
    color: #ffffff !important;
}

.main .block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

.hero {
    background: linear-gradient(120deg, #101d36, #203b63);
    padding: 38px;
    border-radius: 20px;
    color: white;
    margin-bottom: 28px;
    box-shadow: 0 12px 30px rgba(16,29,54,0.12);
}

.hero-label {
    color: #8cc7ff;
    font-size: 13px;
    font-weight: 800;
    letter-spacing: 2px;
}

.hero h1 {
    color: white;
    font-size: 36px;
    margin-top: 15px;
}

.hero p {
    color: #d9e5f5;
    font-size: 17px;
}

.section-card {
    background: white;
    padding: 24px;
    border-radius: 16px;
    border: 1px solid #e2e9f3;
    margin-bottom: 18px;
    box-shadow: 0 5px 18px rgba(16,29,54,0.04);
}

.metric-card {
    background: white;
    padding: 22px;
    border-radius: 15px;
    border: 1px solid #e2e9f3;
    box-shadow: 0 5px 18px rgba(16,29,54,0.04);
}

.metric-label {
    color: #718096;
    font-size: 13px;
    font-weight: 600;
}

.metric-value {
    color: #142747;
    font-size: 32px;
    font-weight: 800;
    margin-top: 8px;
}

.positive-card {
    border-left: 5px solid #16a36a;
}

.negative-card {
    border-left: 5px solid #e34b50;
}

.neutral-card {
    border-left: 5px solid #e5a32a;
}

.result-card {
    background: white;
    padding: 25px;
    border-radius: 15px;
    border: 1px solid #e2e9f3;
    box-shadow: 0 5px 18px rgba(16,29,54,0.05);
    margin-top: 12px;
}

.small-note {
    color: #8290a5;
    font-size: 12px;
}

.stButton > button {
    border-radius: 10px;
    font-weight: 700;
    min-height: 44px;
}

div.stButton > button[kind="primary"] {
    background-color: #2864e8;
    border: none;
    color: white;
}

div.stButton > button[kind="primary"]:hover {
    background-color: #174fc7;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# ==========================================================
# 3. LOAD CALIBRATED MODEL AND TF-IDF
# ==========================================================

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


# ==========================================================
# 4. LOAD ENGLISH STOPWORDS
# ==========================================================

@st.cache_resource
def load_stopwords():

    nltk.download("stopwords", quiet=True)

    words = set(stopwords.words("english"))

    keep_words = {"not", "no", "nor", "never"}

    words = words - keep_words

    return words


english_stopwords = load_stopwords()


# ==========================================================
# 5. TEXT PREPROCESSING
# ==========================================================

def clean_punctuation(text):

    text = unicodedata.normalize(
        "NFC",
        str(text).lower()
    )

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

    cleaned_text = clean_punctuation(text)

    expanded_text = contractions.fix(cleaned_text)

    words = expanded_text.split()

    filtered_words = [
        word for word in words
        if word not in english_stopwords
    ]

    return " ".join(filtered_words)


# ==========================================================
# 6. SENTIMENT PREDICTION AND PROBABILITIES
# ==========================================================

SENTIMENT_ORDER = ["Negative", "Neutral", "Positive"]


def predict_one(text):

    processed_text = preprocess_text(text)

    if not processed_text.strip():
        return None

    transformed_text = tfidf.transform([processed_text])

    prediction = model.predict(transformed_text)[0]

    raw_probabilities = model.predict_proba(
        transformed_text
    )[0]

    probabilities = {
        label: float(raw_probabilities[
            list(model.classes_).index(label)
        ])
        for label in SENTIMENT_ORDER
    }

    return prediction, probabilities


def predict_many(texts):

    processed_texts = [
        preprocess_text(text)
        for text in texts
    ]

    valid_indices = [
        i for i, text in enumerate(processed_texts)
        if text.strip()
    ]

    predictions = [None] * len(texts)
    probability_results = [None] * len(texts)

    if not valid_indices:
        return predictions, probability_results

    valid_texts = [
        processed_texts[i]
        for i in valid_indices
    ]

    transformed = tfidf.transform(valid_texts)

    predicted_labels = model.predict(transformed)

    probability_matrix = model.predict_proba(transformed)

    class_order = list(model.classes_)

    for position, original_index in enumerate(valid_indices):

        predictions[original_index] = predicted_labels[position]

        probability_results[original_index] = {
            label: float(
                probability_matrix[position][
                    class_order.index(label)
                ]
            )
            for label in SENTIMENT_ORDER
        }

    return predictions, probability_results


# ==========================================================
# 7. HELPER FUNCTIONS
# ==========================================================

def render_hero():

    st.markdown("""
    <div class="hero">
        <div class="hero-label">
            AI-POWERED CUSTOMER INTELLIGENCE
        </div>
        <h1>Understand what your customers feel.</h1>
        <p>
            Turn customer feedback into clear,
            actionable sentiment insights.
        </p>
    </div>
    """, unsafe_allow_html=True)


def metric_card(label, value, card_class=""):

    st.markdown(f"""
    <div class="metric-card {card_class}">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
    </div>
    """, unsafe_allow_html=True)


def render_probability_chart(probabilities):

    chart_data = pd.DataFrame({
        "Sentiment": SENTIMENT_ORDER,
        "Probability (%)": [
            probabilities[label] * 100
            for label in SENTIMENT_ORDER
        ]
    }).set_index("Sentiment")

    st.bar_chart(
        chart_data,
        y="Probability (%)",
        color="#2864e8",
        height=300
    )


def sentiment_emoji(sentiment):

    emojis = {
        "Positive": "😊",
        "Negative": "😞",
        "Neutral": "😐"
    }

    return emojis.get(sentiment, "📊")


# ==========================================================
# 8. SIDEBAR NAVIGATION
# ==========================================================

if "page_choice" not in st.session_state:
    st.session_state["page_choice"] = "Overview"


with st.sidebar:

    st.markdown("## 📊 ReviewIQ")

    st.caption("Customer Sentiment Intelligence")

    st.markdown("---")

    st.markdown("### NAVIGATION")

    page = st.radio(
        "Select Page",
        ["Overview", "Single Review", "Bulk Analysis"],
        key="page_choice",
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.markdown("### MODEL INFORMATION")

    st.caption("Calibrated Linear SVM")
    st.caption("TF-IDF feature extraction")
    st.caption("Three sentiment classes")

    st.markdown("---")

    st.caption("P728 · NLP Sentiment Analysis")


# ==========================================================
# 9. OVERVIEW PAGE
# ==========================================================

if page == "Overview":

    render_hero()

    st.subheader("Your sentiment workspace")

    st.write(
        "Analyse individual feedback or upload a dataset "
        "to discover customer sentiment patterns."
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("""
        <div class="section-card">
            <h2>📝</h2>
            <h3>Single review analysis</h3>
            <p>
                Predict Positive, Neutral or Negative sentiment
                and view the calibrated probability distribution.
            </p>
        </div>
        """, unsafe_allow_html=True)

        if st.button(
            "Analyse a review →",
            type="primary",
            use_container_width=True,
            key="overview_single"
        ):

            st.session_state["page_choice"] = "Single Review"
            st.rerun()

    with col2:

        st.markdown("""
        <div class="section-card">
            <h2>📁</h2>
            <h3>Bulk review analysis</h3>
            <p>
                Upload CSV or Excel reviews, explore sentiment
                trends and download the prediction report.
            </p>
        </div>
        """, unsafe_allow_html=True)

        if st.button(
            "Analyse a dataset →",
            type="primary",
            use_container_width=True,
            key="overview_bulk"
        ):

            st.session_state["page_choice"] = "Bulk Analysis"
            st.rerun()

    st.markdown("---")

    st.subheader("How ReviewIQ works")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
        <div class="section-card">
            <h2>01</h2>
            <h3>Input reviews</h3>
            <p>Enter a customer review or upload a dataset.</p>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="section-card">
            <h2>02</h2>
            <h3>AI prediction</h3>
            <p>Calibrated Linear SVM analyses the review.</p>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="section-card">
            <h2>03</h2>
            <h3>Explore insights</h3>
            <p>Review sentiment probabilities, patterns and reports.</p>
        </div>
        """, unsafe_allow_html=True)


# ==========================================================
# 10. SINGLE REVIEW PAGE
# ==========================================================

elif page == "Single Review":

    render_hero()

    st.subheader("📝 Analyse a customer review")

    st.caption(
        "Enter an English-language customer review "
        "to estimate its sentiment."
    )

    review = st.text_area(
        "Enter Customer Review",
        placeholder=(
            "Example: The camera quality is excellent "
            "and the battery lasts all day."
        ),
        height=130,
        key="single_review_input"
    )

    if st.button(
        "✨ Analyse sentiment",
        type="primary",
        key="single_analyse"
    ):

        if not review.strip():

            st.warning("Please enter a customer review.")

        else:

            result = predict_one(review)

            if result is None:

                st.warning("Please enter a valid review.")

            else:

                sentiment, probabilities = result

                st.session_state["single_result"] = {
                    "sentiment": sentiment,
                    "probabilities": probabilities,
                    "review": review
                }

    if "single_result" in st.session_state:

        result = st.session_state["single_result"]

        sentiment = result["sentiment"]
        probabilities = result["probabilities"]

        st.markdown("---")

        st.subheader("Prediction result")

        highest_probability = probabilities[sentiment] * 100

        card_class = {
            "Positive": "positive-card",
            "Negative": "negative-card",
            "Neutral": "neutral-card"
        }[sentiment]

        st.markdown(f"""
        <div class="result-card {card_class}">
            <div class="metric-label">PREDICTED SENTIMENT</div>
            <h2>
                {sentiment_emoji(sentiment)} {sentiment}
            </h2>
            <p>
                Highest estimated class probability:
                <b>{highest_probability:.2f}%</b>
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("### Sentiment probability distribution")

        c1, c2, c3 = st.columns(3)

        with c1:
            st.metric(
                "Negative",
                f"{probabilities['Negative'] * 100:.2f}%"
            )

        with c2:
            st.metric(
                "Neutral",
                f"{probabilities['Neutral'] * 100:.2f}%"
            )

        with c3:
            st.metric(
                "Positive",
                f"{probabilities['Positive'] * 100:.2f}%"
            )

        st.markdown("### Probability chart")

        render_probability_chart(probabilities)

        st.caption(
            "Probabilities are calibrated model estimates, "
            "not guarantees of prediction correctness."
        )


# ==========================================================
# 11. BULK REVIEW ANALYSIS PAGE
# ==========================================================

elif page == "Bulk Analysis":

    render_hero()

    st.subheader("📁 Bulk review analysis")

    st.write(
        "Upload a CSV or Excel file containing customer reviews."
    )

    uploaded_file = st.file_uploader(
        "Upload review dataset",
        type=["csv", "xlsx"],
        key="bulk_upload"
    )

    if uploaded_file is not None:

        try:

            if uploaded_file.name.lower().endswith(".csv"):

                uploaded_data = pd.read_csv(uploaded_file)

            else:

                uploaded_data = pd.read_excel(uploaded_file)

            if uploaded_data.empty:
                st.warning("The uploaded file contains no records.")
                st.stop()

            st.subheader("Dataset preview")

            st.dataframe(
                uploaded_data.head(10),
                use_container_width=True
            )

            text_column = st.selectbox(
                "Select the customer review column",
                uploaded_data.columns,
                key="bulk_text_column"
            )

            if st.button(
                "✨ Analyse all reviews",
                type="primary",
                key="bulk_analyse"
            ):

                results = uploaded_data.copy()

                review_texts = (
                    results[text_column]
                    .fillna("")
                    .astype(str)
                    .tolist()
                )

                with st.spinner("Analysing customer reviews..."):

                    predictions, probabilities = predict_many(
                        review_texts
                    )

                results["Predicted Sentiment"] = predictions

                results["Negative Probability (%)"] = [
                    round(p["Negative"] * 100, 2)
                    if p is not None else np.nan
                    for p in probabilities
                ]

                results["Neutral Probability (%)"] = [
                    round(p["Neutral"] * 100, 2)
                    if p is not None else np.nan
                    for p in probabilities
                ]

                results["Positive Probability (%)"] = [
                    round(p["Positive"] * 100, 2)
                    if p is not None else np.nan
                    for p in probabilities
                ]

                st.session_state["bulk_results"] = results

                st.success(
                    "Sentiment analysis completed successfully!"
                )

        except Exception as e:

            st.error(f"Error processing uploaded file: {e}")


    # ------------------------------------------------------
    # BULK RESULTS DASHBOARD
    # ------------------------------------------------------

    if "bulk_results" in st.session_state:

        results = st.session_state["bulk_results"]

        valid_results = results[
            results["Predicted Sentiment"].notna()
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

        st.subheader("📊 Sentiment intelligence dashboard")

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            metric_card("TOTAL REVIEWS", total_reviews)

        with c2:
            metric_card(
                "POSITIVE",
                positive_count,
                "positive-card"
            )

        with c3:
            metric_card(
                "NEUTRAL",
                neutral_count,
                "neutral-card"
            )

        with c4:
            metric_card(
                "NEGATIVE",
                negative_count,
                "negative-card"
            )

        st.markdown("<br>", unsafe_allow_html=True)

        left, right = st.columns(2)

        with left:

            st.markdown("### Sentiment distribution")

            chart_df = pd.DataFrame({
                "Sentiment": SENTIMENT_ORDER,
                "Reviews": [
                    negative_count,
                    neutral_count,
                    positive_count
                ]
            }).set_index("Sentiment")

            st.bar_chart(
                chart_df,
                y="Reviews",
                color="#2864e8",
                height=300
            )

        with right:

            st.markdown("### Sentiment share (%)")

            if analysed_reviews > 0:

                share_df = pd.DataFrame({
                    "Sentiment": SENTIMENT_ORDER,
                    "Share (%)": [
                        negative_count / analysed_reviews * 100,
                        neutral_count / analysed_reviews * 100,
                        positive_count / analysed_reviews * 100
                    ]
                }).set_index("Sentiment")

                st.bar_chart(
                    share_df,
                    y="Share (%)",
                    color="#16a36a",
                    height=300
                )

            else:

                st.info("No valid reviews available for analysis.")

        st.markdown("---")

        st.subheader("Prediction results")

        sentiment_filter = st.multiselect(
            "Filter by sentiment",
            SENTIMENT_ORDER,
            default=SENTIMENT_ORDER
        )

        filtered_results = results[
            results["Predicted Sentiment"].isin(sentiment_filter)
        ]

        st.dataframe(
            filtered_results,
            use_container_width=True,
            height=400
        )

        st.markdown("---")

        st.subheader("Download your report")

        csv_data = results.to_csv(
            index=False
        ).encode("utf-8-sig")

        st.download_button(
            label="⬇️ Download sentiment analysis report",
            data=csv_data,
            file_name="ReviewIQ_Sentiment_Report.csv",
            mime="text/csv",
            type="primary"
        )

        st.caption(
            f"Successfully analysed {analysed_reviews} "
            f"valid reviews out of {total_reviews} uploaded records."
        )


# ==========================================================
# 12. FOOTER
# ==========================================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center; color:#8290a5; padding:12px;">
        <b>ReviewIQ</b> · P728 NLP Sentiment Analysis Project
        <br>
        Powered by TF-IDF and Calibrated Linear SVM
    </div>
    """,
    unsafe_allow_html=True
)

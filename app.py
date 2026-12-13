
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
# REVIEWIQ | P728 CUSTOMER SENTIMENT ANALYSIS
# Existing calibrated Linear SVM + fitted TF-IDF
# No retraining is performed.
# =========================================================

st.set_page_config(
    page_title="ReviewIQ | Customer Sentiment Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ------------------------- DESIGN -------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #F5F7FB;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

[data-testid="stSidebar"] {
    background: #101C35;
}

[data-testid="stSidebar"] * {
    color: #E8EEF8 !important;
}

.hero {
    background: linear-gradient(120deg, #101C35, #1B3155);
    padding: 2.2rem;
    border-radius: 20px;
    color: white;
    margin-bottom: 1.7rem;
    box-shadow: 0 12px 30px rgba(16,28,53,.12);
}

.hero-kicker {
    color: #9CCBFA;
    font-size: .82rem;
    font-weight: 700;
    letter-spacing: .12em;
    text-transform: uppercase;
}

.hero h1 {
    color: white;
    font-family: 'Manrope', sans-serif;
    font-size: 2.15rem;
    font-weight: 800;
    margin: .5rem 0;
}

.hero p {
    color: #C5D2E5;
    margin: 0;
}

.section-title {
    color: #172642;
    font-family: 'Manrope', sans-serif;
    font-weight: 800;
    font-size: 1.3rem;
    margin: .5rem 0 .8rem;
}

.subtle {
    color: #718096;
    font-size: .9rem;
}

.panel {
    background: white;
    border: 1px solid #E7ECF3;
    border-radius: 16px;
    padding: 1.35rem;
    min-height: 175px;
    box-shadow: 0 4px 16px rgba(23,38,66,.035);
}

.result-card {
    background: white;
    border: 1px solid #E7ECF3;
    border-left: 6px solid #16A36A;
    border-radius: 15px;
    padding: 1.2rem;
}

.result-positive { border-left-color: #16A36A; }
.result-negative { border-left-color: #E05252; }
.result-neutral { border-left-color: #E0A12B; }

.result-label {
    color: #718096;
    font-size: .8rem;
    font-weight: 700;
}

.result-sentiment {
    color: #172642;
    font-family: 'Manrope', sans-serif;
    font-size: 1.6rem;
    font-weight: 800;
}

.stButton > button, .stDownloadButton > button {
    border-radius: 10px;
    background: #2563EB;
    color: white;
    border: 0;
    font-weight: 700;
    min-height: 2.7rem;
}

.stButton > button:hover, .stDownloadButton > button:hover {
    background: #1D4ED8;
    color: white;
    border: 0;
}

div[data-testid="stFileUploader"] {
    background: white;
    border: 1px dashed #B9C7D9;
    border-radius: 14px;
    padding: .8rem;
}

.footer {
    text-align: center;
    color: #8793A5;
    font-size: .78rem;
    padding-top: 1.5rem;
}
</style>
""", unsafe_allow_html=True)


# ------------------------- MODEL --------------------------

MODEL_FILE = "calibrated_linear_svm_sentiment_model.pkl"

@st.cache_resource
def load_model():
    artifacts = joblib.load(MODEL_FILE)
    return artifacts["model"], artifacts["tfidf"]


try:
    model, tfidf = load_model()
except Exception as e:
    st.error(
        f"Unable to load {MODEL_FILE}. "
        "Please check that the model file is in the same GitHub folder as app.py."
    )
    st.stop()


# ---------------------- PREPROCESSING ---------------------

@st.cache_resource
def load_stopwords():
    nltk.download("stopwords", quiet=True)
    words = set(stopwords.words("english"))
    return words - {"not", "no", "nor", "never"}


english_stopwords = load_stopwords()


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

    return re.sub(r"\s+", " ", "".join(result)).strip()


def preprocess_text(text):
    cleaned_text = clean_punctuation(text)
    expanded_text = contractions.fix(cleaned_text)
    words = expanded_text.split()

    filtered_words = [
        word for word in words
        if word not in english_stopwords
    ]

    return " ".join(filtered_words)


# ----------------------- PREDICTION -----------------------

SENTIMENT_ORDER = ["Negative", "Neutral", "Positive"]

def sentiment_emoji(label):
    return {
        "Positive": "😊",
        "Neutral": "😐",
        "Negative": "😞"
    }.get(label, "•")


def predict_one(text):
    processed = preprocess_text(text)

    if not processed.strip():
        return None, None

    vector = tfidf.transform([processed])
    prediction = model.predict(vector)[0]
    probabilities = model.predict_proba(vector)[0]

    probability_map = {
        label: float(probabilities[list(model.classes_).index(label)])
        for label in model.classes_
    }

    return prediction, probability_map


def predict_many(texts):
    processed = [
        preprocess_text(x) if str(x).strip() else ""
        for x in texts
    ]

    valid_positions = [
        i for i, value in enumerate(processed)
        if value.strip()
    ]

    predictions = [None] * len(processed)
    probability_maps = [None] * len(processed)

    if valid_positions:
        matrix = tfidf.transform(
            [processed[i] for i in valid_positions]
        )

        batch_predictions = model.predict(matrix)
        batch_probabilities = model.predict_proba(matrix)

        for row_num, original_pos in enumerate(valid_positions):
            predictions[original_pos] = batch_predictions[row_num]

            probability_maps[original_pos] = {
                label: float(
                    batch_probabilities[row_num][
                        list(model.classes_).index(label)
                    ]
                )
                for label in model.classes_
            }

    return predictions, probability_maps


# -------------------- NAVIGATION CALLBACK -----------------

PAGE_OPTIONS = ["Overview", "Single Review", "Bulk Analysis"]

if "main_navigation" not in st.session_state:
    st.session_state["main_navigation"] = "Overview"


def navigate_to(page_name):
    # Callback runs before Streamlit recreates the radio widget.
    st.session_state["main_navigation"] = page_name


# ------------------------- SIDEBAR -------------------------

with st.sidebar:

    st.markdown("## 📊 ReviewIQ")
    st.caption("Customer Sentiment Intelligence")
    st.markdown("---")

    page = st.radio(
        "NAVIGATION",
        PAGE_OPTIONS,
        key="main_navigation"
    )

    st.markdown("---")
    st.markdown("**MODEL INFORMATION**")
    st.caption("Calibrated Linear SVM")
    st.caption("TF-IDF feature extraction")
    st.caption("Three sentiment classes")
    st.markdown("---")
    st.caption("P728 · NLP Sentiment Analysis")


# --------------------------- HERO --------------------------

st.markdown("""
<div class="hero">
    <div class="hero-kicker">AI-powered customer intelligence</div>
    <h1>Understand what your customers feel.</h1>
    <p>Turn customer feedback into clear, actionable sentiment insights.</p>
</div>
""", unsafe_allow_html=True)


# ------------------------- OVERVIEW ------------------------

if page == "Overview":

    st.markdown(
        '<div class="section-title">Your sentiment workspace</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtle">Analyse individual feedback or upload a dataset to discover customer sentiment patterns.</div>',
        unsafe_allow_html=True
    )

    st.write("")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("""
        <div class="panel">
            <div style="font-size:1.7rem">📝</div>
            <h3 style="color:#172642">Single review analysis</h3>
            <p style="color:#718096">
            Predict Positive, Neutral or Negative sentiment
            and view the probability distribution.
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.button(
            "Analyse a review →",
            key="go_single",
            use_container_width=True,
            on_click=navigate_to,
            args=("Single Review",)
        )

    with col2:

        st.markdown("""
        <div class="panel">
            <div style="font-size:1.7rem">📁</div>
            <h3 style="color:#172642">Bulk review analysis</h3>
            <p style="color:#718096">
            Upload CSV or Excel reviews, explore sentiment
            trends and download the prediction report.
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.button(
            "Analyse a dataset →",
            key="go_bulk",
            use_container_width=True,
            on_click=navigate_to,
            args=("Bulk Analysis",)
        )

    st.write("")
    st.markdown(
        '<div class="section-title">How ReviewIQ works</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3 = st.columns(3)

    steps = [
        ("01", "Input reviews",
         "Enter a review or upload a CSV / Excel file."),
        ("02", "AI prediction",
         "Existing calibrated Linear SVM analyses the review."),
        ("03", "Explore insights",
         "Understand sentiment patterns and download reports.")
    ]

    for col, step in zip([c1, c2, c3], steps):
        number, heading, description = step

        with col:
            st.markdown(f"""
            <div class="panel">
                <h3 style="color:#2563EB">{number}</h3>
                <h4 style="color:#172642">{heading}</h4>
                <p style="color:#718096">{description}</p>
            </div>
            """, unsafe_allow_html=True)


# ---------------------- SINGLE REVIEW ----------------------

elif page == "Single Review":

    st.markdown(
        '<div class="section-title">📝 Analyse a customer review</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtle">Enter an English-language customer review to estimate its sentiment.</div>',
        unsafe_allow_html=True
    )

    review = st.text_area(
        "Customer review",
        placeholder="Example: The camera quality is excellent and the battery lasts all day.",
        height=145,
        key="single_review_input"
    )

    if st.button("✨ Analyse sentiment", key="single_prediction"):

        if not review.strip():
            st.warning("Please enter a customer review.")

        else:
            sentiment, probabilities = predict_one(review)

            if sentiment is None:
                st.warning("Please enter a valid review.")

            else:
                st.session_state["single_review_result"] = {
                    "review": review,
                    "sentiment": sentiment,
                    "probabilities": probabilities
                }

    if "single_review_result" in st.session_state:

        result = st.session_state["single_review_result"]
        sentiment = result["sentiment"]
        probabilities = result["probabilities"]

        percent = probabilities[sentiment] * 100
        css_class = f"result-{sentiment.lower()}"

        st.write("")
        st.markdown(
            '<div class="section-title">Prediction result</div>',
            unsafe_allow_html=True
        )

        st.markdown(f"""
        <div class="result-card {css_class}">
            <div class="result-label">PREDICTED SENTIMENT</div>
            <div class="result-sentiment">
                {sentiment_emoji(sentiment)} {sentiment}
            </div>
            <div class="subtle">
                Highest estimated class probability: {percent:.2f}%
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.write("")
        st.markdown(
            '<div class="section-title">Sentiment probability distribution</div>',
            unsafe_allow_html=True
        )

        p1, p2, p3 = st.columns(3)

        for col, label in zip(
            [p1, p2, p3], SENTIMENT_ORDER
        ):
            with col:
                st.metric(
                    label,
                    f"{probabilities[label] * 100:.2f}%"
                )

        prob_df = pd.DataFrame({
            "Probability (%)": [
                probabilities[label] * 100
                for label in SENTIMENT_ORDER
            ]
        }, index=SENTIMENT_ORDER)

        st.bar_chart(
            prob_df,
            height=280
        )

        st.caption(
            "Probability values are model estimates and do not guarantee prediction correctness."
        )

        with st.expander("View the analysed review"):
            st.write(result["review"])


# ----------------------- BULK ANALYSIS ---------------------

elif page == "Bulk Analysis":

    st.markdown(
        '<div class="section-title">📁 Bulk review analysis</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtle">Upload a CSV or Excel file containing customer reviews.</div>',
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "Upload review dataset",
        type=["csv", "xlsx"],
        help="Your file should contain a column with customer review text."
    )

    if uploaded_file is not None:

        try:
            if uploaded_file.name.lower().endswith(".csv"):
                uploaded_data = pd.read_csv(uploaded_file)
            else:
                uploaded_data = pd.read_excel(uploaded_file)

            if uploaded_data.empty or len(uploaded_data.columns) == 0:
                st.warning("The uploaded file is empty.")
                st.stop()

            st.markdown(
                '<div class="section-title">Dataset preview</div>',
                unsafe_allow_html=True
            )

            st.dataframe(
                uploaded_data.head(8),
                use_container_width=True,
                hide_index=True
            )

            column_names = list(uploaded_data.columns)

            # Automatically select a likely review column.
            preferred_names = [
                "review", "reviews", "body", "text",
                "customer_review", "review_text"
            ]

            lower_names = {
                str(col).strip().lower(): col
                for col in column_names
            }

            default_column = None

            for name in preferred_names:
                if name in lower_names:
                    default_column = lower_names[name]
                    break

            if default_column is None:
                default_column = column_names[0]

            text_column = st.selectbox(
                "Select the customer review column",
                options=column_names,
                index=column_names.index(default_column)
            )

            if st.button(
                "✨ Analyse all reviews",
                key="bulk_prediction"
            ):

                with st.spinner("Analysing customer reviews..."):

                    review_texts = (
                        uploaded_data[text_column]
                        .fillna("")
                        .astype(str)
                        .tolist()
                    )

                    predictions, probability_maps = predict_many(
                        review_texts
                    )

                    # Customer-facing output contains predictions only.
                    results = pd.DataFrame({
                        "Customer Review": review_texts,
                        "Predicted Sentiment": predictions,
                        "Negative Probability (%)": [
                            round(p.get("Negative", 0) * 100, 2)
                            if p else np.nan
                            for p in probability_maps
                        ],
                        "Neutral Probability (%)": [
                            round(p.get("Neutral", 0) * 100, 2)
                            if p else np.nan
                            for p in probability_maps
                        ],
                        "Positive Probability (%)": [
                            round(p.get("Positive", 0) * 100, 2)
                            if p else np.nan
                            for p in probability_maps
                        ]
                    })

                    st.session_state["bulk_results"] = results
                    st.session_state["bulk_source_name"] = uploaded_file.name

        except Exception as e:
            st.error(f"Unable to process the uploaded file: {e}")

    # -------------------- BULK RESULTS ---------------------

    if "bulk_results" in st.session_state:

        results = st.session_state["bulk_results"]

        valid = results["Predicted Sentiment"].dropna()

        counts = (
            valid.value_counts()
            .reindex(SENTIMENT_ORDER, fill_value=0)
        )

        total = len(results)
        analysed = int(counts.sum())
        skipped = total - analysed

        positive_pct = (
            counts["Positive"] / analysed * 100
            if analysed else 0
        )

        neutral_pct = (
            counts["Neutral"] / analysed * 100
            if analysed else 0
        )

        negative_pct = (
            counts["Negative"] / analysed * 100
            if analysed else 0
        )

        st.write("")
        st.markdown(
            '<div class="section-title">📊 Sentiment intelligence dashboard</div>',
            unsafe_allow_html=True
        )

        m1, m2, m3, m4 = st.columns(4)

        m1.metric("Total reviews", f"{total:,}")
        m2.metric("Positive", f"{counts['Positive']:,}",
                  f"{positive_pct:.1f}%")
        m3.metric("Neutral", f"{counts['Neutral']:,}",
                  f"{neutral_pct:.1f}%")
        m4.metric("Negative", f"{counts['Negative']:,}",
                  f"{negative_pct:.1f}%")

        if skipped > 0:
            st.info(
                f"{skipped} empty or unusable review(s) were skipped."
            )

        st.write("")

        left, right = st.columns(2)

        with left:
            st.markdown(
                '<div class="section-title">Sentiment distribution</div>',
                unsafe_allow_html=True
            )

            distribution = pd.DataFrame({
                "Number of reviews": counts
            })

            st.bar_chart(
                distribution,
                height=280
            )

        with right:
            st.markdown(
                '<div class="section-title">Sentiment share (%)</div>',
                unsafe_allow_html=True
            )

            share = pd.DataFrame({
                "Share (%)": [
                    negative_pct,
                    neutral_pct,
                    positive_pct
                ]
            }, index=SENTIMENT_ORDER)

            st.bar_chart(
                share,
                height=280
            )

        st.write("")
        st.markdown(
            '<div class="section-title">Customer sentiment summary</div>',
            unsafe_allow_html=True
        )

        if analysed > 0:

            if positive_pct > negative_pct:
                st.success(
                    f"Most customer feedback is positive. "
                    f"{positive_pct:.1f}% of analysed reviews "
                    "express positive sentiment."
                )

            elif negative_pct > positive_pct:
                st.warning(
                    f"Negative feedback is higher. "
                    f"{negative_pct:.1f}% of analysed reviews "
                    "express negative sentiment. Consider reviewing "
                    "the main customer concerns."
                )

            else:
                st.info(
                    "Positive and negative feedback are currently balanced."
                )

        st.write("")
        st.markdown(
            '<div class="section-title">Prediction results explorer</div>',
            unsafe_allow_html=True
        )

        filter_choice = st.selectbox(
            "Filter reviews",
            ["All", "Positive", "Neutral", "Negative"]
        )

        if filter_choice == "All":
            filtered_results = results
        else:
            filtered_results = results[
                results["Predicted Sentiment"] == filter_choice
            ]

        st.caption(
            f"Showing {len(filtered_results):,} of {total:,} reviews"
        )

        st.dataframe(
            filtered_results,
            use_container_width=True,
            hide_index=True
        )

        csv_data = results.to_csv(
            index=False
        ).encode("utf-8-sig")

        st.download_button(
            "⬇️ Download sentiment report",
            data=csv_data,
            file_name="ReviewIQ_sentiment_analysis_report.csv",
            mime="text/csv"
        )


# -------------------------- FOOTER -------------------------

st.markdown("---")

st.markdown("""
<div class="footer">
    ReviewIQ · P728 NLP Sentiment Analysis<br>
    TF-IDF + Calibrated Linear SVM<br>
    Probability values are model estimates and do not guarantee prediction correctness.
</div>
""", unsafe_allow_html=True)

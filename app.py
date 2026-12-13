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
# REVIEWIQ | P728 CUSTOMER REVIEW SENTIMENT ANALYSIS
# Uses existing calibrated Linear SVM + fitted TF-IDF.
# No model training or retraining is performed.
# =========================================================

st.set_page_config(
    page_title="ReviewIQ | Customer Sentiment Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------- DESIGN -----------------------

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    .stApp {
        background: #F5F7FB;
    }
    [data-testid="stHeader"] {
        background: rgba(245,247,251,0.92);
    }
    .block-container {
        padding-top: 1.6rem;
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
        background: linear-gradient(120deg, #101C35 0%, #1B3155 100%);
        padding: 2rem 2.1rem;
        border-radius: 20px;
        color: white;
        margin-bottom: 1.4rem;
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
        margin: .45rem 0 .35rem 0;
    }
    .hero p {
        color: #C5D2E5;
        margin: 0;
        font-size: 1rem;
    }
    .section-title {
        color: #172642;
        font-family: 'Manrope', sans-serif;
        font-weight: 800;
        font-size: 1.25rem;
        margin: .3rem 0 .8rem 0;
    }
    .subtle {
        color: #718096;
        font-size: .88rem;
    }
    .panel {
        background: white;
        border: 1px solid #E7ECF3;
        border-radius: 16px;
        padding: 1.2rem 1.25rem;
        box-shadow: 0 4px 16px rgba(23,38,66,.035);
    }
    .metric-label {
        color: #718096;
        font-size: .82rem;
        font-weight: 600;
        margin-bottom: .35rem;
    }
    .metric-value {
        color: #172642;
        font-family: 'Manrope', sans-serif;
        font-size: 1.8rem;
        font-weight: 800;
        line-height: 1.15;
    }
    .metric-note {
        color: #8793A5;
        font-size: .76rem;
        margin-top: .3rem;
    }
    .result-card {
        background: white;
        border: 1px solid #E7ECF3;
        border-left: 6px solid #16A36A;
        border-radius: 15px;
        padding: 1.1rem 1.25rem;
        box-shadow: 0 4px 16px rgba(23,38,66,.04);
    }
    .result-negative { border-left-color: #E05252; }
    .result-neutral { border-left-color: #E0A12B; }
    .result-positive { border-left-color: #16A36A; }
    .result-label {
        color: #718096;
        font-size: .82rem;
        font-weight: 600;
    }
    .result-sentiment {
        color: #172642;
        font-family: 'Manrope', sans-serif;
        font-size: 1.55rem;
        font-weight: 800;
        margin-top: .15rem;
    }
    .prob-row {
        display: flex;
        justify-content: space-between;
        color: #4A5870;
        font-size: .88rem;
        margin: .65rem 0 .25rem 0;
    }
    .stButton > button, .stDownloadButton > button {
        border-radius: 10px;
        border: 0;
        background: #2563EB;
        color: white;
        font-weight: 700;
        padding: .58rem 1.15rem;
        min-height: 2.65rem;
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
    div[data-testid="stTextArea"] textarea {
        border-radius: 12px;
        border: 1px solid #DCE4EF;
        background: #FBFCFE;
    }
    div[data-testid="stDataFrame"] {
        border: 1px solid #E7ECF3;
        border-radius: 12px;
        overflow: hidden;
    }
    .footer {
        text-align: center;
        color: #8793A5;
        font-size: .78rem;
        padding-top: 1.5rem;
    }
</style>
""", unsafe_allow_html=True)

# --------------------------- MODEL ------------------------

MODEL_FILE = "calibrated_linear_svm_sentiment_model.pkl"


@st.cache_resource
def load_model():
    artifacts = joblib.load(MODEL_FILE)
    model = artifacts["model"]
    tfidf = artifacts["tfidf"]
    return model, tfidf


try:
    model, tfidf = load_model()
except Exception as e:
    st.error(
        f"Could not load `{MODEL_FILE}`. Confirm that the calibrated model "
        f"file is in the same GitHub folder as app.py. Details: {e}"
    )
    st.stop()


@st.cache_resource
def load_stopwords():
    nltk.download("stopwords", quiet=True)
    words = set(stopwords.words("english"))
    return words - {"not", "no", "nor", "never"}


english_stopwords = load_stopwords()

# ---------------------- PREPROCESSING ---------------------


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


# ---------------------- PREDICTION ------------------------

SENTIMENT_ORDER = ["Negative", "Neutral", "Positive"]

SENTIMENT_COLORS = {
    "Negative": "#E05252",
    "Neutral": "#E0A12B",
    "Positive": "#16A36A"
}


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


def sentiment_emoji(label):
    return {
        "Positive": "😊",
        "Neutral": "😐",
        "Negative": "😞"
    }.get(label, "•")


def probability_frame(probability_map):
    return pd.DataFrame({
        "Sentiment": SENTIMENT_ORDER,
        "Probability": [
            probability_map.get(label, 0.0) * 100
            for label in SENTIMENT_ORDER
        ]
    })


# ------------------------- SIDEBAR ------------------------

with st.sidebar:
    st.markdown("## 📊 ReviewIQ")
    st.caption("Customer Sentiment Intelligence")
    st.markdown("---")

    page_options = ["Overview", "Single Review", "Bulk Analysis"]

    if st.session_state.get("page_choice") not in page_options:
        st.session_state["page_choice"] = "Overview"

    # Use one navigation state key to avoid duplicate widget errors.
    if "main_navigation" not in st.session_state:
        st.session_state["main_navigation"] = st.session_state["page_choice"]

    page = st.radio(
        "NAVIGATION",
        page_options,
        key="main_navigation",
        label_visibility="visible"
    )

    st.session_state["page_choice"] = page

    st.markdown("---")
    st.markdown("**MODEL INFORMATION**")
    st.caption("Calibrated Linear SVM")
    st.caption("TF-IDF feature extraction")
    st.caption("Three sentiment classes")
    st.markdown("---")
    st.caption("P728 · NLP Sentiment Analysis")


# --------------------------- HERO -------------------------

st.markdown("""
<div class="hero">
    <div class="hero-kicker">AI-powered customer intelligence</div>
    <h1>Understand what your customers feel.</h1>
    <p>Turn customer feedback into clear, actionable sentiment insights.</p>
</div>
""", unsafe_allow_html=True)


# ------------------------- OVERVIEW -----------------------

if page == "Overview":

    st.markdown(
        '<div class="section-title">Your sentiment workspace</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtle">Analyse individual feedback or upload a dataset '
        'to discover customer sentiment patterns.</div>',
        unsafe_allow_html=True
    )

    st.write("")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="panel">
            <div style="font-size:1.6rem">📝</div>
            <h3 style="color:#172642;margin:.35rem 0">
                Single review analysis
            </h3>
            <p style="color:#718096;font-size:.9rem">
                Predict Positive, Neutral or Negative sentiment and view
                the calibrated probability distribution.
            </p>
        </div>
        """, unsafe_allow_html=True)

        if st.button(
            "Analyse a review →",
            key="go_single",
            use_container_width=True
        ):
            st.session_state["main_navigation"] = "Single Review"
            st.rerun()

    with col2:
        st.markdown("""
        <div class="panel">
            <div style="font-size:1.6rem">📁</div>
            <h3 style="color:#172642;margin:.35rem 0">
                Bulk review analysis
            </h3>
            <p style="color:#718096;font-size:.9rem">
                Upload CSV or Excel reviews, explore sentiment trends
                and download the prediction report.
            </p>
        </div>
        """, unsafe_allow_html=True)

        if st.button(
            "Analyse a dataset →",
            key="go_bulk",
            use_container_width=True
        ):
            st.session_state["main_navigation"] = "Bulk Analysis"
            st.rerun()

    st.write("")

    st.markdown(
        '<div class="section-title">How ReviewIQ works</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3 = st.columns(3)

    for col, number, heading, description in [
        (c1, "01", "Input reviews",
         "Enter a review or upload a CSV / Excel file."),
        (c2, "02", "AI prediction",
         "Existing calibrated Linear SVM analyses the review."),
        (c3, "03", "Explore insights",
         "Review sentiment probabilities, patterns and reports.")
    ]:
        with col:
            st.markdown(
                f'<div class="panel">'
                f'<div style="color:#2563EB;font-weight:800;font-size:1.1rem">'
                f'{number}</div>'
                f'<h4 style="color:#172642;margin:.35rem 0">{heading}</h4>'
                f'<p style="color:#718096;font-size:.86rem">'
                f'{description}</p></div>',
                unsafe_allow_html=True
            )


# ---------------------- SINGLE REVIEW ---------------------

elif page == "Single Review":

    st.markdown(
        '<div class="section-title">📝 Analyse a customer review</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtle">Enter an English-language customer review '
        'to estimate its sentiment.</div>',
        unsafe_allow_html=True
    )

    review = st.text_area(
        "Customer review",
        placeholder="Example: The camera quality is excellent and the battery lasts all day.",
        height=145,
        label_visibility="collapsed",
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

        st.markdown(
            f'<div class="result-card {css_class}">'
            f'<div class="result-label">PREDICTED SENTIMENT</div>'
            f'<div class="result-sentiment">'
            f'{sentiment_emoji(sentiment)} {sentiment}</div>'
            f'<div class="subtle">Highest estimated class probability: '
            f'{percent:.2f}%</div>'
            f'</div>',
            unsafe_allow_html=True
        )

        st.write("")

        st.markdown(
            '<div class="section-title">'
            'Sentiment probability distribution</div>',
            unsafe_allow_html=True
        )

        p1, p2, p3 = st.columns(3)

        for col, label in zip([p1, p2, p3], SENTIMENT_ORDER):
            with col:
                st.metric(
                    label,
                    f"{probabilities[label] * 100:.2f}%"
                )

        prob_df = probability_frame(probabilities).set_index("Sentiment")

        st.bar_chart(
            prob_df,
            y="Probability",
            color="#3478D4",
            height=250
        )

        st.caption(
            "Calibrated probability estimates from the trained model; "
            "not guarantees of prediction correctness."
        )

        with st.expander("View the analysed review"):
            st.write(result["review"])


# ----------------------- BULK ANALYSIS --------------------

elif page == "Bulk Analysis":

    st.markdown(
        '<div class="section-title">📁 Bulk review analysis</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtle">Upload a CSV or Excel file containing '
        'customer reviews.</div>',
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "Upload review dataset",
        type=["csv", "xlsx"],
        help="Your file should contain one column with customer review text."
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

            # Automatically select the review column when available.
            column_names = list(uploaded_data.columns)

            review_candidates = [
                col for col in column_names
                if str(col).strip().lower() in [
                    "review", "reviews", "review_text",
                    "text", "body", "comment"
                ]
            ]

            default_text_index = (
                column_names.index(review_candidates[0])
                if review_candidates else 0
            )

            text_column = st.selectbox(
                "Select the customer review column",
                options=column_names,
                index=default_text_index,
                help="Choose the column containing the actual written customer reviews."
            )

            # Reference labels are optional.
            reference_options = ["None (prediction only)"] + [
                col for col in column_names
                if col != text_column
            ]

            default_reference_index = (
                reference_options.index("expected_sentiment")
                if "expected_sentiment" in reference_options else 0
            )

            reference_choice = st.selectbox(
                "Reference sentiment column (optional)",
                options=reference_options,
                index=default_reference_index,
                help=(
                    "Select a human-provided sentiment label only if you "
                    "want to evaluate predictions. Leave as None for "
                    "normal customer use."
                )
            )

            if st.button(
                "✨ Analyse all reviews",
                key="bulk_prediction"
            ):

                with st.spinner("Analysing customer reviews..."):

                    results = uploaded_data.copy()

                    review_texts = (
                        results[text_column]
                        .fillna("")
                        .astype(str)
                        .tolist()
                    )

                    predictions, probability_maps = predict_many(
                        review_texts
                    )

                    results["Predicted Sentiment"] = predictions

                    results["Negative Probability (%)"] = [
                        round(p.get("Negative", 0) * 100, 2)
                        if p else np.nan
                        for p in probability_maps
                    ]

                    results["Neutral Probability (%)"] = [
                        round(p.get("Neutral", 0) * 100, 2)
                        if p else np.nan
                        for p in probability_maps
                    ]

                    results["Positive Probability (%)"] = [
                        round(p.get("Positive", 0) * 100, 2)
                        if p else np.nan
                        for p in probability_maps
                    ]

                    results["Predicted Sentiment Probability (%)"] = [
                        round(p.get(pred, 0) * 100, 2)
                        if p and pred else np.nan
                        for p, pred in zip(
                            probability_maps,
                            predictions
                        )
                    ]

                    st.session_state["bulk_results"] = results
                    st.session_state["bulk_source_name"] = uploaded_file.name

                    st.session_state["bulk_reference_column"] = (
                        None
                        if reference_choice == "None (prediction only)"
                        else reference_choice
                    )

        except Exception as e:
            st.error(f"Unable to process the uploaded file: {e}")

    # Display results after analysis.
    if "bulk_results" in st.session_state:

        results = st.session_state["bulk_results"]

        valid = results["Predicted Sentiment"].dropna()

        counts = valid.value_counts().reindex(
            SENTIMENT_ORDER,
            fill_value=0
        )

        total = len(results)
        analysed = int(counts.sum())

        positive_pct = (
            counts["Positive"] / analysed * 100
            if analysed else 0
        )

        negative_pct = (
            counts["Negative"] / analysed * 100
            if analysed else 0
        )

        neutral_pct = (
            counts["Neutral"] / analysed * 100
            if analysed else 0
        )

        # Optional evaluation against human-provided labels.
        reference_column = st.session_state.get(
            "bulk_reference_column"
        )

        evaluation_data = None

        if reference_column and reference_column in results.columns:

            from sklearn.metrics import (
                accuracy_score,
                f1_score,
                confusion_matrix,
                classification_report
            )

            evaluation_data = results[
                [reference_column, "Predicted Sentiment"]
            ].dropna().copy()

            evaluation_data[reference_column] = (
                evaluation_data[reference_column]
                .astype(str)
                .str.strip()
                .str.title()
            )

            evaluation_data["Predicted Sentiment"] = (
                evaluation_data["Predicted Sentiment"]
                .astype(str)
                .str.strip()
                .str.title()
            )

            evaluation_data = evaluation_data[
                evaluation_data[reference_column].isin(SENTIMENT_ORDER)
                & evaluation_data["Predicted Sentiment"].isin(SENTIMENT_ORDER)
            ]

        st.write("")

        st.markdown(
            '<div class="section-title">'
            '📊 Sentiment intelligence dashboard</div>',
            unsafe_allow_html=True
        )

        m1, m2, m3, m4 = st.columns(4)

        m1.metric("Total reviews", f"{total:,}")
        m2.metric(
            "Positive",
            f"{counts['Positive']:,}",
            f"{positive_pct:.1f}%"
        )
        m3.metric(
            "Neutral",
            f"{counts['Neutral']:,}",
            f"{neutral_pct:.1f}%"
        )
        m4.metric(
            "Negative",
            f"{counts['Negative']:,}",
            f"{negative_pct:.1f}%"
        )

        st.write("")

        left, right = st.columns([1.05, 1])

        with left:

            st.markdown(
                '<div class="panel"><h4 style="color:#172642">'
                'Sentiment distribution</h4></div>',
                unsafe_allow_html=True
            )

            distribution = pd.DataFrame({
                "Reviews": counts
            })

            st.bar_chart(
                distribution,
                color="#3478D4",
                height=270
            )

        with right:

            st.markdown(
                '<div class="panel"><h4 style="color:#172642">'
                'Sentiment share (%)</h4></div>',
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
                color="#16A36A",
                height=270
            )

        # ---------------- MODEL EVALUATION ----------------

        if reference_column:

            st.write("")

            st.markdown(
                '<div class="section-title">'
                'Model evaluation against reference labels</div>',
                unsafe_allow_html=True
            )

            if (
                evaluation_data is not None
                and not evaluation_data.empty
            ):

                y_true = evaluation_data[reference_column]
                y_pred = evaluation_data["Predicted Sentiment"]

                accuracy = accuracy_score(y_true, y_pred)

                macro_f1 = f1_score(
                    y_true,
                    y_pred,
                    labels=SENTIMENT_ORDER,
                    average="macro",
                    zero_division=0
                )

                e1, e2, e3 = st.columns(3)

                e1.metric(
                    "Labelled reviews evaluated",
                    f"{len(evaluation_data):,}"
                )

                e2.metric(
                    "Accuracy",
                    f"{accuracy * 100:.2f}%"
                )

                e3.metric(
                    "Macro F1-score",
                    f"{macro_f1:.3f}"
                )

                matrix = confusion_matrix(
                    y_true,
                    y_pred,
                    labels=SENTIMENT_ORDER
                )

                matrix_df = pd.DataFrame(
                    matrix,
                    index=[
                        f"Actual {label}"
                        for label in SENTIMENT_ORDER
                    ],
                    columns=[
                        f"Predicted {label}"
                        for label in SENTIMENT_ORDER
                    ]
                )

                st.caption(
                    "Confusion matrix: rows are reference labels; "
                    "columns are model predictions."
                )

                st.dataframe(
                    matrix_df,
                    use_container_width=True
                )

                with st.expander(
                    "View precision, recall and F1-score by class"
                ):

                    report = classification_report(
                        y_true,
                        y_pred,
                        labels=SENTIMENT_ORDER,
                        output_dict=True,
                        zero_division=0
                    )

                    report_df = pd.DataFrame(report).transpose()

                    st.dataframe(
                        report_df.round(3),
                        use_container_width=True
                    )

            else:

                st.info(
                    "A reference column was selected, but it contains "
                    "no usable Positive / Neutral / Negative labels. "
                    "Predictions are still available below."
                )

        else:

            st.info(
                "Prediction-only mode: no reference sentiment labels "
                "were supplied. ReviewIQ has generated predictions "
                "without requiring expected_sentiment."
            )

        # ---------------- RESULTS EXPLORER ----------------

        st.write("")

        st.markdown(
            '<div class="section-title">'
            'Prediction results explorer</div>',
            unsafe_allow_html=True
        )

        filter_choice = st.selectbox(
            "Filter by predicted sentiment",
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

        # ---------------- DOWNLOAD REPORT -----------------

        csv_data = results.to_csv(
            index=False
        ).encode("utf-8-sig")

        st.download_button(
            "⬇️ Download complete sentiment report",
            data=csv_data,
            file_name="ReviewIQ_sentiment_analysis_report.csv",
            mime="text/csv"
        )


# --------------------------- FOOTER -----------------------

st.markdown("---")

st.markdown(
    '<div class="footer">ReviewIQ · P728 NLP Sentiment Analysis · '
    'TF-IDF + Calibrated Linear SVM<br>'
    'Probability values are model estimates and do not guarantee '
    'prediction correctness.</div>',
    unsafe_allow_html=True
)

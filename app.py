import io
import re
import zipfile
from collections import Counter

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer

# ============================================================
# APP CONFIGURATION
# ============================================================
st.set_page_config(
    page_title="MindfulApps | Review Intelligence",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# CUSTOM DESIGN
# ============================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    .stApp {
        background: linear-gradient(135deg, #F7F7FC 0%, #F4F8F7 55%, #FFF8F3 100%);
        color: #20283A;
    }
    [data-testid="stHeader"] { background: rgba(247,247,252,0.85); }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #202B45 0%, #283D54 100%);
    }
    [data-testid="stSidebar"] * { color: #F5F7FB !important; }
    .hero {
        padding: 30px 34px;
        border-radius: 24px;
        color: white;
        background: linear-gradient(115deg, #243B53 0%, #416B75 52%, #7D8F83 100%);
        box-shadow: 0 12px 35px rgba(36,59,83,.16);
        margin-bottom: 22px;
    }
    .hero h1 {
        font-family: 'Manrope', sans-serif;
        font-size: 2.25rem;
        font-weight: 800;
        color: white;
        margin: 0 0 8px 0;
    }
    .hero p { color: #E8F0EF; font-size: 1rem; margin: 0; }
    .eyebrow {
        text-transform: uppercase;
        letter-spacing: 2px;
        font-size: .72rem;
        font-weight: 700;
        color: #C8E1D8;
        margin-bottom: 10px;
    }
    .section-title {
        font-family: 'Manrope', sans-serif;
        font-weight: 800;
        color: #26364A;
        font-size: 1.35rem;
        margin: 14px 0 4px 0;
    }
    .section-sub { color: #6D7888; font-size: .9rem; margin-bottom: 14px; }
    .metric-card {
        background: rgba(255,255,255,.94);
        border: 1px solid #E6EAF0;
        border-radius: 18px;
        padding: 18px 20px;
        box-shadow: 0 5px 18px rgba(35,52,75,.055);
        min-height: 112px;
    }
    .metric-label { color: #6B7788; font-size: .82rem; font-weight: 600; }
    .metric-value {
        color: #243B53;
        font-family: 'Manrope', sans-serif;
        font-size: 1.85rem;
        font-weight: 800;
        margin-top: 5px;
    }
    .metric-note { color: #84909E; font-size: .75rem; margin-top: 2px; }
    .insight-card {
        background: #FFFFFF;
        border: 1px solid #E7EBF0;
        border-left: 5px solid #6A9C89;
        border-radius: 13px;
        padding: 15px 17px;
        margin: 8px 0;
        color: #354256;
    }
    .pill {
        display:inline-block; padding:5px 10px; border-radius:30px;
        background:#E4F1EC; color:#356B5A; font-size:.75rem; font-weight:700;
    }
    div[data-testid="stDataFrame"] {
        border: 1px solid #E6EAF0; border-radius: 14px; overflow: hidden;
    }
    .stButton>button {
        background: #315C63; color: white; border: 0; border-radius: 10px;
        font-weight: 700; padding: .55rem 1rem;
    }
    .stButton>button:hover { background: #24474D; color: white; }
    .small-note { color:#788596; font-size:.78rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# DATA LOADING AND NORMALISATION
# ============================================================
EXPECTED_COLUMNS = {
    "app_name": ["app_name", "app name", "application", "app"],
    "review_text": ["review_text", "review text", "review", "content"],
    "rating": ["rating", "score", "stars"],
    "language": ["language", "lang"],
    "date_time": ["date_time", "date/time", "date", "review_date", "at"],
    "country": ["country_scraped_from", "country", "country code"],
    "region": ["region"],
    "processed_text": ["processed_text", "cleaned_text", "clean_text"],
}

def normalise_columns(df):
    df = df.copy()
    lookup = {str(c).strip().lower(): c for c in df.columns}
    rename = {}
    for target, aliases in EXPECTED_COLUMNS.items():
        for alias in aliases:
            if alias in lookup:
                rename[lookup[alias]] = target
                break
    df = df.rename(columns=rename)

    required = ["app_name", "review_text", "rating"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required columns: {missing}. "
            f"Available columns: {list(df.columns)}"
        )

    for c in ["language", "country", "region", "processed_text"]:
        if c not in df.columns:
            df[c] = ""

    if "date_time" not in df.columns:
        df["date_time"] = pd.NaT
    else:
        df["date_time"] = pd.to_datetime(
            df["date_time"], errors="coerce", dayfirst=True
        )

    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df["review_text"] = df["review_text"].fillna("").astype(str)
    df["app_name"] = df["app_name"].fillna("Unknown app").astype(str)
    df["region"] = df["region"].fillna("Unknown").astype(str)
    df["language"] = df["language"].fillna("Unknown").astype(str)
    df["country"] = df["country"].fillna("Unknown").astype(str)
    df["processed_text"] = df["processed_text"].fillna("").astype(str)

    df = df[df["review_text"].str.strip().ne("")]
    df = df[df["rating"].between(1, 5)]
    df["rating"] = df["rating"].astype(int)

    # Explicitly a rating-derived proxy, not NLP/human sentiment annotation.
    df["rating_sentiment_proxy"] = np.select(
        [df["rating"].isin([1, 2]), df["rating"].eq(3), df["rating"].isin([4, 5])],
        ["Negative", "Neutral", "Positive"],
        default="Unknown",
    )
    return df.reset_index(drop=True)

@st.cache_data(show_spinner="Reading and preparing review data...")
def load_uploaded_files(file_blobs):
    frames = []
    for name, raw in file_blobs:
        lower = name.lower()
        if lower.endswith((".xlsx", ".xls")):
            temp = pd.read_excel(io.BytesIO(raw))
        elif lower.endswith(".csv"):
            # Try common encodings and delimiter inference.
            last_error = None
            for enc in ("utf-8-sig", "cp1252", "latin1"):
                try:
                    temp = pd.read_csv(
                        io.BytesIO(raw), encoding=enc, sep=None,
                        engine="python", on_bad_lines="warn"
                    )
                    break
                except Exception as exc:
                    last_error = exc
            else:
                raise last_error
        else:
            continue
        temp = normalise_columns(temp)
        if "asia" in name.lower():
            temp["region"] = "Asia"
        elif "west" in name.lower():
            temp["region"] = "West"
        frames.append(temp)
    if not frames:
        return pd.DataFrame()
    result = pd.concat(frames, ignore_index=True)
    # Remove only exact duplicate records; report how many were removed.
    before = len(result)
    result = result.drop_duplicates(
        subset=["app_name", "review_text", "rating", "date_time", "country"],
        keep="first"
    ).reset_index(drop=True)
    result.attrs["duplicates_removed"] = before - len(result)
    return result

def make_metric(label, value, note, accent):
    st.markdown(
        f"""
        <div class="metric-card" style="border-top:4px solid {accent};">
          <div class="metric-label">{label}</div>
          <div class="metric-value">{value}</div>
          <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

def text_for_analysis(df):
    use_processed = (
        "processed_text" in df.columns
        and df["processed_text"].fillna("").str.strip().ne("").mean() > 0.5
    )
    if use_processed:
        return df["processed_text"].fillna("").astype(str)
    return (
        df["review_text"].fillna("").astype(str)
        .str.lower()
        .str.replace(r"http\S+|www\S+", " ", regex=True)
        .str.replace(r"[^a-zA-Z\s']", " ", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

def top_terms(texts, n=15, ngram=(1, 1)):
    texts = [t for t in texts if isinstance(t, str) and len(t.split()) >= 1]
    if len(texts) < 3:
        return pd.DataFrame(columns=["Term", "Frequency"])
    vec = CountVectorizer(
        stop_words="english",
        ngram_range=ngram,
        max_features=5000,
        min_df=2,
    )
    try:
        matrix = vec.fit_transform(texts)
        counts = np.asarray(matrix.sum(axis=0)).ravel()
        names = vec.get_feature_names_out()
        order = counts.argsort()[::-1][:n]
        return pd.DataFrame({
            "Term": names[order],
            "Frequency": counts[order].astype(int),
        })
    except ValueError:
        return pd.DataFrame(columns=["Term", "Frequency"])

# ============================================================
# SIDEBAR: DATA INPUT AND FILTERS
# ============================================================
with st.sidebar:
    st.markdown("## 🧠 MindfulApps")
    st.caption("Mobile app review intelligence")
    st.markdown("---")
    st.markdown("### 1. Load review data")
    uploads = st.file_uploader(
        "Upload Asia and/or West raw Excel/CSV files",
        type=["xlsx", "xls", "csv"],
        accept_multiple_files=True,
        help="Recommended: mental_health_reviews_asia (1).xlsx and mental_health_reviews_west.xlsx",
    )
    st.markdown(
        '<div class="small-note">Use the original raw files where possible. '
        'The supplied preprocessed Asia CSV may need parsing/encoding validation.</div>',
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.markdown("### 2. Filters")

if not uploads:
    st.markdown(
        """
        <div class="hero">
          <div class="eyebrow">RESEARCH • TEXT MINING • USER EXPERIENCE</div>
          <h1>Beyond Star Ratings</h1>
          <p>Discover what users really think about mental health and meditation applications.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.info(
        "Upload one or both original Excel datasets in the sidebar to open the dashboard. "
        "No sample or fabricated review data is displayed."
    )
    st.markdown("#### Expected dataset fields")
    st.write(
        "App name · Review text · Rating · Language · Date/time · Country · Region"
    )
    st.stop()

file_blobs = [(f.name, f.getvalue()) for f in uploads]
try:
    raw_df = load_uploaded_files(file_blobs)
except Exception as exc:
    st.error(f"Could not read the uploaded file(s): {exc}")
    st.stop()

if raw_df.empty:
    st.error("No valid reviews were found in the uploaded file(s).")
    st.stop()

with st.sidebar:
    apps = sorted(raw_df["app_name"].dropna().unique().tolist())
    regions = sorted(raw_df["region"].dropna().unique().tolist())
    languages = sorted(raw_df["language"].dropna().unique().tolist())

    selected_apps = st.multiselect("Applications", apps, default=apps)
    selected_regions = st.multiselect("Regions", regions, default=regions)
    selected_languages = st.multiselect(
        "Languages", languages,
        default=["en"] if "en" in languages else languages
    )
    min_rating, max_rating = st.slider(
        "Rating range", 1, 5, (1, 5)
    )
    st.caption(f"Loaded records: {len(raw_df):,}")

df = raw_df[
    raw_df["app_name"].isin(selected_apps)
    & raw_df["region"].isin(selected_regions)
    & raw_df["language"].isin(selected_languages)
    & raw_df["rating"].between(min_rating, max_rating)
].copy()

if df.empty:
    st.warning("No reviews match the selected filters. Change the filters in the sidebar.")
    st.stop()

# ============================================================
# HERO
# ============================================================
st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">MOBILE APP EXPERIENCE INTELLIGENCE</div>
      <h1>Beyond Star Ratings</h1>
      <p>What do users really think about mental health and meditation apps?</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="section-title">Your review landscape</div>'
    '<div class="section-sub">Descriptive view of the currently selected reviews.</div>',
    unsafe_allow_html=True,
)

# ============================================================
# KPI CARDS
# ============================================================
total = len(df)
avg_rating = df["rating"].mean()
negative = int((df["rating_sentiment_proxy"] == "Negative").sum())
positive = int((df["rating_sentiment_proxy"] == "Positive").sum())
neutral = int((df["rating_sentiment_proxy"] == "Neutral").sum())
app_count = df["app_name"].nunique()

k1, k2, k3, k4 = st.columns(4)
with k1:
    make_metric("TOTAL REVIEWS", f"{total:,}", f"Across {app_count} selected app(s)", "#5B8E7D")
with k2:
    make_metric("AVERAGE RATING", f"{avg_rating:.2f}/5", "Mean star rating", "#E3A45B")
with k3:
    make_metric("POSITIVE RATING PROXY", f"{positive:,}", f"{positive/total:.1%} of selected reviews", "#79A98F")
with k4:
    make_metric("NEGATIVE RATING PROXY", f"{negative:,}", f"{negative/total:.1%} of selected reviews", "#D98282")

st.markdown(
    '<div class="small-note">Sentiment proxy definition: ratings 1–2 = Negative, '
    '3 = Neutral, 4–5 = Positive. This is derived from star ratings and is not '
    'independent sentiment-model output.</div>',
    unsafe_allow_html=True,
)

# ============================================================
# OVERVIEW CHARTS
# ============================================================
st.markdown('<div class="section-title">How are users rating these apps?</div>', unsafe_allow_html=True)
c1, c2 = st.columns(2)

with c1:
    rating_counts = (
        df["rating"].value_counts().reindex([1, 2, 3, 4, 5], fill_value=0)
        .rename_axis("Rating").reset_index(name="Reviews")
    )
    fig = px.bar(
        rating_counts, x="Rating", y="Reviews", text="Reviews",
        color="Rating", color_continuous_scale=["#D98282", "#E9B66B", "#A9B6C8", "#82B7A1", "#477D70"],
        title="Star rating distribution"
    )
    fig.update_layout(
        plot_bgcolor="white", paper_bgcolor="white",
        font_color="#354256", coloraxis_showscale=False,
        margin=dict(l=10, r=10, t=55, b=10),
    )
    st.plotly_chart(fig, use_container_width=True)

with c2:
    sentiment_counts = pd.DataFrame({
        "Rating-derived group": ["Positive", "Neutral", "Negative"],
        "Reviews": [positive, neutral, negative],
    })
    fig = px.pie(
        sentiment_counts, names="Rating-derived group", values="Reviews",
        hole=.58, color="Rating-derived group",
        color_discrete_map={
            "Positive": "#5B9A82", "Neutral": "#E7B565", "Negative": "#D87979"
        },
        title="Rating-derived sentiment groups"
    )
    fig.update_layout(
        plot_bgcolor="white", paper_bgcolor="white",
        font_color="#354256", margin=dict(l=10, r=10, t=55, b=10),
        legend_title_text="",
    )
    st.plotly_chart(fig, use_container_width=True)

# ============================================================
# APP AND REGION COMPARISON
# ============================================================
st.markdown('<div class="section-title">Compare applications and regions</div>', unsafe_allow_html=True)
c1, c2 = st.columns(2)

with c1:
    app_summary = (
        df.groupby("app_name")
        .agg(Reviews=("rating", "size"), Average_Rating=("rating", "mean"))
        .reset_index()
        .sort_values("Average_Rating", ascending=False)
    )
    fig = px.bar(
        app_summary, x="app_name", y="Average_Rating",
        color="Average_Rating", color_continuous_scale=["#E6B56D", "#83B7A0"],
        hover_data=["Reviews"], title="Average rating by application",
        range_y=[0, 5],
    )
    fig.update_layout(
        plot_bgcolor="white", paper_bgcolor="white",
        font_color="#354256", coloraxis_showscale=False,
        xaxis_title="", yaxis_title="Average rating",
        margin=dict(l=10, r=10, t=55, b=10),
    )
    st.plotly_chart(fig, use_container_width=True)

with c2:
    region_summary = (
        df.groupby("region")
        .agg(Reviews=("rating", "size"), Average_Rating=("rating", "mean"))
        .reset_index()
    )
    fig = px.bar(
        region_summary, x="region", y="Average_Rating",
        color="region", text="Reviews",
        color_discrete_sequence=["#5C8292", "#D69A78", "#8BAA91"],
        title="Average rating by region", range_y=[0, 5],
    )
    fig.update_layout(
        plot_bgcolor="white", paper_bgcolor="white",
        font_color="#354256", showlegend=False,
        xaxis_title="", yaxis_title="Average rating",
        margin=dict(l=10, r=10, t=55, b=10),
    )
    st.plotly_chart(fig, use_container_width=True)

# ============================================================
# TEMPORAL ANALYSIS
# ============================================================
st.markdown('<div class="section-title">Review activity over time</div>', unsafe_allow_html=True)
dated = df.dropna(subset=["date_time"]).copy()
if not dated.empty:
    dated["Month"] = dated["date_time"].dt.to_period("M").astype(str)
    monthly = (
        dated.groupby(["Month", "region"])
        .size().reset_index(name="Reviews")
    )
    fig = px.line(
        monthly, x="Month", y="Reviews", color="region",
        markers=True, title="Monthly review volume by region",
        color_discrete_sequence=["#5B8E7D", "#D58B68", "#7D78A8"],
    )
    fig.update_layout(
        plot_bgcolor="white", paper_bgcolor="white",
        font_color="#354256", xaxis_title="", yaxis_title="Number of reviews",
        margin=dict(l=10, r=10, t=55, b=10),
    )
    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("No valid review dates are available for the selected data.")

# ============================================================
# TEXT EXPLORATION
# ============================================================
st.markdown('<div class="section-title">What are users talking about?</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-sub">Exploratory word and phrase frequencies. '
    'These are not topic-model outputs.</div>',
    unsafe_allow_html=True,
)

analysis_text = text_for_analysis(df)
valid_text = analysis_text[analysis_text.str.strip().ne("")]
# Cap computation for responsiveness; deterministic sample.
if len(valid_text) > 20000:
    valid_text = valid_text.sample(20000, random_state=42)

t1, t2 = st.columns(2)
with t1:
    unigrams = top_terms(valid_text.tolist(), n=15, ngram=(1, 1))
    if not unigrams.empty:
        fig = px.bar(
            unigrams.sort_values("Frequency"),
            x="Frequency", y="Term", orientation="h",
            title="Most frequent terms",
            color="Frequency", color_continuous_scale=["#B8D6CB", "#477D70"],
        )
        fig.update_layout(
            plot_bgcolor="white", paper_bgcolor="white",
            font_color="#354256", coloraxis_showscale=False,
            margin=dict(l=10, r=10, t=55, b=10),
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Not enough usable text to calculate frequent terms.")

with t2:
    bigrams = top_terms(valid_text.tolist(), n=15, ngram=(2, 2))
    if not bigrams.empty:
        fig = px.bar(
            bigrams.sort_values("Frequency"),
            x="Frequency", y="Term", orientation="h",
            title="Most frequent two-word phrases",
            color="Frequency", color_continuous_scale=["#F1D6C6", "#C47B61"],
        )
        fig.update_layout(
            plot_bgcolor="white", paper_bgcolor="white",
            font_color="#354256", coloraxis_showscale=False,
            margin=dict(l=10, r=10, t=55, b=10),
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Not enough usable text to calculate bigrams.")

# ============================================================
# REVIEW EXPLORER
# ============================================================
st.markdown('<div class="section-title">Explore individual reviews</div>', unsafe_allow_html=True)
search_text = st.text_input("Search within review text", placeholder="Try: subscription, meditation, login, therapist...")
review_view = df.copy()
if search_text.strip():
    review_view = review_view[
        review_view["review_text"].str.contains(
            re.escape(search_text.strip()), case=False, na=False
        )
    ]

display_cols = [
    c for c in [
        "app_name", "region", "country", "rating",
        "rating_sentiment_proxy", "date_time", "review_text"
    ] if c in review_view.columns
]
st.caption(f"{len(review_view):,} matching reviews. Showing up to 300 rows.")
st.dataframe(
    review_view[display_cols].head(300),
    use_container_width=True,
    hide_index=True,
    height=430,
)

csv_bytes = review_view[display_cols].to_csv(index=False).encode("utf-8-sig")
st.download_button(
    "⬇ Download filtered reviews (CSV)",
    data=csv_bytes,
    file_name="filtered_mobile_app_reviews.csv",
    mime="text/csv",
)

# ============================================================
# DATA QUALITY AND METHODOLOGY
# ============================================================
with st.expander("Dataset quality and methodology notes"):
    st.write(f"Rows after validation and exact duplicate removal: **{len(raw_df):,}**")
    st.write(f"Rows currently selected by filters: **{len(df):,}**")
    st.write(f"Applications in selected data: **{df['app_name'].nunique()}**")
    st.write(f"Regions in selected data: **{df['region'].nunique()}**")
    st.write(f"Languages in selected data: **{df['language'].nunique()}**")
    st.write(f"Rows with missing/unparseable dates: **{df['date_time'].isna().sum():,}**")
    st.write(f"Rows with blank processed_text: **{df['processed_text'].str.strip().eq('').sum():,}**")
    st.markdown(
        """
        **Interpretation cautions**
        - The sentiment groups shown here are rating-derived proxies, not independently annotated sentiment.
        - Frequent words and bigrams are exploratory text statistics, not validated LDA/BERTopic topics.
        - Differences between regions or applications are descriptive; they do not establish causality.
        - Reviews may be multilingual. This dashboard does not translate reviews.
        - Topic modelling, OLS, Ordered Logistic Regression and relative-importance analysis must be conducted and validated separately in the research notebook.
        """
    )

st.markdown("---")
st.markdown(
    '<div style="text-align:center;color:#82909E;font-size:.78rem;">'
    'MindfulApps Review Intelligence · Academic project dashboard · '
    'Descriptive analytics, not clinical guidance</div>',
    unsafe_allow_html=True,
)

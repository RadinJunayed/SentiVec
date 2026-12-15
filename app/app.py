
import streamlit as st
import pandas as pd
import numpy as np
import faiss
import pickle
from sentence_transformers import SentenceTransformer
from transformers import pipeline
import time
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime

# PAGE CONFIGURATION

st.set_page_config(
    page_title="Sentiment-Aware Review Finder",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CUSTOM CSS STYLING (FINAL)

st.markdown("""
<style>
    /* Main background - Light gradient */
    .main {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    }

    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1e3a8a 0%, #1e40af 100%);
    }

    [data-testid="stSidebar"] * {
        color: white !important;
    }

    /* Fix selectbox text visibility */
    [data-testid="stSidebar"] .stSelectbox > div > div {
        background-color: white !important;
        color: #1e293b !important;
    }

    [data-testid="stSidebar"] .stSelectbox option {
        background-color: white !important;
        color: #1e293b !important;
    }

    /* Card styling */
    .metric-card {
        background: white;
        padding: 25px;
        border-radius: 15px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.1);
        margin: 10px 0;
        border-left: 5px solid #3b82f6;
    }

    .metric-card h4 {
        color: #1e40af !important;
        margin: 0 0 10px 0 !important;
        font-size: 14px !important;
        font-weight: 600 !important;
    }

    .metric-card h2 {
        color: #1e293b !important;
        margin: 5px 0 !important;
        font-size: 32px !important;
    }

    .metric-card p {
        color: #64748b !important;
        margin: 5px 0 0 0 !important;
        font-size: 14px !important;
    }

    /* Result card */
    .result-card {
        background: white;
        padding: 25px;
        border-radius: 12px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        margin: 15px 0;
        border-top: 4px solid #3b82f6;
        transition: all 0.3s;
    }

    .result-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 6px 16px rgba(0,0,0,0.12);
    }

    .result-card .rank-badge {
        background: linear-gradient(135deg, #3b82f6 0%, #1e40af 100%);
        color: white;
        padding: 8px 16px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 20px;
        display: inline-block;
    }

    .result-card .review-text {
        color: #1e293b !important;
        font-size: 15px !important;
        line-height: 1.7 !important;
        margin: 15px 0 0 0 !important;
    }

    /* Headers */
    h1 {
        color: #1e293b !important;
        font-family: "Helvetica Neue", sans-serif;
        font-weight: 800;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }

    h2, h3 {
        color: #1e40af !important;
        font-family: "Helvetica Neue", sans-serif;
    }

    /* Buttons */
    .stButton>button {
        background: linear-gradient(90deg, #3b82f6 0%, #1e40af 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 12px 24px;
        font-weight: 600;
        font-size: 15px;
        box-shadow: 0 4px 12px rgba(59, 130, 246, 0.3);
        transition: all 0.3s;
    }

    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 16px rgba(59, 130, 246, 0.4);
    }

    /* Text input */
    .stTextInput>div>div>input, .stTextArea>div>div>textarea {
        border-radius: 8px;
        border: 2px solid #3b82f6;
        padding: 12px;
        font-size: 15px;
        background: white;
        color: #1e293b;
    }

    /* Sentiment badges */
    .sentiment-positive {
        background: #10b981;
        color: white;
        padding: 6px 16px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 14px;
        display: inline-block;
    }

    .sentiment-negative {
        background: #ef4444;
        color: white;
        padding: 6px 16px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 14px;
        display: inline-block;
    }

    /* Score badge */
    .score-badge {
        background: linear-gradient(135deg, #8b5cf6 0%, #6366f1 100%);
        color: white;
        padding: 8px 16px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 16px;
        display: inline-block;
    }

    /* Welcome box */
    .welcome-box {
        background: white;
        border-radius: 20px;
        padding: 40px;
        box-shadow: 0 4px 16px rgba(0,0,0,0.1);
    }

    .welcome-box h2 {
        color: #1e40af !important;
        font-size: 2.2em !important;
    }

    .welcome-box p {
        color: #475569 !important;
        font-size: 1.1em !important;
        line-height: 1.8 !important;
    }

    .feature-box {
        background: #f8fafc;
        padding: 20px;
        border-radius: 10px;
        border-left: 4px solid #3b82f6;
    }

    .feature-box h4 {
        color: #1e40af !important;
        margin-bottom: 8px !important;
    }

    .feature-box p {
        color: #64748b !important;
        margin: 0 !important;
    }

    /* Query box */
    .query-box {
        background: white;
        padding: 20px;
        border-radius: 12px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        margin: 10px 0;
        border-left: 4px solid #8b5cf6;
    }

    .query-box .query-label {
        color: #6366f1;
        font-weight: 600;
        font-size: 14px;
        margin-bottom: 8px;
    }

    .query-box .query-text {
        color: #1e293b;
        font-size: 15px;
        font-style: italic;
    }
</style>
""", unsafe_allow_html=True)

# LOAD MODELS AND DATA

@st.cache_resource
def load_resources():
    """Load all models, indexes, and data"""

    # Load embedding model
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

    # Load sentiment classifier
    sentiment_classifier = pipeline(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english",
        device=-1
    )

    # Load FAISS indexes
    indexes = {
        "flatl2": faiss.read_index("faiss_flat.index"),
        "ivf": faiss.read_index("faiss_ivf.index"),
        "hnsw": faiss.read_index("faiss_hnsw.index"),
        "ivfpq": faiss.read_index("faiss_ivfpq.index")
    }

    # Load embeddings
    embeddings_normalized = np.load("embeddings_normalized.npy")

    # Load dataframe
    df = pd.read_csv("reviews_processed.csv")

    return embedding_model, sentiment_classifier, indexes, embeddings_normalized, df

# Load everything
with st.spinner("🚀 Loading AI models and data..."):
    embedding_model, sentiment_classifier, indexes, embeddings_normalized, df = load_resources()

# RETRIEVAL FUNCTION

def search_reviews(query_text, k, index_type, filter_by_sentiment):
    """Main search function"""
    start_time = time.time()

    # Truncate query
    query_text = query_text[:2000] if len(query_text) > 2000 else query_text

    # Infer sentiment
    sentiment_result = sentiment_classifier(query_text, truncation=True, max_length=512)[0]
    inferred_sentiment = sentiment_result["label"].lower()
    sentiment_confidence = sentiment_result["score"]
    sentiment_label = 1 if inferred_sentiment == "positive" else 0

    # Encode query
    query_embedding = embedding_model.encode([query_text], convert_to_numpy=True)
    query_embedding = query_embedding / np.linalg.norm(query_embedding, axis=1, keepdims=True)

    # Select index
    index = indexes[index_type]

    # Search
    if filter_by_sentiment:
        search_k = min(k * 10, len(df))
        distances, indices = index.search(query_embedding, search_k)

        # Filter by sentiment
        retrieved_sentiments = df.iloc[indices[0]]["sentiment_label"].values
        mask = retrieved_sentiments == sentiment_label
        filtered_indices = indices[0][mask][:k]
        filtered_distances = distances[0][mask][:k]
    else:
        distances, indices = index.search(query_embedding, k)
        filtered_indices = indices[0]
        filtered_distances = distances[0]

    query_time = time.time() - start_time

    # Prepare results with cosine similarity
    results_df = df.iloc[filtered_indices][["review_clean", "sentiment", "sentiment_label"]].copy()
    results_df["similarity_score"] = 1 - (filtered_distances / 2)  # Convert to cosine similarity
    results_df["rank"] = range(1, len(results_df) + 1)
    results_df = results_df.reset_index(drop=True)

    return results_df, query_time, inferred_sentiment, sentiment_confidence

# HEADER

st.markdown("<h1 style=\\'text-align: center; font-size: 3em; margin-bottom: 10px;\\'>🎬 Sentiment-Aware Review Finder</h1>", unsafe_allow_html=True)
st.markdown("<p style=\\'text-align: center; color: #475569; font-size: 1.1em; margin-bottom: 30px;\\'>Advanced Vector Database Retrieval System | IMDB Movie Reviews</p>", unsafe_allow_html=True)

# SIDEBAR

st.sidebar.markdown("### ⚙️ Configuration")

# Number of results (1-30)
k = st.sidebar.slider(
    "📊 Number of Results",
    min_value=1,
    max_value=30,
    value=5,
    step=1,
    help="How many reviews to retrieve (1-30)"
)

# Index selection
index_type = st.sidebar.selectbox(
    "🔍 Search Index",
    ["flatl2", "ivf", "hnsw", "ivfpq"],
    format_func=lambda x: {
        "flatl2": "FlatL2 (Exact Search)",
        "ivf": "IVF (Fast Approximate)",
        "hnsw": "HNSW (Hierarchical)",
        "ivfpq": "IVF+PQ (Compressed)"
    }[x],
    help="Choose the FAISS index type"
)

# Sentiment filtering
filter_sentiment = st.sidebar.checkbox(
    "🎭 Enable Sentiment Filtering",
    value=True,
    help="Filter results by query sentiment"
)

st.sidebar.markdown("---")

# System stats
st.sidebar.markdown("### 📈 System Statistics")
st.sidebar.metric("Total Reviews", f"{len(df):,}")
st.sidebar.metric("Embedding Dimension", "384")
st.sidebar.metric("Active Index", index_type.upper())

st.sidebar.markdown("---")
st.sidebar.markdown("### 🎓 About")
st.sidebar.info("""
**Sentiment-Aware Review Finder**

This system uses:
- 🤖 SentenceTransformers for embeddings
- 🔎 FAISS for vector search
- 🎭 DistilBERT for sentiment analysis
- 📊 4 different index types

""")

# MAIN CONTENT - MULTIPLE QUERY INPUT

st.markdown("### 🔍 Enter Your Queries")
st.markdown("You can enter multiple queries at once (one per line) or use the single query input below.")

# Tab selection
tab1, tab2 = st.tabs(["📝 Single Query", "📋 Multiple Queries"])

queries_to_search = []

with tab1:
    st.markdown("**Enter a single movie review query:**")
    single_query = st.text_input(
        "",
        placeholder="e.g., This movie was amazing and emotional",
        label_visibility="collapsed",
        key="single_query"
    )

    if single_query:
        queries_to_search = [single_query]

with tab2:
    st.markdown("**Enter multiple queries (one per line):**")
    multi_queries = st.text_area(
        "",
        placeholder="This movie was amazing\\nTerrible waste of time\\nGreat cinematography but weak plot",
        height=150,
        label_visibility="collapsed",
        key="multi_queries"
    )

    if multi_queries:
        queries_to_search = [q.strip() for q in multi_queries.split("\\n") if q.strip()]

# Search button
search_col1, search_col2, search_col3 = st.columns([1, 2, 1])
with search_col2:
    search_button = st.button("🚀 Search All Queries", use_container_width=True, type="primary")

# SEARCH EXECUTION

if queries_to_search and search_button:

    st.markdown("---")
    st.markdown(f"### 📊 Processing {len(queries_to_search)} {'Query' if len(queries_to_search) == 1 else 'Queries'}")

    # Process each query
    for query_idx, query in enumerate(queries_to_search, 1):

        st.markdown(f"""
        <div class="query-box">
            <div class="query-label">Query {query_idx} of {len(queries_to_search)}</div>
            <div class="query-text">"{query}"</div>
        </div>
        """, unsafe_allow_html=True)

        with st.spinner(f"🔎 Searching query {query_idx}..."):
            results, latency, sentiment, confidence = search_reviews(
                query, k, index_type, filter_sentiment
            )

        # Metrics row
        metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)

        with metric_col1:
            st.markdown(f"""
            <div class="metric-card">
                <h4>⏱️ Query Time</h4>
                <h2>{latency*1000:.2f} ms</h2>
            </div>
            """, unsafe_allow_html=True)

        with metric_col2:
            sentiment_color = "#10b981" if sentiment == "positive" else "#ef4444"
            st.markdown(f"""
            <div class="metric-card">
                <h4>🎭 Detected Sentiment</h4>
                <h2 style="color: {sentiment_color} !important;">{sentiment.upper()}</h2>
                <p>{confidence:.1%} confidence</p>
            </div>
            """, unsafe_allow_html=True)

        with metric_col3:
            st.markdown(f"""
            <div class="metric-card">
                <h4>📝 Results Found</h4>
                <h2>{len(results)}</h2>
            </div>
            """, unsafe_allow_html=True)

        with metric_col4:
            avg_similarity = results["similarity_score"].mean()
            st.markdown(f"""
            <div class="metric-card">
                <h4>📊 Avg Similarity</h4>
                <h2>{avg_similarity:.3f}</h2>
            </div>
            """, unsafe_allow_html=True)

        # Results
        st.markdown(f"#### 🎯 Top {k} Results for Query {query_idx}")

        # Create expandable sections for better organization with many results
        with st.expander(f"View all {len(results)} results", expanded=True):
            for idx, row in results.iterrows():
                sentiment_class = "sentiment-positive" if row["sentiment"] == "positive" else "sentiment-negative"
                sentiment_emoji = "😊" if row["sentiment"] == "positive" else "😞"

                st.markdown(f"""
                <div class="result-card">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 15px;">
                        <div>
                            <span class="rank-badge">#{row["rank"]}</span>
                            <span class="{sentiment_class}" style="margin-left: 15px;">{sentiment_emoji} {row["sentiment"].upper()}</span>
                        </div>
                        <span class="score-badge">Similarity: {row["similarity_score"]:.3f}</span>
                    </div>
                    <p class="review-text">
                        {row["review_clean"][:400]}{"..." if len(row["review_clean"]) > 400 else ""}
                    </p>
                </div>
                """, unsafe_allow_html=True)

        # Separator between queries
        if query_idx < len(queries_to_search):
            st.markdown("---")

elif not queries_to_search and search_button:
    st.warning("⚠️ Please enter at least one query")

else:
    # Welcome screen
    st.markdown("---")
    st.markdown("""
    <div class="welcome-box">
        <h2 style="text-align: center; margin-bottom: 20px;">👋 Welcome to Sentiment-Aware Review Finder</h2>
        <p style="text-align: center;">
            Enter movie review queries above to find semantically similar reviews from the IMDB dataset.<br>
            Our AI-powered system uses advanced vector search and sentiment analysis to deliver accurate results.
        </p>
        <div style="margin-top: 40px;">
            <h3 style="color: #1e40af; text-align: center;">🚀 Key Features</h3>
            <div style="display: grid; grid-template-columns: repeat(2, 1fr); gap: 20px; margin-top: 20px;">
                <div class="feature-box">
                    <h4>🔍 Semantic Search</h4>
                    <p>Find reviews based on meaning, not just keywords</p>
                </div>
                <div class="feature-box">
                    <h4>🎭 Sentiment Analysis</h4>
                    <p>Automatic detection and filtering by sentiment</p>
                </div>
                <div class="feature-box">
                    <h4>📋 Multiple Queries</h4>
                    <p>Process multiple queries at once for batch analysis</p>
                </div>
                <div class="feature-box">
                    <h4>⚡ Multiple Indexes</h4>
                    <p>Choose from 4 different FAISS index types</p>
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #64748b; padding: 20px;">
    <p style="font-size: 14px;">
        Built with Streamlit • Powered by FAISS & SentenceTransformers<br>
        CSE488 Project • Vector Database Implementation
    </p>
</div>
""", unsafe_allow_html=True)
import json
import os
import joblib
import pandas as pd
from scipy import sparse
from sklearn.metrics import pairwise_distances
import streamlit as st

st.set_page_config(
    page_title="RESEARCH-RECOMMEND.",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------------------------------
# INJECT SWISS / INTERNATIONAL TYPOGRAPHIC STYLES
# --------------------------------------------------------------------------
def inject_styles():
    css_path = os.path.join(os.path.dirname(__file__), "styles.css")
    if os.path.exists(css_path):
        with open(css_path, "r") as f:
            css = f.read()
            st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

inject_styles()

MODELS_DIR = "models"

@st.cache_resource
def load_trained_artifacts():
    if not os.path.exists(os.path.join(MODELS_DIR, "knn_model.joblib")):
        return None, None, None, None, None

    # Load metadata
    metadata = {}
    meta_path = os.path.join(MODELS_DIR, "metadata.json")
    if os.path.exists(meta_path):
        with open(meta_path, "r") as f:
            metadata = json.load(f)

    # Load papers dataframe
    parquet_path = os.path.join(MODELS_DIR, "papers.parquet")
    csv_path = os.path.join(MODELS_DIR, "papers.csv")
    if os.path.exists(parquet_path):
        df = pd.read_parquet(parquet_path)
    elif os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
    else:
        return None, None, None, None, None

    # Load matrix, vectorizer, and KNN
    X = sparse.load_npz(os.path.join(MODELS_DIR, "tfidf_matrix.npz"))
    vectorizer = joblib.load(os.path.join(MODELS_DIR, "vectorizer.joblib"))
    knn = joblib.load(os.path.join(MODELS_DIR, "knn_model.joblib"))

    return df, X, vectorizer, knn, metadata

df, X, vectorizer, knn, metadata = load_trained_artifacts()

def format_authors(raw_authors):
    """Format authors into clean string e.g. 'Corinna Cortes, Vladimir Vapnik'"""
    if not raw_authors or pd.isna(raw_authors):
        return "Unknown Authors"
    if isinstance(raw_authors, str):
        cleaned = raw_authors.strip("[]").replace("'", "").replace('"', '').strip()
        parts = [p.strip() for p in cleaned.split(",") if p.strip()]
        return ", ".join(parts) if parts else "Unknown Authors"
    if isinstance(raw_authors, list):
        return ", ".join(str(a) for a in raw_authors)
    return str(raw_authors)

# --------------------------------------------------------------------------
# TOP NAVIGATION (SWISS MINIMAL)
# --------------------------------------------------------------------------
st.markdown(
    """
    <div class="swiss-top-nav">
        <div class="masthead-lockup">
            <div class="brand-wordmark">RESEARCH-RECOMMEND<span class="dot">.</span></div>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)
st.markdown(
    '<p class="project-deck">Find the papers that move your research forward.</p>',
    unsafe_allow_html=True
)

if df is None:
    st.markdown('<span class="swiss-eyebrow">SYSTEM STATUS</span>', unsafe_allow_html=True)
    st.markdown('<h1 class="swiss-hero-title">Model not initialized.</h1>', unsafe_allow_html=True)
    st.warning("Pre-trained model artifacts not found in models/ directory.")
    st.info("Execute training pipeline in terminal:\n\n```bash\npython train.py --nrows 50000\n```")
    st.stop()


# --------------------------------------------------------------------------
# SIDEBAR CONTROLS
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<span class="swiss-eyebrow">SYSTEM CONFIG</span>', unsafe_allow_html=True)
    st.markdown("### PARAMETERS")
    k = st.slider("Number of recommendations", min_value=1, max_value=20, value=5)
    metric = st.selectbox("Distance metric", ["cosine", "euclidean", "manhattan"])
    
    st.divider()
    st.markdown('<span class="swiss-eyebrow">INDEX METADATA</span>', unsafe_allow_html=True)
    st.write(f"**Total Papers:** `{len(df):,}`")
    if metadata:
        st.write(f"**Corpus Source:** `{metadata.get('dataset', 'dblp-v10.csv')}`")
        st.write(f"**Vocabulary:** `{metadata.get('vocab_size', 'N/A'):,}` tokens")
        st.write(f"**Trained On:** `{metadata.get('trained_at', 'N/A')}`")
    
    st.divider()
    if st.button("🔄 Reload Model & Refresh Data"):
        st.cache_resource.clear()
        st.rerun()

    st.caption("Terminal retrain syntax:\n`python train.py --nrows 100000`")

# --------------------------------------------------------------------------
# TABBED WORKSPACE MODES
# --------------------------------------------------------------------------
tab1, tab2 = st.tabs(["Search & Select Paper", "Query Custom Topic / Abstract"])

with tab1:
    # --- UNIFIED SEARCH & SELECTION (ONE COMPACT BLOCK) ---
    st.markdown('<span class="swiss-eyebrow">FIND & SELECT PAPER</span>', unsafe_allow_html=True)
    st.markdown('<h2 class="swiss-section-h2">Find a paper</h2>', unsafe_allow_html=True)
    st.markdown('<p class="swiss-section-helper">Search using keywords and select a target paper to discover similar research.</p>', unsafe_allow_html=True)
    
    # Row 1: 70% keyword input + 30% search method selector
    col_search1, col_search2 = st.columns([7, 3], gap="small")
    with col_search1:
        search_keyword = st.text_input(
            "SEARCH QUERY",
            placeholder="Search by topic, keyword, or author...",
            key="search_keyword_input"
        )
    with col_search2:
        search_field = st.selectbox(
            "SEARCH METHOD",
            [
                "Search only using keyword",
                "Title only",
                "Abstract only",
                "Authors"
            ],
            key="search_field_select"
        )

    # Perform search filtering
    is_idle = not search_keyword.strip()
    if not is_idle:
        kw = search_keyword.strip()
        if search_field == "Title only":
            matches = df[df["title"].str.contains(kw, case=False, na=False)]
        elif search_field == "Abstract only":
            matches = df[df["abstract"].str.contains(kw, case=False, na=False)]
        elif search_field == "Authors" and "authors" in df.columns:
            matches = df[df["authors"].str.contains(kw, case=False, na=False)]
        else: # "Search only using keyword" (Title & Abstract)
            matches = df[
                df["title"].str.contains(kw, case=False, na=False) |
                df["abstract"].str.contains(kw, case=False, na=False)
            ]
        
        if "n_citation" in matches.columns:
            matches = matches.sort_values(by="n_citation", ascending=False)
    else:
        matches = df.head(0)

    # Row 2: immediately below, single full-width st.selectbox
    match_indices = matches.index[:50].tolist() if not is_idle else []

    def format_paper_option(idx):
        row = df.loc[idx]
        title = str(row['title'])
        year = row.get('year', 'N/A')
        cit = row.get('n_citation', 0)
        return f"{title} — {year} · {cit} CITATIONS"

    if is_idle:
        selectbox_label = "SELECT PAPER"
        placeholder_text = "Enter a keyword above first"
        is_disabled = True
    elif len(match_indices) == 0:
        selectbox_label = "SELECT PAPER (0 MATCHES)"
        placeholder_text = "No matches. Try a broader keyword."
        is_disabled = True
    else:
        selectbox_label = f"SELECT PAPER ({len(matches)} MATCHES)"
        placeholder_text = "Choose a paper..."
        is_disabled = False

    selected_paper_idx = st.selectbox(
        selectbox_label,
        options=match_indices,
        format_func=format_paper_option,
        index=None,
        placeholder=placeholder_text,
        disabled=is_disabled,
        key="target_paper_selectbox"
    )

    # --- PROGRESSIVE DISCLOSURE: SECTION B RENDERED ONLY AFTER SELECTION ---
    if selected_paper_idx is not None and selected_paper_idx in df.index:
        target_paper = df.loc[selected_paper_idx]
        
        st.markdown('<div class="swiss-section-gap"></div>', unsafe_allow_html=True)
        st.markdown('<div id="target-paper-section"></div>', unsafe_allow_html=True)
        
        authors_formatted = format_authors(target_paper.get("authors", ""))
        venue_text = str(target_paper.get('venue', 'N/A')) if pd.notna(target_paper.get('venue')) else 'N/A'
        year_text = str(target_paper.get('year', 'N/A')) if pd.notna(target_paper.get('year')) else 'N/A'
        cit_text = f"{target_paper.get('n_citation', 0):,}"

        st.markdown(
            f"""
            <div class="swiss-selected-card">
                <div class="selected-eyebrow">SELECTED</div>
                <div class="selected-title">{target_paper['title']}</div>
                <div class="selected-meta-line">{venue_text} · {year_text} · {cit_text} CITATIONS</div>
                <div class="selected-authors-line">{authors_formatted}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

        with st.expander("VIEW ABSTRACT TEXT"):
            st.write(target_paper["abstract"])

        st.markdown('<span class="swiss-eyebrow">FIND SIMILAR PAPERS</span>', unsafe_allow_html=True)
        # Action button to trigger recommendations
        if st.button("RECOMMEND SIMILAR PAPERS ↗", key="rec_btn_1"):
            with st.spinner("Finding nearest papers across vector index..."):
                distances = pairwise_distances(
                    X[selected_paper_idx],
                    X,
                    metric=metric
                ).flatten()

                distances[selected_paper_idx] = float("inf")
                recommended_indices = distances.argsort()[:k]

                st.markdown('<div id="recommendations-results"></div>', unsafe_allow_html=True)
                st.markdown(
                    """
                    <script>
                        var el = document.getElementById('recommendations-results');
                        if (el) { el.scrollIntoView({behavior: 'smooth'}); }
                    </script>
                    """,
                    unsafe_allow_html=True
                )

                st.markdown(f'<span class="swiss-eyebrow">SIMILARITY RESULTS · TOP {k} RECOMMENDATIONS</span>', unsafe_allow_html=True)
                for idx in recommended_indices:
                    rec = df.iloc[idx]
                    dist = distances[idx]
                    score = (1 - dist) if metric == "cosine" else (1 / (1 + dist))
                    rec_authors = format_authors(rec.get("authors", ""))
                    rec_venue = str(rec.get('venue', 'N/A')) if pd.notna(rec.get('venue')) else 'N/A'
                    rec_year = str(rec.get('year', 'N/A')) if pd.notna(rec.get('year')) else 'N/A'
                    rec_cit = f"{rec.get('n_citation', 0):,}"
                    
                    with st.expander(f"{rec['title']} · Similarity: {score:.4f}"):
                        st.markdown(f"**Venue:** `{rec_venue}` · **Year:** `{rec_year}` · **Citations:** `{rec_cit}`")
                        st.markdown(f"**Authors:** {rec_authors}")
                        st.write(rec["abstract"])
                        st.caption(f"Metric: {metric} | Distance: {dist:.4f} | Normalized Score: {score:.4f}")

with tab2:
    st.markdown('<span class="swiss-eyebrow">TOPIC QUERY</span>', unsafe_allow_html=True)
    st.markdown('<h2 class="swiss-section-h2">Query by Raw Text or Abstract</h2>', unsafe_allow_html=True)
    st.markdown('<p class="swiss-section-helper">Paste an abstract or topic formulation to search the global vector space.</p>', unsafe_allow_html=True)
    
    custom_query = st.text_area(
        "Query text",
        value="Deep reinforcement learning for autonomous robot navigation in dynamic environments",
        height=130,
        label_visibility="collapsed"
    )
    
    if st.button("FIND CLOSEST PUBLICATIONS ↗", key="rec_btn_2"):
        if not custom_query.strip():
            st.warning("Please enter a query or abstract text.")
        else:
            with st.spinner("Transforming query vector and evaluating nearest neighbors..."):
                query_vec = vectorizer.transform([custom_query])
                distances = pairwise_distances(
                    query_vec,
                    X,
                    metric=metric
                ).flatten()
                
                recommended_indices = distances.argsort()[:k]
                
                st.divider()
                st.markdown('<div id="query-results-anchor"></div>', unsafe_allow_html=True)
                st.markdown(
                    """
                    <script>
                        var el = document.getElementById('query-results-anchor');
                        if (el) { el.scrollIntoView({behavior: 'smooth'}); }
                    </script>
                    """,
                    unsafe_allow_html=True
                )
                
                st.markdown(f'<span class="swiss-eyebrow">TOP {k} CLOSEST PUBLICATIONS FOUND</span>', unsafe_allow_html=True)
                for idx in recommended_indices:
                    rec = df.iloc[idx]
                    dist = distances[idx]
                    score = (1 - dist) if metric == "cosine" else (1 / (1 + dist))
                    rec_authors = format_authors(rec.get("authors", ""))
                    rec_venue = str(rec.get('venue', 'N/A')) if pd.notna(rec.get('venue')) else 'N/A'
                    rec_year = str(rec.get('year', 'N/A')) if pd.notna(rec.get('year')) else 'N/A'
                    rec_cit = f"{rec.get('n_citation', 0):,}"
                    
                    with st.expander(f"{rec['title']} · Similarity: {score:.4f}"):
                        st.markdown(f"**Venue:** `{rec_venue}` · **Year:** `{rec_year}` · **Citations:** `{rec_cit}`")
                        st.markdown(f"**Authors:** {rec_authors}")
                        st.write(rec["abstract"])
                        st.caption(f"Metric: {metric} | Distance: {dist:.4f} | Normalized Score: {score:.4f}")

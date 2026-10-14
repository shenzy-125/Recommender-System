
import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import pairwise_distances

st.set_page_config(
    page_title="Research Paper Recommender",
    page_icon="📚"
)

st.title("📚 Research Paper Recommendation System")
st.write("Find research papers similar to a paper you're interested in.")

@st.cache_data
def load_data():
    data = pd.read_csv("research_papers_dataset.csv")

    data["title"] = data["title"].fillna("").astype(str)
    data["abstract"] = data["abstract"].fillna("").astype(str)

    data = data[data["title"].str.strip() != ""]
    data = data.drop_duplicates(
        subset=["title", "abstract"]
    ).reset_index(drop=True)

    data["text"] = data["title"] + " " + data["abstract"]

    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(data["text"])

    return data, matrix

try:
    df, X = load_data()
except Exception as e:
    st.error(f"Unable to load the dataset: {e}")
    st.stop()

paper_index = st.selectbox(
    "Select a research paper",
    range(len(df)),
    format_func=lambda i: df.iloc[i]["title"]
)

k = st.slider(
    "Number of recommendations",
    min_value=1,
    max_value=min(10, len(df) - 1),
    value=min(5, len(df) - 1)
)

metric = st.selectbox(
    "Distance metric",
    ["cosine", "euclidean", "manhattan"]
)

st.subheader("Selected Paper")
st.write(df.iloc[paper_index]["title"])
st.write(df.iloc[paper_index]["abstract"])

if st.button("Recommend Papers"):

    distances = pairwise_distances(
        X[paper_index],
        X,
        metric=metric
    ).flatten()

    distances[paper_index] = float("inf")
    indices = distances.argsort()[:k]

    st.subheader("Recommended Papers")

    for rank, i in enumerate(indices, start=1):

        if metric == "cosine":
            score = 1 - distances[i]
        else:
            score = 1 / (1 + distances[i])

        with st.expander(
            f"{rank}. {df.iloc[i]['title']}"
        ):
            st.write(df.iloc[i]["abstract"])
            st.write(f"Distance: {distances[i]:.4f}")
            st.write(f"Display score: {score:.4f}")

st.caption(
    "Recommendations are based on TF-IDF text similarity. "
    "Scores are not probabilities."
)

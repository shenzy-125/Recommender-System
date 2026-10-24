import argparse
import json
import os
import time
import joblib
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors


def train_recommender(
    data_path="dblp-v10.csv",
    nrows=50000,
    max_features=25000,
    min_citations=0,
    output_dir="models"
):
    print(f"🚀 Starting training pipeline with dataset: {data_path}")
    start_time = time.time()

    if not os.path.exists(data_path):
        if os.path.exists("research_papers_dataset.csv"):
            print(f"⚠️ {data_path} not found. Falling back to research_papers_dataset.csv")
            data_path = "research_papers_dataset.csv"
            nrows = None
        else:
            raise FileNotFoundError(f"Dataset file '{data_path}' not found!")

    os.makedirs(output_dir, exist_ok=True)

    # 1. Load data
    print(f"📂 Loading data from {data_path} (nrows={nrows})...")
    load_start = time.time()
    
    # Check columns in dataset
    sample_df = pd.read_csv(data_path, nrows=2)
    available_cols = sample_df.columns.tolist()
    
    desired_cols = ["id", "title", "abstract", "year", "venue", "n_citation", "authors"]
    usecols = [col for col in desired_cols if col in available_cols]
    if "title" not in usecols or "abstract" not in usecols:
        usecols = None

    df = pd.read_csv(data_path, usecols=usecols, nrows=nrows)
    print(f"   Raw records loaded: {len(df):,} in {time.time() - load_start:.2f}s")

    # 2. Cleaning & Preprocessing
    print("🧹 Cleaning text and dropping invalid records...")
    df["title"] = df["title"].fillna("").astype(str).str.strip()
    df["abstract"] = df["abstract"].fillna("").astype(str).str.strip()
    
    # Filter empty titles or abstracts
    df = df[(df["title"] != "") & (df["abstract"] != "")]

    if "n_citation" in df.columns and min_citations > 0:
        df["n_citation"] = pd.to_numeric(df["n_citation"], errors="coerce").fillna(0)
        df = df[df["n_citation"] >= min_citations]

    df = df.drop_duplicates(subset=["title", "abstract"]).reset_index(drop=True)
    print(f"   Clean papers ready: {len(df):,}")

    df["combined_text"] = df["title"] + " " + df["abstract"]

    # 3. TF-IDF Vectorization
    print(f"🔤 Computing TF-IDF matrix (max_features={max_features})...")
    tfidf_start = time.time()
    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=max_features,
        sublinear_tf=True
    )
    X = vectorizer.fit_transform(df["combined_text"])
    print(f"   TF-IDF matrix shape: {X.shape} created in {time.time() - tfidf_start:.2f}s")

    # 4. Fit KNN
    print("🤖 Fitting NearestNeighbors model (metric='cosine')...")
    knn_start = time.time()
    knn = NearestNeighbors(n_neighbors=25, metric="cosine", algorithm="brute")
    knn.fit(X)
    print(f"   KNN fitted in {time.time() - knn_start:.2f}s")

    # 5. Save Artifacts
    print(f"💾 Saving trained models and metadata to '{output_dir}/'...")
    # Drop combined_text to save memory/storage
    save_df = df.drop(columns=["combined_text"])
    
    try:
        save_df.to_parquet(os.path.join(output_dir, "papers.parquet"), index=False)
    except Exception:
        save_df.to_csv(os.path.join(output_dir, "papers.csv"), index=False)

    sparse.save_npz(os.path.join(output_dir, "tfidf_matrix.npz"), X)
    joblib.dump(vectorizer, os.path.join(output_dir, "vectorizer.joblib"))
    joblib.dump(knn, os.path.join(output_dir, "knn_model.joblib"))

    metadata = {
        "dataset": data_path,
        "num_papers": len(df),
        "vocab_size": len(vectorizer.vocabulary_),
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "training_duration_seconds": round(time.time() - start_time, 2)
    }
    with open(os.path.join(output_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    total_time = time.time() - start_time
    print(f"✅ Training successfully completed in {total_time:.2f}s!")
    print(f"   Total papers indexed: {len(df):,}")
    print(f"   Vocabulary size: {len(vectorizer.vocabulary_):,}")
    print(f"   Models saved in: {os.path.abspath(output_dir)}")
    return df, vectorizer, knn, X


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Paper Recommender on DBLP dataset")
    parser.add_argument("--data", type=str, default="dblp-v10.csv", help="Path to dataset CSV")
    parser.add_argument("--nrows", type=int, default=50000, help="Number of rows to load (default: 50000)")
    parser.add_argument("--max-features", type=int, default=25000, help="Max TF-IDF features (default: 25000)")
    parser.add_argument("--min-citations", type=int, default=0, help="Minimum citation filter (default: 0)")
    parser.add_argument("--output-dir", type=str, default="models", help="Directory to save models (default: models)")
    
    args = parser.parse_args()
    train_recommender(
        data_path=args.data,
        nrows=args.nrows,
        max_features=args.max_features,
        min_citations=args.min_citations,
        output_dir=args.output_dir
    )

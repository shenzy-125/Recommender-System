# An ML-Based Research Paper Recommendation System Using K-Nearest Neighbors

## 1. Project Overview

The **Research Paper Recommendation System** is a content-based
recommendation system that helps users discover research papers similar
to a paper they are interested in. As the number of research
publications grows, manually finding relevant literature can take
considerable time. This project uses the text in each paper's **title**
and **abstract** to identify papers with similar content.

The system converts text into numerical features using **Term
Frequency--Inverse Document Frequency (TF-IDF)** and uses the
**K-Nearest Neighbors (KNN)** algorithm to retrieve the closest papers.
Cosine distance is used for the main recommendation model, and other
distance metrics can be compared experimentally.

### Problem Statement

Keyword searches may miss useful papers when related ideas are described
using different words. The goal of this project is to provide a simple
way to find papers whose titles and abstracts have similar textual
content.

### Objectives

-   Load and inspect a dataset of research papers.
-   Combine each paper's title and abstract into one text field.
-   Convert the text into numerical feature vectors using TF-IDF.
-   Apply KNN to find the most similar papers.
-   Return the top-*k* recommendations for a selected paper.
-   Compare distance metrics such as cosine, Euclidean, and Manhattan
    distance where supported by the implementation.

## 2. Dataset

The input file is `research_papers_dataset.csv`. The dataset used in the
current implementation contains these attributes:

  Attribute    Description
  ------------ -------------------------------------------------------
  `title`      Title of the research paper
  `abstract`   Summary of the paper's purpose, methods, and findings

The current CSV does **not** contain category or relevance labels.
Therefore, the implemented system ranks papers by textual similarity; it
does not yet establish whether a recommendation is objectively relevant
using labelled ground truth.

Place the CSV in the same directory as the Jupyter Notebook.

## 3. Technologies Used

-   **Python** --- implementation language
-   **Pandas** --- loading and inspecting the CSV dataset
-   **Scikit-learn** --- TF-IDF vectorization, KNN, and distance
    calculations
-   **Jupyter Notebook** --- running the implementation interactively

## 4. Implementation

### Step 1: Load and inspect the dataset

The CSV is loaded into a Pandas DataFrame. Inspecting its first rows,
shape, and column names helps verify that the dataset was read
correctly.

``` python
import pandas as pd

df = pd.read_csv("research_papers_dataset.csv")

print(df.head())
print("Dataset shape:", df.shape)
print(df.columns)
```

### Step 2: Combine the title and abstract

The title and abstract are joined into a single text field so that both
contribute to the recommendation.

``` python
from sklearn.feature_extraction.text import TfidfVectorizer

df["text"] = df["title"] + " " + df["abstract"]

vectorizer = TfidfVectorizer(stop_words="english")
X = vectorizer.fit_transform(df["text"])

print("TF-IDF matrix shape:", X.shape)
```

`TfidfVectorizer` converts the text into a sparse numerical matrix.
Common English stop words are removed, and words that are more
informative within the dataset receive more weight than words that occur
in many documents.

### Step 3: Train the KNN model

KNN finds the nearest paper vectors in the TF-IDF feature space. In this
project, cosine distance is used for the main recommendation model.

``` python
from sklearn.neighbors import NearestNeighbors

knn = NearestNeighbors(n_neighbors=6, metric="cosine")
knn.fit(X)

print("KNN model trained successfully!")
```

The model is fitted to the paper vectors. KNN does not require a
conventional iterative training process; it stores the vectors and
searches for the nearest neighbours when queried.

### Step 4: Generate recommendations

The following function retrieves the nearest papers for a selected
dataset row. The selected paper itself is skipped, and the next five
papers are printed as recommendations.

``` python
def recommend_papers(paper_index, k=5):
    distances, indices = knn.kneighbors(X[paper_index])

    print("Input paper:")
    print(df.iloc[paper_index]["title"])
    print("\\nRecommended Papers:\\n")

    count = 0

    for i in range(1, len(indices[0])):
        index = indices[0][i]

        print("Title:", df.iloc[index]["title"])
        print("Similarity:", round(1 - distances[0][i], 3))
        print()

        count += 1

        if count == k:
            break
```

Test the function with the first paper in the dataset:

``` python
recommend_papers(0, 5)
```

The `paper_index` identifies the paper used as the query, and `k` is the
requested number of recommendations. With cosine distance, similarity is
calculated as `1 - distance`; higher values indicate more similar text
vectors.

### Step 5: Compare distance metrics

Distance metrics can change how neighbours are ranked. The project
explores cosine, Euclidean, and Manhattan distance using the TF-IDF
vectors.

``` python
from sklearn.metrics import pairwise_distances

def compare_metrics(paper_index, metric, k=5):
    distances = pairwise_distances(
        X[paper_index],
        X,
        metric=metric
    )[0]

    distances[paper_index] = float("inf")
    indices = distances.argsort()[:k]

    print("\\nMetric:", metric)

    for index in indices:
        print(df.iloc[index]["title"])
        print("Distance:", round(distances[index], 3))
        print()

compare_metrics(0, "cosine", 5)
compare_metrics(0, "euclidean", 5)
compare_metrics(0, "manhattan", 5)
```

**Implementation note:** Some scikit-learn versions or sparse-matrix
combinations may not support Manhattan distance directly for sparse
TF-IDF data. If that call raises an error, use a supported dense
representation only for a small dataset, or adjust the
distance-comparison implementation. Dense conversion can require
substantial memory for large datasets.

## 5. How the System Works

The overall workflow is:

**CSV dataset → Combine title and abstract → TF-IDF vectorization → KNN
model → Find nearest papers → Display top-*k* recommendations**

1.  The dataset provides each paper's title and abstract.
2.  The text fields are combined into one document per paper.
3.  TF-IDF converts the documents into numerical vectors.
4.  KNN searches for papers with the smallest distance from the selected
    paper.
5.  The selected paper is excluded from the results.
6.  The titles of the nearest papers and their similarity/distance
    values are displayed.

## 6. How to Run the Project

1.  Install Python and Jupyter Notebook, or use an existing Python
    environment.

2.  Install the required libraries:

    ``` bash
    pip install pandas scikit-learn notebook
    ```

3.  Place `research_papers_dataset.csv` and `Recommender-System.ipynb`
    in the same directory.

4.  Open the notebook:

    ``` bash
    jupyter notebook
    ```

5.  Run the cells in order, from dataset loading through recommendation
    and metric comparison.

6.  Call `recommend_papers(paper_index, k)` with a valid row index to
    try a different query paper.

## 7. Current Scope and Limitations

-   **Content-based:** recommendations depend on the text in the title
    and abstract. User history, ratings, citations, and author networks
    are not used.
-   **Textual similarity is not the same as semantic understanding:**
    TF-IDF represents word importance and overlap. Papers that discuss
    the same idea using very different terminology may not always rank
    highly.
-   **No category labels in the current CSV:** category-based relevance
    evaluation is not currently available.
-   **Evaluation metrics need ground truth:** Precision@K, Recall@K,
    F1-score, and Mean Reciprocal Rank require a defined set of relevant
    papers for each query. They should not be reported as measured
    results unless such relevance labels or a justified relevance
    criterion are added.
-   **Distance metric comparison:** the three metrics may behave
    differently on high-dimensional sparse text vectors, and support
    depends on the implementation and library version.

## 8. Future Enhancements

-   Add paper categories, citation links, or manually labelled
    relevant-paper pairs to support quantitative evaluation.
-   Evaluate recommendations using a held-out set of query papers and
    appropriate relevance labels.
-   Build a simple web interface using Streamlit so users can select a
    paper and view recommendations.
-   Add filtering by research topic, author, or publication year if
    those attributes become available.
-   Explore semantic text embeddings for cases where papers use
    different words to express related ideas.

## 9. Conclusion

This project demonstrates a lightweight research paper recommendation
pipeline using TF-IDF and K-Nearest Neighbors. By combining a paper's
title and abstract, representing the text numerically, and retrieving
the nearest vectors, the system can suggest papers with similar textual
content. It provides a straightforward baseline that can be extended
with better relevance data, systematic evaluation, and a user-facing
interface.


"""
Build and persist the customized TF-IDF
retrieval artifacts.
"""

import json

import joblib

import pandas as pd

import sklearn

from sklearn.feature_extraction.text import (
    TfidfVectorizer,
    ENGLISH_STOP_WORDS
)

from src import config


def build_tfidf():

    # Load existing policy metadata
    with open(
        config.METADATA_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        metadata = pd.DataFrame(
            json.load(file)
        )

    # Maintain FAISS vector ordering
    metadata = (
        metadata
        .sort_values("Vector_ID")
        .reset_index(drop=True)
    )

    if metadata["Vector_ID"].tolist() != list(
        range(len(metadata))
    ):
        raise ValueError("Invalid vector ID sequence")

    if not metadata["Chunk_ID"].is_unique:
        raise ValueError("Duplicate policy chunk IDs")

    # Prepare policy documents
    policy_texts = (

        metadata["Title"]

        + "\n"

        + metadata["Chunk_Text"]

    ).tolist()

    # Create customized stopwords
    retrieval_stopwords = sorted(

        ENGLISH_STOP_WORDS
        - config.PROTECTED_TERMS

    )

    # Initialize vectorizer
    vectorizer = TfidfVectorizer(

        lowercase=True,

        ngram_range=config.TFIDF_NGRAM_RANGE,

        min_df=config.TFIDF_MIN_DF,

        max_df=config.TFIDF_MAX_DF,

        norm=config.TFIDF_NORM,

        smooth_idf=True,

        stop_words=(
            retrieval_stopwords
            if config.TFIDF_USE_STOPWORDS
            else None
        )
    )

    # Fit the vectorizer
    matrix = vectorizer.fit_transform(
        policy_texts
    )

    # Prepare artifact
    artifact = {

        "vectorizer": vectorizer,

        "matrix": matrix,

        "chunk_ids": metadata["Chunk_ID"].tolist(),

        "sklearn_version": sklearn.__version__,

        "vocabulary_size": matrix.shape[1],

        "document_count": matrix.shape[0]
    }

    config.ARTIFACTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Serialize artifact
    joblib.dump(

        artifact,

        config.TFIDF_ARTIFACT_PATH,

        compress=3
    )

    print("TF-IDF artifact built successfully")

    print("Matrix Shape:", matrix.shape)

    print("Non-zero Values:", matrix.nnz)

    print("Vocabulary Size:", matrix.shape[1])

    print("Saved Location:", config.TFIDF_ARTIFACT_PATH)


if __name__ == "__main__":

    build_tfidf()
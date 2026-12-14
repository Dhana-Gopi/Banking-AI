"""
Integration tests for the Banking AI retrieval pipeline.
"""

import pytest

from src.retrieval import BankingRetriever

from src import config


# ==========================================
# Shared Retrieval Fixture
# ==========================================

@pytest.fixture(scope="module")
def retriever():

    return BankingRetriever()


# ==========================================
# Test 1 - Retriever Initialization
# ==========================================

def test_retriever_initialization(retriever):

    assert retriever.embedding_model is not None

    assert retriever.index is not None

    assert retriever.metadata is not None

    assert retriever.tfidf_vectorizer is not None

    assert retriever.tfidf_matrix is not None


# ==========================================
# Test 2 - FAISS Metadata Alignment
# ==========================================

def test_faiss_metadata_alignment(retriever):

    assert retriever.index.ntotal == len(
        retriever.metadata
    )

    assert retriever.metadata[
        "Chunk_ID"
    ].is_unique


# ==========================================
# Test 3 - TF-IDF Alignment
# ==========================================

def test_tfidf_alignment(retriever):

    assert retriever.tfidf_matrix.shape[0] == len(
        retriever.metadata
    )

    assert retriever.tfidf_chunk_ids == (
        retriever.metadata["Chunk_ID"].tolist()
    )


# ==========================================
# Test 4 - Semantic Retrieval
# ==========================================

def test_semantic_retrieval(retriever):

    query = (
        "What is the minimum CIBIL score "
        "required for a personal loan?"
    )

    results = retriever.semantic_search(query)

    assert len(results) == config.TOP_K

    assert (
        results[0]["Chunk_ID"]
        == "loan_processing_policy_s2"
    )


# ==========================================
# Test 5 - Keyword Retrieval
# ==========================================

def test_keyword_retrieval(retriever):

    query = (
        "Multiple small transactions are "
        "showing up that I didn't make"
    )

    results = retriever.keyword_search(query)

    assert len(results) > 0

    assert (
        results[0]["Chunk_ID"]
        == "fraud_handling_policy_s5"
    )


# ==========================================
# Test 6 - Hybrid Retrieval
# ==========================================

def test_hybrid_retrieval(retriever):

    query = (
        "Multiple small transactions are "
        "showing up that I didn't make"
    )

    results = retriever.retrieve(query)

    assert len(results) == config.TOP_K

    assert all(
        "RRF_Score" in result
        for result in results
    )


# ==========================================
# Test 7 - Complete Evidence Coverage
# ==========================================

def test_complete_evidence(retriever):

    query = (
        "Multiple small transactions are "
        "showing up that I didn't make"
    )

    expected_chunks = {

        "fraud_handling_policy_s3",

        "fraud_handling_policy_s5",

        "fraud_handling_policy_s6"
    }

    results = retriever.retrieve(query)

    retrieved_chunks = {

        result["Chunk_ID"]

        for result in results
    }

    assert expected_chunks.issubset(
        retrieved_chunks
    )


# ==========================================
# Test 8 - Duplicate Handling
# ==========================================

def test_unique_results(retriever):

    results = retriever.retrieve(
        "What documents are needed for KYC?"
    )

    ids = [
        result["Chunk_ID"]
        for result in results
    ]

    assert len(ids) == len(set(ids))


# ==========================================
# Test 9 - Custom Top K
# ==========================================

def test_custom_top_k(retriever):

    results = retriever.retrieve(

        "How long does loan approval take?",

        top_k=2
    )

    assert len(results) == 2


# ==========================================
# Test 10 - Invalid Customer Queries
# ==========================================

@pytest.mark.parametrize(
    "invalid_query",
    ["", "   ", None, 12345]
)
def test_invalid_query(retriever, invalid_query):

    with pytest.raises(ValueError):

        retriever.retrieve(invalid_query)


# ==========================================
# Test 11 - Invalid Top K
# ==========================================

@pytest.mark.parametrize(
    "invalid_k",
    [0, -1, 2.5]
)
def test_invalid_top_k(retriever, invalid_k):

    with pytest.raises(ValueError):

        retriever.retrieve(

            "What is KYC?",

            top_k=invalid_k
        )


# ==========================================
# Test 12 - Unknown Keyword Vocabulary
# ==========================================

def test_unknown_vocabulary(retriever):

    results = retriever.keyword_search(
        "zxqvplmnbtr"
    )

    assert results == []


# ==========================================
# Test 13 - Ranking Order
# ==========================================

def test_ranking_order(retriever):

    results = retriever.retrieve(
        "What are the loan eligibility criteria?"
    )

    scores = [

        result["RRF_Score"]

        for result in results
    ]

    assert scores == sorted(
        scores,
        reverse=True
    )
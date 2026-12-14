import pytest

from src.fusion import reciprocal_rank_fusion


# ==========================================
# Helper Function
# ==========================================

def create_document(chunk_id, rank):

    return {
        "Rank": rank,
        "Chunk_ID": chunk_id,
        "Policy_Name": "test_policy",
        "Section_Number": str(rank),
        "Section_Heading": f"Section {chunk_id}",
        "Content": f"Sample content for {chunk_id}",
        "Version": "1.0",
        "Effective_Date": "01-Jan-2024"
    }


# ==========================================
# Pytest Fixtures
# ==========================================

@pytest.fixture
def semantic_results():

    return [
        create_document("A", 1),
        create_document("B", 2),
        create_document("C", 3)
    ]


@pytest.fixture
def keyword_results():

    return [
        create_document("C", 1),
        create_document("B", 2),
        create_document("D", 3)
    ]


# ==========================================
# Test 1 - Equal Weight Fusion
# ==========================================

def test_equal_weight_fusion(
    semantic_results,
    keyword_results
):

    results = reciprocal_rank_fusion(
        semantic_results,
        keyword_results,
        top_k=4
    )

    retrieved_ids = [
        result["Chunk_ID"]
        for result in results
    ]

    assert retrieved_ids == ["C", "B", "A", "D"]


# ==========================================
# Test 2 - Weighted Fusion
# ==========================================

def test_weighted_fusion(
    semantic_results,
    keyword_results
):

    results = reciprocal_rank_fusion(
        semantic_results,
        keyword_results,
        top_k=4,
        semantic_weight=0.90,
        keyword_weight=0.10
    )

    retrieved_ids = [
        result["Chunk_ID"]
        for result in results
    ]

    assert retrieved_ids == ["B", "C", "A", "D"]


# ==========================================
# Test 3 - RRF Score Calculation
# ==========================================

def test_rrf_score(
    semantic_results,
    keyword_results
):

    results = reciprocal_rank_fusion(
        semantic_results,
        keyword_results,
        top_k=4
    )

    expected_score = (1 / 63) + (1 / 61)

    assert results[0]["RRF_Score"] == pytest.approx(
        expected_score
    )


# ==========================================
# Test 4 - Duplicate Document Handling
# ==========================================

def test_no_duplicate_documents(
    semantic_results,
    keyword_results
):

    results = reciprocal_rank_fusion(
        semantic_results,
        keyword_results,
        top_k=10
    )

    ids = [
        result["Chunk_ID"]
        for result in results
    ]

    assert len(ids) == len(set(ids))

    assert len(ids) == 4


# ==========================================
# Test 5 - Top K Restriction
# ==========================================

def test_top_k_limit(
    semantic_results,
    keyword_results
):

    results = reciprocal_rank_fusion(
        semantic_results,
        keyword_results,
        top_k=2
    )

    assert len(results) == 2


# ==========================================
# Test 6 - Empty Keyword Results
# ==========================================

def test_empty_keyword_results(semantic_results):

    results = reciprocal_rank_fusion(
        semantic_results,
        [],
        top_k=4
    )

    ids = [
        result["Chunk_ID"]
        for result in results
    ]

    assert ids == ["A", "B", "C"]


# ==========================================
# Test 7 - Empty Semantic Results
# ==========================================

def test_empty_semantic_results(keyword_results):

    results = reciprocal_rank_fusion(
        [],
        keyword_results,
        top_k=4
    )

    ids = [
        result["Chunk_ID"]
        for result in results
    ]

    assert ids == ["C", "B", "D"]


# ==========================================
# Test 8 - Both Results Empty
# ==========================================

def test_empty_results():

    results = reciprocal_rank_fusion(
        [],
        [],
        top_k=4
    )

    assert results == []


# ==========================================
# Test 9 - Invalid Top K
# ==========================================

def test_invalid_top_k(
    semantic_results,
    keyword_results
):

    with pytest.raises(ValueError):

        reciprocal_rank_fusion(
            semantic_results,
            keyword_results,
            top_k=0
        )


# ==========================================
# Test 10 - Negative Weights
# ==========================================

def test_negative_weights(
    semantic_results,
    keyword_results
):

    with pytest.raises(ValueError):

        reciprocal_rank_fusion(
            semantic_results,
            keyword_results,
            semantic_weight=-0.5
        )


# ==========================================
# Test 11 - Zero Weights
# ==========================================

def test_zero_weights(
    semantic_results,
    keyword_results
):

    with pytest.raises(ValueError):

        reciprocal_rank_fusion(
            semantic_results,
            keyword_results,
            semantic_weight=0,
            keyword_weight=0
        )
"""
Unit tests for retrieval relevance guardrails.
"""

import pytest

from src.guardrails import (
    RetrievalGuardrails,
    CoverageStatus
)


# ==========================================
# Shared Fixture
# ==========================================

@pytest.fixture
def guardrails():

    return RetrievalGuardrails(
        threshold=0.35
    )


# ==========================================
# Helper Function
# ==========================================

def create_results(score):

    return [

        {
            "Rank": 1,
            "Similarity_Score": score,
            "Chunk_ID": "test_policy_s1"
        }
    ]


# ==========================================
# Test 1 - Relevant Query
# ==========================================

def test_relevant_query(guardrails):

    results = create_results(0.60)

    decision = guardrails.evaluate(results)

    assert decision["is_relevant"] is True

    assert (
        decision["status"]
        == CoverageStatus.REVIEW_REQUIRED.value
    )


# ==========================================
# Test 2 - Insufficient Evidence
# ==========================================

def test_insufficient_evidence(guardrails):

    results = create_results(0.20)

    decision = guardrails.evaluate(results)

    assert decision["is_relevant"] is False

    assert (
        decision["status"]
        == CoverageStatus.INSUFFICIENT_EVIDENCE.value
    )


# ==========================================
# Test 3 - Exact Threshold
# ==========================================

def test_exact_threshold(guardrails):

    results = create_results(0.35)

    decision = guardrails.evaluate(results)

    assert decision["is_relevant"] is True


# ==========================================
# Test 4 - Just Below Threshold
# ==========================================

def test_below_threshold(guardrails):

    results = create_results(0.3499)

    decision = guardrails.evaluate(results)

    assert decision["is_relevant"] is False


# ==========================================
# Test 5 - Just Above Threshold
# ==========================================

def test_above_threshold(guardrails):

    results = create_results(0.3501)

    decision = guardrails.evaluate(results)

    assert decision["is_relevant"] is True


# ==========================================
# Test 6 - Empty Retrieval Results
# ==========================================

def test_empty_results(guardrails):

    decision = guardrails.evaluate([])

    assert decision["is_relevant"] is False

    assert decision["allow_generation"] is False


# ==========================================
# Test 7 - Generation Remains Disabled
# ==========================================

@pytest.mark.parametrize(
    "score",
    [0.10, 0.35, 0.60, 0.90, 1.0]
)
def test_generation_disabled(
    guardrails,
    score
):

    decision = guardrails.evaluate(
        create_results(score)
    )

    assert decision["allow_generation"] is False


# ==========================================
# Test 8 - Invalid Thresholds
# ==========================================

@pytest.mark.parametrize(
    "threshold",
    [-0.1, 1.1, "0.35", True, float("nan")]
)
def test_invalid_threshold(threshold):

    with pytest.raises(ValueError):

        RetrievalGuardrails(
            threshold=threshold
        )


# ==========================================
# Test 9 - Invalid Similarity Scores
# ==========================================

@pytest.mark.parametrize(
    "score",
    [
        float("nan"),
        float("inf"),
        float("-inf")
    ]
)
def test_invalid_similarity_scores(
    guardrails,
    score
):

    decision = guardrails.evaluate(
        create_results(score)
    )

    assert decision["is_relevant"] is False

    assert decision["allow_generation"] is False


# ==========================================
# Test 10 - Review Required
# ==========================================

def test_review_required(guardrails):

    decision = guardrails.evaluate(
        create_results(0.95)
    )

    assert decision["requires_review"] is True
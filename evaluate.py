"""Evaluation metrics for banking retrieval experiments."""


def calculate_retrieval_metrics(
    retrieved_ids,
    relevant_ids
):
    """Calculate retrieval metrics for a single query."""

    retrieved_set = set(retrieved_ids)
    relevant_set = set(relevant_ids)

    if not relevant_set:
        raise ValueError("Relevant IDs cannot be empty.")

    if not retrieved_ids:
        raise ValueError("Retrieved IDs cannot be empty.")

    relevant_retrieved = retrieved_set.intersection(
        relevant_set
    )

    # Hit Rate
    hit_rate = int(
        len(relevant_retrieved) > 0
    )

    # Precision
    precision = (
        len(relevant_retrieved)
        / len(retrieved_ids)
    )

    # Recall
    recall = (
        len(relevant_retrieved)
        / len(relevant_set)
    )

    # Reciprocal Rank
    reciprocal_rank = 0.0

    for rank, chunk_id in enumerate(
        retrieved_ids,
        start=1
    ):

        if chunk_id in relevant_set:

            reciprocal_rank = 1 / rank

            break

    # Complete evidence retrieval
    complete_evidence = int(
        relevant_set.issubset(retrieved_set)
    )

    return {
        "hit_rate": hit_rate,
        "precision": precision,
        "recall": recall,
        "reciprocal_rank": reciprocal_rank,
        "complete_evidence": complete_evidence
    }
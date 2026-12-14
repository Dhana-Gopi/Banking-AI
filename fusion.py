"""
Reciprocal Rank Fusion for banking policy retrieval.

Combines semantic and keyword retrieval results
using configurable retrieval weights.
"""


def reciprocal_rank_fusion(
    semantic_results,
    keyword_results,
    top_k=4,
    rrf_constant=60,
    semantic_weight=1.0,
    keyword_weight=1.0
):

    """
    Combine independently ranked policy passages.

    Parameters
    ----------
    semantic_results : list
        Ranked semantic retrieval results.

    keyword_results : list
        Ranked keyword retrieval results.

    top_k : int
        Number of final passages to return.

    rrf_constant : int
        Reciprocal rank smoothing constant.

    semantic_weight : float
        Importance assigned to semantic retrieval.

    keyword_weight : float
        Importance assigned to keyword retrieval.

    Returns
    -------
    list
        Ranked policy passages with fusion scores.
    """

    if not isinstance(top_k, int) or top_k < 1:
        raise ValueError(
            "top_k must be a positive integer"
        )

    if rrf_constant < 0:
        raise ValueError(
            "RRF constant cannot be negative"
        )

    if semantic_weight < 0 or keyword_weight < 0:
        raise ValueError(
            "Weights cannot be negative"
        )

    if semantic_weight + keyword_weight == 0:
        raise ValueError(
            "At least one weight must be positive"
        )

    scores = {}

    documents = {}

    semantic_ranks = {}

    keyword_ranks = {}

    # Process semantic candidates
    for result in semantic_results:

        chunk_id = result["Chunk_ID"]

        rank = result["Rank"]

        semantic_ranks[chunk_id] = rank

        documents[chunk_id] = result

        scores[chunk_id] = (
            semantic_weight
            / (rrf_constant + rank)
        )

    # Process keyword candidates
    for result in keyword_results:

        chunk_id = result["Chunk_ID"]

        rank = result["Rank"]

        keyword_ranks[chunk_id] = rank

        documents.setdefault(
            chunk_id,
            result
        )

        scores[chunk_id] = (

            scores.get(chunk_id, 0)

            + keyword_weight
            / (rrf_constant + rank)
        )

    # Rank combined candidates
    ranked_ids = sorted(

        [
            key for key in scores
            if scores[key] > 0
        ],

        key=lambda key: (

            -scores[key],

            semantic_ranks.get(
                key,
                float("inf")
            ),

            key
        )
    )

    final_results = []

    for rank, chunk_id in enumerate(
        ranked_ids[:top_k],
        start=1
    ):

        document = documents[chunk_id]

        final_results.append({

            "Rank": rank,

            "Chunk_ID": chunk_id,

            "RRF_Score": scores[chunk_id],

            "Semantic_Rank":
                semantic_ranks.get(chunk_id),

            "Keyword_Rank":
                keyword_ranks.get(chunk_id),

            "Policy_Name":
                document["Policy_Name"],

            "Section_Number":
                document["Section_Number"],

            "Section_Heading":
                document["Section_Heading"],

            "Content":
                document["Content"],

            "Version":
                document["Version"],

            "Effective_Date":
                document["Effective_Date"]
        })

    return final_results
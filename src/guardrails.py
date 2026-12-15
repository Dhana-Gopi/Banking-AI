"""
Evidence-based guardrails for the
Banking AI Support Assistant.
"""

import math

from enum import Enum

from src import config


class CoverageStatus(str, Enum):

    SUPPORTED = "SUPPORTED"

    PARTIALLY_SUPPORTED = "PARTIALLY_SUPPORTED"

    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"

    REVIEW_REQUIRED = "REVIEW_REQUIRED"


class RetrievalGuardrails:

    """
    Preliminary retrieval relevance screening
    and evidence-based response routing.
    """

    def __init__(self, threshold=None):

        if threshold is None:

            threshold = config.RELEVANCE_THRESHOLD

        if (

            isinstance(threshold, bool)

            or not isinstance(threshold, (int, float))

            or not math.isfinite(threshold)

            or not 0 <= threshold <= 1
        ):

            raise ValueError(
                "Threshold must be between 0 and 1"
            )

        self.threshold = float(threshold)

        self.min_results = (
            config.MIN_RETRIEVAL_RESULTS
        )

    def check_relevance(
        self,
        semantic_results
    ):

        """
        Check whether semantic retrieval provides
        potentially relevant policy evidence.
        """

        if (

            not semantic_results

            or len(semantic_results) < self.min_results
        ):

            return {

                "is_relevant": False,

                "semantic_score": None,

                "threshold": self.threshold,

                "reason": "No policy passages retrieved"
            }

        top_score = float(

            semantic_results[0][
                "Similarity_Score"
            ]
        )

        if not math.isfinite(top_score):

            return {

                "is_relevant": False,

                "semantic_score": None,

                "threshold": self.threshold,

                "reason": "Invalid similarity score"
            }

        is_relevant = top_score >= self.threshold

        return {

            "is_relevant": is_relevant,

            "semantic_score": top_score,

            "threshold": self.threshold,

            "reason": (

                "Potentially relevant evidence retrieved"

                if is_relevant

                else "Insufficient semantic relevance"
            )
        }

    def evaluate(
        self,
        semantic_results
    ):

        """
        Perform preliminary guardrail evaluation.

        Relevant passages require a separate
        evidence sufficiency assessment.
        """

        relevance = self.check_relevance(
            semantic_results
        )

        if not relevance["is_relevant"]:

            return {

                **relevance,

                "status":
                    CoverageStatus.INSUFFICIENT_EVIDENCE.value,

                "allow_generation": False,

                "requires_review": True,

                "recommended_action":
                    "Refer to an authorized support agent"
            }

        return {

            **relevance,

            "status":
                CoverageStatus.REVIEW_REQUIRED.value,

            "allow_generation": False,

            "requires_review": True,

            "recommended_action":
                "Evaluate evidence sufficiency"
        }
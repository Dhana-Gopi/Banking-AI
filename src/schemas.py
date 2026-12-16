"""
Pydantic schemas for structured LLM output.

EvidenceAssessment and EvidenceExtraction are ported unchanged from
notebooks/04_llm_and_rag.ipynb (§4 and §7). GroundedResponse is the
customer-facing extension used by src.rag.

Each model's JSON schema is passed to Ollama's `format` field, and the
model's raw output is validated again here, so malformed or
self-contradictory answers never reach the customer.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


CoverageLabel = Literal[
    "SUPPORTED",
    "PARTIALLY_SUPPORTED",
    "INSUFFICIENT_EVIDENCE",
]


class EvidenceAssessment(BaseModel):
    """
    Single-prompt evidence sufficiency assessment (NB04 §4).

    Kept for reproducibility: NB04 showed this approach produced false
    refusals, so the pipeline uses EvidenceExtraction instead.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    coverage_status: CoverageLabel

    supported_information: list[str]

    missing_information: list[str]

    evidence_references: list[str]

    @model_validator(mode="after")
    def validate_consistency(self):
        """Ensure the listed fields agree with the coverage status."""

        supported = self.supported_information
        missing = self.missing_information
        references = self.evidence_references

        if any(not item for item in supported + missing + references):
            raise ValueError("Empty information or references are invalid.")

        if self.coverage_status == "SUPPORTED":
            if not supported or missing or not references:
                raise ValueError(
                    "SUPPORTED requires evidence and no missing information."
                )

        elif self.coverage_status == "PARTIALLY_SUPPORTED":
            if not supported or not missing or not references:
                raise ValueError(
                    "Partial coverage requires supported and missing "
                    "information with references."
                )

        elif self.coverage_status == "INSUFFICIENT_EVIDENCE":
            if supported or references or not missing:
                raise ValueError(
                    "Insufficient evidence requires missing information "
                    "without supported claims."
                )

        return self


class EvidenceExtraction(BaseModel):
    """
    Task-decomposed evidence extraction (NB04 §7, selected design).

    The LLM only extracts an answer, a verbatim quote and the chunk ID;
    Python then verifies the quote against the cited chunk.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    found: bool

    extracted_answer: str

    supporting_quote: str

    chunk_id: str

    @model_validator(mode="after")
    def validate_extraction(self):
        """A found answer needs all fields; a missing one needs none."""

        fields = [self.extracted_answer, self.supporting_quote, self.chunk_id]

        if self.found and not all(fields):
            raise ValueError(
                "Successful extraction requires an answer, quote and chunk ID."
            )

        if not self.found and any(fields):
            raise ValueError("Missing evidence requires empty extraction fields.")

        return self


class GroundedResponse(BaseModel):
    """Customer-facing answer written only from verified policy evidence."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    response: str = Field(min_length=1, max_length=1500)

    citations: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_citations(self):
        """Citations must be non-empty strings."""

        if any(not citation for citation in self.citations):
            raise ValueError("Empty citation IDs are invalid.")

        return self

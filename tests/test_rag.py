"""
Tests for src.rag (pipeline), src.actions and src.prompts.

The retriever, NLP layer and LLM are replaced by small fakes so the
tests are fast and never call Ollama. One test uses the real
retriever (skipped if artifacts are missing) to check the contract.
"""

import zlib

import numpy as np
import pytest
import requests

from src import config
from src import llm as llm_module
from src.actions import (
    ALL_ACTIONS,
    BLOCK_CARD,
    ESCALATE_FRAUD,
    REFER_HUMAN,
    REQUEST_KYC_DOCUMENTS,
    suggest_actions,
)
from src.llm import OllamaClient
from src.prompts import build_response_prompt, prepare_llm_evidence
from src.rag import (
    INSUFFICIENT_EVIDENCE,
    PARTIALLY_SUPPORTED,
    REFERRAL_MESSAGE,
    SUPPORTED,
    BankingAssistant,
    keyword_query_analysis,
    split_policy_units,
    verify_extraction,
)
from src.schemas import EvidenceExtraction, GroundedResponse


CONTRACT_KEYS = {
    "query", "intent", "intent_confidence", "sentiment", "urgency",
    "risk_level", "risk_reasons", "retrieved", "guardrail",
    "coverage_status", "response", "citations", "actions", "llm_used",
    "llm_model", "fallback_reason", "latency_ms",
}

RETRIEVED_KEYS = {
    "rank", "chunk_id", "policy_name", "section_heading", "text", "score",
    "semantic_score",
}

LOAN_TEXT = (
    "2. ELIGIBILITY CRITERIA\n"
    "2.1 Minimum age: 21 years\n"
    "2.2 Minimum CIBIL Score:\n"
    "  - Home Loan: 700\n"
    "  - Personal Loan: 720\n"
)

FRAUD_TEXT = (
    "4. BANK RESPONSE SLA\n"
    "4.3 Provisional Credit: Within 10 working days for CNP fraud.\n"
    "4.4 Investigation completion: 30-45 working days.\n"
)

DOCUMENTS = [
    ("loan_processing_policy_s2", "loan_processing_policy", "2",
     "ELIGIBILITY CRITERIA", LOAN_TEXT),
    ("fraud_handling_policy_s4", "fraud_handling_policy", "4",
     "BANK RESPONSE SLA", FRAUD_TEXT),
]


# ======================================================================
# Fakes
# ======================================================================

class FakeEmbeddingModel:
    """Deterministic pseudo-embeddings (hash-seeded)."""

    def encode(self, texts, **_):
        vectors = []
        for text in texts:
            rng = np.random.default_rng(zlib.crc32(text.encode("utf-8")))
            vector = rng.normal(size=8)
            vectors.append(vector / np.linalg.norm(vector))
        return np.array(vectors, dtype=np.float32)


class FakeIndex:
    ntotal = len(DOCUMENTS)


class FakeRetriever:
    """Returns DOCUMENTS with a configurable top semantic score."""

    def __init__(self, top_score=0.6):
        self.top_score = top_score
        self.embedding_model = FakeEmbeddingModel()
        self.index = FakeIndex()

    def _base(self, rank, document):
        chunk_id, policy, number, heading, text = document
        return {
            "Rank": rank, "Chunk_ID": chunk_id, "Policy_Name": policy,
            "Section_Number": number, "Section_Heading": heading,
            "Content": text, "Version": "1", "Effective_Date": "x",
        }

    def retrieve(self, query, top_k=4):
        return [
            {**self._base(rank, doc), "RRF_Score": 0.016 - rank / 1000,
             "Semantic_Rank": rank, "Keyword_Rank": None}
            for rank, doc in enumerate(DOCUMENTS[:top_k], start=1)
        ]

    def semantic_search(self, query, top_k=4):
        return [
            {**self._base(rank, doc),
             "Similarity_Score": self.top_score - 0.1 * (rank - 1),
             "Vector_ID": rank - 1}
            for rank, doc in enumerate(DOCUMENTS[:top_k], start=1)
        ]


class FakeNLP:
    """Fixed NLP output."""

    def __init__(self, intent="Loan", risk="Low"):
        self.intent, self.risk = intent, risk

    def analyze(self, text):
        return {
            "intent": self.intent, "intent_confidence": 0.9,
            "sentiment": "Neutral", "urgency": "Low",
            "risk_level": self.risk, "risk_reasons": ["test"],
            "nlp_source": "fake",
        }


class FakeLLM:
    """Scripted OllamaClient: returns queued objects in order."""

    model = "fake-llm"

    def __init__(self, replies, available=True):
        self.replies = list(replies)
        self.available = available
        self.calls = []
        self.last_availability_error = None if available else "down"

    def is_available(self):
        return self.available

    def generate_json(self, prompt, schema_model, system=None):
        self.calls.append(schema_model.__name__)
        reply = self.replies.pop(0)
        meta = {"error": None if reply is not None else "bad output",
                "latency_ms": 1.0}
        return reply, meta


def make_assistant(llm=None, use_llm=True, top_score=0.6, intent="Loan",
                   risk="Low"):
    return BankingAssistant(
        use_llm=use_llm,
        retriever=FakeRetriever(top_score),
        llm_client=llm,
        nlp_layer=FakeNLP(intent, risk),
    )


GOOD_EXTRACTION = EvidenceExtraction(
    found=True,
    extracted_answer="720",
    supporting_quote="Personal Loan: 720",
    chunk_id="loan_processing_policy_s2",
)


# ======================================================================
# Contract and fallbacks
# ======================================================================

def test_answer_contract_without_llm():
    result = make_assistant(use_llm=False).answer("Minimum CIBIL score?")

    assert CONTRACT_KEYS <= set(result)
    assert all(RETRIEVED_KEYS <= set(doc) for doc in result["retrieved"])
    assert result["llm_used"] is False
    assert result["llm_model"] is None
    assert result["fallback_reason"] == "llm_disabled"
    assert result["coverage_status"] == PARTIALLY_SUPPORTED
    assert result["citations"]
    assert "total" in result["latency_ms"]


def test_llm_outage_falls_back_to_extractive_answer():
    llm = FakeLLM([], available=False)

    result = make_assistant(llm).answer("Minimum CIBIL score?")

    assert result["fallback_reason"].startswith("llm_unavailable")
    assert result["llm_used"] is False
    assert result["response"]
    assert llm.calls == []
    retrieved_ids = {doc["chunk_id"] for doc in result["retrieved"]}
    assert set(result["citations"]) <= retrieved_ids


def test_real_client_connection_error_never_raises(monkeypatch):
    def refuse(*args, **kwargs):
        raise requests.ConnectionError("refused")

    monkeypatch.setattr(llm_module.requests, "get", refuse)
    monkeypatch.setattr(llm_module.requests, "post", refuse)

    result = make_assistant(OllamaClient()).answer("Minimum CIBIL score?")

    assert result["fallback_reason"].startswith("llm_unavailable")
    assert result["coverage_status"] == PARTIALLY_SUPPORTED


def test_stage1_failure_refers_to_human_without_llm_call():
    llm = FakeLLM([GOOD_EXTRACTION])

    result = make_assistant(llm, top_score=0.1).answer("Open a joint account?")

    assert result["coverage_status"] == INSUFFICIENT_EVIDENCE
    assert result["response"] == REFERRAL_MESSAGE
    assert result["citations"] == []
    assert llm.calls == []
    assert REFER_HUMAN in [action["action"] for action in result["actions"]]


def test_invalid_llm_output_falls_back():
    result = make_assistant(FakeLLM([None])).answer("Minimum CIBIL score?")

    assert result["fallback_reason"].startswith("llm_invalid_output")
    assert result["coverage_status"] == PARTIALLY_SUPPORTED


def test_invalid_query_returns_error_dict():
    result = make_assistant(use_llm=False).answer("   ")

    assert CONTRACT_KEYS <= set(result)
    assert result["error"]
    assert result["fallback_reason"] == "invalid_query"


# ======================================================================
# LLM path
# ======================================================================

def test_supported_answer_with_filtered_citations():
    response = GroundedResponse(
        response="The minimum CIBIL score for a personal loan is 720.",
        citations=["loan_processing_policy_s2", "made_up_s9"],
    )
    llm = FakeLLM([GOOD_EXTRACTION, response])

    result = make_assistant(llm).answer("Minimum CIBIL score?")

    assert result["coverage_status"] == SUPPORTED
    assert result["llm_used"] is True
    assert result["llm_model"] == "fake-llm"
    assert result["citations"] == ["loan_processing_policy_s2"]
    assert result["fallback_reason"] is None
    assert llm.calls == ["EvidenceExtraction", "GroundedResponse"]


def test_ungrounded_number_uses_templated_answer():
    response = GroundedResponse(
        response="The minimum score is 750.",  # 750 not in evidence
        citations=["loan_processing_policy_s2"],
    )

    result = make_assistant(FakeLLM([GOOD_EXTRACTION, response])).answer(
        "Minimum CIBIL score?"
    )

    assert result["coverage_status"] == SUPPORTED
    assert result["fallback_reason"].startswith("ungrounded_numbers")
    assert "720" in result["response"]
    assert "750" not in result["response"]


def test_model_reports_missing_evidence():
    missing = EvidenceExtraction(found=False, extracted_answer="",
                                 supporting_quote="", chunk_id="")

    result = make_assistant(FakeLLM([missing])).answer("Gold loan rate?")

    assert result["coverage_status"] == PARTIALLY_SUPPORTED
    assert result["fallback_reason"] == "llm_reported_missing_evidence"
    assert result["response"].startswith("I could not find a direct answer")
    assert REFER_HUMAN in [action["action"] for action in result["actions"]]


def test_hallucinated_quote_is_rejected():
    fake = EvidenceExtraction(
        found=True, extracted_answer="650",
        supporting_quote="Personal Loan: 650",
        chunk_id="loan_processing_policy_s2",
    )

    result = make_assistant(FakeLLM([fake])).answer("Minimum CIBIL score?")

    assert result["fallback_reason"] == (
        "verification_failed: Quotation absent from source"
    )
    assert result["coverage_status"] == PARTIALLY_SUPPORTED


# ======================================================================
# Verification
# ======================================================================

EVIDENCE = prepare_llm_evidence(FakeRetriever().retrieve("q"))


def test_verify_exact_quote():
    result = verify_extraction(GOOD_EXTRACTION, EVIDENCE)

    assert result["verified"] is True
    assert result["answer_match"] == "strict"
    assert result["exact_match"] is True


def test_verify_tolerates_formatting_differences():
    extraction = EvidenceExtraction(
        found=True,
        extracted_answer="30-45 working days",
        supporting_quote="4.4 Investigation completion:\n30–45 working days",
        chunk_id="fraud_handling_policy_s4",
    )

    assert verify_extraction(extraction, EVIDENCE)["verified"] is True


def test_verify_sentence_answer_lenient_but_numbers_must_match():
    good = EvidenceExtraction(
        found=True,
        extracted_answer="The minimum CIBIL score for a personal loan is 720.",
        supporting_quote="Personal Loan: 720",
        chunk_id="loan_processing_policy_s2",
    )
    bad = good.model_copy(update={
        "extracted_answer": "The minimum CIBIL score for a personal loan is 750."
    })

    assert verify_extraction(good, EVIDENCE)["answer_match"] == "lenient"
    assert verify_extraction(bad, EVIDENCE)["reason"] == (
        "Answer absent from quotation"
    )


def test_unsupported_answer_shows_verified_quote():
    vague = EvidenceExtraction(
        found=True,
        extracted_answer="It depends on several eligibility factors.",
        supporting_quote="Personal Loan: 720",
        chunk_id="loan_processing_policy_s2",
    )

    result = make_assistant(FakeLLM([vague])).answer("Minimum CIBIL score?")

    assert result["coverage_status"] == PARTIALLY_SUPPORTED
    assert '"Personal Loan: 720"' in result["response"]
    assert result["citations"] == ["loan_processing_policy_s2"]


@pytest.mark.parametrize(
    "chunk_id, reason",
    [("unknown_s1", "Invalid chunk ID"),
     ("fraud_handling_policy_s4", "Quotation absent from source")],
)
def test_verify_rejects_wrong_source(chunk_id, reason):
    extraction = GOOD_EXTRACTION.model_copy(update={"chunk_id": chunk_id})

    assert verify_extraction(extraction, EVIDENCE)["reason"] == reason


def test_verify_none_is_invalid():
    assert verify_extraction(None, EVIDENCE)["verified"] is False


# ======================================================================
# Helpers, prompts and actions
# ======================================================================

def test_split_policy_units_keeps_bullets_with_heading():
    units = split_policy_units(LOAN_TEXT)

    assert units[1] == "2.2 Minimum CIBIL Score: Home Loan: 700; Personal Loan: 720"


def test_keyword_fallback_intent():
    analysis = keyword_query_analysis("Someone used my OTP to transfer money")

    assert analysis["intent"] == "Fraud"
    assert analysis["urgency"] == "High"
    assert analysis["intent"] in config.INTENT_LABELS


def test_response_prompt_lists_only_retrieved_ids():
    verified = verify_extraction(GOOD_EXTRACTION, EVIDENCE)

    prompt = build_response_prompt("Minimum CIBIL score?", verified, EVIDENCE)

    assert "loan_processing_policy_s2, fraud_handling_policy_s4" in prompt
    assert "Personal Loan: 720" in prompt


def test_high_risk_fraud_actions():
    names = [a["action"] for a in suggest_actions("Fraud", "High", SUPPORTED)]

    assert names[:2] == [BLOCK_CARD, ESCALATE_FRAUD]
    assert REFER_HUMAN not in names


def test_insufficient_evidence_always_refers_to_human():
    for intent in config.INTENT_LABELS:
        actions = suggest_actions(intent, "Low", INSUFFICIENT_EVIDENCE)
        assert REFER_HUMAN in [action["action"] for action in actions]


def test_actions_are_valid_and_sorted():
    actions = suggest_actions("KYC", "Medium", PARTIALLY_SUPPORTED)

    assert actions[0]["action"] == REQUEST_KYC_DOCUMENTS
    order = {"High": 0, "Medium": 1, "Low": 2}
    assert [order[a["priority"]] for a in actions] == sorted(
        order[a["priority"]] for a in actions
    )
    assert all(a["action"] in ALL_ACTIONS and a["reason"] for a in actions)


def test_unknown_risk_and_intent_are_handled():
    actions = suggest_actions("Something", None, SUPPORTED)

    assert [a["action"] for a in actions] == [REFER_HUMAN]


# ======================================================================
# Real retriever (contract smoke test)
# ======================================================================

@pytest.mark.skipif(
    not config.INDEX_PATH.is_file(), reason="retrieval artifacts missing"
)
def test_real_pipeline_contract_without_llm():
    assistant = BankingAssistant(use_llm=False)

    result = assistant.answer(
        "What is the minimum CIBIL score required for a personal loan?"
    )

    assert CONTRACT_KEYS <= set(result)
    assert len(result["retrieved"]) == config.TOP_K
    assert result["guardrail"]["is_relevant"] is True
    assert set(result["citations"]) <= {d["chunk_id"] for d in result["retrieved"]}


def test_statement_queries_use_next_step_requirement():
    """Statements ask for next steps; questions keep the original wording."""
    from src.rag import build_requirement, is_question

    assert is_question("How long does fraud investigation take?")
    assert is_question("can I pause my EMIs")
    assert not is_question("I see a transaction of ₹10,000 I didn't make")
    assert "what the customer should do next" in build_requirement(
        "I see a transaction of ₹10,000 I didn't make"
    )
    assert "what the customer should do next" not in build_requirement(
        "How long does fraud investigation take?"
    )

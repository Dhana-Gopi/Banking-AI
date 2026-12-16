"""
Tests for src.llm (Ollama client) and src.schemas.

Ollama is never called: `requests.get` / `requests.post` inside
src.llm are monkeypatched with fakes.
"""

import json

import pytest
import requests

from pydantic import ValidationError

from src import llm as llm_module
from src.llm import OllamaClient
from src.schemas import EvidenceAssessment, EvidenceExtraction, GroundedResponse


class FakeResponse:
    """Minimal stand-in for requests.Response."""

    def __init__(self, payload=None, status_code=200, text=""):
        self._payload = payload
        self.status_code = status_code
        self.text = text

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")


def ollama_reply(content, done=True, done_reason="stop"):
    """Build an /api/generate style JSON body."""

    return {
        "response": json.dumps(content) if isinstance(content, dict) else content,
        "done": done,
        "done_reason": done_reason,
        "prompt_eval_count": 100,
        "eval_count": 20,
    }


VALID_EXTRACTION = {
    "found": True,
    "extracted_answer": "720",
    "supporting_quote": "Personal Loan: 720",
    "chunk_id": "loan_processing_policy_s2",
}


@pytest.fixture
def client():
    return OllamaClient(model="qwen2.5:7b", base_url="http://fake:11434")


def patch_post(monkeypatch, response=None, exception=None):
    """Replace requests.post in src.llm and record the payload sent."""

    calls = []

    def fake_post(url, json=None, timeout=None):
        calls.append({"url": url, "json": json, "timeout": timeout})
        if exception is not None:
            raise exception
        return response

    monkeypatch.setattr(llm_module.requests, "post", fake_post)

    return calls


def patch_get(monkeypatch, response=None, exception=None):
    """Replace requests.get in src.llm."""

    def fake_get(url, timeout=None):
        if exception is not None:
            raise exception
        return response

    monkeypatch.setattr(llm_module.requests, "get", fake_get)


# ----------------------------------------------------------------------
# is_available
# ----------------------------------------------------------------------

def test_available_when_model_is_pulled(monkeypatch, client):
    patch_get(monkeypatch, FakeResponse({"models": [{"name": "qwen2.5:7b"}]}))
    assert client.is_available() is True


def test_unavailable_when_model_not_pulled(monkeypatch, client):
    patch_get(monkeypatch, FakeResponse({"models": [{"name": "qwen2.5:3b"}]}))
    assert client.is_available() is False
    assert "not pulled" in client.last_availability_error


def test_unavailable_on_connection_error(monkeypatch, client):
    patch_get(monkeypatch, exception=requests.ConnectionError("refused"))
    assert client.is_available() is False


def test_unavailable_on_timeout(monkeypatch, client):
    patch_get(monkeypatch, exception=requests.Timeout("slow"))
    assert client.is_available() is False


def test_availability_result_is_cached(monkeypatch, client):
    patch_get(monkeypatch, FakeResponse({"models": [{"name": "qwen2.5:7b"}]}))
    assert client.is_available() is True
    patch_get(monkeypatch, exception=requests.ConnectionError("down"))
    assert client.is_available() is True
    assert client.is_available(use_cache=False) is False


# ----------------------------------------------------------------------
# generate_json
# ----------------------------------------------------------------------

def test_generate_json_success_and_payload(monkeypatch, client):
    calls = patch_post(monkeypatch, FakeResponse(ollama_reply(VALID_EXTRACTION)))

    parsed, meta = client.generate_json("prompt", EvidenceExtraction, system="sys")

    assert isinstance(parsed, EvidenceExtraction)
    assert parsed.extracted_answer == "720"
    assert meta["error"] is None
    assert meta["output_tokens"] == 20
    assert meta["latency_ms"] >= 0

    payload = calls[0]["json"]
    assert payload["format"] == EvidenceExtraction.model_json_schema()
    assert payload["options"]["temperature"] == 0
    assert payload["stream"] is False
    assert payload["system"] == "sys"


@pytest.mark.parametrize(
    "exception, expected",
    [
        (requests.Timeout("slow"), "Timeout"),
        (requests.ConnectionError("refused"), "Connection error"),
    ],
)
def test_generate_json_network_errors(monkeypatch, client, exception, expected):
    patch_post(monkeypatch, exception=exception)

    parsed, meta = client.generate_json("prompt", EvidenceExtraction)

    assert parsed is None
    assert expected in meta["error"]


def test_generate_json_http_error(monkeypatch, client):
    patch_post(monkeypatch, FakeResponse({}, status_code=500, text="boom"))

    parsed, meta = client.generate_json("prompt", EvidenceExtraction)

    assert parsed is None
    assert meta["error"].startswith("HTTP 500")


def test_generate_json_truncated_output(monkeypatch, client):
    reply = ollama_reply('{"found": true, "extr', done_reason="length")
    patch_post(monkeypatch, FakeResponse(reply))

    parsed, meta = client.generate_json("prompt", EvidenceExtraction)

    assert parsed is None
    assert meta["done_reason"] == "length"
    assert "truncated" in meta["error"]


def test_generate_json_schema_violation(monkeypatch, client):
    bad = {**VALID_EXTRACTION, "extracted_answer": ""}  # found but empty
    patch_post(monkeypatch, FakeResponse(ollama_reply(bad)))

    parsed, meta = client.generate_json("prompt", EvidenceExtraction)

    assert parsed is None
    assert "Schema validation failed" in meta["error"]


def test_generate_json_non_json_body(monkeypatch, client):
    patch_post(monkeypatch, FakeResponse(ValueError("not json")))

    parsed, meta = client.generate_json("prompt", EvidenceExtraction)

    assert parsed is None
    assert "Non-JSON" in meta["error"]


# ----------------------------------------------------------------------
# Schemas
# ----------------------------------------------------------------------

def test_extraction_not_found_requires_empty_fields():
    EvidenceExtraction(found=False, extracted_answer="", supporting_quote="",
                       chunk_id="")

    with pytest.raises(ValidationError):
        EvidenceExtraction(found=False, extracted_answer="720",
                           supporting_quote="", chunk_id="")


def test_extraction_forbids_extra_fields():
    with pytest.raises(ValidationError):
        EvidenceExtraction(**VALID_EXTRACTION, confidence=0.9)


def test_assessment_consistency_rules():
    EvidenceAssessment(
        coverage_status="SUPPORTED",
        supported_information=["Minimum CIBIL score is 720."],
        missing_information=[],
        evidence_references=["loan_processing_policy_s2"],
    )

    with pytest.raises(ValidationError):
        EvidenceAssessment(
            coverage_status="SUPPORTED",
            supported_information=[],
            missing_information=["Loan approval timeline."],
            evidence_references=[],
        )


def test_grounded_response_requires_citation():
    with pytest.raises(ValidationError):
        GroundedResponse(response="Hello", citations=[])

    with pytest.raises(ValidationError):
        GroundedResponse(response="Hello", citations=[""])

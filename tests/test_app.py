"""Tests for the Streamlit app (AppTest) and src.database.

The RAG pipeline and the risk model are replaced by small fakes so these
tests need no LLM, FAISS index or trained artifacts.
"""

import sys
import types
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from src import config, database

APP = str(Path(__file__).resolve().parent.parent / "app.py")
PAGES = ["Project Overview", "Design & Findings", "Ask the Assistant", "Transaction Risk Check",
         "Model Performance", "Query History"]

FAKE_RESULT = {
    "query": "I see a transaction of ₹10,000 I didn't make",
    "intent": "Fraud", "intent_confidence": 0.91, "sentiment": "Anxious", "urgency": "High",
    "risk_level": "High", "risk_reasons": ["Fraud intent", "High urgency"],
    "retrieved": [{"rank": 1, "chunk_id": "FRAUD_03", "policy_name": "fraud_handling_policy",
                   "section_heading": "Unauthorized transactions", "text": "Block the card $5.",
                   "score": 0.0161, "semantic_score": 0.62}],
    "guardrail": {"is_relevant": True, "semantic_score": 0.62, "threshold": 0.35,
                  "reason": "Potentially relevant evidence retrieved"},
    "coverage_status": "SUPPORTED", "response": "Your card will be blocked [FRAUD_03].",
    "citations": ["FRAUD_03"],
    "actions": [{"action": "Block card", "reason": "Unauthorized debit", "priority": "High"}],
    "llm_used": False, "llm_model": None, "fallback_reason": "Ollama is not reachable",
    "latency_ms": {"classify": 3.0, "retrieve": 5.0, "total": 9.0},
}


class FakeAssistant:
    def __init__(self, use_llm=True):
        self.use_llm = use_llm

    def answer(self, query):
        return {**FAKE_RESULT, "query": query}


class FakeRiskModel:
    def predict(self, transaction):
        return {"fraud_probability": 0.82, "risk_level": "High",
                "top_factors": ["International transaction", "Off-hours"]}


@pytest.fixture()
def fake_modules(monkeypatch, tmp_path):
    rag = types.ModuleType("src.rag")
    rag.BankingAssistant = FakeAssistant
    risk = types.ModuleType("src.risk")
    risk.TransactionRiskModel = FakeRiskModel
    risk.TRANSACTION_INPUT_FIELDS = [
        ("amount_inr", float, None),
        ("merchant_category", str, ["E-commerce", "Crypto"]),
        ("hour_of_day", int, None),
        ("is_international", str, ["No", "Yes"]),
    ]
    monkeypatch.setitem(sys.modules, "src.rag", rag)
    monkeypatch.setitem(sys.modules, "src.risk", risk)
    monkeypatch.setattr(config, "DATABASE_PATH", tmp_path / "test.db")
    st.cache_resource.clear()
    st.cache_data.clear()
    yield tmp_path
    st.cache_resource.clear()


def _app(page=None):
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    if page:
        at.radio(key="top_navigation").set_value(page).run()
    return at


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders(fake_modules, page):
    at = _app(page)
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]


def test_ask_flow_logs_query(fake_modules):
    at = _app("Ask the Assistant")
    at.button(key="sample_0").click().run()
    assert "₹10,000" in at.text_area(key="query_text").value
    at.button(key="ask_button").click().run()
    assert not at.exception and not at.error
    text = " ".join(m.value for m in at.markdown)
    assert "Your card will be blocked" in text
    assert "fell back" in text
    assert database.count_query_logs(db_path=config.DATABASE_PATH) == 1
    at.radio(key="top_navigation").set_value("Query History").run()
    assert not at.exception and not at.error
    assert len(at.dataframe) >= 1


def test_ask_without_pipeline_shows_friendly_error(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "src.rag", types.ModuleType("src.rag"))  # empty module
    monkeypatch.setattr(config, "DATABASE_PATH", tmp_path / "test.db")
    st.cache_resource.clear()
    at = _app("Ask the Assistant")
    at.text_area(key="query_text").input("What is KYC?").run()
    at.button(key="ask_button").click().run()
    assert not at.exception
    assert any("not available yet" in e.value for e in at.error)


def test_performance_page_handles_missing_reports(fake_modules, monkeypatch):
    monkeypatch.setattr(config, "REPORTS_DIR", fake_modules / "no_reports")
    at = _app("Model Performance")
    assert not at.exception and not at.error
    notes = [m.value for m in at.markdown if "not generated yet" in m.value]
    assert len(notes) == 6  # intent, sentiment, fraud, retrieval, guardrails, pipeline


def test_risk_form_scores_transaction(fake_modules):
    at = _app("Transaction Risk Check")
    at.button[0].click().run()  # form submit button
    assert not at.exception and not at.error
    assert any("High risk" in m.value for m in at.markdown)


# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------
@pytest.fixture()
def db(tmp_path):
    path = tmp_path / "bank.db"
    database.initialize_database(db_path=path)
    return path


def test_initialize_loads_normalized_tables(db):
    counts = database.initialize_database(db_path=db)  # idempotent
    assert counts["tickets"] == len(pd.read_csv(config.TICKETS_PATH))
    assert counts["transactions"] == len(pd.read_csv(config.TRANSACTIONS_PATH))
    assert counts["ticket_categories"] == 4
    assert 0 < counts["merchants"] < counts["transactions"]


def test_rebuild_keeps_query_logs(db):
    database.log_query(FAKE_RESULT, db_path=db)
    counts = database.initialize_database(rebuild=True, db_path=db)
    assert counts["query_logs"] == 1
    assert counts["transactions"] > 0


def test_transaction_filters_and_pagination(db):
    total = database.count_transactions(db_path=db)
    fraud = database.count_transactions({"fraud_label": 1}, db_path=db)
    assert 0 < fraud < total
    page = database.fetch_transactions({"fraud_label": 1}, limit=7, offset=0, db_path=db)
    assert len(page) == 7 and set(page["fraud_label"]) == {1}
    page2 = database.fetch_transactions({"fraud_label": 1}, limit=7, offset=7, db_path=db)
    assert not set(page["transaction_id"]) & set(page2["transaction_id"])
    city = database.transaction_filter_options(db_path=db)["city"][0]
    rows = database.fetch_transactions({"city": city}, limit=500, db_path=db)
    assert set(rows["city"]) == {city}


def test_query_log_filters(db):
    database.log_query(FAKE_RESULT, db_path=db)
    database.log_query({**FAKE_RESULT, "intent": "Loan", "risk_level": "Low", "llm_used": True},
                       db_path=db)
    assert database.count_query_logs(db_path=db) == 2
    loans = database.fetch_query_logs({"intent": "Loan"}, db_path=db)
    assert list(loans["risk_level"]) == ["Low"] and loans["llm_used"].iat[0] == 1
    assert database.count_query_logs({"risk_level": "High"}, db_path=db) == 1
    assert database.fetch_query_logs(db_path=db)["latency_ms"].iat[0] == 9.0


def test_sql_injection_is_treated_as_data(db):
    assert database.count_transactions({"city": "Mumbai' OR '1'='1"}, db_path=db) == 0
    assert database.count_query_logs({"search": "'; DROP TABLE query_logs; --"}, db_path=db) == 0
    assert database.count_query_logs(db_path=db) == 0

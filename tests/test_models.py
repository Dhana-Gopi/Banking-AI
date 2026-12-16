"""Unit tests for the intent/sentiment classifier, risk rules and fraud model.

Small models are trained on toy data inside temporary folders so the tests
are fast and do not depend on the saved artifacts.
"""

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src import config
from src.baseline import (
    QueryClassifier,
    build_candidates,
    urgency_from_sentiment,
)
from src.data import load_qa_pairs, load_tickets, load_transactions
from src.risk import (
    TRANSACTION_INPUT_FIELDS,
    TransactionRiskModel,
    assess_query_risk,
    build_fraud_pipeline,
)

# ==========================================
# Fixtures
# ==========================================

INTENT_TRAINING = {
    "Fraud": [
        "someone used my card without permission",
        "unauthorized transaction on my card",
        "I see a debit I didn't make",
    ],
    "Loan": [
        "my loan emi is too high",
        "home loan application status",
        "personal loan interest rate",
    ],
    "KYC": [
        "update my kyc documents",
        "kyc aadhaar mismatch",
        "kyc verification failing",
    ],
    "Account Access": [
        "cannot login to net banking",
        "forgot my atm pin",
        "account locked online",
    ],
}


@pytest.fixture
def model_paths(tmp_path):
    """Train toy intent and sentiment models and save them as bundles."""
    texts = [text for samples in INTENT_TRAINING.values() for text in samples]
    intents = [
        label for label, samples in INTENT_TRAINING.items() for _ in samples
    ]
    sentiments = ["Angry", "Neutral", "Confused"] * 4

    intent_model = build_candidates()["tfidf_word_logreg"].fit(texts, intents)
    sentiment_model = build_candidates()["tfidf_word_logreg"].fit(
        texts, sentiments
    )

    intent_path = tmp_path / "intent.joblib"
    sentiment_path = tmp_path / "sentiment.joblib"
    joblib.dump({"pipeline": intent_model}, intent_path)
    joblib.dump({"pipeline": sentiment_model}, sentiment_path)
    return intent_path, sentiment_path


@pytest.fixture
def fraud_model_path(tmp_path):
    """Train a toy fraud model where large amounts are fraud."""
    rng = np.random.default_rng(config.RANDOM_STATE)
    amounts = np.concatenate(
        [rng.uniform(100, 5000, 80), rng.uniform(20000, 50000, 20)]
    )
    frame = pd.DataFrame(
        {
            "amount_inr": amounts,
            "hour_of_day": rng.integers(0, 24, 100),
            "day_of_week": rng.choice(["Monday", "Sunday"], 100),
        }
    )
    labels = np.array([0] * 80 + [1] * 20)
    pipeline = build_fraud_pipeline(LogisticRegression(max_iter=500))
    pipeline.fit(frame, labels)
    bundle = {
        "pipeline": pipeline,
        "threshold": 0.5,
        "medium_threshold": 0.25,
        "profile": {
            "overall_fraud_rate": 0.2,
            "night_fraud_rate": 0.3,
            "legit_amount_p95": 4800.0,
            "legit_amount_max": 5000.0,
            "legit_amount_median": 2500.0,
        },
    }
    path = tmp_path / "fraud.joblib"
    joblib.dump(bundle, path)
    return path


# ==========================================
# QueryClassifier
# ==========================================


def test_query_classifier_contract(model_paths):
    classifier = QueryClassifier(*model_paths, general_threshold=0.0)
    result = classifier.predict("someone used my card without permission")

    expected_keys = {
        "intent",
        "intent_confidence",
        "intent_probabilities",
        "sentiment",
        "sentiment_confidence",
        "urgency",
    }
    assert set(result) == expected_keys
    assert result["intent"] in config.INTENT_LABELS
    assert isinstance(result["intent_confidence"], float)
    assert isinstance(result["intent_probabilities"], dict)
    assert abs(sum(result["intent_probabilities"].values()) - 1.0) < 1e-3
    assert isinstance(result["sentiment"], str)
    assert 0.0 <= result["sentiment_confidence"] <= 1.0
    assert result["urgency"] in {"High", "Medium", "Low"}


def test_general_fallback_when_confidence_low(model_paths):
    strict = QueryClassifier(*model_paths, general_threshold=0.99)
    assert (
        strict.predict("what are your branch timings")["intent"] == "General"
    )

    lenient = QueryClassifier(*model_paths, general_threshold=0.0)
    assert (
        lenient.predict("what are your branch timings")["intent"] != "General"
    )


def test_missing_artifact_raises(tmp_path, model_paths):
    with pytest.raises(FileNotFoundError):
        QueryClassifier(tmp_path / "missing.joblib", model_paths[1])


def test_empty_query_rejected(model_paths):
    with pytest.raises(ValueError):
        QueryClassifier(*model_paths).predict("   ")


def test_urgency_mapping():
    assert urgency_from_sentiment("Angry", "hello", confidence=0.9) == "High"
    assert (
        urgency_from_sentiment("Confused", "hello", confidence=0.9) == "Medium"
    )
    assert urgency_from_sentiment("Neutral", "hello", confidence=0.9) == "Low"
    # Low-confidence sentiment is ignored; keywords still count.
    assert urgency_from_sentiment("Angry", "hello", confidence=0.1) == "Low"
    assert (
        urgency_from_sentiment("Neutral", "My card was stolen", 0.1) == "High"
    )


# ==========================================
# Query risk rules
# ==========================================


@pytest.mark.parametrize(
    "intent, urgency, text, expected",
    [
        ("Fraud", "Low", "Someone used my OTP to transfer money", "High"),
        ("Fraud", "Low", "How long does fraud investigation take?", "Medium"),
        ("KYC", "Low", "My account is frozen because of KYC", "Medium"),
        ("KYC", "Low", "What documents do I need for KYC?", "Low"),
        ("Loan", "Low", "I lost my job. Can I pause my EMIs?", "High"),
        ("General", "Low", "What are your branch timings?", "Low"),
        ("General", "High", "What are your branch timings?", "Medium"),
        ("Account Access", "Low", "I lost my card yesterday", "High"),
        ("Unknown", "Low", "hello", "Low"),
    ],
)
def test_assess_query_risk_rules(intent, urgency, text, expected):
    result = assess_query_risk(intent, urgency, text)
    assert result["risk_level"] == expected
    assert result["reasons"]
    assert all(isinstance(reason, str) for reason in result["reasons"])


# ==========================================
# Transaction risk model
# ==========================================


def test_transaction_predict_contract(fraud_model_path):
    model = TransactionRiskModel(fraud_model_path)
    risky = model.predict(
        {"amount_inr": 40000, "hour_of_day": 2, "day_of_week": "Sunday"}
    )
    safe = model.predict(
        {"amount_inr": 300, "hour_of_day": 14, "day_of_week": "Monday"}
    )

    assert set(risky) == {"fraud_probability", "risk_level", "top_factors"}
    assert 0.0 <= risky["fraud_probability"] <= 1.0
    assert risky["fraud_probability"] > safe["fraud_probability"]
    assert risky["risk_level"] == "High"
    assert safe["risk_level"] == "Low"
    assert any("Amount" in factor for factor in risky["top_factors"])
    assert all(isinstance(factor, str) for factor in safe["top_factors"])


def test_transaction_overlay_raises_risk(fraud_model_path):
    model = TransactionRiskModel(fraud_model_path)
    result = model.predict(
        {
            "amount_inr": 300,
            "hour_of_day": 14,
            "day_of_week": "Monday",
            "is_international": "Yes",
        }
    )
    assert result["risk_level"] == "Medium"


@pytest.mark.parametrize(
    "transaction",
    [
        {"hour_of_day": 2, "day_of_week": "Sunday"},
        {"amount_inr": -5, "hour_of_day": 2, "day_of_week": "Sunday"},
        {"amount_inr": 100, "hour_of_day": 30, "day_of_week": "Sunday"},
        {"amount_inr": 100, "hour_of_day": 3, "day_of_week": "Someday"},
    ],
)
def test_transaction_invalid_input(fraud_model_path, transaction):
    with pytest.raises(ValueError):
        TransactionRiskModel(fraud_model_path).predict(transaction)


def test_transaction_missing_artifact(tmp_path):
    with pytest.raises(FileNotFoundError):
        TransactionRiskModel(tmp_path / "missing.joblib")


def test_transaction_input_fields_shape():
    names = [field for field, _, _ in TRANSACTION_INPUT_FIELDS]
    assert names[:3] == ["amount_inr", "hour_of_day", "day_of_week"]
    for field, field_type, choices in TRANSACTION_INPUT_FIELDS:
        assert field_type in {"float", "int", "str"}
        assert choices is None or len(choices) > 0


# ==========================================
# Data loaders
# ==========================================


def test_loaders_raise_on_missing_file(tmp_path):
    for loader in (load_tickets, load_transactions, load_qa_pairs):
        with pytest.raises(FileNotFoundError):
            loader(tmp_path / "nope.csv")


@pytest.mark.skipif(not config.TICKETS_PATH.exists(), reason="dataset absent")
def test_ticket_loader_columns():
    tickets = load_tickets()
    assert len(tickets) == 200
    assert set(tickets["category"].map(config.INTENT_LABEL_MAP)) <= set(
        config.INTENT_LABELS
    )

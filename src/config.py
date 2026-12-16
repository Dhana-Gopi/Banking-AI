"""Centralized configuration for the Banking AI project."""

import os

from pathlib import Path


# Project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent


# Data directories
DATA_DIR = PROJECT_ROOT / "data"

RAW_DIR = DATA_DIR / "raw"

PROCESSED_DIR = DATA_DIR / "processed"

POLICY_DIR = DATA_DIR / "policies"

EVALUATION_DIR = DATA_DIR / "evaluation"


# Output directories
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

REPORTS_DIR = PROJECT_ROOT / "reports"


# Dataset paths
TICKETS_PATH = RAW_DIR / "01_support_tickets.csv"

TRANSACTIONS_PATH = RAW_DIR / "02_transactions.csv"

QA_PATH = EVALUATION_DIR / "04_qa_pairs.json"

CHUNKS_PATH = PROCESSED_DIR / "policy_chunks.json"


# Embedding configuration
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

BATCH_SIZE = 16

TOP_K = 4


# Saved artifacts
EMBEDDINGS_PATH = ARTIFACTS_DIR / "policy_embeddings.npy"

INDEX_PATH = ARTIFACTS_DIR / "policy_index.faiss"

METADATA_PATH = ARTIFACTS_DIR / "policy_metadata.json"


# MLflow configuration
MLFLOW_DB_PATH = PROJECT_ROOT / "mlflow.db"

MLFLOW_TRACKING_URI = f"sqlite:///{MLFLOW_DB_PATH}"


# Experiment names
RAG_EXPERIMENT = "Banking-AI-RAG-Retrieval"

INTENT_EXPERIMENT = "Banking-AI-Intent"

SENTIMENT_EXPERIMENT = "Banking-AI-Sentiment"

FRAUD_EXPERIMENT = "Banking-AI-Fraud"


# Reproducibility
RANDOM_STATE = 42

# ==========================================
# Selected Retrieval Configuration
# ==========================================

RETRIEVAL_METHOD = "WRRF_90_10"

CANDIDATE_K = 10

RRF_CONSTANT = 60

SEMANTIC_WEIGHT = 0.90

KEYWORD_WEIGHT = 0.10


# ==========================================
# TF-IDF Configuration
# ==========================================

TFIDF_NGRAM_RANGE = (1, 2)

TFIDF_MIN_DF = 1

TFIDF_MAX_DF = 1.0

TFIDF_NORM = "l2"

TFIDF_USE_STOPWORDS = True

# ==========================================
# TF-IDF Artifact Configuration
# ==========================================

TFIDF_ARTIFACT_PATH = (
    ARTIFACTS_DIR / "tfidf_retrieval.joblib"
)

PROTECTED_TERMS = {

    "no",
    "not",
    "never",
    "without",
    "cannot",

    "before",
    "after",
    "within",
    "during",
    "until",

    "above",
    "below",
    "under",
    "over",
    "more",
    "less",

    "must",
    "may",
    "should",
    "only"
}

# ==========================================
# Retrieval Guardrail Configuration
# ==========================================

RELEVANCE_THRESHOLD = 0.35

MIN_RETRIEVAL_RESULTS = 1

# ==========================================
# Guardrail Experiment Tracking
# ==========================================

GUARDRAIL_EXPERIMENT = "Banking-AI-Guardrails"


# ==========================================
# Local LLM (Ollama) Configuration
# ==========================================

OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://127.0.0.1:11434"
)

# 7B selected in notebook 04 §8: 3B failed structured extraction.
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:7b")

LLM_TEMPERATURE = 0

LLM_MAX_TOKENS = 400

LLM_TIMEOUT_SECONDS = 180

LLM_AVAILABILITY_TIMEOUT_SECONDS = 3


# ==========================================
# NLP Layer (Intent + Sentiment) Configuration
# ==========================================

INTENT_MODEL_PATH = ARTIFACTS_DIR / "intent_model.joblib"

SENTIMENT_MODEL_PATH = ARTIFACTS_DIR / "sentiment_model.joblib"

# Ticket category -> assistant intent label
INTENT_LABEL_MAP = {
    "Fraud/Unauthorized": "Fraud",
    "Loan": "Loan",
    "KYC": "KYC",
    "Account Access": "Account Access",
}

# Below this top-class probability a query is labelled "General"
# 0.50 chosen by off-topic probe (8/10 caught, QA accuracy unchanged 0.95)
GENERAL_INTENT_THRESHOLD = 0.50

INTENT_LABELS = ["Fraud", "Loan", "KYC", "Account Access", "General"]


# ==========================================
# Risk Classification Configuration
# ==========================================

FRAUD_MODEL_PATH = ARTIFACTS_DIR / "fraud_model.joblib"

RISK_LEVELS = ["High", "Medium", "Low"]


# ==========================================
# SQLite Database (query log + structured data)
# ==========================================

DATABASE_PATH = DATA_DIR / "banking_support.db"


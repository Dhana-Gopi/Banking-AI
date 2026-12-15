"""Centralized configuration for the Banking AI project."""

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
# Retrieval Artifact Paths
# ==========================================

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

INDEX_PATH = ARTIFACTS_DIR / "policy_index.faiss"

METADATA_PATH = ARTIFACTS_DIR / "policy_metadata.json"

EMBEDDINGS_PATH = ARTIFACTS_DIR / "policy_embeddings.npy"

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
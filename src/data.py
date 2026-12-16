"""Dataset loaders for the Banking AI project.

Each loader reads one raw file, checks that the columns the models depend on
are present and raises a clear error when the file is missing or malformed.
Paths default to the locations defined in ``src.config``.
"""

import json
from pathlib import Path

import pandas as pd

from src import config

TICKET_COLUMNS = ["query_text", "category", "sentiment", "risk_level"]

TRANSACTION_COLUMNS = [
    "amount_inr",
    "hour_of_day",
    "day_of_week",
    "transaction_type",
    "is_international",
    "velocity_flag",
    "fraud_label",
]

QA_FIELDS = ["id", "question", "category", "risk_level"]


def _check_file(path: Path) -> Path:
    """Return ``path`` as a Path, raising FileNotFoundError if it is absent."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Data file not found: {path}. "
            "Check that the dataset is in the data/ folder."
        )
    return path


def _check_columns(frame: pd.DataFrame, required: list, name: str) -> None:
    """Raise ValueError if a ``required`` column is missing from ``frame``."""
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def load_tickets(path: Path = config.TICKETS_PATH) -> pd.DataFrame:
    """Load the customer support tickets used for intent and sentiment models.

    Rows with an empty ``query_text`` are dropped. The ``sub_category`` column
    contains truncated template text and must not be used as a feature.

    Args:
        path: CSV file location (defaults to ``config.TICKETS_PATH``).

    Returns:
        DataFrame with one row per ticket.
    """
    path = _check_file(path)
    try:
        tickets = pd.read_csv(path)
    except (pd.errors.ParserError, UnicodeDecodeError) as error:
        raise ValueError(
            f"Could not parse tickets file {path}: {error}"
        ) from error
    _check_columns(tickets, TICKET_COLUMNS, "Tickets file")
    tickets = tickets.dropna(subset=["query_text"]).reset_index(drop=True)
    tickets["query_text"] = tickets["query_text"].astype(str).str.strip()
    return tickets


def load_transactions(path: Path = config.TRANSACTIONS_PATH) -> pd.DataFrame:
    """Load the card / UPI transactions used for the fraud model.

    Args:
        path: CSV file location (defaults to ``config.TRANSACTIONS_PATH``).

    Returns:
        DataFrame with one row per transaction and an integer ``fraud_label``.
    """
    path = _check_file(path)
    try:
        transactions = pd.read_csv(path)
    except (pd.errors.ParserError, UnicodeDecodeError) as error:
        raise ValueError(
            f"Could not parse transactions file {path}: {error}"
        ) from error
    _check_columns(transactions, TRANSACTION_COLUMNS, "Transactions file")
    transactions["fraud_label"] = transactions["fraud_label"].astype(int)
    return transactions


def load_qa_pairs(path: Path = config.QA_PATH) -> list:
    """Load the 20 evaluation question/answer pairs.

    Args:
        path: JSON file location (defaults to ``config.QA_PATH``).

    Returns:
        List of dictionaries, each with at least id, question, category and
        risk_level.
    """
    path = _check_file(path)
    try:
        with open(path, encoding="utf-8") as handle:
            qa_pairs = json.load(handle)
    except json.JSONDecodeError as error:
        raise ValueError(
            f"QA file {path} is not valid JSON: {error}"
        ) from error
    if not isinstance(qa_pairs, list):
        raise ValueError(f"QA file {path} must contain a JSON list.")
    for pair in qa_pairs:
        missing = [field for field in QA_FIELDS if field not in pair]
        if missing:
            raise ValueError(
                f"QA pair {pair.get('id', '?')} is missing fields: {missing}"
            )
    return qa_pairs

"""SQLite storage for the Banking AI project.

The database (``config.DATABASE_PATH``) holds:

* the structured datasets from ``data/raw`` in normalized tables
  (customers, ticket_categories, tickets, accounts, merchants, transactions);
* ``query_logs`` - one row per question asked in the Streamlit assistant.

Naming conventions: snake_case plural table names, ``<entity>_id`` primary
keys, ``idx_<table>_<column>`` index names. All SQL is parameterized.

Run ``python -m src.database`` to (re)build the tables from the CSV files.
"""

from __future__ import annotations

import argparse
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src import config

# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------
DATA_TABLES = [
    "transactions", "merchants", "accounts",
    "tickets", "ticket_categories", "customers",
]  # drop order (children first)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS customers (
    customer_id TEXT PRIMARY KEY
);

CREATE TABLE IF NOT EXISTS ticket_categories (
    category_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    category_name TEXT NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS tickets (
    ticket_id               TEXT PRIMARY KEY,
    customer_id             TEXT NOT NULL REFERENCES customers (customer_id),
    category_id             INTEGER NOT NULL REFERENCES ticket_categories (category_id),
    date_created            TEXT NOT NULL,
    channel                 TEXT NOT NULL,
    query_text              TEXT NOT NULL,
    sentiment               TEXT,
    risk_level              TEXT CHECK (risk_level IN ('High', 'Medium', 'Low')),
    resolution_text         TEXT,
    resolution_time_minutes INTEGER,
    resolved_by             TEXT,
    customer_satisfaction   INTEGER,
    is_escalated            INTEGER NOT NULL DEFAULT 0 CHECK (is_escalated IN (0, 1))
);

CREATE TABLE IF NOT EXISTS accounts (
    account_id TEXT PRIMARY KEY
);

CREATE TABLE IF NOT EXISTS merchants (
    merchant_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    merchant_name     TEXT NOT NULL UNIQUE,
    merchant_category TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS transactions (
    transaction_id   TEXT PRIMARY KEY,
    account_id       TEXT NOT NULL REFERENCES accounts (account_id),
    merchant_id      INTEGER NOT NULL REFERENCES merchants (merchant_id),
    transaction_time TEXT NOT NULL,
    amount_inr       REAL NOT NULL CHECK (amount_inr >= 0),
    transaction_type TEXT NOT NULL,
    city             TEXT NOT NULL,
    hour_of_day      INTEGER,
    day_of_week      TEXT,
    is_international INTEGER NOT NULL CHECK (is_international IN (0, 1)),
    velocity_flag    INTEGER NOT NULL CHECK (velocity_flag IN (0, 1)),
    geo_anomaly_flag INTEGER NOT NULL CHECK (geo_anomaly_flag IN (0, 1)),
    high_amount_flag INTEGER NOT NULL CHECK (high_amount_flag IN (0, 1)),
    fraud_label      INTEGER NOT NULL CHECK (fraud_label IN (0, 1)),
    fraud_reason     TEXT
);

CREATE TABLE IF NOT EXISTS query_logs (
    query_log_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at      TEXT NOT NULL,
    query_text      TEXT NOT NULL,
    intent          TEXT,
    risk_level      TEXT,
    coverage_status TEXT,
    llm_used        INTEGER NOT NULL DEFAULT 0 CHECK (llm_used IN (0, 1)),
    latency_ms      REAL
);

CREATE INDEX IF NOT EXISTS idx_tickets_category_id ON tickets (category_id);
CREATE INDEX IF NOT EXISTS idx_tickets_customer_id ON tickets (customer_id);
CREATE INDEX IF NOT EXISTS idx_tickets_risk_level ON tickets (risk_level);
CREATE INDEX IF NOT EXISTS idx_transactions_account_id ON transactions (account_id);
CREATE INDEX IF NOT EXISTS idx_transactions_merchant_id ON transactions (merchant_id);
CREATE INDEX IF NOT EXISTS idx_transactions_city ON transactions (city);
CREATE INDEX IF NOT EXISTS idx_transactions_fraud_label ON transactions (fraud_label);
CREATE INDEX IF NOT EXISTS idx_merchants_category ON merchants (merchant_category);
CREATE INDEX IF NOT EXISTS idx_query_logs_created_at ON query_logs (created_at);
CREATE INDEX IF NOT EXISTS idx_query_logs_intent ON query_logs (intent);
CREATE INDEX IF NOT EXISTS idx_query_logs_risk_level ON query_logs (risk_level);
"""

TRANSACTION_SELECT = """
SELECT t.transaction_id, t.account_id, t.transaction_time, t.amount_inr,
       m.merchant_name, m.merchant_category, t.transaction_type, t.city,
       t.hour_of_day, t.day_of_week, t.is_international, t.velocity_flag,
       t.geo_anomaly_flag, t.high_amount_flag, t.fraud_label, t.fraud_reason
FROM transactions AS t
JOIN merchants AS m ON m.merchant_id = t.merchant_id
"""


class DatabaseError(RuntimeError):
    """Raised when a database operation fails, with a readable message."""


def _db_path(db_path: str | Path | None) -> Path:
    return Path(db_path) if db_path is not None else Path(config.DATABASE_PATH)


def get_connection(db_path: str | Path | None = None) -> sqlite3.Connection:
    """Open a connection with foreign keys enabled and the schema in place."""
    path = _db_path(db_path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.executescript(SCHEMA_SQL)
        return conn
    except sqlite3.Error as err:
        raise DatabaseError(f"Could not open the SQLite database at {path}: {err}") from err


# ---------------------------------------------------------------------------
# Loading data/raw into normalized tables
# ---------------------------------------------------------------------------
def _yes_no(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin(["yes", "1", "true"]).astype(int)


def _none_if_nan(value):
    return None if pd.isna(value) else value


def _load_tickets(conn: sqlite3.Connection, path: Path) -> int:
    df = pd.read_csv(path)
    conn.executemany("INSERT OR IGNORE INTO customers (customer_id) VALUES (?)",
                     [(c,) for c in sorted(df["customer_id"].dropna().unique())])
    conn.executemany("INSERT OR IGNORE INTO ticket_categories (category_name) VALUES (?)",
                     [(c,) for c in sorted(df["category"].dropna().unique())])
    category_ids = {row["category_name"]: row["category_id"] for row in
                    conn.execute("SELECT category_id, category_name FROM ticket_categories")}
    escalated = _yes_no(df["escalated"])
    rows = [
        (r.ticket_id, r.customer_id, category_ids[r.category], r.date_created, r.channel,
         r.query_text, _none_if_nan(r.sentiment), _none_if_nan(r.risk_level),
         _none_if_nan(r.resolution_text),
         None if pd.isna(r.resolution_time_minutes) else int(r.resolution_time_minutes),
         _none_if_nan(r.resolved_by),
         None if pd.isna(r.customer_satisfaction) else int(r.customer_satisfaction),
         int(esc))
        for r, esc in zip(df.itertuples(index=False), escalated)
    ]
    conn.executemany(
        """INSERT INTO tickets (ticket_id, customer_id, category_id, date_created, channel,
               query_text, sentiment, risk_level, resolution_text, resolution_time_minutes,
               resolved_by, customer_satisfaction, is_escalated)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""", rows)
    return len(rows)


def _load_transactions(conn: sqlite3.Connection, path: Path) -> int:
    df = pd.read_csv(path)
    conn.executemany("INSERT OR IGNORE INTO accounts (account_id) VALUES (?)",
                     [(a,) for a in sorted(df["account_id"].dropna().unique())])
    merchants = df[["merchant_name", "merchant_category"]].drop_duplicates("merchant_name")
    conn.executemany(
        "INSERT OR IGNORE INTO merchants (merchant_name, merchant_category) VALUES (?, ?)",
        list(merchants.itertuples(index=False, name=None)))
    merchant_ids = {row["merchant_name"]: row["merchant_id"] for row in
                    conn.execute("SELECT merchant_id, merchant_name FROM merchants")}
    flags = {c: _yes_no(df[c]) for c in
             ("is_international", "velocity_flag", "geo_anomaly_flag", "high_amount_flag")}
    rows = [
        (r.transaction_id, r.account_id, merchant_ids[r.merchant_name], r.timestamp,
         float(r.amount_inr), r.transaction_type, r.city, int(r.hour_of_day), r.day_of_week,
         int(flags["is_international"].iat[i]), int(flags["velocity_flag"].iat[i]),
         int(flags["geo_anomaly_flag"].iat[i]), int(flags["high_amount_flag"].iat[i]),
         int(r.fraud_label), _none_if_nan(r.fraud_reason))
        for i, r in enumerate(df.itertuples(index=False))
    ]
    conn.executemany(
        """INSERT INTO transactions (transaction_id, account_id, merchant_id, transaction_time,
               amount_inr, transaction_type, city, hour_of_day, day_of_week, is_international,
               velocity_flag, geo_anomaly_flag, high_amount_flag, fraud_label, fraud_reason)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""", rows)
    return len(rows)


def initialize_database(rebuild: bool = False, db_path: str | Path | None = None,
                        tickets_path: str | Path | None = None,
                        transactions_path: str | Path | None = None) -> dict:
    """Create the schema and load the raw CSVs into the data tables.

    Data tables are only loaded when empty, unless ``rebuild=True`` drops and
    reloads them. ``query_logs`` is never dropped, so the query history
    survives a rebuild.

    Returns:
        Row counts per table.
    """
    tickets_path = Path(tickets_path or config.TICKETS_PATH)
    transactions_path = Path(transactions_path or config.TRANSACTIONS_PATH)
    try:
        with closing(get_connection(db_path)) as conn:
            if rebuild:
                conn.execute("PRAGMA foreign_keys = OFF")
                for table in DATA_TABLES:
                    conn.execute(f"DROP TABLE IF EXISTS {table}")  # fixed names only
                conn.execute("PRAGMA foreign_keys = ON")
                conn.executescript(SCHEMA_SQL)
            with conn:  # one transaction for the whole load
                if _count(conn, "tickets") == 0 and tickets_path.exists():
                    _load_tickets(conn, tickets_path)
                if _count(conn, "transactions") == 0 and transactions_path.exists():
                    _load_transactions(conn, transactions_path)
            return {table: _count(conn, table) for table in [*reversed(DATA_TABLES), "query_logs"]}
    except sqlite3.Error as err:
        raise DatabaseError(f"Database initialisation failed: {err}") from err
    except (KeyError, ValueError) as err:
        raise DatabaseError(f"Raw CSV files do not have the expected columns: {err}") from err


def _count(conn: sqlite3.Connection, table: str) -> int:
    return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]  # internal names only


# ---------------------------------------------------------------------------
# Query log
# ---------------------------------------------------------------------------
def log_query(result: dict, db_path: str | Path | None = None) -> int:
    """Store one assistant answer (``BankingAssistant.answer`` dict); return its id."""
    latency = result.get("latency_ms") or {}
    if isinstance(latency, dict):
        total = latency.get("total", sum(float(v) for v in latency.values()
                                         if isinstance(v, (int, float))))
    else:
        total = latency
    row = (datetime.now(timezone.utc).isoformat(timespec="seconds"),
           str(result.get("query", "")), result.get("intent"), result.get("risk_level"),
           result.get("coverage_status"), int(bool(result.get("llm_used"))),
           None if total is None else float(total))
    try:
        with closing(get_connection(db_path)) as conn, conn:
            cur = conn.execute(
                """INSERT INTO query_logs (created_at, query_text, intent, risk_level,
                       coverage_status, llm_used, latency_ms)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""", row)
            return int(cur.lastrowid)
    except sqlite3.Error as err:
        raise DatabaseError(f"Could not save the query to the log: {err}") from err


def _log_where(filters: dict | None) -> tuple[str, list]:
    clauses, params = [], []
    for column in ("intent", "risk_level", "coverage_status"):
        value = (filters or {}).get(column)
        if value not in (None, "", "All"):
            clauses.append(f"{column} = ?")
            params.append(value)
    if (filters or {}).get("search"):
        clauses.append("query_text LIKE ?")
        params.append(f"%{filters['search']}%")
    return (" WHERE " + " AND ".join(clauses)) if clauses else "", params


def fetch_query_logs(filters: dict | None = None, limit: int = 20, offset: int = 0,
                     db_path: str | Path | None = None) -> pd.DataFrame:
    """Newest-first page of the query log. Filters: intent, risk_level, coverage_status, search."""
    where, params = _log_where(filters)
    sql = ("SELECT query_log_id, created_at, query_text, intent, risk_level, coverage_status,"
           " llm_used, latency_ms FROM query_logs" + where
           + " ORDER BY query_log_id DESC LIMIT ? OFFSET ?")
    try:
        with closing(get_connection(db_path)) as conn:
            return pd.read_sql_query(sql, conn, params=[*params, int(limit), int(offset)])
    except sqlite3.Error as err:
        raise DatabaseError(f"Could not read the query log: {err}") from err


def count_query_logs(filters: dict | None = None, db_path: str | Path | None = None) -> int:
    """Number of logged queries matching ``filters``."""
    where, params = _log_where(filters)
    try:
        with closing(get_connection(db_path)) as conn:
            return conn.execute("SELECT COUNT(*) FROM query_logs" + where, params).fetchone()[0]
    except sqlite3.Error as err:
        raise DatabaseError(f"Could not count the query log: {err}") from err


def query_log_summary(db_path: str | Path | None = None) -> pd.DataFrame:
    """Counts per intent and risk level (for the history charts)."""
    sql = ("SELECT COALESCE(intent, 'Unknown') AS intent, COALESCE(risk_level, 'Unknown')"
           " AS risk_level, COUNT(*) AS queries, AVG(latency_ms) AS avg_latency_ms,"
           " SUM(llm_used) AS llm_answers FROM query_logs GROUP BY 1, 2 ORDER BY 1, 2")
    try:
        with closing(get_connection(db_path)) as conn:
            return pd.read_sql_query(sql, conn)
    except sqlite3.Error as err:
        raise DatabaseError(f"Could not summarise the query log: {err}") from err


# ---------------------------------------------------------------------------
# Transactions (paginated browse)
# ---------------------------------------------------------------------------
def _transaction_where(filters: dict | None) -> tuple[str, list]:
    filters = filters or {}
    clauses, params = [], []
    if filters.get("city") not in (None, "", "All"):
        clauses.append("t.city = ?")
        params.append(filters["city"])
    if filters.get("merchant_category") not in (None, "", "All"):
        clauses.append("m.merchant_category = ?")
        params.append(filters["merchant_category"])
    if filters.get("fraud_label") in (0, 1):
        clauses.append("t.fraud_label = ?")
        params.append(int(filters["fraud_label"]))
    if filters.get("min_amount") is not None:
        clauses.append("t.amount_inr >= ?")
        params.append(float(filters["min_amount"]))
    return (" WHERE " + " AND ".join(clauses)) if clauses else "", params


def count_transactions(filters: dict | None = None, db_path: str | Path | None = None) -> int:
    """Number of transactions matching ``filters`` (city, merchant_category, fraud_label, min_amount)."""
    where, params = _transaction_where(filters)
    sql = ("SELECT COUNT(*) FROM transactions AS t JOIN merchants AS m"
           " ON m.merchant_id = t.merchant_id" + where)
    try:
        with closing(get_connection(db_path)) as conn:
            return conn.execute(sql, params).fetchone()[0]
    except sqlite3.Error as err:
        raise DatabaseError(f"Could not count transactions: {err}") from err


def fetch_transactions(filters: dict | None = None, limit: int = 25, offset: int = 0,
                       db_path: str | Path | None = None) -> pd.DataFrame:
    """One page of transactions (joined with merchant details), newest first."""
    where, params = _transaction_where(filters)
    sql = TRANSACTION_SELECT + where + " ORDER BY t.transaction_time DESC LIMIT ? OFFSET ?"
    try:
        with closing(get_connection(db_path)) as conn:
            return pd.read_sql_query(sql, conn, params=[*params, int(limit), int(offset)])
    except sqlite3.Error as err:
        raise DatabaseError(f"Could not read transactions: {err}") from err


def transaction_filter_options(db_path: str | Path | None = None) -> dict:
    """Distinct cities and merchant categories for the filter dropdowns."""
    try:
        with closing(get_connection(db_path)) as conn:
            cities = [r[0] for r in conn.execute(
                "SELECT DISTINCT city FROM transactions ORDER BY city")]
            categories = [r[0] for r in conn.execute(
                "SELECT DISTINCT merchant_category FROM merchants ORDER BY merchant_category")]
            return {"city": cities, "merchant_category": categories}
    except sqlite3.Error as err:
        raise DatabaseError(f"Could not read filter options: {err}") from err


def main() -> None:
    """CLI: ``python -m src.database [--rebuild]``."""
    parser = argparse.ArgumentParser(description="Build the Banking AI SQLite database.")
    parser.add_argument("--rebuild", action="store_true",
                        help="Drop and reload the data tables (query_logs is kept).")
    args = parser.parse_args()
    counts = initialize_database(rebuild=args.rebuild)
    print(f"SQLite database: {config.DATABASE_PATH}")
    for table, n in counts.items():
        print(f"  {table:<18} {n:>6,} rows")


if __name__ == "__main__":
    main()

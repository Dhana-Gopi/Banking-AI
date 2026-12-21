"""AI-Powered Banking Support & Fraud Intelligence | White & Yellow edition.

Run:  streamlit run app.py
Educational prototype - NOT a real banking system.

Views
  1. Project Overview        - problem, architecture, dataset statistics
  2. Ask the Assistant       - intent + sentiment -> hybrid retrieval -> guardrails -> RAG answer
  3. Transaction Risk Check  - fraud model on one transaction + paginated transaction browser
  4. Model Performance       - saved reports (intent, sentiment, fraud, retrieval, guardrails, pipeline)
  5. Query History           - SQLite log of questions asked in this app

Style mirrors the Retinal OCT project app (same theme, cards and layout).
Model / pipeline modules (src.rag, src.risk) are imported lazily so the app
always loads, even while they are still being built.
"""
from __future__ import annotations

import json
import math
import traceback
from html import escape
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from src import config

ROOT = Path(__file__).resolve().parent
REPORTS = config.REPORTS_DIR
YELLOW = "#F4B400"
GOLD = "#C78B00"
INK = "#202735"
GRAY = "#657080"
MUTED = "#E9DFC0"
RISK_COLORS = {"High": "#C2410C", "Medium": "#D99A00", "Low": "#3F8F5A"}
DISCLAIMER = ("<b>Educational prototype - not a real banking system.</b> "
              "This app was built for a student project. Answers come from four sample "
              "policy documents and models trained on synthetic data; they may be wrong. "
              "<b>Do not enter real account numbers, card details, OTPs or passwords.</b> "
              "For a real issue, contact your bank through its official channels.")

# Sample questions for the "Ask the Assistant" page (label -> query).
SAMPLE_QUERIES = {
    "Unauthorized ₹10,000 debit": "I see a transaction of ₹10,000 I didn't make",
    "Loan · CIBIL score": "What minimum CIBIL score do I need to get a personal loan approved?",
    "KYC documents": "Which documents do I need to submit to complete my KYC update?",
    "Out of scope · pause EMIs": "I lost my job. Can I pause my loan EMIs for six months?",
}
COVERAGE_TEXT = {
    "SUPPORTED": ("Supported by policy", "The retrieved policy passages directly answer the question."),
    "PARTIALLY_SUPPORTED": ("Partially supported", "The policies cover part of the question; "
                            "the rest needs a human agent."),
    "INSUFFICIENT_EVIDENCE": ("Not covered by policy", "The policies do not answer this question, "
                              "so the assistant does not guess."),
    "REVIEW_REQUIRED": ("Needs human review", "The evidence is ambiguous and should be checked "
                        "by an agent."),
}

st.set_page_config(page_title="Banking Support & Fraud Intelligence", page_icon="🏦",
                   layout="wide", initial_sidebar_state="collapsed")
st.markdown('''<style>
:root {color-scheme: light;}
.stApp {background:#FFFFFF;color:#222222}
[data-testid="stSidebar"] {background:#FFFFFF;border-right:1px solid #EDE8D9}
.block-container {padding-top:1.5rem;max-width:1480px;padding-left:2rem;padding-right:2rem;padding-bottom:3rem}
@media (max-width: 640px) {.block-container {padding-left:1rem;padding-right:1rem}}
h1,h2,h3 {color:#202735 !important;letter-spacing:-.025em}
h1 {font-size:2rem !important}
[data-testid="stMetric"] {border:1px solid #EDE8D9;border-radius:13px;padding:15px 17px;box-shadow:0 3px 12px #17171708}
[data-testid="stMetricLabel"] {color:#657080}
[data-testid="stMetricValue"] {color:#202735;font-weight:750}
.stButton>button[kind="primary"],button[kind="primary"] {background:#F4B400;color:#202735;border:0;font-weight:700}
.stButton>button[kind="primary"]:hover {background:#E5A500;color:#202735}
[data-testid="stDataFrame"] {border:1px solid #EDE8D9;border-radius:10px}
.note {background:#FFFBE6;border-left:4px solid #F4B400;padding:13px 17px;border-radius:8px;margin:12px 0 18px;color:#202735}
.eyebrow {color:#9A7400;text-transform:uppercase;letter-spacing:.12em;font-size:.73rem;font-weight:800}
hr {border-color:#EDE8D9 !important}
.insight-card{background:#FFFBE6;border-left:4px solid #F2C300;border-radius:7px;padding:10px 12px;margin:6px 0 11px;font-size:13px;line-height:1.5;color:#222}
.section-title{font-weight:850;font-size:1.15rem;color:#202735;border-bottom:2px solid #F2C300;padding-bottom:4px;margin:14px 0 9px}
[data-testid="stMetric"]{background:#FFFBE6 !important;border-top:0 !important;border-left:4px solid #F2C300 !important}
.chart-explainer{border-top:1px solid #F1E9D0;padding:11px 4px 2px;color:#596273;font-size:12.5px;line-height:1.55}
.chart-explainer b{color:#8D6A00;display:block;font-size:11px;text-transform:uppercase;letter-spacing:.045em;margin-bottom:3px}
[data-testid="stVerticalBlockBorderWrapper"]{border-radius:15px !important;box-shadow:0 4px 22px rgba(32,39,53,.045)}
[data-testid="stHorizontalBlock"]{row-gap:1.4rem}
[data-testid="stRadio"] [role="radiogroup"]{justify-content:center;gap:6px !important;flex-wrap:wrap;background:#fff;border-bottom:1px solid #EDE8D9;padding-bottom:12px}
[data-testid="stRadio"] label{font-weight:700;padding:9px 12px;border-radius:9px;white-space:nowrap}
[data-testid="stRadio"] label:has(input:checked){background:#FFF4C2;color:#202735}
.class-card{background:#FFFBE6;border-left:4px solid #F2C300;border-radius:7px;padding:9px 12px;margin:5px 0;font-size:13px;line-height:1.45}
.class-card b{color:#202735}
.result-label{color:#9A7400;text-transform:uppercase;letter-spacing:.1em;font-size:.75rem;font-weight:800;margin-bottom:4px}
.badge{display:inline-block;padding:3px 11px;border-radius:999px;font-weight:800;font-size:12.5px;letter-spacing:.02em;margin:2px 6px 2px 0;border:1px solid transparent}
.risk-High{background:#FDEBE3;color:#9A3412;border-color:#F6C3AE}
.risk-Medium{background:#FFF4C2;color:#7A5600;border-color:#F2C300}
.risk-Low{background:#E9F5EC;color:#256B3E;border-color:#BFE0C9}
.badge-neutral{background:#F4F5F7;color:#202735;border-color:#E2E5EA}
.badge-cited{background:#202735;color:#FFFFFF}
.flow{display:flex;flex-wrap:wrap;align-items:stretch;gap:6px;margin:6px 0 4px}
.flow-step{flex:1 1 130px;background:#FFFBE6;border:1px solid #F2E2A6;border-top:4px solid #F4B400;border-radius:10px;padding:10px 11px;font-size:12.5px;line-height:1.4;color:#202735}
.flow-step b{display:block;font-size:13.5px;margin-bottom:3px}
.flow-arrow{align-self:center;color:#C78B00;font-weight:900;font-size:18px}
.answer-box{background:#FFFFFF;border:1px solid #EDE8D9;border-left:4px solid #F4B400;border-radius:10px;padding:14px 18px;margin:8px 0 6px;font-size:15px;line-height:1.6;color:#202735}
.action-card{border:1px solid #EDE8D9;border-radius:9px;padding:9px 12px;margin:6px 0;font-size:13.5px;line-height:1.45}
.fix-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(330px,1fr));gap:12px;margin:6px 0 14px}
.fix-card{border:1px solid #EDE8D9;border-radius:11px;padding:12px 14px;background:#fff;font-size:13px;line-height:1.5;color:#202735}
.fix-card .fix-title{font-weight:850;font-size:14px;margin-bottom:6px}
.fix-card .tag{display:inline-block;font-size:10.5px;font-weight:800;letter-spacing:.06em;text-transform:uppercase;padding:1px 7px;border-radius:5px;margin-right:6px}
.fix-card .t-prob{background:#FDEBE3;color:#9A3412}
.fix-card .t-fix{background:#FFF4C2;color:#7A5600}
.fix-card .t-res{background:#E9F5EC;color:#256B3E}
.fix-card div{margin:4px 0}
.lane-label{font-weight:800;color:#9A7400;font-size:12px;text-transform:uppercase;letter-spacing:.08em;margin:12px 0 2px}
.design-table{width:100%;border-collapse:collapse;font-size:13.5px;margin:4px 0 12px}
.design-table th{background:#FFF4C2;color:#202735;text-align:left;padding:8px 10px;border-bottom:2px solid #F2C300}
.design-table td{padding:8px 10px;border-bottom:1px solid #EDE8D9;vertical-align:top;color:#202735}
.fallback{background:#FFF4E5;border-left:4px solid #D97706;padding:12px 16px;border-radius:8px;margin:10px 0;color:#5B3A00}
</style>''', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Presentation helpers (patterns reused from the OCT reference app)
# ---------------------------------------------------------------------------
def note(html: str) -> None:
    st.markdown(f'<div class="note">{html}</div>', unsafe_allow_html=True)


def section(title: str) -> None:
    st.markdown(f'<div class="section-title">{escape(title)}</div>', unsafe_allow_html=True)


def heading(title: str, subtitle: str) -> None:
    st.markdown('<div class="eyebrow">Banking support · NLP + RAG · fraud intelligence</div>',
                unsafe_allow_html=True)
    st.title(title)
    st.caption(subtitle)


def metric_row(items) -> None:
    cols = st.columns(len(items))
    for col, (name, value, helptext) in zip(cols, items):
        col.metric(name, value, help=helptext)


def chart(altair_chart, title: str, meaning: str | None = None) -> None:
    """Chart + 'What this chart denotes' explainer kept together in one card."""
    with st.container(border=True):
        st.markdown(f"**{escape(title)}**")
        st.altair_chart(altair_chart, width="stretch")
        if meaning:
            st.markdown(f'<div class="chart-explainer"><b>What this chart denotes</b>'
                        f'<div>{escape(meaning)}</div></div>', unsafe_allow_html=True)


def insights_panel(title: str, points, subtitle: str | None = None) -> None:
    """Key-takeaways rail: bold heading + one plain-English sentence each."""
    with st.container(border=True):
        st.markdown('<div class="eyebrow">Key takeaways</div>', unsafe_allow_html=True)
        st.subheader(title)
        if subtitle:
            st.caption(subtitle)
        for head, body in points:
            st.markdown('<div class="insight-card"><strong>' + escape(str(head))
                        + '</strong><div style="margin-top:5px">' + escape(str(body))
                        + '</div></div>', unsafe_allow_html=True)


def bar_chart(df: pd.DataFrame, x: str, y: str, fmt: str = ",", height: int = 280,
              color: str = YELLOW, x_title: str = "", y_title: str = "",
              domain: tuple | None = None, highlight: str | None = None,
              label_angle: int = 0) -> alt.Chart:
    """OCT-style bar chart; ``highlight`` paints one x value yellow and the rest muted."""
    scale = alt.Scale(domain=list(domain)) if domain else alt.Undefined
    base = alt.Chart(df).encode(
        x=alt.X(f"{x}:N", sort=None, title=x_title, axis=alt.Axis(labelAngle=label_angle)),
        y=alt.Y(f"{y}:Q", title=y_title, scale=scale))
    if highlight is not None:
        bars = base.mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
            color=alt.condition(alt.datum[x] == highlight, alt.value(color), alt.value(MUTED)))
    else:
        bars = base.mark_bar(color=color, cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
    text = base.mark_text(dy=-7, color=INK, fontWeight="bold").encode(
        text=alt.Text(f"{y}:Q", format=fmt))
    return (bars + text).properties(height=height).configure_view(stroke=None) \
        .configure_axis(grid=False, labelColor=INK, titleColor=GRAY)


def confusion_chart(cm, names: list[str]) -> alt.Chart:
    rows = [{"True": names[i], "Predicted": names[j], "Count": int(cm[i][j])}
            for i in range(len(names)) for j in range(len(names))]
    df = pd.DataFrame(rows)
    base = alt.Chart(df).encode(
        x=alt.X("Predicted:N", sort=names, axis=alt.Axis(labelAngle=0, orient="top")),
        y=alt.Y("True:N", sort=names))
    rect = base.mark_rect(stroke="white", strokeWidth=2).encode(
        color=alt.Color("Count:Q", scale=alt.Scale(range=["#FFFBE6", YELLOW, "#9C6900"]),
                        legend=None),
        tooltip=["True", "Predicted", "Count"])
    vmax = max(int(df["Count"].max()), 1)
    text = base.mark_text(fontSize=15, fontWeight="bold").encode(
        text="Count:Q",
        color=alt.condition(alt.datum.Count > vmax * 0.6, alt.value("white"), alt.value(INK)))
    return (rect + text).properties(height=320).configure_view(stroke=None) \
        .configure_axis(labelColor=INK, titleColor=GRAY, labelFontSize=12)


def badge(text: str, kind: str = "neutral") -> str:
    cls = f"risk-{kind}" if kind in RISK_COLORS else f"badge-{kind}"
    return f'<span class="badge {cls}">{escape(str(text))}</span>'


def md_safe(text) -> str:
    """Stop '$' (₹ amounts written with $) from being rendered as LaTeX."""
    return str(text).replace("$", "\\$")


def pretty_policy(name) -> str:
    return str(name or "Policy").replace("_", " ").replace(".txt", "").title()


def fmt_pct(v) -> str:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "-"
    return "-" if math.isnan(v) else f"{v:.1%}"


def show_error(message: str, err: BaseException) -> None:
    """Friendly error + developer traceback in an expander."""
    traceback.print_exc()
    st.error(message)
    with st.expander("Technical details (for the developer)"):
        st.code("".join(traceback.format_exception(type(err), err, err.__traceback__)))


def missing_report(what: str, command: str) -> None:
    note(f"<b>{escape(what)}: not generated yet.</b> Run <code>{escape(command)}</code> "
         "and refresh this page.")


def paginate(total: int, key: str, default_size: int = 25) -> tuple[int, int]:
    """Page-size + page-number controls; returns (limit, offset)."""
    a, b, c = st.columns([1, 1, 2.4])
    size = a.selectbox("Rows per page", [10, 25, 50, 100],
                       index=[10, 25, 50, 100].index(default_size), key=f"{key}_size")
    pages = max(1, math.ceil(total / size))
    page = b.number_input("Page", min_value=1, max_value=pages, value=1, step=1,
                          key=f"{key}_page")
    c.caption(f"&nbsp;\n\nPage {int(page)} of {pages} · {total:,} matching rows")
    return size, (int(page) - 1) * size


# ---------------------------------------------------------------------------
# Cached data access (files may not exist yet: always return None, never raise)
# ---------------------------------------------------------------------------
def _mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


@st.cache_data(show_spinner=False)
def read_json(path_str: str, mtime: float) -> dict | list | None:
    try:
        return json.loads(Path(path_str).read_text())
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def read_csv(path_str: str, mtime: float) -> pd.DataFrame | None:
    try:
        df = pd.read_csv(path_str)
        return df if not df.empty else None
    except Exception:
        return None


def report_json(name: str):
    path = REPORTS / name
    return read_json(str(path), _mtime(path))


def report_csv(name: str) -> pd.DataFrame | None:
    path = REPORTS / name
    return read_csv(str(path), _mtime(path))


@st.cache_data(show_spinner=False)
def dataset_stats(mtimes: tuple) -> dict:
    """Small summary of data/raw + policy chunks (files are tiny, read once)."""
    stats: dict = {}
    if config.TICKETS_PATH.exists():
        t = pd.read_csv(config.TICKETS_PATH)
        stats["tickets"] = len(t)
        stats["customers"] = t["customer_id"].nunique()
        stats["category_counts"] = t["category"].value_counts().to_dict()
        stats["sentiment_counts"] = t["sentiment"].value_counts().to_dict()
        stats["ticket_risk_counts"] = t["risk_level"].value_counts().to_dict()
    if config.TRANSACTIONS_PATH.exists():
        x = pd.read_csv(config.TRANSACTIONS_PATH)
        stats["transactions"] = len(x)
        stats["fraud_rate"] = float(x["fraud_label"].mean())
        stats["fraud_count"] = int(x["fraud_label"].sum())
        by_type = x.groupby("transaction_type")["fraud_label"].mean().sort_values(ascending=False)
        stats["fraud_by_type"] = by_type.to_dict()
        stats["fraud_reasons"] = x["fraud_reason"].value_counts().to_dict()
        stats["intl_fraud_rate"] = float(x.loc[x["is_international"] == "Yes", "fraud_label"].mean())
        stats["dom_fraud_rate"] = float(x.loc[x["is_international"] == "No", "fraud_label"].mean())
    if config.CHUNKS_PATH.exists():
        chunks = json.loads(config.CHUNKS_PATH.read_text())
        stats["chunks"] = len(chunks)
        per_policy: dict = {}
        for c in chunks:
            name = pretty_policy(c.get("Policy_Name"))
            per_policy[name] = per_policy.get(name, 0) + 1
        stats["chunks_per_policy"] = per_policy
    stats["policies"] = len(list(config.POLICY_DIR.glob("*.txt"))) if config.POLICY_DIR.exists() else 0
    return stats


@st.cache_resource(show_spinner="Preparing the SQLite database ...")
def ensure_database(db_path: str) -> dict:
    from src import database
    return database.initialize_database(db_path=db_path)


def db_ready() -> bool:
    try:
        ensure_database(str(config.DATABASE_PATH))
        return True
    except Exception as err:
        show_error("The SQLite database could not be prepared (run `python -m src.database`).", err)
        return False


@st.cache_resource(show_spinner="Loading the banking assistant (models + FAISS index) ...")
def get_assistant(use_llm: bool):
    from src.rag import BankingAssistant  # lazy: module is built by another agent
    return BankingAssistant(use_llm=use_llm)


@st.cache_resource(show_spinner="Loading the transaction risk model ...")
def get_risk_model():
    from src.risk import TransactionRiskModel
    return TransactionRiskModel()


def risk_fields() -> list | None:
    try:
        from src.risk import TRANSACTION_INPUT_FIELDS
        return list(TRANSACTION_INPUT_FIELDS)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Page header + navigation
# ---------------------------------------------------------------------------
st.markdown('<h1 style="text-align:center;font-weight:900;color:#202735;margin-bottom:0">'
            'BANKING SUPPORT &amp; FRAUD INTELLIGENCE</h1>', unsafe_allow_html=True)
st.markdown('<p style="text-align:center;color:#666;margin:2px 0 12px">Intent &amp; sentiment NLP '
            '• Hybrid FAISS retrieval • Guardrailed RAG (qwen2.5:7b) • Fraud risk • '
            'Educational prototype</p>', unsafe_allow_html=True)
PAGES = ["Project Overview", "Design & Findings", "Ask the Assistant", "Transaction Risk Check",
         "Model Performance", "Query History"]
page = st.radio("Navigation", PAGES, horizontal=True, label_visibility="collapsed",
                key="top_navigation")
note(DISCLAIMER)


# ---------------------------------------------------------------------------
# 1. Project Overview
# ---------------------------------------------------------------------------
ARCHITECTURE = [
    ("User query", "Customer types a banking question in plain English."),
    ("Intent + sentiment", "TF-IDF classifiers: Fraud / Loan / KYC / Account Access / General, "
                           "plus emotion and urgency."),
    ("Retriever", "Hybrid search: MiniLM + FAISS (90%) fused with TF-IDF (10%), top 4 chunks."),
    ("Guardrails", "Rejects questions whose best policy match is below the relevance threshold."),
    ("RAG answer", "Local qwen2.5:7b writes a cited answer; extractive fallback if it is down."),
    ("Response · risk · action", "Answer, risk level and next steps such as blocking a card."),
]


def page_overview() -> None:
    heading("Project Overview", "Customer-support tickets · card & UPI transactions · four bank "
            "policy documents")
    stats = dataset_stats((_mtime(config.TICKETS_PATH), _mtime(config.TRANSACTIONS_PATH),
                           _mtime(config.CHUNKS_PATH)))
    note("<b>Problem.</b> Bank support teams receive thousands of repetitive questions, and the "
         "urgent ones (fraud, blocked accounts) get lost among them. This system reads a "
         "customer question, works out what it is about and how urgent it is, answers only from "
         "the bank's own policies, and flags high-risk cases with a recommended action.")
    section("Architecture")
    steps = []
    for i, (head, body) in enumerate(ARCHITECTURE):
        if i:
            steps.append('<div class="flow-arrow">→</div>')
        steps.append(f'<div class="flow-step"><b>{escape(head)}</b>{escape(body)}</div>')
    st.markdown('<div class="flow">' + "".join(steps) + "</div>", unsafe_allow_html=True)

    if "tickets" not in stats and "transactions" not in stats:
        st.info("Dataset files in data/raw are not available.")
        return
    metric_row([
        ("Support tickets", f"{stats.get('tickets', 0):,}", "Rows in data/raw/01_support_tickets.csv"),
        ("Transactions", f"{stats.get('transactions', 0):,}", "Rows in data/raw/02_transactions.csv"),
        ("Fraud rate", fmt_pct(stats.get("fraud_rate")), "Share of transactions labelled fraud"),
        ("Policy chunks", f"{stats.get('chunks', 0)}",
         f"Section-level chunks from {stats.get('policies', 0)} policy documents"),
    ])
    left, right = st.columns([3.2, 1.25], gap="large")
    with left:
        a, b = st.columns(2, gap="medium")
        with a:
            df = pd.DataFrame({"Category": list(stats.get("category_counts", {})),
                               "Tickets": list(stats.get("category_counts", {}).values())})
            chart(bar_chart(df, "Category", "Tickets", y_title="Tickets"),
                  "Support tickets per category",
                  "Each bar counts the tickets of one category; equal bars mean the intent "
                  "classifier sees the same number of examples for every topic.")
        with b:
            sc = stats.get("sentiment_counts", {})
            df = pd.DataFrame({"Sentiment": list(sc), "Tickets": list(sc.values())})
            chart(bar_chart(df, "Sentiment", "Tickets", y_title="Tickets", color=GOLD),
                  "Customer sentiment in tickets",
                  "Shows the emotion labelled on each ticket; anxious, urgent and angry "
                  "customers are the ones the assistant should prioritise.")
        c, d = st.columns(2, gap="medium")
        with c:
            ft = stats.get("fraud_by_type", {})
            df = pd.DataFrame({"Type": list(ft), "Fraud rate (%)": [v * 100 for v in ft.values()]})
            chart(bar_chart(df, "Type", "Fraud rate (%)", fmt=".1f", y_title="Fraud rate (%)",
                            label_angle=-30),
                  "Fraud rate by transaction type",
                  "The share of transactions of each payment type that are fraudulent; tall "
                  "bars are the channels the risk model should watch most closely.")
        with d:
            cp = stats.get("chunks_per_policy", {})
            df = pd.DataFrame({"Policy": list(cp), "Chunks": list(cp.values())})
            chart(bar_chart(df, "Policy", "Chunks", y_title="Chunks", color=GOLD, label_angle=-20),
                  "Retrievable chunks per policy",
                  "Each policy was split at its section headings; these chunks are what the "
                  "retriever searches and what the answer cites.")
    with right:
        cats = stats.get("category_counts", {})
        sent = stats.get("sentiment_counts", {})
        top_sent = max(sent, key=sent.get) if sent else "-"
        reasons = stats.get("fraud_reasons", {})
        top_reason = max(reasons, key=reasons.get) if reasons else "-"
        points = [
            ("Balanced intents",
             f"The {stats.get('tickets', 0)} tickets are split evenly across {len(cats)} "
             "categories, so accuracy is not inflated by one dominant topic."),
            (f"Most common emotion: {top_sent}",
             f"{sent.get(top_sent, 0)} tickets are labelled {top_sent}; emotion and urgency feed "
             "the risk level, not just the topic."),
            ("Fraud is rare",
             f"Only {stats.get('fraud_count', 0)} of {stats.get('transactions', 0):,} transactions "
             f"({fmt_pct(stats.get('fraud_rate'))}) are fraud, so we judge the fraud model by "
             "recall and PR-AUC rather than accuracy."),
            ("International risk",
             f"International transactions are fraud {fmt_pct(stats.get('intl_fraud_rate'))} of "
             f"the time vs {fmt_pct(stats.get('dom_fraud_rate'))} for domestic ones. Top labelled "
             f"reason: {top_reason}."),
            ("Small policy corpus",
             f"{stats.get('chunks', 0)} chunks from {stats.get('policies', 0)} policies keep "
             "retrieval fast (milliseconds) and every answer traceable to a section."),
        ]
        insights_panel("Dataset Key Takeaways", points,
                       f"{stats.get('customers', 0)} customers · {stats.get('policies', 0)} policies")


# ---------------------------------------------------------------------------
# 1b. Design & Findings - system design, results, and what was fixed
# ---------------------------------------------------------------------------
OFFLINE_FLOW = [
    ("4 policy documents", "Fraud, loan, KYC and refund & dispute policies (.txt)."),
    ("Chunk by section", "Split at headings → 31 chunks with policy + section metadata."),
    ("Embed + index", "MiniLM-L6 (384-d) → FAISS IndexFlatIP, plus a TF-IDF index."),
    ("Train models", "Intent + sentiment (200 tickets), fraud Random Forest (2,000 txns)."),
    ("Artifacts", "Index, chunks and .joblib models saved to artifacts/."),
]

ONLINE_FLOW = [
    ("Query", "Customer question in plain English."),
    ("Intent + urgency", "TF-IDF + Logistic Regression; urgency from keywords."),
    ("Hybrid retrieval", "FAISS 90% + TF-IDF 10%, weighted RRF, top 4 chunks."),
    ("Guardrail 1", "Best semantic score < 0.35 → refuse and refer to an agent."),
    ("LLM extraction", "qwen2.5:7b returns answer + verbatim quote + chunk ID as JSON."),
    ("Guardrail 2", "Python checks the quote is in the chunk and numbers are in the evidence."),
    ("Risk + actions", "Rules on intent + keywords → High/Medium/Low and next steps."),
    ("Log", "Answer, citations, risk and latency stored in SQLite."),
]

DESIGN_ROWS = [
    ("Intent / sentiment", "TF-IDF (word + char) + Logistic Regression",
     "Tiny, template-style data: a linear model is fast, explainable and enough."),
    ("Embeddings", "all-MiniLM-L6-v2 (384-d)", "Small, CPU-friendly, strong on short questions."),
    ("Vector store", "FAISS IndexFlatIP", "Exact cosine search; 31 chunks need no approximate index."),
    ("Keyword search", "TF-IDF with custom stopwords",
     "Catches exact terms (CIBIL, KYC); keeps words like not / within / only."),
    ("Fusion", "Weighted reciprocal rank fusion 90/10", "Best MRR of all tested combinations."),
    ("LLM", "qwen2.5:7b via Ollama, temperature 0",
     "Runs locally (data never leaves the machine), free and reproducible."),
    ("Output control", "JSON schema + Pydantic + Python quote check",
     "The model cannot invent a citation: every quote is verified."),
    ("Fraud model", "Random Forest, balanced classes, threshold 0.31",
     "Threshold chosen for recall (F2): a missed fraud costs more than a false alarm."),
    ("Storage", "SQLite, normalised tables, 11 indexes", "Zero-setup database for logs and data."),
    ("Ops", "MLflow, pytest (130 tests), Docker, GitHub Actions",
     "Tracked experiments, repeatable builds, automatic testing on every push."),
]

RECOVERIES = [
    ("Fake 100% intent accuracy",
     "Normal cross-validation scored 1.00. The 200 tickets contain only 66 distinct sentences, "
     "so the same text was in train and test (data leakage).",
     "Switched to grouped cross-validation: every distinct sentence stays on one side.",
     "Honest accuracy 62.5% (macro-F1 0.59); 95% on the 20 QA questions."),
    ("Sentiment cannot be learned",
     "Sentiment scored 19%, exactly the majority baseline; identical sentences carry different "
     "sentiment labels.",
     "Reported it honestly and took urgency from keywords (stolen, immediately, didn't make).",
     "Urgency is reliable and feeds the risk level."),
    ("Fraud model 'too perfect'",
     "Shortcut columns (merchant, city, transaction type, international / geo / velocity / high-amount flags) separate fraud perfectly in this synthetic data → ROC-AUC 1.0.",
     "Dropped them (and fraud_reason, which leaks the label); kept amount and time features only.",
     "Realistic ROC-AUC 0.938, recall 85.2% at threshold 0.31."),
    ("LLM invented facts",
     "Without context, Qwen said the minimum CIBIL score is ~600 (policy: 720). A loose prompt "
     "invented a 'Section 7.2.3'; a strict prompt refused even when evidence was present.",
     "Split the job: the LLM only extracts an answer + verbatim quote; Python verifies it.",
     "Citation validity 100%, false refusals 0%."),
    ("3B model too weak",
     "qwen2.5:3b returned empty answers and failed JSON-schema validation.",
     "Moved to qwen2.5:7b at temperature 0.",
     "Correct, verifiable extraction ('720' with a real quote)."),
    ("Plain RRF hurt retrieval",
     "50/50 fusion dropped MRR to 0.803 because TF-IDF alone is weaker (MRR 0.67).",
     "Weighted the fusion 90% semantic / 10% keyword.",
     "MRR 0.955, hit rate 1.0, ~5 ms."),
    ("Stopwords removed meaning",
     "Default stopword lists delete 'not', 'within', 'before', 'only', which change policy rules.",
     "Built a custom stopword list that protects them.",
     "TF-IDF hit rate 0.73 → 0.91."),
    ("Guardrail alone leaks",
     "The best threshold (0.35, F1 0.846) still lets 44% of unanswerable questions through.",
     "Added stage 2 (quote check) and a number check as a second line of defence.",
     "All 5 out-of-scope questions refused."),
    ("Off-topic questions got a banking label",
     "The classifier always picks one of 4 intents, even for unrelated questions.",
     "Added a 'General' intent when the top probability is below 0.50.",
     "Catches 8 of 10 off-topic probes without losing QA accuracy."),
    ("₹10,000 statement got 'no answer'",
     "'I see a transaction of ₹10,000 I didn't make' is a statement, not a question, so the LLM "
     "found no evidence.",
     "Statements use a 'what should the customer do next' requirement.",
     "Now a supported answer citing Fraud Policy §3; QA accuracy stays 65%."),
    ("Ollama may be down",
     "Without the LLM server the app would fail.",
     "Extractive fallback quotes the top policy lines, with a banner.",
     "Still 60% accurate at ~38 ms per question."),
]


def flow_html(steps) -> str:
    parts = []
    for i, (head, body) in enumerate(steps):
        if i:
            parts.append('<div class="flow-arrow">→</div>')
        parts.append(f'<div class="flow-step"><b>{escape(head)}</b>{escape(body)}</div>')
    return '<div class="flow">' + "".join(parts) + "</div>"


def page_design() -> None:
    heading("Design & Findings", "How the system is built, what the results show, and the "
            "problems found and fixed along the way")
    note("<b>In one sentence.</b> A support-agent assistant that classifies a customer query, "
         "retrieves the bank's own policy, writes an answer that must quote that policy word for "
         "word, and flags fraud risk with a suggested next action, all running locally.")

    section("System design")
    st.markdown('<div class="lane-label">Offline · build once (python -m src.build_index, '
                'src.baseline, src.risk)</div>' + flow_html(OFFLINE_FLOW), unsafe_allow_html=True)
    st.markdown('<div class="lane-label">Online · every customer question (~4 s)</div>'
                + flow_html(ONLINE_FLOW), unsafe_allow_html=True)
    note("<b>Two independent safety nets.</b> Guardrail 1 refuses questions the policies "
         "clearly don't cover. Guardrail 2 catches the rest: if the model's quote is not found in "
         "the cited chunk, or the answer contains a number that is not in the evidence, the app "
         "falls back to quoting the policy instead of trusting the model.")

    section("Architecture · components and why they were chosen")
    rows = "".join(f"<tr><td><b>{escape(a)}</b></td><td>{escape(b)}</td><td>{escape(c)}</td></tr>"
                   for a, b, c in DESIGN_ROWS)
    st.markdown('<table class="design-table"><tr><th>Layer</th><th>Technology</th>'
                f'<th>Why</th></tr>{rows}</table>', unsafe_allow_html=True)

    section("Key findings")
    metric_row([
        ("Response accuracy", "65%", "End-to-end on 20 QA pairs (in-scope 53%)"),
        ("Out-of-scope refused", "100%", "5 of 5 refused; 0% false refusals"),
        ("Citation validity", "100%", "Every quote verified in its cited chunk"),
        ("Mean latency", "~4.3 s", "Per question with qwen2.5:7b"),
    ])
    metric_row([
        ("Retrieval MRR", "0.955", "WRRF 90/10, hit rate 1.0, ~5 ms"),
        ("Intent accuracy", "95%", "On QA pairs; grouped CV 62.5%"),
        ("Fraud recall", "85.2%", "Precision 45.2%, ROC-AUC 0.938"),
        ("Risk agreement", "95%", "With QA labels; 72.5% with ticket labels"),
    ])
    left, right = st.columns([1, 1], gap="large")
    with left:
        insights_panel("What worked", [
            ("Grounding beats a bigger model",
             "Retrieval fixed the CIBIL hallucination (600 → 720) that no prompt could fix."),
            ("Verify, don't trust",
             "Splitting extraction (LLM) from verification (Python) gave 100% valid citations."),
            ("Safe by default",
             "Unanswerable questions are refused and referred to an agent, never guessed."),
        ])
    with right:
        insights_panel("Where it still fails", [
            ("Missing facts", "QA001, QA004, QA008 are correct but leave out a key fact."),
            ("Neighbouring section", "QA011 quotes the section next to the right one."),
            ("Paraphrases", "QA003, QA005, QA020 return 'no answer found'."),
        ])

    section("Problems found and how I fixed them")
    cards = "".join(
        '<div class="fix-card"><div class="fix-title">' + escape(title) + "</div>"
        '<div><span class="tag t-prob">Problem</span>' + escape(prob) + "</div>"
        '<div><span class="tag t-fix">Fix</span>' + escape(fix) + "</div>"
        '<div><span class="tag t-res">Result</span>' + escape(res) + "</div></div>"
        for title, prob, fix, res in RECOVERIES)
    st.markdown('<div class="fix-grid">' + cards + "</div>", unsafe_allow_html=True)

    section("Limitations and next steps")
    a, b = st.columns(2, gap="large")
    a.markdown("**Limitations**\n"
               "- Small, template-generated data: 66 distinct ticket texts, 20 QA pairs.\n"
               "- No account-access policy, so those questions go to an agent.\n"
               "- Accuracy is graded automatically (key facts + similarity), not by humans.\n"
               "- The fraud model uses only amount and time features.")
    b.markdown("**Next steps**\n"
               "- Collect more, real (anonymised) data.\n"
               "- Add an account-access policy document.\n"
               "- Add a re-ranker to fix neighbouring-section quotes.\n"
               "- Human grading and re-tuning the 0.35 threshold on a larger set.")


# ---------------------------------------------------------------------------
# 2. Ask the Assistant
# ---------------------------------------------------------------------------
def _use_sample(text: str) -> None:
    st.session_state["query_text"] = text


def render_answer(result: dict) -> None:
    """Show one BankingAssistant.answer() result."""
    risk = result.get("risk_level") or "Low"
    coverage = result.get("coverage_status") or "-"
    cov_head, cov_body = COVERAGE_TEXT.get(coverage, (coverage, ""))
    with st.container(border=True):
        st.markdown('<div class="result-label">Assistant output - educational, not official '
                    'bank advice</div>', unsafe_allow_html=True)
        badges = (badge(f"{risk} risk", risk if risk in RISK_COLORS else "neutral")
                  + badge(f"Intent: {result.get('intent', '-')}")
                  + badge(cov_head)
                  + badge("LLM: " + (result.get("llm_model") or "qwen2.5:7b")
                          if result.get("llm_used") else "Extractive answer"))
        st.markdown(badges, unsafe_allow_html=True)
        conf = result.get("intent_confidence")
        metric_row([
            ("Intent", str(result.get("intent", "-")),
             "Topic predicted by the intent classifier ('General' when it is unsure)"),
            ("Confidence", fmt_pct(conf), "Probability of the predicted intent"),
            ("Sentiment", str(result.get("sentiment", "-")), "Emotion detected in the message"),
            ("Urgency", str(result.get("urgency", "-")), "How quickly the customer needs help"),
        ])
        if result.get("fallback_reason"):
            st.markdown('<div class="fallback"><b>The local LLM was not used for this answer.</b> '
                        f'{escape(str(result["fallback_reason"]))} - the assistant fell back to an '
                        'extractive answer built directly from the retrieved policy passages.</div>',
                        unsafe_allow_html=True)
        section("Response")
        st.markdown(md_safe(result.get("response", "")), unsafe_allow_html=False)
        cites = result.get("citations") or []
        if cites:
            st.caption("Citations: " + ", ".join(str(c) for c in cites))
        if cov_body:
            st.caption(f"Coverage: **{cov_head}** - {cov_body}")

    left, right = st.columns([3.2, 1.25], gap="large")
    with left:
        actions = result.get("actions") or []
        section("Suggested actions")
        if not actions:
            st.caption("No follow-up action suggested.")
        order = {"High": 0, "Medium": 1, "Low": 2}
        for act in sorted(actions, key=lambda a: order.get(a.get("priority"), 3)):
            prio = act.get("priority", "Low")
            st.markdown(f'<div class="action-card">{badge(prio + " priority", prio)}'
                        f'<b>{escape(str(act.get("action", "")))}</b>'
                        f'<div style="color:#596273;margin-top:3px">'
                        f'{escape(str(act.get("reason", "")))}</div></div>',
                        unsafe_allow_html=True)
        section("Retrieved policy passages")
        retrieved = result.get("retrieved") or []
        if not retrieved:
            st.caption("No policy passages were retrieved.")
        for item in retrieved:
            cited = item.get("chunk_id") in cites
            with st.container(border=True):
                head = (f'<b>#{item.get("rank", "?")} · {escape(pretty_policy(item.get("policy_name")))}</b>'
                        f' — {escape(str(item.get("section_heading", "")))} '
                        + (badge("Cited in answer", "cited") if cited else ""))
                st.markdown(head, unsafe_allow_html=True)
                sem = item.get("semantic_score")
                st.caption(f"Chunk {item.get('chunk_id', '-')} · fused score "
                           f"{float(item.get('score', 0)):.4f}"
                           + (f" · semantic similarity {float(sem):.3f}" if sem is not None else ""))
                with st.expander("Policy text"):
                    st.markdown(md_safe(item.get("text", "")))
    with right:
        guard = result.get("guardrail") or {}
        points = [(f"Risk level: {risk}",
                   " ".join(result.get("risk_reasons") or []) or
                   "Combines the intent, urgency and wording of the message.")]
        if guard:
            sem = guard.get("semantic_score")
            points.append((
                "Guardrail: " + ("passed" if guard.get("is_relevant") else "blocked"),
                f"Best policy similarity {sem:.3f} vs threshold {guard.get('threshold', config.RELEVANCE_THRESHOLD)}. "
                f"{guard.get('reason', '')}" if isinstance(sem, (int, float)) else
                str(guard.get("reason", "No similarity score."))))
        points.append((cov_head, cov_body or "Coverage status reported by the pipeline."))
        insights_panel("Answer Key Takeaways", points,
                       f"Retrieval: {config.RETRIEVAL_METHOD} · top {config.TOP_K}")
        lat = result.get("latency_ms") or {}
        if isinstance(lat, dict) and lat:
            df = pd.DataFrame({"Stage": list(lat), "ms": [float(v) for v in lat.values()]})
            chart(bar_chart(df, "Stage", "ms", fmt=",.0f", y_title="Milliseconds", height=220,
                            label_angle=-30),
                  "Latency breakdown",
                  "Time spent in each pipeline stage for this question; the LLM step usually "
                  "dominates, retrieval takes only milliseconds.")


def page_ask() -> None:
    heading("Ask the Assistant", "Your question → intent & sentiment → hybrid retrieval → "
            "guardrails → grounded answer, risk level and next steps")
    left, right = st.columns([3.2, 1.25], gap="large")
    with right:
        with st.container(border=True):
            st.markdown('<div class="eyebrow">Settings</div>', unsafe_allow_html=True)
            use_llm = st.toggle(f"Use local LLM ({config.LLM_MODEL})", value=True, key="use_llm",
                                help="Off = fast extractive answer from the retrieved passages. "
                                     "On = Ollama writes the answer (needs `ollama serve`).")
            st.caption(f"Ollama at {config.OLLAMA_BASE_URL}. If it is not running, the assistant "
                       "automatically falls back to an extractive answer.")
        with st.container(border=True):
            st.markdown('<div class="eyebrow">Try a sample question</div>', unsafe_allow_html=True)
            for i, (label, text) in enumerate(SAMPLE_QUERIES.items()):
                st.button(label, key=f"sample_{i}", width="stretch",
                          on_click=_use_sample, args=(text,))
    with left:
        query = st.text_area("Your question", key="query_text", height=110,
                             placeholder="e.g. My debit card was used without my permission. "
                                         "What should I do?",
                             help="Do not type real account numbers, card numbers or OTPs.")
        ask = st.button("Ask the assistant", type="primary", width="stretch", key="ask_button")
        if ask:
            if not query.strip():
                st.warning("Please type a question or pick a sample question first.")
            else:
                try:
                    with st.spinner("Classifying, retrieving policies and drafting the answer ..."):
                        assistant = get_assistant(bool(use_llm))
                        result = assistant.answer(query.strip())
                    st.session_state["last_result"] = result
                    try:
                        from src import database
                        database.log_query(result)
                    except Exception as err:  # logging must never break the answer
                        st.caption(f"(Query could not be saved to the history log: {err})")
                except (ImportError, AttributeError) as err:
                    st.session_state.pop("last_result", None)
                    show_error("The RAG pipeline (src/rag.py → BankingAssistant) is not available "
                               "yet. Build it, then run `python -m src.build_index`.", err)
                except FileNotFoundError as err:
                    st.session_state.pop("last_result", None)
                    show_error("A model or index file is missing. Run `python -m src.baseline`, "
                               "`python -m src.risk` and `python -m src.build_index`.", err)
                except Exception as err:
                    st.session_state.pop("last_result", None)
                    show_error("Sorry, the assistant could not answer this question. Please try "
                               "again or rephrase it.", err)
    result = st.session_state.get("last_result")
    if result:
        render_answer(result)
    else:
        with left:
            st.caption("Pick a sample question on the right or type your own, then press "
                       "**Ask the assistant**.")


# ---------------------------------------------------------------------------
# 3. Transaction Risk Check
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def transaction_defaults(mtime: float) -> dict:
    """Typical values (median / most common) used to pre-fill the form."""
    try:
        x = pd.read_csv(config.TRANSACTIONS_PATH)
    except Exception:
        return {}
    out = {}
    for col in x.columns:
        s = x[col].dropna()
        if s.empty:
            continue
        out[col] = float(s.median()) if pd.api.types.is_numeric_dtype(s) else s.mode().iat[0]
    return out


def _type_name(kind) -> str:
    return kind.__name__ if isinstance(kind, type) else str(kind).lower()


def transaction_form(fields: list, defaults: dict) -> tuple[bool, dict]:
    values: dict = {}
    with st.form("risk_form", border=True):
        st.markdown('<div class="eyebrow">Transaction details (synthetic values only)</div>',
                    unsafe_allow_html=True)
        cols = st.columns(3, gap="medium")
        for i, spec in enumerate(fields):
            field, kind, choices = (list(spec) + [None, None])[:3]
            label = str(field).replace("_", " ").capitalize()
            tname = _type_name(kind)
            default = defaults.get(field)
            with cols[i % 3]:
                if choices:
                    choices = list(choices)
                    if default is not None and choices and isinstance(choices[0], (int, float)) \
                            and not isinstance(default, str):
                        default = type(choices[0])(default)  # e.g. median 13.0 -> hour 13
                    idx = choices.index(default) if default in choices else 0
                    values[field] = st.selectbox(label, choices, index=idx, key=f"tx_{field}")
                elif tname in ("bool", "boolean"):
                    values[field] = st.checkbox(label, value=bool(default) and default not in ("No", 0),
                                                key=f"tx_{field}")
                elif tname in ("int", "integer"):
                    values[field] = int(st.number_input(label, value=int(default or 0), step=1,
                                                        key=f"tx_{field}"))
                elif tname in ("float", "number", "numeric", "double"):
                    values[field] = float(st.number_input(label, value=float(default or 0.0),
                                                          min_value=0.0, step=100.0,
                                                          key=f"tx_{field}"))
                else:
                    values[field] = st.text_input(label, value=str(default or ""), key=f"tx_{field}")
        submitted = st.form_submit_button("Check fraud risk", type="primary", width="stretch")
    return submitted, values


def probability_bar(prob: float, level: str) -> alt.Chart:
    df = pd.DataFrame({"label": ["Fraud probability"], "pct": [prob * 100]})
    track = alt.Chart(pd.DataFrame({"label": ["Fraud probability"], "pct": [100]})).mark_bar(
        color="#F4F1E6", cornerRadius=6, size=34).encode(
        x=alt.X("pct:Q", scale=alt.Scale(domain=[0, 100]), title="Fraud probability (%)"),
        y=alt.Y("label:N", title=None, axis=None))
    bar = alt.Chart(df).mark_bar(color=RISK_COLORS.get(level, YELLOW), cornerRadius=6, size=34) \
        .encode(x="pct:Q", y=alt.Y("label:N", axis=None))
    text = alt.Chart(df).mark_text(align="left", dx=6, color=INK, fontWeight="bold", fontSize=14) \
        .encode(x="pct:Q", y=alt.Y("label:N", axis=None), text=alt.Text("pct:Q", format=".1f"))
    return (track + bar + text).properties(height=70).configure_view(stroke=None) \
        .configure_axis(grid=False, labelColor=INK, titleColor=GRAY)


def render_transaction_browser() -> None:
    section("Browse transactions (SQLite, paginated)")
    if not db_ready():
        return
    from src import database
    try:
        opts = database.transaction_filter_options()
        a, b, c = st.columns(3, gap="medium")
        city = a.selectbox("City", ["All"] + opts["city"], key="tx_city")
        cat = b.selectbox("Merchant category", ["All"] + opts["merchant_category"], key="tx_cat")
        label = c.selectbox("Fraud label", ["All", "Fraud only", "Legitimate only"], key="tx_label")
        filters = {"city": city, "merchant_category": cat,
                   "fraud_label": {"Fraud only": 1, "Legitimate only": 0}.get(label)}
        total = database.count_transactions(filters)
        limit, offset = paginate(total, "tx_browse")
        df = database.fetch_transactions(filters, limit=limit, offset=offset)
        st.dataframe(df, hide_index=True, width="stretch",
                     column_config={"amount_inr": st.column_config.NumberColumn("Amount (₹)",
                                                                                format="%.2f")})
        st.caption("Only the current page is loaded from SQLite (LIMIT/OFFSET with indexed "
                   "filters), never the whole table.")
    except Exception as err:
        show_error("Could not read transactions from the database.", err)


def page_risk() -> None:
    heading("Transaction Risk Check", "Score one transaction with the fraud model · browse the "
            "transaction table")
    fields = risk_fields()
    left, right = st.columns([3.2, 1.25], gap="large")
    with left:
        if fields is None:
            missing_report("Transaction risk model (src/risk.py)", "python -m src.risk")
        else:
            submitted, values = transaction_form(
                fields, transaction_defaults(_mtime(config.TRANSACTIONS_PATH)))
            if submitted:
                try:
                    with st.spinner("Scoring the transaction ..."):
                        st.session_state["risk_result"] = (values, get_risk_model().predict(values))
                except FileNotFoundError as err:
                    show_error("The fraud model file is missing. Run `python -m src.risk` first.", err)
                except Exception as err:
                    show_error("Sorry, this transaction could not be scored.", err)
            saved = st.session_state.get("risk_result")
            if saved:
                _, res = saved
                prob = float(res.get("fraud_probability", 0.0))
                level = res.get("risk_level", "Low")
                with st.container(border=True):
                    st.markdown('<div class="result-label">Model output - educational only</div>',
                                unsafe_allow_html=True)
                    st.markdown(badge(f"{level} risk", level if level in RISK_COLORS else "neutral"),
                                unsafe_allow_html=True)
                    st.altair_chart(probability_bar(prob, level), width="stretch")
                    st.markdown('<div class="chart-explainer"><b>What this chart denotes</b><div>'
                                'The model\'s estimated chance that this transaction is fraud; the '
                                'risk level also applies rule checks such as international or '
                                'off-hours activity.</div></div>', unsafe_allow_html=True)
                    factors = res.get("top_factors") or []
                    if factors:
                        section("Top contributing factors")
                        for f in factors:
                            st.markdown(f'<div class="class-card">{escape(str(f))}</div>',
                                        unsafe_allow_html=True)
    with right:
        points = [
            ("What the model sees",
             "Amount, merchant category, payment type, city, hour, international flag and "
             "velocity / location / high-amount flags."),
            ("Why probability, not yes/no",
             "Fraud is only about 12% of transactions, so a probability lets the bank choose how "
             "cautious to be instead of a fixed cut-off."),
            ("Levels", "High = block the card and call the customer; Medium = step-up "
             "verification; Low = allow and monitor."),
        ]
        if fields is not None:
            points.insert(0, ("Form fields", f"{len(fields)} inputs taken from "
                                             "src.risk.TRANSACTION_INPUT_FIELDS."))
        insights_panel("Risk Check Key Takeaways", points)
    render_transaction_browser()


# ---------------------------------------------------------------------------
# 4. Model Performance
# ---------------------------------------------------------------------------
def dig(d, path: str, default=None):
    """Safe nested lookup: dig(metrics, 'test.recall')."""
    cur = d
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def flatten_scalars(d: dict, prefix: str = "") -> dict:
    """Numeric leaf values of a metrics dict (one nesting level), e.g. overall.accuracy."""
    out = {}
    if not isinstance(d, dict):
        return out
    for k, v in d.items():
        if isinstance(v, bool):
            continue
        if isinstance(v, (int, float)):
            out[f"{prefix}{k}"] = v
        elif isinstance(v, dict) and not prefix:
            out.update(flatten_scalars(v, f"{k}."))
    return out


def fmt_metric(v) -> str:
    if isinstance(v, float) and 0 <= v <= 1:
        return f"{v:.1%}"
    if isinstance(v, float):
        return f"{v:,.2f}"
    return f"{v:,}"


def headline_metrics(d: dict, n: int = 4) -> None:
    """Up to n headline numbers, preferring accuracy-style keys."""
    flat = flatten_scalars(d)
    if not flat:
        return
    prefs = ["accuracy", "f1", "recall", "precision", "coverage", "hit", "mrr", "latency"]
    ranked = sorted(flat, key=lambda k: next((i for i, p in enumerate(prefs) if p in k.lower()), 99))
    metric_row([(k.replace("_", " ").replace(".", " · "), fmt_metric(flat[k]), f"Report key: {k}")
                for k in ranked[:n]])


def fmt_num(v, fmt: str = "{:.3f}") -> str:
    return fmt.format(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else "-"


def per_class_frame(report) -> pd.DataFrame | None:
    """sklearn classification_report dict -> per-class table."""
    if not isinstance(report, dict):
        return None
    rows = [{"Class": k, "Precision": v.get("precision"), "Recall": v.get("recall"),
             "F1": v.get("f1-score", v.get("f1")), "Support": v.get("support")}
            for k, v in report.items() if isinstance(v, dict)
            and k not in ("accuracy", "macro avg", "weighted avg")]
    return pd.DataFrame(rows) if rows else None


def per_class_block(report, title: str) -> pd.DataFrame | None:
    pc = per_class_frame(report)
    if pc is None:
        st.caption("No per-class report available.")
        return None
    rec = pc.assign(**{"Recall (%)": pd.to_numeric(pc["Recall"], errors="coerce") * 100})
    chart(bar_chart(rec, "Class", "Recall (%)", fmt=".1f", y_title="Recall (%)",
                    domain=(0, 100), height=250, label_angle=-20),
          title, "Share of real examples of each class that the model found in cross-validation; "
                 "a low bar means that class is often missed.")
    st.dataframe(pc.style.format({c: "{:.1%}" for c in ["Precision", "Recall", "F1"]},
                                 na_rep="-"), hide_index=True, width="stretch")
    return pc


def png_card(name: str, title: str, meaning: str) -> bool:
    path = REPORTS / name
    if not path.exists():
        return False
    with st.container(border=True):
        st.markdown(f"**{escape(title)}**")
        st.image(str(path), width="stretch")
        st.markdown(f'<div class="chart-explainer"><b>What this chart denotes</b>'
                    f'<div>{escape(meaning)}</div></div>', unsafe_allow_html=True)
    return True


def render_intent() -> None:
    data = report_json("intent_metrics.json")
    if not isinstance(data, dict):
        missing_report("Intent metrics (reports/intent_metrics.json)", "python -m src.baseline")
        return
    metric_row([
        ("Grouped CV accuracy", fmt_pct(data.get("cv_accuracy")),
         data.get("cv_scheme", "Cross-validation with duplicate texts kept in the same fold")),
        ("Grouped CV macro-F1", fmt_pct(data.get("cv_macro_f1")), "Average F1 over the intents"),
        ("QA-set accuracy", fmt_pct(data.get("external_qa_accuracy_with_general_fallback",
                                             data.get("external_qa_accuracy"))),
         f"Accuracy on {data.get('external_qa_n', 'the')} evaluation questions (with 'General' fallback)"),
        ("Naive CV accuracy", fmt_pct(data.get("naive_cv_accuracy")),
         "Ordinary CV - inflated because identical ticket texts leak between folds"),
    ])
    left, right = st.columns([3.2, 1.25], gap="large")
    base = report_csv("intent_baseline.csv")
    with left:
        a, b = st.columns(2, gap="medium")
        with a:
            if not png_card("intent_confusion_matrix.png", "Intent confusion matrix",
                            "Rows are the true intent and columns the prediction; the diagonal "
                            "counts correct answers and every other cell is a mistake."):
                st.caption("Confusion matrix image not generated yet.")
        with b:
            pc = per_class_block(data.get("cv_classification_report"), "Recall per intent")
        if base is not None and "model" in base.columns:
            metric = next((c for c in ("grouped_cv_macro_f1", "grouped_cv_accuracy")
                           if c in base.columns), None)
            if metric:
                plot = base.assign(**{"Macro-F1 (%)": base[metric].astype(float) * 100})
                chart(bar_chart(plot, "model", "Macro-F1 (%)", fmt=".1f", domain=(0, 100),
                                y_title="Grouped CV macro-F1 (%)",
                                highlight=data.get("selected_model"), label_angle=-15),
                      "Candidate intent models",
                      "Each bar is one candidate classifier scored with grouped cross-validation; "
                      "the yellow bar is the model that was saved and used by the assistant.")
            st.dataframe(base, hide_index=True, width="stretch")
            st.caption("Source: reports/intent_baseline.csv, reports/intent_metrics.json")
        sweep = data.get("threshold_sweep")
        if isinstance(sweep, list) and sweep:
            with st.expander("'General' threshold sweep"):
                st.dataframe(pd.DataFrame(sweep), hide_index=True, width="stretch")
    with right:
        points = [(f"Selected: {data.get('selected_model', '-')}",
                   f"Grouped CV macro-F1 {fmt_pct(data.get('cv_macro_f1'))}; chosen by "
                   f"{data.get('selection_rule', 'the highest grouped-CV score')}.")]
        if isinstance(data.get("naive_cv_accuracy"), (int, float)):
            points.append(("Leakage check",
                           f"Naive CV says {fmt_pct(data.get('naive_cv_accuracy'))} but grouped CV "
                           f"only {fmt_pct(data.get('cv_accuracy'))}: tickets repeat the same "
                           "template text, so ordinary CV over-states accuracy."))
        points.append(("Real questions",
                       f"On the evaluation questions the classifier is "
                       f"{fmt_pct(data.get('external_qa_accuracy_with_general_fallback', data.get('external_qa_accuracy')))} "
                       "accurate, closer to how the assistant is used."))
        if pc is not None and pc["Recall"].notna().any():
            worst = pc.loc[pd.to_numeric(pc["Recall"]).idxmin()]
            points.append((f"Weakest intent: {worst['Class']}",
                           f"Recall {fmt_pct(worst['Recall'])} in cross-validation - these "
                           "tickets are most often confused with another topic."))
        points.append(("'General' fallback",
                       f"Queries whose top probability is below {data.get('general_threshold', config.GENERAL_INTENT_THRESHOLD)} "
                       "are labelled General instead of forcing a topic."))
        insights_panel("Intent Key Takeaways", points, "Source: reports/intent_metrics.json")


def render_sentiment() -> None:
    data = report_json("sentiment_metrics.json")
    if not isinstance(data, dict):
        missing_report("Sentiment metrics (reports/sentiment_metrics.json)", "python -m src.baseline")
        return
    metric_row([
        ("Grouped CV accuracy", fmt_pct(data.get("cv_accuracy")), data.get("cv_scheme", "")),
        ("Grouped CV macro-F1", fmt_pct(data.get("cv_macro_f1")), "Average F1 over the emotions"),
        ("Majority-class baseline", fmt_pct(data.get("chance_accuracy_majority_class")),
         "Accuracy of always predicting the most common emotion"),
    ])
    left, right = st.columns([3.2, 1.25], gap="large")
    with left:
        a, b = st.columns(2, gap="medium")
        comp = data.get("comparison")
        with a:
            if isinstance(comp, dict) and comp:
                df = pd.DataFrame([{"Model": k, "Macro-F1 (%)": float(v.get("grouped_cv_macro_f1", 0)) * 100}
                                   for k, v in comp.items() if isinstance(v, dict)])
                chart(bar_chart(df, "Model", "Macro-F1 (%)", fmt=".1f", domain=(0, 100),
                                y_title="Grouped CV macro-F1 (%)",
                                highlight=data.get("selected_model"), label_angle=-15),
                      "Sentiment models vs baseline",
                      "Grouped cross-validation macro-F1 of each candidate next to the "
                      "always-predict-the-majority baseline; bars near the baseline mean the "
                      "text carries little emotion signal.")
            else:
                st.caption("No model comparison in this report.")
        with b:
            per_class_block(data.get("cv_classification_report"), "Recall per emotion")
        with st.expander("Full report (JSON)"):
            st.json(data)
    with right:
        points = [("Near-chance accuracy",
                   f"{fmt_pct(data.get('cv_accuracy'))} vs {fmt_pct(data.get('chance_accuracy_majority_class'))} "
                   "for always guessing the majority emotion.")]
        if data.get("limitation"):
            points.append(("Why", str(data["limitation"])))
        if isinstance(data.get("repeated_texts_with_conflicting_sentiment"), (int, float)):
            points.append(("Label noise", f"{fmt_pct(data['repeated_texts_with_conflicting_sentiment'])} "
                           "of repeated texts carry conflicting sentiment labels."))
        points.append(("How it is used", "Urgency combines the predicted emotion with keyword cues "
                       "(e.g. 'urgent', 'blocked'), so a weak sentiment model does not hide "
                       "urgent fraud reports."))
        insights_panel("Sentiment Key Takeaways", points, "Source: reports/sentiment_metrics.json")


def render_fraud() -> None:
    data = report_json("fraud_metrics.json")
    if not isinstance(data, dict):
        missing_report("Fraud metrics (reports/fraud_metrics.json)", "python -m src.risk")
        return
    metric_row([
        ("Test recall", fmt_pct(dig(data, "test.recall")), "Share of real fraud the model caught"),
        ("Test precision", fmt_pct(dig(data, "test.precision")), "Share of alerts that were real fraud"),
        ("Test ROC-AUC", fmt_num(dig(data, "test.roc_auc")), "Ranking quality over all thresholds"),
        ("Test PR-AUC", fmt_num(dig(data, "test.pr_auc")), "Precision-recall area; better for rare fraud"),
    ])
    left, right = st.columns([3.2, 1.25], gap="large")
    cmd = data.get("test_confusion_matrix")
    with left:
        a, b = st.columns([1, 1.15], gap="medium")
        with a:
            if isinstance(cmd, dict) and all(k in cmd for k in ("tn", "fp", "fn", "tp")):
                cm = [[cmd["tn"], cmd["fp"]], [cmd["fn"], cmd["tp"]]]
                chart(confusion_chart(cm, ["Legitimate", "Fraud"]),
                      f"Fraud confusion matrix (test, threshold {data.get('decision_threshold', '-')})",
                      "Rows are the true label and columns the prediction; the bottom-left cell "
                      "is fraud that slipped through, the top-right cell is false alarms.")
            elif not png_card("fraud_confusion_matrix.png", "Fraud confusion matrix",
                              "Rows are the true label and columns the prediction."):
                st.caption("No confusion matrix in this report.")
        with b:
            comp = report_csv("fraud_model_comparison.csv")
            if comp is not None and {"model", "cv_pr_auc"} <= set(comp.columns):
                deployed = comp[comp.get("feature_set", pd.Series([""] * len(comp)))
                                .astype(str).str.contains("deployed")]
                plot = deployed if not deployed.empty else comp
                plot = plot.assign(**{"PR-AUC": plot["cv_pr_auc"].astype(float)})
                chart(bar_chart(plot, "model", "PR-AUC", fmt=".3f", domain=(0, 1.05),
                                y_title="CV PR-AUC", highlight=data.get("selected_model"),
                                label_angle=-15),
                      "Candidate fraud models (deployed features)",
                      "Cross-validated precision-recall AUC of each model; the yellow bar is the "
                      "saved model, picked for catching the most fraud.")
        if comp is not None:
            st.dataframe(comp, hide_index=True, width="stretch")
            st.caption("Source: reports/fraud_model_comparison.csv - 'shortcut features' rows "
                       "use the dataset's pre-computed flags and are shown only as an experiment.")
        bands = data.get("risk_bands")
        if isinstance(bands, dict):
            section("Risk bands used by the app")
            for level, rule in bands.items():
                kind = level if level in RISK_COLORS else "neutral"
                st.markdown(f'<div class="class-card">{badge(level, kind)} {escape(str(rule))}</div>',
                            unsafe_allow_html=True)
    with right:
        points = [(f"Selected: {data.get('selected_model', '-')}",
                   f"{data.get('selection_rule', 'Chosen on cross-validated PR-AUC / recall.')}")]
        if isinstance(cmd, dict) and "fn" in cmd:
            total_fraud = cmd.get("fn", 0) + cmd.get("tp", 0)
            points.append(("Missed fraud",
                           f"{cmd['fn']} of {total_fraud} fraudulent test transactions were missed, "
                           f"while {cmd.get('fp', 0)} legitimate ones were flagged for review."))
        points.append(("Threshold favours recall",
                       f"The decision threshold {data.get('decision_threshold', '-')} was tuned "
                       "for F2, which values catching fraud over avoiding false alarms."))
        if data.get("limitation"):
            points.append(("Limitation", str(data["limitation"])))
        insights_panel("Fraud Model Key Takeaways", points, "Source: reports/fraud_metrics.json")


def render_retrieval() -> None:
    df = report_csv("final_retrieval_comparison.csv")
    if df is None:
        missing_report("Retrieval comparison (reports/final_retrieval_comparison.csv)",
                       "notebook 02 (retrieval experiments)")
        return
    method_col = "Method" if "Method" in df.columns else df.columns[-1]
    selected = config.RETRIEVAL_METHOD
    sel = df[df[method_col] == selected]
    row = sel.iloc[0] if not sel.empty else df.iloc[0]
    metric_row([
        ("Selected method", str(row[method_col]), "Chosen in notebook 02 (config.RETRIEVAL_METHOD)"),
        ("MRR", f"{row.get('mrr', float('nan')):.3f}", "Mean reciprocal rank of the first correct chunk"),
        ("Hit rate @4", fmt_pct(row.get("hit_rate")), "Questions with a correct chunk in the top 4"),
        ("Latency", f"{row.get('average_latency_ms', float('nan')):.1f} ms", "Average search time"),
    ])
    left, right = st.columns([3.2, 1.25], gap="large")
    with left:
        a, b = st.columns(2, gap="medium")
        with a:
            chart(bar_chart(df, method_col, "mrr", fmt=".3f", y_title="MRR", domain=(0, 1.1),
                            highlight=selected, label_angle=-30),
                  "Mean reciprocal rank by method",
                  "Higher means the correct policy chunk appears nearer the top of the results; "
                  "the yellow bar is the selected method.")
        with b:
            chart(bar_chart(df, method_col, "average_latency_ms", fmt=".1f", y_title="ms",
                            highlight=selected, color=GOLD, label_angle=-30),
                  "Average search latency by method",
                  "Milliseconds per query; the hybrid method is as fast as plain TF-IDF and much "
                  "faster than semantic search alone in this run.")
        st.dataframe(df.drop(columns=[c for c in df.columns if c.lower() == "run_id"]),
                     hide_index=True, width="stretch")
        st.caption("Source: reports/final_retrieval_comparison.csv (11 evaluation questions, top_k=4).")
    with right:
        best_mrr = df.loc[df["mrr"].idxmax()] if "mrr" in df.columns else row
        insights_panel("Retrieval Key Takeaways", [
            (f"{selected} selected",
             f"90% semantic + 10% keyword fusion reached MRR {row.get('mrr', 0):.3f} with recall "
             f"{fmt_pct(row.get('recall'))}."),
            ("Best MRR", f"{best_mrr[method_col]} has the highest MRR ({best_mrr.get('mrr', 0):.3f})."),
            ("Why hybrid", "Embeddings understand paraphrases, while TF-IDF keeps exact terms such "
             "as 'CIBIL' or '₹' amounts; fusing both is more robust than either alone."),
            ("Caveat", "Only 11 questions were used, so the selection is provisional."),
        ])


def render_guardrails() -> None:
    df = report_csv("guardrail_experiment_history.csv")
    if df is None or "Threshold" not in df.columns:
        missing_report("Guardrail experiments (reports/guardrail_experiment_history.csv)",
                       "notebook 03 (guardrail experiments)")
        return
    df = df.sort_values("Threshold")
    th = config.RELEVANCE_THRESHOLD
    near = df.iloc[(df["Threshold"] - th).abs().argsort().iloc[0]]
    metric_row([
        ("Threshold", f"{th:.2f}", "Minimum semantic similarity to accept a question"),
        ("F1", fmt_pct(near.get("f1_score")), "Answerability F1 at the selected threshold"),
        ("False acceptance", fmt_pct(near.get("false_acceptance_rate")),
         "Out-of-scope questions wrongly let through"),
        ("False rejection", fmt_pct(near.get("false_rejection_rate")),
         "Answerable questions wrongly blocked"),
    ])
    left, right = st.columns([3.2, 1.25], gap="large")
    with left:
        metrics = [c for c in ("f1_score", "false_acceptance_rate", "false_rejection_rate")
                   if c in df.columns]
        long = df.melt(id_vars="Threshold", value_vars=metrics, var_name="Metric", value_name="Value")
        long["Metric"] = long["Metric"].map({"f1_score": "F1", "false_acceptance_rate": "False acceptance",
                                             "false_rejection_rate": "False rejection"})
        lines = alt.Chart(long).mark_line(point=True, strokeWidth=3).encode(
            x=alt.X("Threshold:Q", title="Relevance threshold"),
            y=alt.Y("Value:Q", title="Rate", axis=alt.Axis(format="%")),
            color=alt.Color("Metric:N", scale=alt.Scale(range=[YELLOW, "#C2410C", INK]),
                            legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["Threshold", "Metric", alt.Tooltip("Value:Q", format=".1%")])
        rule = alt.Chart(pd.DataFrame({"Threshold": [th]})).mark_rule(
            color=GOLD, strokeDash=[5, 4], strokeWidth=2).encode(x="Threshold:Q")
        chart((lines + rule).properties(height=300).configure_view(stroke=None)
              .configure_axis(grid=False, labelColor=INK, titleColor=GRAY),
              "Threshold trade-off",
              "Raising the threshold blocks more out-of-scope questions (false acceptance falls) "
              "but starts blocking real ones (false rejection rises); the dashed line is the "
              "chosen value.")
        st.dataframe(df.drop(columns=[c for c in df.columns if c.lower() == "run_id"]),
                     hide_index=True, width="stretch")
    with right:
        insights_panel("Guardrail Key Takeaways", [
            (f"Chosen threshold {th}",
             f"Best F1 ({fmt_pct(near.get('f1_score'))}) without rejecting any answerable question."),
            ("Remaining risk", f"{fmt_pct(near.get('false_acceptance_rate'))} of out-of-scope "
             "questions still pass Stage 1, so the LLM evidence check acts as a second guard."),
            ("Edge cases", "Scores close to the threshold (e.g. 0.336 vs 0.353) can flip, so the "
             "threshold is reported as provisional."),
        ])


def render_pipeline() -> None:
    data = report_json("pipeline_metrics.json")
    df = report_csv("pipeline_evaluation.csv")
    if not isinstance(data, dict) and df is None:
        missing_report("End-to-end pipeline evaluation (reports/pipeline_metrics.json)",
                       "python -m src.evaluate_pipeline")
        return
    if isinstance(data, dict):
        metric_row([
            ("Response accuracy", fmt_pct(data.get("response_accuracy")),
             "Out-of-scope: correctly refused. In-scope: answered and contains the "
             "reference answer's key facts (or is semantically close to it)."),
            ("Refusal correctness", fmt_pct(data.get("refusal_correctness")),
             "Share of out-of-scope questions the assistant correctly declined."),
            ("Citation validity", fmt_pct(data.get("citation_validity")),
             "Share of answers whose citations all point to retrieved policy chunks."),
            ("Mean latency", f"{data.get('mean_latency_ms', 0) / 1000:.1f} s",
             f"End-to-end time per question with {data.get('llm_model') or 'the LLM'}."),
        ])
        metric_row([
            ("Intent accuracy", fmt_pct(data.get("intent_accuracy")), "Predicted vs expected category."),
            ("Risk accuracy", fmt_pct(data.get("risk_accuracy")), "Predicted vs expected risk level."),
            ("Action match", fmt_pct(data.get("action_match_rate")),
             "Suggested actions overlap the expected action."),
            ("In-scope accuracy", fmt_pct(data.get("response_accuracy_in_scope")),
             "Response accuracy on the answerable questions only."),
        ])
    left, right = st.columns([3.2, 1.25], gap="large")
    with left:
        if df is not None:
            cov_col = next((c for c in df.columns if "coverage" in c.lower()), None)
            if cov_col:
                counts = df[cov_col].astype(str).value_counts().reset_index()
                counts.columns = ["Coverage", "Questions"]
                chart(bar_chart(counts, "Coverage", "Questions", y_title="Questions"),
                      "Coverage status across evaluation questions",
                      "How many of the evaluation questions the pipeline judged supported, "
                      "partly supported or not covered by the policies.")
            st.dataframe(df, hide_index=True, width="stretch")
            st.caption("Source: reports/pipeline_evaluation.csv")
        if isinstance(data, dict):
            with st.expander("Full metrics (JSON)"):
                st.json(data)
    with right:
        d = data if isinstance(data, dict) else {}
        points = [
            ("No made-up answers", f"{fmt_pct(d.get('refusal_correctness'))} of out-of-scope "
             f"questions were refused and {fmt_pct(d.get('false_refusal_rate'))} of in-scope "
             "ones were wrongly refused."),
            ("Answers are grounded", f"{fmt_pct(d.get('citation_validity'))} of citations point to "
             "retrieved policy text; quotes are verified in Python before use."),
            ("Room to improve", f"In-scope accuracy is {fmt_pct(d.get('response_accuracy_in_scope'))}: "
             "some answers are correct but omit a key fact, or quote a neighbouring section."),
        ]
        points.append(("What is measured", "All QA pairs are run through the full pipeline "
                       "(intent → retrieval → guardrails → answer) and compared with the "
                       "expected answer and policy."))
        insights_panel("Pipeline Key Takeaways", points)


def page_performance() -> None:
    heading("Model Performance", "Saved evaluation reports only (reports/*) · no live retraining")
    tabs = st.tabs(["Intent", "Sentiment", "Fraud risk", "Retrieval", "Guardrails",
                    "End-to-end pipeline"])
    with tabs[0]:
        render_intent()
    with tabs[1]:
        render_sentiment()
    with tabs[2]:
        render_fraud()
    with tabs[3]:
        render_retrieval()
    with tabs[4]:
        render_guardrails()
    with tabs[5]:
        render_pipeline()


# ---------------------------------------------------------------------------
# 5. Query History
# ---------------------------------------------------------------------------
def page_history() -> None:
    heading("Query History", "Every question asked in this app is logged to SQLite (query_logs)")
    if not db_ready():
        return
    from src import database
    try:
        a, b, c = st.columns([1, 1, 1.6], gap="medium")
        intent = a.selectbox("Intent", ["All"] + list(config.INTENT_LABELS), key="hist_intent")
        risk = b.selectbox("Risk level", ["All"] + list(config.RISK_LEVELS), key="hist_risk")
        search = c.text_input("Search text", key="hist_search")
        filters = {"intent": intent, "risk_level": risk, "search": search.strip()}
        total_all = database.count_query_logs()
        if total_all == 0:
            note("No questions logged yet. Ask something on the <b>Ask the Assistant</b> page and "
                 "it will appear here.")
            return
        summary = database.query_log_summary()
        left, right = st.columns([3.2, 1.25], gap="large")
        with left:
            total = database.count_query_logs(filters)
            limit, offset = paginate(total, "hist", default_size=10)
            df = database.fetch_query_logs(filters, limit=limit, offset=offset)
            df["llm_used"] = df["llm_used"].map({1: "Yes", 0: "No"})
            st.dataframe(df, hide_index=True, width="stretch",
                         column_config={"latency_ms": st.column_config.NumberColumn(
                             "Latency (ms)", format="%.0f")})
            by_intent = summary.groupby("intent", as_index=False)["queries"].sum()
            chart(bar_chart(by_intent, "intent", "queries", y_title="Questions"),
                  "Questions by intent",
                  "How many logged questions fell into each topic; it shows what customers "
                  "ask about most in this demo.")
        with right:
            by_risk = summary.groupby("risk_level")["queries"].sum().to_dict()
            llm_share = summary["llm_answers"].sum() / max(summary["queries"].sum(), 1)
            avg = (summary["avg_latency_ms"] * summary["queries"]).sum() / max(summary["queries"].sum(), 1)
            insights_panel("History Key Takeaways", [
                ("Questions logged", f"{total_all} questions in total, {total} match the filters."),
                ("High-risk share", f"{by_risk.get('High', 0)} of {total_all} were rated High risk "
                 "and would be escalated to the fraud team."),
                ("LLM vs fallback", f"{llm_share:.0%} were answered by the local LLM; the rest "
                 "used the extractive fallback."),
                ("Average latency", f"{avg:,.0f} ms per question end-to-end."),
            ])
    except Exception as err:
        show_error("Could not read the query history from SQLite.", err)


# ---------------------------------------------------------------------------
# Router - every page is wrapped so users never see a stack trace
# ---------------------------------------------------------------------------
try:
    {"Project Overview": page_overview, "Design & Findings": page_design,
     "Ask the Assistant": page_ask,
     "Transaction Risk Check": page_risk, "Model Performance": page_performance,
     "Query History": page_history}[page]()
except Exception as err:
    traceback.print_exc()            # full details go to the terminal running streamlit
    st.error("Something went wrong while building this page. Please refresh, or try "
             "another view.")
    with st.expander("Technical details (for the developer)"):
        st.code(f"{type(err).__name__}: {err}")

st.divider()
st.caption("AI-Powered Banking Support & Fraud Intelligence · GUVI capstone project · "
           "Educational prototype - not a real banking system · Synthetic data only")

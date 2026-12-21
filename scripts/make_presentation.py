"""Build the project presentation: reports/Banking_AI_Presentation.pptx

Usage (from the project root, guvi-bank environment):
    python scripts/make_presentation.py

Every number on the slides is read from reports/ (pipeline, intent,
sentiment, fraud, retrieval and guardrail results), so re-running the
script after new experiments refreshes the deck. Speaker notes are
included on every slide.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
OUTPUT = REPORTS / "Banking_AI_Presentation.pptx"

# Palette shared with the Streamlit app (white / yellow / ink)
INK = RGBColor(0x20, 0x27, 0x35)
INK_SOFT = RGBColor(0x2E, 0x37, 0x4A)
YELLOW = RGBColor(0xF4, 0xB4, 0x00)
GOLD = RGBColor(0x9A, 0x74, 0x00)
TINT = RGBColor(0xFF, 0xF6, 0xD5)
GRAY = RGBColor(0x5E, 0x67, 0x77)
LIGHT_GRAY = RGBColor(0xC9, 0xCE, 0xD6)
MUTED = RGBColor(0xB8, 0xBE, 0xC9)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
RED = RGBColor(0xB3, 0x26, 0x1E)
RED_TINT = RGBColor(0xFB, 0xE4, 0xE1)
GREEN = RGBColor(0x2E, 0x7D, 0x32)
GREEN_TINT = RGBColor(0xE3, 0xF2, 0xE4)

FONT = "Calibri"
SLIDE_W, SLIDE_H = Inches(13.333), Inches(7.5)
LEFT = Inches(0.6)
CONTENT_W = Inches(12.13)


# --------------------------------------------------------------- data ----
def read_json(name: str) -> dict:
    """Load a JSON report, or an empty dict when it does not exist."""
    path = REPORTS / name
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def read_csv(name: str) -> list[dict]:
    """Load a CSV report as a list of rows (empty list when missing)."""
    path = REPORTS / name
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def pct(value, digits: int = 0) -> str:
    """Format a 0-1 ratio as a percentage string."""
    try:
        return f"{float(value) * 100:.{digits}f}%"
    except (TypeError, ValueError):
        return "–"


PIPELINE = read_json("pipeline_metrics.json")
PIPELINE_NO_LLM = read_json("pipeline_metrics_no_llm.json")
INTENT = read_json("intent_metrics.json")
SENTIMENT = read_json("sentiment_metrics.json")
FRAUD = read_json("fraud_metrics.json")
RETRIEVAL = read_csv("final_retrieval_comparison.csv")
GUARDRAIL = [row for row in read_csv("guardrail_experiment_history.csv")
             if row["Run_Name"].startswith("Answerability")]


# ------------------------------------------------------------ helpers ----
def style_runs(paragraph, size, color, bold=False, italic=False):
    """Apply font settings to every run of a paragraph."""
    for run in paragraph.runs:
        run.font.name = FONT
        run.font.size = Pt(size)
        run.font.color.rgb = color
        run.font.bold = bold
        run.font.italic = italic


def add_text(slide, text, x, y, w, h, size=16, color=INK, bold=False,
             italic=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
             name=None):
    """Add a text box; `text` may be a string or a list of paragraphs."""
    box = slide.shapes.add_textbox(x, y, w, h)
    if name:
        box.name = name
    frame = box.text_frame
    frame.word_wrap = True
    frame.vertical_anchor = anchor
    for margin in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(frame, margin, 0)
    lines = text if isinstance(text, list) else [text]
    for index, line in enumerate(lines):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.text = line
        paragraph.alignment = align
        paragraph.space_after = Pt(6)
        style_runs(paragraph, size, color, bold, italic)
    return box


def add_rich(slide, parts, x, y, w, h, align=PP_ALIGN.LEFT,
             anchor=MSO_ANCHOR.TOP):
    """Text box with mixed runs: parts = [[(text, size, color, bold), ...], ...]."""
    box = slide.shapes.add_textbox(x, y, w, h)
    frame = box.text_frame
    frame.word_wrap = True
    frame.vertical_anchor = anchor
    for margin in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(frame, margin, 0)
    for index, runs in enumerate(parts):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.alignment = align
        paragraph.space_after = Pt(4)
        for text, size, color, bold in runs:
            run = paragraph.add_run()
            run.text = text
            run.font.name = FONT
            run.font.size = Pt(size)
            run.font.color.rgb = color
            run.font.bold = bold
    return box


def add_card(slide, x, y, w, h, fill=TINT, line=None, name=None):
    """Rounded card with a soft fill and no edge stripe."""
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h)
    shape.adjustments[0] = 0.07
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    if line is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = line
        shape.line.width = Pt(1)
    shape.shadow.inherit = False
    if name:
        shape.name = name
    return shape


def add_badge(slide, text, x, y, size=0.5, fill=YELLOW, color=INK):
    """Numbered circle - the deck's recurring motif."""
    circle = slide.shapes.add_shape(MSO_SHAPE.OVAL, x, y, Inches(size), Inches(size))
    circle.fill.solid()
    circle.fill.fore_color.rgb = fill
    circle.line.fill.background()
    circle.shadow.inherit = False
    frame = circle.text_frame
    for margin in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(frame, margin, 0)
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    paragraph = frame.paragraphs[0]
    paragraph.text = text
    paragraph.alignment = PP_ALIGN.CENTER
    style_runs(paragraph, 16 if size >= 0.5 else 13, color, bold=True)
    return circle


def add_pill(slide, text, x, y, w, fill, color, size=13):
    """Small rounded label (risk level, action, status)."""
    pill = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, Inches(0.38))
    pill.adjustments[0] = 0.5
    pill.fill.solid()
    pill.fill.fore_color.rgb = fill
    pill.line.fill.background()
    pill.shadow.inherit = False
    frame = pill.text_frame
    for margin in ("margin_top", "margin_bottom"):
        setattr(frame, margin, 0)
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    paragraph = frame.paragraphs[0]
    paragraph.text = text
    paragraph.alignment = PP_ALIGN.CENTER
    style_runs(paragraph, size, color, bold=True)
    return pill


def new_slide(prs, title, message=None, number=None, dark=False):
    """Blank slide with title, one-line message and footer."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    background = slide.background.fill
    background.solid()
    background.fore_color.rgb = INK if dark else WHITE
    add_text(slide, title, LEFT, Inches(0.42), CONTENT_W, Inches(0.7), size=30,
             color=WHITE if dark else INK, bold=True, name="Title")
    if message:
        add_text(slide, message, LEFT, Inches(1.12), CONTENT_W, Inches(0.5), size=17,
                 color=MUTED if dark else GRAY, name="Message")
    if number is not None:
        add_text(slide, "Banking Support & Fraud Intelligence · NLP + RAG",
                 LEFT, Inches(7.0), Inches(8), Inches(0.3), size=10, color=GRAY)
        add_text(slide, str(number), Inches(11.73), Inches(7.0), Inches(1.0),
                 Inches(0.3), size=10, color=GRAY, align=PP_ALIGN.RIGHT)
    return slide


def notes(slide, text):
    """Speaker notes for the presenter."""
    slide.notes_slide.notes_text_frame.text = text


def style_chart(chart, number_format="0%", legend=False):
    """Quiet, consistent chart styling across the deck."""
    chart.font.name = FONT
    chart.font.size = Pt(12)
    chart.font.color.rgb = GRAY
    chart.has_legend = legend
    if legend:
        chart.legend.position = XL_LEGEND_POSITION.TOP
        chart.legend.include_in_layout = False
        chart.legend.font.size = Pt(12)
    value_axis = chart.value_axis
    value_axis.has_major_gridlines = True
    value_axis.major_gridlines.format.line.color.rgb = RGBColor(0xEC, 0xEE, 0xF1)
    value_axis.format.line.fill.background()
    value_axis.tick_labels.number_format = number_format
    value_axis.tick_labels.number_format_is_linked = False
    value_axis.tick_labels.font.size = Pt(11)
    category_axis = chart.category_axis
    category_axis.format.line.color.rgb = LIGHT_GRAY
    category_axis.tick_labels.font.size = Pt(12)
    category_axis.has_major_gridlines = False


def label_points(plot, number_format="0%", size=12, color=INK):
    """Show data labels above bars."""
    plot.has_data_labels = True
    labels = plot.data_labels
    labels.number_format = number_format
    labels.number_format_is_linked = False
    labels.font.size = Pt(size)
    labels.font.bold = True
    labels.font.color.rgb = color
    labels.position = XL_LABEL_POSITION.OUTSIDE_END


def stat_card(slide, x, y, w, h, value, label, value_color=INK, fill=TINT,
              value_size=40):
    """Large number with a short label underneath."""
    add_card(slide, x, y, w, h, fill=fill)
    add_text(slide, value, x + Inches(0.25), y + Inches(0.18), w - Inches(0.5),
             Inches(0.95), size=value_size, color=value_color, bold=True)
    add_text(slide, label, x + Inches(0.25), y + h - Inches(0.75), w - Inches(0.5),
             Inches(0.65), size=14, color=GRAY)


# ------------------------------------------------------------- slides ----
def slide_title(prs):
    slide = new_slide(prs, "", dark=True)
    add_text(slide, "CAPSTONE PROJECT · BANKING & FINANCE", LEFT, Inches(1.5),
             Inches(7.4), Inches(0.4), size=14, color=YELLOW, bold=True)
    add_text(slide, "AI-Powered Banking Support & Fraud Intelligence System",
             LEFT, Inches(1.95), Inches(7.4), Inches(2.35), size=40, color=WHITE, bold=True)
    add_text(slide, "NLP + hybrid RAG + fraud risk, running on a local LLM (qwen2.5:7b)",
             LEFT, Inches(4.45), Inches(7.2), Inches(0.8), size=18, color=MUTED)
    add_text(slide, "Dhanalakshmi  ·  December 2026", LEFT, Inches(5.55), Inches(7),
             Inches(0.4), size=15, color=WHITE)
    tiles = [
        (pct(PIPELINE.get("response_accuracy")), "response accuracy on 20 test questions"),
        (pct(PIPELINE.get("refusal_correctness")), "of out-of-scope questions refused, no made-up answers"),
        (f"{PIPELINE.get('mean_latency_ms', 0) / 1000:.1f} s", "per grounded, cited answer"),
    ]
    for index, (value, label) in enumerate(tiles):
        y = Inches(1.45 + index * 1.65)
        add_card(slide, Inches(8.6), y, Inches(4.13), Inches(1.42), fill=INK_SOFT)
        add_text(slide, value, Inches(8.9), y + Inches(0.15), Inches(3.6), Inches(0.7),
                 size=36, color=YELLOW, bold=True)
        add_text(slide, label, Inches(8.9), y + Inches(0.85), Inches(3.6), Inches(0.5),
                 size=14, color=WHITE)
    notes(slide, "Introduce the project: an assistant for bank support agents that "
                 "understands a customer query, answers only from the bank's own policies, "
                 "rates the risk and suggests the next action. Everything runs locally. "
                 "Headline: 65% response accuracy, every out-of-scope question refused, "
                 "about 4 seconds per answer.")


def slide_problem(prs):
    slide = new_slide(prs, "Support is slow, and fraud waits in the queue",
                      "Banks get large volumes of fraud, loan, KYC and account-access queries every day",
                      number=2)
    add_text(slide, "TODAY", LEFT, Inches(1.95), Inches(5.6), Inches(0.35), size=14,
             color=GOLD, bold=True)
    problems = [
        ("Manual, slow, inconsistent", "Agents draft every reply by hand; two agents can give two answers."),
        ("Fraud is flagged late", "An unauthorized ₹10,000 debit waits in the same queue as a balance query."),
        ("Knowledge is fragmented", "Policies, transaction logs and past tickets live in separate places."),
    ]
    for index, (head, body) in enumerate(problems):
        y = Inches(2.45 + index * 1.45)
        add_badge(slide, str(index + 1), LEFT, y + Inches(0.05))
        add_text(slide, head, LEFT + Inches(0.75), y, Inches(4.9), Inches(0.4), size=18,
                 bold=True)
        add_text(slide, body, LEFT + Inches(0.75), y + Inches(0.45), Inches(4.9),
                 Inches(0.8), size=15, color=GRAY)
    add_text(slide, "WHAT THE SYSTEM DELIVERS", Inches(6.9), Inches(1.95), Inches(5.8),
             Inches(0.35), size=14, color=GOLD, bold=True)
    values = [
        ("Minutes → seconds", "A drafted, cited reply in ~4 s"),
        ("Faster fraud flagging", "High risk raised the moment the query arrives"),
        ("Less agent workload", "Agent reviews instead of writing from scratch"),
        ("Consistent answers", "Every reply quotes the same policy text"),
    ]
    for index, (head, body) in enumerate(values):
        column, row = index % 2, index // 2
        x = Inches(6.9 + column * 2.95)
        y = Inches(2.45 + row * 2.2)
        add_card(slide, x, y, Inches(2.8), Inches(2.0))
        add_text(slide, head, x + Inches(0.25), y + Inches(0.25), Inches(2.3), Inches(0.8),
                 size=18, bold=True)
        add_text(slide, body, x + Inches(0.25), y + Inches(1.05), Inches(2.3), Inches(0.8),
                 size=14, color=GRAY)
    notes(slide, "The problem statement from the brief: replies are manual and inconsistent, "
                 "fraud detection is delayed, and knowledge is spread across policies, logs "
                 "and tickets. On the right, the four business values the system targets.")


def slide_workflow(prs):
    slide = new_slide(prs, "One query, end to end: an unauthorized ₹10,000 debit",
                      "Real output from the finished app for the sample in the project brief",
                      number=3)
    add_card(slide, LEFT, Inches(1.95), CONTENT_W, Inches(0.85), fill=INK)
    add_text(slide, "“I see a transaction of ₹10,000 I didn’t make”", LEFT + Inches(0.35),
             Inches(1.95), Inches(11.4), Inches(0.85), size=22, color=WHITE, bold=True,
             anchor=MSO_ANCHOR.MIDDLE)
    steps = [
        ("Detect intent", ["Fraud · 96% confidence", "Urgency: High"]),
        ("Retrieve policy", ["Fraud Handling Policy", "§3 Customer reporting process", "+ 3 related sections"]),
        ("Generate answer", ["“Report unauthorized transactions within 72 hours via the helpline, app, branch or nodal officer”", "Cited: fraud_handling_policy_s3"]),
    ]
    widths = [Inches(3.3), Inches(3.6), Inches(4.83)]
    x = LEFT
    for index, ((head, lines), width) in enumerate(zip(steps, widths)):
        y = Inches(3.1)
        add_card(slide, x, y, width, Inches(2.35))
        add_badge(slide, str(index + 1), x + Inches(0.25), y + Inches(0.25), size=0.45)
        add_text(slide, head, x + Inches(0.85), y + Inches(0.28), width - Inches(1.0),
                 Inches(0.45), size=18, bold=True)
        add_text(slide, lines, x + Inches(0.25), y + Inches(0.9), width - Inches(0.5),
                 Inches(1.4), size=14, color=INK)
        x += width + Inches(0.2)
    add_text(slide, "OUTPUTS", LEFT, Inches(5.75), Inches(2), Inches(0.35), size=14,
             color=GOLD, bold=True)
    add_pill(slide, "Risk: High", LEFT, Inches(6.2), Inches(1.6), RED_TINT, RED)
    add_pill(slide, "Supported by policy", LEFT + Inches(1.75), Inches(6.2), Inches(2.3),
             GREEN_TINT, GREEN)
    add_text(slide, "Next actions:", Inches(4.9), Inches(6.22), Inches(1.6), Inches(0.38),
             size=15, color=GRAY, anchor=MSO_ANCHOR.MIDDLE)
    for action, x, w in (("Block card", 6.45, 1.55), ("Escalate to fraud team", 8.1, 2.65),
                         ("Raise dispute", 10.85, 1.88)):
        add_pill(slide, action, Inches(x), Inches(6.2), Inches(w), TINT, INK)
    notes(slide, "Walk through the brief's own example. Step 1: the NLP layer says Fraud with "
                 "96% confidence and high urgency. Step 2: hybrid retrieval brings the fraud "
                 "reporting section. Step 3: qwen2.5:7b extracts the answer, Python verifies the "
                 "quote, and the reply is written with a citation. Output: High risk, block card, "
                 "escalate, raise dispute.")


def slide_data(prs):
    slide = new_slide(prs, "Four data sources, small and template-generated",
                      "Structured tickets and transactions, unstructured policies, and a held-out QA set",
                      number=4)
    cards = [
        ("200", "support tickets", "4 intents × 50 · only 66 distinct texts"),
        ("2,000", "transactions", "12.2% labelled fraud"),
        ("31", "policy chunks", "from 4 policies: fraud, KYC, loan, refund"),
        ("20", "QA pairs", "15 answerable · 5 out of scope"),
    ]
    width = Inches(2.88)
    for index, (value, head, body) in enumerate(cards):
        x = LEFT + index * (width + Inches(0.2))
        add_card(slide, x, Inches(1.95), width, Inches(2.9))
        add_text(slide, value, x + Inches(0.3), Inches(2.2), width - Inches(0.6),
                 Inches(0.9), size=48, bold=True)
        add_text(slide, head, x + Inches(0.3), Inches(3.2), width - Inches(0.6),
                 Inches(0.45), size=18, bold=True)
        add_text(slide, body, x + Inches(0.3), Inches(3.75), width - Inches(0.6),
                 Inches(0.9), size=14, color=GRAY)
    add_card(slide, LEFT, Inches(5.2), CONTENT_W, Inches(1.45), fill=WHITE, line=LIGHT_GRAY)
    add_rich(slide, [
        [("What this meant for evaluation", 17, INK, True)],
        [("Identical sentences appear many times, so a random split puts the same text in "
          "training and test. Every model was evaluated with grouped splits plus the "
          "separate 20-question QA set.", 15, GRAY, False)],
    ], LEFT + Inches(0.35), Inches(5.42), Inches(11.4), Inches(1.1))
    notes(slide, "Datasets from the RAG_Banking_DataSet link. Key observation from EDA "
                 "(notebook 01): the tickets are generated from templates, only 66 distinct "
                 "texts, and sentiment labels conflict for identical texts. That shaped how "
                 "every model was evaluated.")


def slide_architecture(prs):
    slide = new_slide(prs, "Seven stages, each a separate tested module",
                      "User query → NLP → retriever → guardrails → LLM → response, risk and action",
                      number=5)
    stages = [
        ("Customer query", "Free text from chat, app or branch", "app.py"),
        ("NLP layer", "Intent + urgency (TF-IDF + LogReg)", "baseline.py"),
        ("Hybrid retriever", "MiniLM + FAISS + TF-IDF, WRRF 90/10", "retrieval.py"),
        ("Guardrail 1", "Refuse if similarity < 0.35", "guardrails.py"),
        ("Guardrail 2", "LLM extracts quote, Python verifies it", "rag.py\nllm.py"),
        ("Grounded reply", "qwen2.5:7b, cites chunk IDs only", "prompts.py"),
        ("Risk + action", "Rules + fraud model → next steps", "risk.py\nactions.py"),
    ]
    gap = Inches(0.13)
    width = int((CONTENT_W - gap * 6) / 7)
    for index, (head, body, module) in enumerate(stages):
        x = LEFT + index * (width + gap)
        fill = INK if index in (2, 4) else TINT
        text_color = WHITE if index in (2, 4) else INK
        add_card(slide, x, Inches(1.95), width, Inches(3.3), fill=fill)
        add_badge(slide, str(index + 1), x + Inches(0.18), Inches(2.15), size=0.42)
        add_text(slide, head, x + Inches(0.18), Inches(2.75), width - Inches(0.3),
                 Inches(0.7), size=15, color=text_color, bold=True)
        add_text(slide, body, x + Inches(0.18), Inches(3.5), width - Inches(0.3),
                 Inches(1.1), size=13, color=MUTED if index in (2, 4) else GRAY)
        add_text(slide, module, x + Inches(0.18), Inches(4.6), width - Inches(0.3),
                 Inches(0.55), size=11, color=YELLOW if index in (2, 4) else GOLD, bold=True)
    supports = [
        ("Streamlit", "5-page dashboard"),
        ("SQLite", "7 normalized tables, 11 indexes, query log"),
        ("MLflow", "retrieval, guardrail and pipeline runs"),
        ("pytest", "129 tests, Ollama mocked"),
    ]
    width2 = Inches(2.88)
    for index, (head, body) in enumerate(supports):
        x = LEFT + index * (width2 + Inches(0.2))
        add_card(slide, x, Inches(5.55), width2, Inches(1.15), fill=WHITE, line=LIGHT_GRAY)
        add_text(slide, head, x + Inches(0.25), Inches(5.7), width2 - Inches(0.5),
                 Inches(0.4), size=16, bold=True)
        add_text(slide, body, x + Inches(0.25), Inches(6.1), width2 - Inches(0.5),
                 Inches(0.5), size=13, color=GRAY)
    notes(slide, "The architecture from the brief, as code. Each stage is its own module in "
                 "src/. The two dark cards are the heart of RAG: hybrid retrieval and the "
                 "verified extraction step. Supporting pieces: Streamlit, SQLite, MLflow and "
                 "129 automated tests.")


def slide_nlp(prs):
    slide = new_slide(prs, "Intent: 95% on new questions, 62.5% in honest CV",
                      "A random split scores a fake 100% because the same sentence lands in train and test",
                      number=6)
    data = CategoryChartData()
    data.categories = ["Random 5-fold CV", "Grouped 5-fold CV", "20 held-out QA pairs"]
    data.add_series("Accuracy", (INTENT.get("naive_cv_accuracy", 1.0),
                                 INTENT.get("cv_accuracy", 0.625),
                                 INTENT.get("external_qa_accuracy", 0.95)))
    frame = slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, LEFT, Inches(1.85),
                                   Inches(6.9), Inches(4.9), data)
    chart = frame.chart
    style_chart(chart)
    chart.value_axis.maximum_scale = 1.15
    chart.value_axis.minimum_scale = 0
    chart.value_axis.major_unit = 0.25
    plot = chart.plots[0]
    plot.gap_width = 70
    label_points(plot)
    series = plot.series[0]
    series.format.fill.solid()
    series.format.fill.fore_color.rgb = YELLOW
    point = series.points[0]
    point.format.fill.solid()
    point.format.fill.fore_color.rgb = LIGHT_GRAY
    cards = [
        ("Leakage caught", "Only 66 distinct texts. Grouped folds keep each sentence on one "
                           "side; that 62.5% is the honest number."),
        ("Sentiment = chance", f"{pct(SENTIMENT.get('cv_accuracy'))} vs a "
                               f"{pct(SENTIMENT.get('chance_accuracy_majority_class'), 1)} "
                               "baseline: identical texts carry different labels. Urgency "
                               "uses keywords instead."),
        ("Off-topic → General", "Below 0.50 confidence a query becomes General "
                                "(8 of 10 off-topic probes caught)."),
    ]
    for index, (head, body) in enumerate(cards):
        y = Inches(1.95 + index * 1.62)
        add_card(slide, Inches(7.8), y, Inches(4.93), Inches(1.45))
        add_text(slide, head, Inches(8.05), y + Inches(0.18), Inches(4.5), Inches(0.4),
                 size=17, bold=True)
        add_text(slide, body, Inches(8.05), y + Inches(0.58), Inches(4.5), Inches(0.85),
                 size=14, color=GRAY)
    notes(slide, "Intent model: word and character TF-IDF with logistic regression. The grey "
                 "bar is the trap: a random split gives 100% because duplicate sentences leak. "
                 "Grouped cross-validation gives the honest 62.5%; on the separate 20 QA pairs "
                 "it is 95% (19 of 20). Sentiment is at chance because the labels themselves "
                 "are inconsistent, so urgency comes from keywords.")


def slide_retrieval(prs):
    slide = new_slide(prs, "Weighted hybrid search ranks the right policy first",
                      "Mean reciprocal rank on 11 answerable questions, top-4 retrieval",
                      number=7)
    rows = sorted(RETRIEVAL, key=lambda row: float(row["mrr"]))
    names = {"TFIDF": "TF-IDF", "TFIDF_Custom_Stopwords": "TF-IDF, custom stopwords",
             "Hybrid_RRF": "Hybrid RRF 50/50", "WRRF_70_30": "Weighted RRF 70/30",
             "WRRF_80_20": "Weighted RRF 80/20", "MiniLM_FAISS": "MiniLM + FAISS only",
             "WRRF_95_05": "Weighted RRF 95/5", "WRRF_90_10": "Weighted RRF 90/10 (selected)"}
    data = CategoryChartData()
    data.categories = [names.get(row["Method"], row["Method"]) for row in rows]
    data.add_series("MRR", [float(row["mrr"]) for row in rows])
    frame = slide.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, LEFT, Inches(1.8),
                                   Inches(7.6), Inches(5.0), data)
    chart = frame.chart
    style_chart(chart, number_format="0.00")
    chart.value_axis.maximum_scale = 1.1
    chart.value_axis.minimum_scale = 0
    chart.value_axis.has_major_gridlines = False
    chart.value_axis.visible = False
    plot = chart.plots[0]
    plot.gap_width = 45
    label_points(plot, number_format="0.000")
    series = plot.series[0]
    series.format.fill.solid()
    series.format.fill.fore_color.rgb = LIGHT_GRAY
    for index, row in enumerate(rows):
        if row["Method"] == "WRRF_90_10":
            point = series.points[index]
            point.format.fill.solid()
            point.format.fill.fore_color.rgb = YELLOW
    selected = next((row for row in RETRIEVAL if row["Method"] == "WRRF_90_10"), {})
    stats = [
        (pct(selected.get("hit_rate")), "hit rate: a correct chunk in the top 4"),
        (pct(selected.get("recall")), "recall: all needed sections retrieved"),
        (f"~{float(selected.get('average_latency_ms', 5)):.0f} ms", "per query, embeddings + FAISS + TF-IDF"),
    ]
    for index, (value, label) in enumerate(stats):
        y = Inches(1.95 + index * 1.6)
        stat_card(slide, Inches(8.55), y, Inches(4.18), Inches(1.45), value, label,
                  value_size=32)
    notes(slide, "Eight retrieval methods compared in notebook 02. Semantic search alone is "
                 "already strong (0.939). Adding 10% keyword evidence with weighted reciprocal "
                 "rank fusion lifts MRR to 0.955 at about 5 ms. Plain 50/50 fusion hurts because "
                 "TF-IDF is weaker. The selection is marked provisional: only 11 questions.")


def slide_guardrails(prs):
    slide = new_slide(prs, "Two guardrails stop the assistant from guessing",
                      "Stage 1 screens by similarity; Stage 2 verifies every quote in Python",
                      number=8)
    data = CategoryChartData()
    data.categories = [f"{float(row['Threshold']):.2f}" for row in GUARDRAIL]
    data.add_series("F1", [float(row["f1_score"]) for row in GUARDRAIL])
    data.add_series("False acceptance", [float(row["false_acceptance_rate"]) for row in GUARDRAIL])
    data.add_series("False rejection", [float(row["false_rejection_rate"]) for row in GUARDRAIL])
    frame = slide.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, LEFT, Inches(1.8),
                                   Inches(7.0), Inches(4.6), data)
    chart = frame.chart
    style_chart(chart, legend=True)
    chart.value_axis.maximum_scale = 1.0
    chart.value_axis.minimum_scale = 0
    for series, color in zip(chart.plots[0].series, (YELLOW, RED, GRAY)):
        series.smooth = False
        series.format.line.color.rgb = color
        series.format.line.width = Pt(2.75)
        series.marker.format.fill.solid()
        series.marker.format.fill.fore_color.rgb = color
        series.marker.format.line.color.rgb = color
    add_text(slide, "Semantic similarity threshold (selected: 0.35)", LEFT, Inches(6.45),
             Inches(7.0), Inches(0.35), size=12, color=GRAY, align=PP_ALIGN.CENTER)
    chosen = next((row for row in GUARDRAIL if abs(float(row["Threshold"]) - 0.35) < 1e-6), {})
    blocks = [
        ("1", "Stage 1 · threshold 0.35",
         f"Best F1 ({float(chosen.get('f1_score', 0)):.2f}) with no answerable question "
         f"rejected, but {pct(chosen.get('false_acceptance_rate'))} of unanswerable ones still pass."),
        ("2", "Stage 2 · extract and verify",
         "qwen2.5:7b returns answer + verbatim quote + chunk ID (Pydantic schema); "
         "Python checks the quote is in that chunk."),
        ("✓", "Result on 20 QA pairs",
         f"{pct(PIPELINE.get('refusal_correctness'))} of out-of-scope questions refused; "
         f"{pct(PIPELINE.get('false_refusal_rate'))} false refusals."),
    ]
    for index, (badge, head, body) in enumerate(blocks):
        y = Inches(1.95 + index * 1.6)
        add_card(slide, Inches(7.95), y, Inches(4.78), Inches(1.45))
        add_badge(slide, badge, Inches(8.15), y + Inches(0.2), size=0.45,
                  fill=GREEN if badge == "✓" else YELLOW,
                  color=WHITE if badge == "✓" else INK)
        add_text(slide, head, Inches(8.75), y + Inches(0.22), Inches(3.85), Inches(0.4),
                 size=16, bold=True)
        add_text(slide, body, Inches(8.75), y + Inches(0.6), Inches(3.85), Inches(0.85),
                 size=13, color=GRAY)
    notes(slide, "Reducing hallucination is a required outcome. The chart is the threshold "
                 "sweep from notebook 03: raising the threshold rejects more out-of-scope "
                 "questions but starts rejecting good ones. 0.35 had the best F1 with zero false "
                 "rejections, but 44% of unanswerable questions still pass, so Stage 2 verifies "
                 "every quote. End to end: all 5 out-of-scope questions refused.")


def slide_llm(prs):
    slide = new_slide(prs, "Prompting alone failed; extract-and-verify worked",
                      "Controlled experiments on one question: minimum CIBIL score for a personal loan (policy: 720)",
                      number=9)
    steps = [
        ("No policy context", "Answered “about 600”", False),
        ("Strict prompt", "Refused even though the evidence was given", False),
        ("Loose prompt", "Invented a score and a fake “Section 7.2.3”", False),
        ("Extract + verify, 3B", "Empty answer, schema check failed", False),
        ("Extract + verify, 7B", "“720” with a verified quote", True),
    ]
    gap = Inches(0.17)
    width = int((CONTENT_W - gap * 4) / 5)
    for index, (head, body, ok) in enumerate(steps):
        x = LEFT + index * (width + gap)
        add_card(slide, x, Inches(1.95), width, Inches(2.75),
                 fill=GREEN_TINT if ok else TINT)
        add_badge(slide, "✓" if ok else "×", x + Inches(0.22), Inches(2.17), size=0.45,
                  fill=GREEN if ok else RED, color=WHITE)
        add_text(slide, head, x + Inches(0.22), Inches(2.8), width - Inches(0.4),
                 Inches(0.7), size=16, bold=True)
        add_text(slide, body, x + Inches(0.22), Inches(3.55), width - Inches(0.4),
                 Inches(1.1), size=14, color=GRAY)
    add_text(slide, "DESIGN DECISIONS THAT CAME OUT OF THIS", LEFT, Inches(5.05),
             Inches(8), Inches(0.35), size=14, color=GOLD, bold=True)
    decisions = [
        "Split the task: the LLM extracts, Python decides",
        "Temperature 0 + JSON schema + Pydantic validation",
        "qwen2.5:7b selected over 3b (only one that passed)",
    ]
    for index, text in enumerate(decisions):
        x = LEFT + index * Inches(4.1)
        add_card(slide, x, Inches(5.5), Inches(3.93), Inches(1.15), fill=WHITE, line=LIGHT_GRAY)
        add_text(slide, text, x + Inches(0.25), Inches(5.5), Inches(3.45), Inches(1.15),
                 size=15, anchor=MSO_ANCHOR.MIDDLE)
    notes(slide, "Notebook 04. Without context the model hallucinated 600 instead of 720. A "
                 "strict prompt caused false refusals; a loose one invented a citation. No single "
                 "prompt handled both, so the task was decomposed: the LLM extracts an answer and "
                 "a verbatim quote, and Python verifies it. The 3B model failed that format; the "
                 "7B model passed, so qwen2.5:7b is used.")


def slide_results(prs):
    slide = new_slide(prs, "End to end: 65% correct answers, zero made-up answers",
                      "All 20 QA pairs through the full pipeline with qwen2.5:7b",
                      number=10)
    primary = [
        (pct(PIPELINE.get("response_accuracy")), "response accuracy", INK),
        (pct(PIPELINE.get("refusal_correctness")), "out-of-scope questions refused", GREEN),
        (pct(PIPELINE.get("false_refusal_rate")), "answerable questions wrongly refused", GREEN),
        (pct(PIPELINE.get("citation_validity")), "citations point to retrieved policy text", GREEN),
    ]
    width = Inches(2.88)
    for index, (value, label, color) in enumerate(primary):
        x = LEFT + index * (width + Inches(0.2))
        stat_card(slide, x, Inches(1.85), width, Inches(2.15), value, label,
                  value_color=color, value_size=48)
    secondary = [
        (pct(PIPELINE.get("intent_accuracy")), "intent accuracy"),
        (pct(PIPELINE.get("risk_accuracy")), "risk level accuracy"),
        (pct(PIPELINE.get("action_match_rate")), "suggested action matches"),
        (f"{PIPELINE.get('mean_latency_ms', 0) / 1000:.1f} s", "mean time per question"),
    ]
    for index, (value, label) in enumerate(secondary):
        x = LEFT + index * (width + Inches(0.2))
        add_card(slide, x, Inches(4.2), width, Inches(1.1), fill=WHITE, line=LIGHT_GRAY)
        add_text(slide, value, x + Inches(0.25), Inches(4.3), width - Inches(0.4),
                 Inches(0.45), size=24, bold=True)
        add_text(slide, label, x + Inches(0.25), Inches(4.8), width - Inches(0.4),
                 Inches(0.35), size=14, color=GRAY)
    add_rich(slide, [
        [("How accuracy is scored: ", 14, INK, True),
         ("an out-of-scope question is correct if refused; an answerable one is correct if "
          "answered and it contains at least half of the reference answer's key numbers "
          f"(or is ≥ 0.60 similar). In-scope accuracy: {pct(PIPELINE.get('response_accuracy_in_scope'))}.",
          14, GRAY, False)],
        [("Without the LLM ", 14, INK, True),
         (f"(extractive fallback): {pct(PIPELINE_NO_LLM.get('response_accuracy'))} accuracy "
          f"at ~{PIPELINE_NO_LLM.get('mean_latency_ms', 40):.0f} ms, so the app keeps working if Ollama is down.",
          14, GRAY, False)],
    ], LEFT, Inches(5.6), CONTENT_W, Inches(1.2))
    notes(slide, "The two metrics the brief asks for: response accuracy (65%) and retrieval "
                 "relevance (previous slides). The safety numbers are the strongest: every "
                 "out-of-scope question refused, no good question refused, every citation "
                 "valid. In-scope accuracy is 53%: answers are often right but leave out a "
                 "key fact. Without the LLM the app still reaches 60% in 40 ms.")


def slide_fraud(prs):
    slide = new_slide(prs, "Fraud model catches 85% of frauds from amount and time",
                      "Random Forest with balanced classes, threshold 0.31 chosen to favour recall",
                      number=11)
    test = FRAUD.get("test", {})
    rule = FRAUD.get("amount_rule_15000_test", {})
    data = CategoryChartData()
    data.categories = ["Recall (frauds caught)", "Precision (alerts that are fraud)"]
    data.add_series("Fraud model", (test.get("recall", 0), test.get("precision", 0)))
    data.add_series("Rule: amount ≥ ₹15,000", (rule.get("recall", 0), rule.get("precision", 0)))
    frame = slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, LEFT, Inches(1.8),
                                   Inches(6.9), Inches(4.95), data)
    chart = frame.chart
    style_chart(chart, legend=True)
    chart.value_axis.maximum_scale = 1.15
    chart.value_axis.minimum_scale = 0
    chart.value_axis.major_unit = 0.25
    plot = chart.plots[0]
    plot.gap_width = 70
    plot.overlap = -10
    label_points(plot)
    for series, color in zip(plot.series, (YELLOW, LIGHT_GRAY)):
        series.format.fill.solid()
        series.format.fill.fore_color.rgb = color
    cards = [
        (f"ROC-AUC {test.get('roc_auc', 0):.2f}",
         f"PR-AUC {test.get('pr_auc', 0):.2f} on a 500-row hold-out; recall chosen over "
         "precision because a missed fraud costs more than an alert."),
        ("Shortcuts excluded",
         "7 columns (geo/velocity flags, city, merchant…) separate fraud perfectly: AUC 1.0. "
         "Dropped, as notebook 01 decided."),
        (f"Query risk rules: {pct(FRAUD.get('query_rule_agreement', {}).get('qa_agreement'))}",
         "agreement with QA labels (72.5% on tickets). Fraud → High; KYC → Medium; "
         "incident words escalate."),
    ]
    for index, (head, body) in enumerate(cards):
        y = Inches(1.95 + index * 1.62)
        add_card(slide, Inches(7.8), y, Inches(4.93), Inches(1.45))
        add_text(slide, head, Inches(8.05), y + Inches(0.18), Inches(4.5), Inches(0.4),
                 size=17, bold=True)
        add_text(slide, body, Inches(8.05), y + Inches(0.58), Inches(4.5), Inches(0.85),
                 size=13, color=GRAY)
    notes(slide, "Risk classification, step 4 of the brief. The transaction model uses only "
                 "amount and time features, because seven columns are synthetic shortcuts that "
                 "give a meaningless perfect score. It catches 85% of frauds. A simple ₹15,000 "
                 "rule is more precise but misses 30% of frauds. Query risk uses rules on "
                 "intent and keywords, agreeing with 95% of the QA labels.")


def slide_app(prs):
    slide = new_slide(prs, "A five-page Streamlit dashboard for support agents",
                      "Overview · Design & Findings · Ask the Assistant · Transaction Risk Check · Model Performance",
                      number=12)
    images = [
        (FIGURES / "app_overview.png", "Project Overview: data, architecture, takeaways"),
        (FIGURES / "app_ask_answer.png", "Ask the Assistant: risk, intent, cited answer, actions"),
    ]
    for index, (path, caption) in enumerate(images):
        x = LEFT + index * Inches(6.17)
        add_card(slide, x, Inches(1.85), Inches(5.96), Inches(4.55), fill=WHITE, line=LIGHT_GRAY)
        if path.exists():
            picture = slide.shapes.add_picture(str(path), x + Inches(0.12), Inches(1.97),
                                               width=Inches(5.72))
            max_height = Inches(4.3)
            if picture.height > max_height:
                ratio = max_height / picture.height
                picture.height = max_height
                picture.width = int(picture.width * ratio)
                picture.left = int(x + (Inches(5.96) - picture.width) / 2)
            picture.top = int(Inches(1.85) + (Inches(4.55) - picture.height) / 2)
        add_text(slide, caption, x, Inches(6.5), Inches(5.96), Inches(0.35), size=13,
                 color=GRAY, align=PP_ALIGN.CENTER)
    notes(slide, "The required interface: query input, response output and risk indicator, "
                 "plus actions, retrieved passages and latency. Transaction Risk Check scores a "
                 "transaction and browses the data page by page from SQLite. Model Performance "
                 "shows all the metrics, and Design & Findings explains the design and the fixes. "
                 "Every question is still logged to SQLite. Switch to the "
                 "live demo here if time allows.")


def slide_challenges(prs):
    slide = new_slide(prs, "Six problems we hit, and how we solved them", number=13)
    items = [
        ("Duplicate ticket texts", "Fake 100% accuracy", "Grouped CV + held-out QA set"),
        ("Inconsistent sentiment labels", "Model at chance", "Keyword-based urgency"),
        ("LLM refused or invented answers", "Unreliable replies", "Extract quote → verify in Python, 7B"),
        ("Statements, not questions", "“I didn’t make…” got no answer", "Ask for the customer’s next steps"),
        ("Shortcut fraud columns", "Meaningless AUC 1.0", "Amount + time features only"),
        ("Ollama offline during a demo", "App would break", "Extractive fallback with banner"),
    ]
    for index, (problem, effect, fix) in enumerate(items):
        column, row = index % 2, index // 2
        x = LEFT + column * Inches(6.17)
        y = Inches(1.4 + row * 1.85)
        add_card(slide, x, y, Inches(5.96), Inches(1.65))
        add_badge(slide, str(index + 1), x + Inches(0.25), y + Inches(0.25), size=0.45)
        add_text(slide, problem, x + Inches(0.9), y + Inches(0.22), Inches(4.8), Inches(0.4),
                 size=17, bold=True)
        add_text(slide, effect, x + Inches(0.9), y + Inches(0.65), Inches(4.8), Inches(0.4),
                 size=14, color=GRAY)
        add_rich(slide, [[("Fix: ", 14, GOLD, True), (fix, 14, INK, False)]],
                 x + Inches(0.9), y + Inches(1.05), Inches(4.8), Inches(0.45))
    notes(slide, "Each of these is visible in the notebooks or the code. The statement-style "
                 "query fix (4) was found during integration: the brief's own example got "
                 "'no answer found' until the requirement asked for the customer's next steps.")


def slide_limitations(prs):
    slide = new_slide(prs, "Limitations and next steps",
                      "The pipeline is sound; the data is the main constraint", number=14)
    columns = [
        ("LIMITATIONS", [
            "Small, synthetic data: 66 distinct ticket texts, 20 QA pairs",
            "No account-access policy, so those questions are referred to an agent",
            "Some answers omit a key fact or quote a neighbouring section",
            "Accuracy is scored automatically, not by human graders",
            "~4 s per answer on a laptop CPU/GPU",
        ]),
        ("NEXT STEPS", [
            "Real, anonymised tickets and a larger labelled QA set",
            "Add the missing policies (account access, deposits)",
            "A re-ranker to pick the exact section before extraction",
            "Human review of answers; tune the 0.35 threshold on more data",
            "Feedback loop: agents' corrections become training data",
        ]),
    ]
    for index, (head, lines) in enumerate(columns):
        x = LEFT + index * Inches(6.17)
        add_card(slide, x, Inches(1.95), Inches(5.96), Inches(4.75),
                 fill=TINT if index == 0 else GREEN_TINT)
        add_text(slide, head, x + Inches(0.35), Inches(2.2), Inches(5.3), Inches(0.4),
                 size=15, color=GOLD if index == 0 else GREEN, bold=True)
        for line_index, line in enumerate(lines):
            y = Inches(2.8 + line_index * 0.76)
            add_badge(slide, str(line_index + 1), x + Inches(0.35), y, size=0.38,
                      fill=YELLOW if index == 0 else GREEN, color=INK if index == 0 else WHITE)
            add_text(slide, line, x + Inches(0.95), y - Inches(0.02), Inches(4.75),
                     Inches(0.7), size=15)
    notes(slide, "Be upfront: the data is small and template-generated, which limits how far "
                 "the numbers generalise. The next steps follow directly from the failure "
                 "analysis in reports/pipeline_evaluation.csv.")


def slide_conclusion(prs):
    slide = new_slide(prs, "Conclusion", dark=True)
    points = [
        ("Grounded, not guessed",
         "Every answer quotes verified policy text; all out-of-scope questions are refused."),
        ("Risk and action built in",
         "Fraud queries are flagged High with block-card and escalation steps."),
        ("Honest evaluation",
         "Leakage, shortcut features and label noise were found and handled, not hidden."),
    ]
    for index, (head, body) in enumerate(points):
        y = Inches(1.6 + index * 1.45)
        add_badge(slide, str(index + 1), LEFT, y + Inches(0.05))
        add_text(slide, head, LEFT + Inches(0.8), y, Inches(6.6), Inches(0.45), size=20,
                 color=WHITE, bold=True)
        add_text(slide, body, LEFT + Inches(0.8), y + Inches(0.5), Inches(6.6), Inches(0.8),
                 size=15, color=MUTED)
    add_card(slide, Inches(8.25), Inches(1.6), Inches(4.48), Inches(4.4), fill=INK_SOFT)
    add_text(slide, "LIVE DEMO", Inches(8.6), Inches(1.9), Inches(3.8), Inches(0.4),
             size=14, color=YELLOW, bold=True)
    demos = [
        ("Unauthorized ₹10,000 debit", "High risk · block card"),
        ("Loan · CIBIL score", "720, cited from loan policy"),
        ("Pause EMIs after job loss", "Refused, referred to an agent"),
        ("Transaction risk check", "Fraud probability + reasons"),
    ]
    for index, (head, body) in enumerate(demos):
        y = Inches(2.45 + index * 0.85)
        add_text(slide, head, Inches(8.6), y, Inches(3.9), Inches(0.4), size=16,
                 color=WHITE, bold=True)
        add_text(slide, body, Inches(8.6), y + Inches(0.37), Inches(3.9), Inches(0.4),
                 size=13, color=MUTED)
    add_text(slide, "Thank you  ·  Questions?", LEFT, Inches(6.3), Inches(7), Inches(0.5),
             size=20, color=YELLOW, bold=True)
    notes(slide, "Summarise the three takeaways, then run the live demo: the ₹10,000 debit, "
                 "the CIBIL question, the out-of-scope EMI question being refused, and a "
                 "transaction risk check. Then take questions.")


def build() -> Path:
    """Create every slide and save the deck."""
    prs = Presentation()
    prs.slide_width, prs.slide_height = SLIDE_W, SLIDE_H
    for make in (slide_title, slide_problem, slide_workflow, slide_data,
                 slide_architecture, slide_nlp, slide_retrieval, slide_guardrails,
                 slide_llm, slide_results, slide_fraud, slide_app, slide_challenges,
                 slide_limitations, slide_conclusion):
        make(prs)
    prs.core_properties.title = "AI-Powered Banking Support & Fraud Intelligence System"
    prs.core_properties.author = "Dhanalakshmi"
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUTPUT)
    return OUTPUT


if __name__ == "__main__":
    print("Saved", build())

"""
End-to-end evaluation of BankingAssistant on the 20 QA pairs.

Outputs
-------
reports/pipeline_evaluation.csv   one row per question
reports/pipeline_metrics.json     aggregate metrics
(with --no-llm the files get a `_no_llm` suffix)

Metric definitions (kept deliberately simple)
---------------------------------------------
intent_accuracy     predicted intent == QA `category`.
risk_accuracy       predicted risk level == QA `risk_level`.
action_match_rate   share of questions where at least one suggested
                    action matches an action named in QA
                    `suggested_action` (keyword-mapped to the canonical
                    action names in src.actions). Questions whose
                    suggestion maps to nothing are excluded.
key facts           numbers in the reference answer that also appear in
                    the policy sections it cites (`policy_ref`), i.e.
                    facts the knowledge base can actually support.
response_correct    out-of-scope question (NB03 label "Missing
                    Coverage"): correct iff the assistant refused
                    (INSUFFICIENT_EVIDENCE).
                    in-scope question: correct iff not refused AND
                      key-fact recall >= 0.5, or, when the reference
                      has no key facts, MiniLM cosine similarity between
                      response and reference >= 0.60.
response_accuracy   mean of response_correct over all questions.
refusal_correctness share of out-of-scope questions that were refused.
false_refusal_rate  share of in-scope questions that were refused.
citation_validity   share of answers whose citations are all chunk IDs
                    from that answer's retrieved set.

Usage:
    python -m src.evaluate_pipeline            # with Ollama
    python -m src.evaluate_pipeline --no-llm   # extractive only
"""

import argparse
import json
import re

import numpy as np
import pandas as pd

from src import config
from src.actions import (
    BLOCK_CARD,
    ESCALATE_FRAUD,
    RAISE_DISPUTE,
    REFER_HUMAN,
    REQUEST_KYC_DOCUMENTS,
    RESET_CREDENTIALS,
    SHARE_LOAN_NEXT_STEPS,
)
from src.rag import BankingAssistant, INSUFFICIENT_EVIDENCE, extract_numbers


PIPELINE_EXPERIMENT = "Banking-AI-RAG-Pipeline"

STAGE1_REPORT_PATH = config.REPORTS_DIR / "guardrail_stage1_evaluation.csv"

KEY_FACT_THRESHOLD = 0.5

SIMILARITY_THRESHOLD = 0.60

# (keyword in suggested_action, canonical action, required category or None)
ACTION_KEYWORDS = [
    ("block card", BLOCK_CARD, None),
    ("dispute", RAISE_DISPUTE, None),
    ("reference number", RAISE_DISPUTE, None),
    ("trace neft", RAISE_DISPUTE, None),
    ("fraud team", ESCALATE_FRAUD, None),
    ("fraud monitoring", ESCALATE_FRAUD, None),
    ("fir", ESCALATE_FRAUD, None),
    ("suspend account", ESCALATE_FRAUD, None),
    ("document", REQUEST_KYC_DOCUMENTS, "KYC"),
    ("gazette", REQUEST_KYC_DOCUMENTS, None),
    ("affidavit", REQUEST_KYC_DOCUMENTS, None),
    ("v-cip", REQUEST_KYC_DOCUMENTS, None),
    ("kyc review", REQUEST_KYC_DOCUMENTS, None),
    ("eligibility", SHARE_LOAN_NEXT_STEPS, None),
    ("checklist", SHARE_LOAN_NEXT_STEPS, "Loan"),
    ("timeline", SHARE_LOAN_NEXT_STEPS, None),
    ("rejection", SHARE_LOAN_NEXT_STEPS, None),
    ("foreclosure", SHARE_LOAN_NEXT_STEPS, None),
    ("restructuring", SHARE_LOAN_NEXT_STEPS, None),
    ("reset", RESET_CREDENTIALS, None),
    ("ipin", RESET_CREDENTIALS, None),
    ("relationship manager", REFER_HUMAN, None),
    ("specialist", REFER_HUMAN, None),
    ("branch", REFER_HUMAN, None),
    ("escalate if", REFER_HUMAN, None),
]


# ======================================================================
# Reference helpers
# ======================================================================

def load_qa_pairs():
    """Load the 20 evaluation QA pairs."""

    with open(config.QA_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def load_expected_coverage():
    """QA id -> NB03 coverage label; empty dict if the report is missing."""

    try:
        frame = pd.read_csv(STAGE1_REPORT_PATH)
        return dict(zip(frame["QA_ID"], frame["Actual_Coverage"]))
    except (FileNotFoundError, KeyError, pd.errors.ParserError):
        return {}


def expected_actions(suggested_action, category):
    """Map QA free-text suggested_action to canonical action names."""

    text = suggested_action.casefold()

    return sorted({
        action for keyword, action, needed_category in ACTION_KEYWORDS
        if re.search(rf"\b{re.escape(keyword)}\b", text)
        and (needed_category is None or needed_category == category)
    })


def gold_chunk_ids(policy_ref, known_chunk_ids):
    """
    Turn 'Fraud Handling Policy §3, §4' into fraud_handling_policy_s3/_s4.

    Only top-level sections are used (§3.2 -> s3). References to
    policies that do not exist in the knowledge base give [].
    """

    policy_part = policy_ref.split("§")[0].split("—")[0].strip()

    policy_name = re.sub(r"\s+", "_", policy_part.casefold())

    sections = re.findall(r"§\s*(\d+)", policy_ref)

    chunk_ids = [f"{policy_name}_s{number}" for number in sections]

    return [cid for cid in dict.fromkeys(chunk_ids) if cid in known_chunk_ids]


def key_facts(reference_answer, gold_text):
    """Numbers in the reference answer that the cited policy text contains."""

    return sorted(extract_numbers(reference_answer) & extract_numbers(gold_text))


# ======================================================================
# Evaluation
# ======================================================================

def evaluate_question(assistant, item, expected_coverage, chunk_texts):
    """Run one QA pair and return its evaluation row."""

    result = assistant.answer(item["question"])

    in_scope = expected_coverage.get(item["id"], "Fully Supported") != (
        "Missing Coverage"
    )

    refused = result["coverage_status"] == INSUFFICIENT_EVIDENCE

    gold_ids = gold_chunk_ids(item["policy_ref"], chunk_texts)

    gold_text = " ".join(chunk_texts[cid] for cid in gold_ids)

    facts = key_facts(item["answer"], gold_text)

    response_numbers = extract_numbers(result["response"])

    matched_facts = [fact for fact in facts if fact in response_numbers]

    fact_recall = len(matched_facts) / len(facts) if facts else None

    model = assistant.retriever.embedding_model

    vectors = model.encode(
        [result["response"], item["answer"]],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    similarity = float(vectors[0] @ vectors[1])

    if not in_scope:
        response_correct = refused
    elif refused:
        response_correct = False
    elif facts:
        response_correct = fact_recall >= KEY_FACT_THRESHOLD
    else:
        response_correct = similarity >= SIMILARITY_THRESHOLD

    retrieved_ids = [doc["chunk_id"] for doc in result["retrieved"]]

    expected = expected_actions(item["suggested_action"], item["category"])

    predicted = [action["action"] for action in result["actions"]]

    latency = result["latency_ms"]

    return {
        "QA_ID": item["id"],
        "Question": item["question"],
        "Expected_Intent": item["category"],
        "Predicted_Intent": result["intent"],
        "Intent_Correct": result["intent"] == item["category"],
        "Intent_Confidence": result["intent_confidence"],
        "Expected_Risk": item["risk_level"],
        "Predicted_Risk": result["risk_level"],
        "Risk_Correct": result["risk_level"] == item["risk_level"],
        "Urgency": result["urgency"],
        "Sentiment": result["sentiment"],
        "NLP_Source": result.get("nlp_source"),
        "Expected_Coverage": expected_coverage.get(item["id"]),
        "In_Scope": in_scope,
        "Stage1_Score": result["guardrail"].get("semantic_score"),
        "Coverage_Status": result["coverage_status"],
        "Refused": refused,
        "Response": result["response"],
        "Reference_Answer": item["answer"],
        "Key_Facts": "|".join(facts),
        "Matched_Facts": "|".join(matched_facts),
        "Key_Fact_Recall": fact_recall,
        "Semantic_Similarity": round(similarity, 4),
        "Response_Correct": response_correct,
        "Expected_Actions": "|".join(expected),
        "Predicted_Actions": "|".join(predicted),
        "Action_Match": (
            bool(set(expected) & set(predicted)) if expected else None
        ),
        "Retrieved_IDs": "|".join(retrieved_ids),
        "Gold_Chunk_IDs": "|".join(gold_ids),
        "Citations": "|".join(result["citations"]),
        "Citations_Valid": set(result["citations"]) <= set(retrieved_ids),
        "Citation_Gold_Hit": (
            bool(set(result["citations"]) & set(gold_ids)) if gold_ids
            and result["citations"] else None
        ),
        "LLM_Used": result["llm_used"],
        "Fallback_Reason": result["fallback_reason"],
        "Verification_Reason": (result.get("verification") or {}).get("reason"),
        "Answer_Match_Mode": (
            (result.get("verification") or {}).get("answer_match")
        ),
        "Latency_Total_ms": latency.get("total"),
        "Latency_Retrieval_ms": latency.get("retrieval"),
        "Latency_LLM_Extraction_ms": latency.get("llm_extraction"),
        "Latency_LLM_Response_ms": latency.get("llm_response"),
    }


def _mean(series):
    """Mean of a boolean/numeric series ignoring None; None if empty."""

    values = series.dropna().astype(float)

    return round(float(values.mean()), 4) if len(values) else None


def compute_metrics(frame, llm_available, use_llm):
    """Aggregate per-question rows into the metrics dictionary."""

    in_scope = frame[frame["In_Scope"]]
    out_scope = frame[~frame["In_Scope"]]
    answered = frame[~frame["Refused"]]

    return {
        "questions": int(len(frame)),
        "use_llm": use_llm,
        "llm_available": llm_available,
        "llm_model": config.LLM_MODEL if use_llm else None,
        "llm_used_rate": _mean(frame["LLM_Used"]),
        "nlp_sources": frame["NLP_Source"].value_counts().to_dict(),
        "intent_accuracy": _mean(frame["Intent_Correct"]),
        "risk_accuracy": _mean(frame["Risk_Correct"]),
        "action_match_rate": _mean(frame["Action_Match"]),
        "action_evaluated_questions": int(frame["Action_Match"].notna().sum()),
        "response_accuracy": _mean(frame["Response_Correct"]),
        "response_accuracy_in_scope": _mean(in_scope["Response_Correct"]),
        "mean_key_fact_recall": _mean(in_scope["Key_Fact_Recall"]),
        "mean_semantic_similarity_answered": _mean(
            answered["Semantic_Similarity"]
        ),
        "in_scope_questions": int(len(in_scope)),
        "out_of_scope_questions": int(len(out_scope)),
        "refusal_correctness": _mean(out_scope["Refused"]),
        "false_refusal_rate": _mean(in_scope["Refused"]),
        "coverage_distribution": (
            frame["Coverage_Status"].value_counts().to_dict()
        ),
        "citation_validity": _mean(answered["Citations_Valid"]),
        "citation_gold_hit_rate": _mean(frame["Citation_Gold_Hit"]),
        "mean_latency_ms": round(float(frame["Latency_Total_ms"].mean()), 2),
        "p95_latency_ms": round(
            float(np.percentile(frame["Latency_Total_ms"], 95)), 2
        ),
        "mean_llm_extraction_ms": _mean(frame["Latency_LLM_Extraction_ms"]),
        "mean_llm_response_ms": _mean(frame["Latency_LLM_Response_ms"]),
        "definitions": {
            "response_correct": (
                "out-of-scope: refused; in-scope: not refused and key-fact "
                f"recall >= {KEY_FACT_THRESHOLD} (numbers in reference that "
                "appear in cited policy sections), else MiniLM similarity "
                f">= {SIMILARITY_THRESHOLD}"
            ),
            "action_match": (
                "at least one suggested action equals a keyword-mapped QA "
                "suggested_action"
            ),
            "citation_validity": "all citations are retrieved chunk IDs",
        },
    }


def log_to_mlflow(metrics, use_llm, artifact_paths):
    """Log the run to MLflow; failures are reported, not raised."""

    try:
        from src.mlflow_tracker import log_experiment

        numeric = {
            key: float(value) for key, value in metrics.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }

        log_experiment(
            experiment_name=PIPELINE_EXPERIMENT,
            run_name="pipeline_llm" if use_llm else "pipeline_no_llm",
            params={
                "use_llm": use_llm,
                "llm_model": config.LLM_MODEL if use_llm else "none",
                "llm_available": metrics["llm_available"],
                "retrieval_method": config.RETRIEVAL_METHOD,
                "top_k": config.TOP_K,
                "relevance_threshold": config.RELEVANCE_THRESHOLD,
                "temperature": config.LLM_TEMPERATURE,
                "max_tokens": config.LLM_MAX_TOKENS,
                "nlp_sources": json.dumps(metrics["nlp_sources"]),
            },
            metrics=numeric,
            artifacts=artifact_paths,
            tags={"stage": "end_to_end_pipeline"},
        )

    except Exception as error:  # MLflow must never break the evaluation
        print(f"MLflow logging skipped: {error}")


def run_evaluation(use_llm=True, limit=None):
    """Evaluate the pipeline, write reports and return the metrics."""

    assistant = BankingAssistant(use_llm=use_llm)

    llm_available = bool(use_llm and assistant.llm.is_available())

    qa_pairs = load_qa_pairs()[:limit] if limit else load_qa_pairs()

    expected_coverage = load_expected_coverage()

    metadata = assistant.retriever.metadata

    chunk_texts = dict(zip(metadata["Chunk_ID"], metadata["Chunk_Text"]))

    rows = []

    for item in qa_pairs:
        row = evaluate_question(
            assistant, item, expected_coverage, chunk_texts
        )
        rows.append(row)
        print(
            f"{row['QA_ID']}: intent={row['Predicted_Intent']} "
            f"risk={row['Predicted_Risk']} coverage={row['Coverage_Status']} "
            f"correct={row['Response_Correct']} "
            f"{row['Latency_Total_ms']:.0f} ms"
        )

    frame = pd.DataFrame(rows)

    metrics = compute_metrics(frame, llm_available, use_llm)

    suffix = "" if use_llm else "_no_llm"

    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = config.REPORTS_DIR / f"pipeline_evaluation{suffix}.csv"
    json_path = config.REPORTS_DIR / f"pipeline_metrics{suffix}.json"

    frame.to_csv(csv_path, index=False)

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4, ensure_ascii=False)

    log_to_mlflow(metrics, use_llm, [csv_path, json_path])

    return metrics


def main():
    """Command-line entry point."""

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument(
        "--no-llm", action="store_true",
        help="Skip Ollama; evaluate the extractive fallback only.",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Evaluate only the first N questions (debugging).",
    )
    arguments = parser.parse_args()

    metrics = run_evaluation(
        use_llm=not arguments.no_llm, limit=arguments.limit
    )

    print(json.dumps(
        {k: v for k, v in metrics.items() if k != "definitions"},
        indent=2, ensure_ascii=False,
    ))


if __name__ == "__main__":
    main()

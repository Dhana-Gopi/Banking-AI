"""Intent and sentiment classifiers for customer banking queries.

The models are deliberately simple and explainable: TF-IDF features followed by
a linear classifier. Training data is ``data/raw/01_support_tickets.csv``.

Evaluation note: the 200 tickets contain only 66 distinct query texts (they are
generated from templates). A plain stratified split puts the same sentence in
both train and test folds, which inflates the scores. The headline metrics are
therefore computed with ``StratifiedGroupKFold`` grouped by query text, and the
20 QA pairs are used as an external test set.

Usage:
    python -m src.baseline          # train, evaluate and save artifacts

    from src.baseline import QueryClassifier
    QueryClassifier().predict("Someone used my card without permission")
"""

import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from src import config
from src.data import load_qa_pairs, load_tickets

N_SPLITS = 5

GENERAL_LABEL = "General"

# Sentiment label -> urgency. Urgent / Angry / Anxious customers need a fast
# response; Frustrated / Confused customers need attention; Neutral is routine.
SENTIMENT_TO_URGENCY = {
    "Urgent": "High",
    "Angry": "High",
    "Anxious": "High",
    "Frustrated": "Medium",
    "Confused": "Medium",
    "Neutral": "Low",
}

# Predicted sentiment is only trusted for urgency when the model is at least
# this confident; otherwise urgency comes from keyword cues alone. (Six
# classes, so chance level is about 0.17.)
SENTIMENT_URGENCY_MIN_CONFIDENCE = 0.40

# Phrases that signal urgency regardless of the predicted sentiment. The
# sentiment model is weak on this templated data, so these cues act as a
# safety net for clearly time-critical messages.
URGENCY_KEYWORDS = [
    "urgent",
    "urgently",
    "immediately",
    "asap",
    "right now",
    "emergency",
    "stolen",
    "hacked",
    "didn't make",
    "did not make",
    "unauthorized",
    "unauthorised",
]

# Phrases that signal a problem needing attention (Medium urgency).
MEDIUM_URGENCY_KEYWORDS = [
    "blocked",
    "frozen",
    "locked",
    "delayed",
    "not received",
    "haven't received",
    "still",
    "again",
    "failing",
    "rejected",
]

# Out-of-scope queries used to sanity-check the "General" threshold.
GENERAL_PROBE_QUERIES = [
    "What are your branch timings?",
    "Hello",
    "Do you have a branch near Anna Nagar?",
    "What is the customer care number?",
    "Thank you for your help",
    "What is the weather today?",
    "Is the bank open on Sunday?",
    "How do I change my registered address?",
    "What are the interest rates on fixed deposits?",
    "Can I get a new cheque book?",
]

THRESHOLD_SWEEP = [0.35, 0.40, 0.45, 0.50, 0.55, 0.60]

# The QA set uses "Fraud" where the tickets use "Fraud/Unauthorized"; both
# naming styles are mapped onto config.INTENT_LABELS.
QA_CATEGORY_MAP = {
    **config.INTENT_LABEL_MAP,
    "Fraud": "Fraud",
}


# ==========================================
# Model definitions
# ==========================================


def _word_tfidf() -> TfidfVectorizer:
    """Word uni/bi-gram TF-IDF. Stopwords are kept so negations survive."""
    return TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        sublinear_tf=True,
        token_pattern=r"(?u)\b\w[\w']*\b",
    )


def _char_tfidf() -> TfidfVectorizer:
    """Character 2-5 gram TF-IDF (robust to typos and word variants)."""
    return TfidfVectorizer(
        lowercase=True,
        analyzer="char_wb",
        ngram_range=(2, 5),
        sublinear_tf=True,
    )


def build_candidates() -> dict:
    """Return the candidate text-classification pipelines, keyed by name."""
    random_state = config.RANDOM_STATE
    return {
        "tfidf_word_logreg": Pipeline(
            [
                ("tfidf", _word_tfidf()),
                (
                    "clf",
                    LogisticRegression(
                        C=10.0, max_iter=2000, random_state=random_state
                    ),
                ),
            ]
        ),
        "tfidf_word_char_logreg": Pipeline(
            [
                (
                    "tfidf",
                    FeatureUnion(
                        [
                            ("word", _word_tfidf()),
                            ("char", _char_tfidf()),
                        ]
                    ),
                ),
                (
                    "clf",
                    LogisticRegression(
                        C=10.0, max_iter=2000, random_state=random_state
                    ),
                ),
            ]
        ),
        "tfidf_word_linearsvc_calibrated": Pipeline(
            [
                ("tfidf", _word_tfidf()),
                (
                    "clf",
                    CalibratedClassifierCV(
                        LinearSVC(random_state=random_state), cv=3
                    ),
                ),
            ]
        ),
        "tfidf_word_complement_nb": Pipeline(
            [
                ("tfidf", _word_tfidf()),
                ("clf", ComplementNB(alpha=0.5)),
            ]
        ),
    }


# ==========================================
# Evaluation helpers
# ==========================================


def cross_validate_text_model(pipeline, texts, labels, grouped=True) -> dict:
    """Run 5-fold CV and return accuracy, macro-F1 and out-of-fold predictions.

    Args:
        pipeline: Unfitted sklearn pipeline.
        texts: Series of query texts.
        labels: Series of target labels.
        grouped: If True, identical texts never appear in both train and test
            folds (StratifiedGroupKFold); otherwise plain StratifiedKFold.

    Returns:
        Dict with accuracy, macro_f1 (mean over folds), fold scores and the
        out-of-fold prediction array.
    """
    texts = pd.Series(texts).reset_index(drop=True)
    labels = pd.Series(labels).reset_index(drop=True)
    if grouped:
        splitter = StratifiedGroupKFold(
            n_splits=N_SPLITS, shuffle=True, random_state=config.RANDOM_STATE
        )
        splits = splitter.split(texts, labels, groups=texts.str.lower())
    else:
        splitter = StratifiedKFold(
            n_splits=N_SPLITS, shuffle=True, random_state=config.RANDOM_STATE
        )
        splits = splitter.split(texts, labels)

    out_of_fold = np.empty(len(texts), dtype=object)
    fold_accuracy, fold_f1 = [], []
    for train_index, test_index in splits:
        model = clone(pipeline)
        model.fit(texts.iloc[train_index], labels.iloc[train_index])
        predicted = model.predict(texts.iloc[test_index])
        out_of_fold[test_index] = predicted
        fold_accuracy.append(
            accuracy_score(labels.iloc[test_index], predicted)
        )
        fold_f1.append(
            f1_score(
                labels.iloc[test_index],
                predicted,
                average="macro",
                zero_division=0,
            )
        )

    return {
        "accuracy": float(np.mean(fold_accuracy)),
        "accuracy_std": float(np.std(fold_accuracy)),
        "macro_f1": float(np.mean(fold_f1)),
        "macro_f1_std": float(np.std(fold_f1)),
        "oof_predictions": out_of_fold,
    }


def save_confusion_matrix(y_true, y_pred, labels, title, path: Path) -> None:
    """Save a labelled confusion-matrix heatmap as a PNG (Agg backend)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    figure, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(matrix, cmap="YlOrBr")
    axis.set_xticks(range(len(labels)), labels=labels, rotation=30, ha="right")
    axis.set_yticks(range(len(labels)), labels=labels)
    axis.set_xlabel("Predicted")
    axis.set_ylabel("Actual")
    axis.set_title(title)
    threshold = matrix.max() / 2 if matrix.max() else 0
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            colour = "white" if matrix[row, col] > threshold else "black"
            axis.text(
                col,
                row,
                int(matrix[row, col]),
                ha="center",
                va="center",
                color=colour,
            )
    figure.colorbar(image, ax=axis)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=120)
    plt.close(figure)


def _write_json(payload: dict, path: Path) -> None:
    """Write ``payload`` to ``path`` as indented JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def apply_general_fallback(
    probabilities: np.ndarray, classes, threshold: float
) -> list:
    """Return the top class per row, or "General" if its probability is low."""
    labels = []
    for row in probabilities:
        best = int(np.argmax(row))
        labels.append(
            classes[best] if row[best] >= threshold else GENERAL_LABEL
        )
    return labels


def urgency_from_sentiment(
    sentiment: str, text: str = "", confidence: float = 1.0
) -> str:
    """Map a sentiment label plus keyword cues in ``text`` to urgency.

    Order of rules:
      1. explicit urgent phrases (e.g. "stolen", "immediately") -> High;
      2. sentiment mapping (SENTIMENT_TO_URGENCY) when the sentiment
         confidence is at least SENTIMENT_URGENCY_MIN_CONFIDENCE;
      3. problem phrases (e.g. "blocked", "delayed") -> Medium;
      4. otherwise Low.

    Args:
        sentiment: Predicted sentiment label from the dataset vocabulary.
        text: Original query text.
        confidence: Probability of the predicted sentiment.

    Returns:
        "High", "Medium" or "Low".
    """
    lowered = text.lower()
    if any(keyword in lowered for keyword in URGENCY_KEYWORDS):
        return "High"
    if confidence >= SENTIMENT_URGENCY_MIN_CONFIDENCE:
        return SENTIMENT_TO_URGENCY.get(sentiment, "Low")
    if any(keyword in lowered for keyword in MEDIUM_URGENCY_KEYWORDS):
        return "Medium"
    return "Low"


# ==========================================
# Training
# ==========================================


def _train_intent(tickets: pd.DataFrame, qa_pairs: list) -> dict:
    """Compare intent candidates, fit the best and return bundle + metrics."""
    texts = tickets["query_text"]
    labels = tickets["category"].map(config.INTENT_LABEL_MAP)
    if labels.isna().any():
        unknown = sorted(tickets.loc[labels.isna(), "category"].unique())
        raise ValueError(f"Unmapped ticket categories: {unknown}")

    qa_texts = [pair["question"] for pair in qa_pairs]
    qa_labels = [
        QA_CATEGORY_MAP.get(pair["category"], GENERAL_LABEL)
        for pair in qa_pairs
    ]
    threshold = config.GENERAL_INTENT_THRESHOLD

    rows, cv_results = [], {}
    for name, pipeline in build_candidates().items():
        grouped = cross_validate_text_model(
            pipeline, texts, labels, grouped=True
        )
        naive = cross_validate_text_model(
            pipeline, texts, labels, grouped=False
        )
        fitted = clone(pipeline).fit(texts, labels)
        qa_pred = fitted.predict(qa_texts)
        qa_fallback = apply_general_fallback(
            fitted.predict_proba(qa_texts), list(fitted.classes_), threshold
        )
        cv_results[name] = grouped
        rows.append(
            {
                "model": name,
                "grouped_cv_accuracy": round(grouped["accuracy"], 4),
                "grouped_cv_macro_f1": round(grouped["macro_f1"], 4),
                "grouped_cv_macro_f1_std": round(grouped["macro_f1_std"], 4),
                "naive_cv_accuracy": round(naive["accuracy"], 4),
                "naive_cv_macro_f1": round(naive["macro_f1"], 4),
                "qa_accuracy": round(accuracy_score(qa_labels, qa_pred), 4),
                "qa_accuracy_with_general_fallback": round(
                    accuracy_score(qa_labels, qa_fallback), 4
                ),
            }
        )

    comparison = pd.DataFrame(rows).sort_values(
        ["grouped_cv_macro_f1", "qa_accuracy"], ascending=False
    )
    best_name = comparison.iloc[0]["model"]
    best_model = clone(build_candidates()[best_name]).fit(texts, labels)
    classes = list(best_model.classes_)

    qa_proba = best_model.predict_proba(qa_texts)
    qa_pred = [classes[i] for i in qa_proba.argmax(axis=1)]
    qa_fallback = apply_general_fallback(qa_proba, classes, threshold)
    oof = cv_results[best_name]["oof_predictions"]

    probe_proba = best_model.predict_proba(GENERAL_PROBE_QUERIES)
    probe_rows = [
        {
            "text": text,
            "top_label": classes[int(np.argmax(row))],
            "top_probability": round(float(np.max(row)), 4),
        }
        for text, row in zip(GENERAL_PROBE_QUERIES, probe_proba)
    ]
    threshold_sweep = []
    for candidate in THRESHOLD_SWEEP:
        qa_candidate = apply_general_fallback(qa_proba, classes, candidate)
        threshold_sweep.append(
            {
                "threshold": candidate,
                "qa_accuracy_with_fallback": round(
                    accuracy_score(qa_labels, qa_candidate), 4
                ),
                "general_probe_recall": round(
                    float((probe_proba.max(axis=1) < candidate).mean()), 4
                ),
            }
        )

    metrics = {
        "selected_model": best_name,
        "selection_rule": "highest grouped-CV macro-F1, then QA accuracy",
        "cv_scheme": f"StratifiedGroupKFold(n_splits={N_SPLITS}) grouped by "
        "query_text (66 unique texts in 200 tickets)",
        "cv_accuracy": round(cv_results[best_name]["accuracy"], 4),
        "cv_macro_f1": round(cv_results[best_name]["macro_f1"], 4),
        "cv_macro_f1_std": round(cv_results[best_name]["macro_f1_std"], 4),
        "naive_cv_accuracy": float(comparison.iloc[0]["naive_cv_accuracy"]),
        "cv_classification_report": classification_report(
            labels, oof, output_dict=True, zero_division=0
        ),
        "external_qa_n": len(qa_pairs),
        "external_qa_accuracy": round(accuracy_score(qa_labels, qa_pred), 4),
        "external_qa_accuracy_with_general_fallback": round(
            accuracy_score(qa_labels, qa_fallback), 4
        ),
        "general_threshold": threshold,
        "qa_top_probability": {
            "min": round(float(qa_proba.max(axis=1).min()), 4),
            "median": round(float(np.median(qa_proba.max(axis=1))), 4),
        },
        "qa_predictions": [
            {
                "id": pair["id"],
                "expected": expected,
                "predicted": predicted,
                "with_fallback": fallback,
                "top_probability": round(float(row.max()), 4),
            }
            for pair, expected, predicted, fallback, row in zip(
                qa_pairs, qa_labels, qa_pred, qa_fallback, qa_proba
            )
        ],
        "general_probe": probe_rows,
        "threshold_sweep": threshold_sweep,
        "classes": classes,
    }

    bundle = {
        "pipeline": best_model,
        "classes": classes,
        "model_name": best_name,
        "general_threshold": threshold,
    }
    return {
        "bundle": bundle,
        "metrics": metrics,
        "comparison": comparison,
        "oof": oof,
        "labels": labels,
    }


def _train_sentiment(tickets: pd.DataFrame) -> dict:
    """Fit the sentiment model and compare it with a majority baseline."""
    texts = tickets["query_text"]
    labels = tickets["sentiment"].astype(str)

    candidates = {
        "majority_class_baseline": DummyClassifier(strategy="most_frequent"),
        "tfidf_word_logreg": build_candidates()["tfidf_word_logreg"],
        "tfidf_word_char_logreg": build_candidates()["tfidf_word_char_logreg"],
    }
    results = {}
    for name, pipeline in candidates.items():
        results[name] = {
            "grouped": cross_validate_text_model(
                pipeline, texts, labels, True
            ),
            "naive": cross_validate_text_model(pipeline, texts, labels, False),
        }

    best_name = max(
        (name for name in results if name != "majority_class_baseline"),
        key=lambda name: results[name]["grouped"]["macro_f1"],
    )
    best_model = clone(candidates[best_name]).fit(texts, labels)

    # How consistent are the labels? Share of texts whose duplicates carry
    # more than one sentiment label.
    per_text = tickets.groupby(tickets["query_text"].str.lower())["sentiment"]
    repeated = per_text.size() > 1
    inconsistent = float((per_text.nunique()[repeated] > 1).mean())

    metrics = {
        "selected_model": best_name,
        "cv_scheme": f"StratifiedGroupKFold(n_splits={N_SPLITS}) grouped by "
        "query_text",
        "cv_accuracy": round(results[best_name]["grouped"]["accuracy"], 4),
        "cv_macro_f1": round(results[best_name]["grouped"]["macro_f1"], 4),
        "naive_cv_accuracy": round(results[best_name]["naive"]["accuracy"], 4),
        "naive_cv_macro_f1": round(results[best_name]["naive"]["macro_f1"], 4),
        "chance_accuracy_majority_class": round(
            results["majority_class_baseline"]["grouped"]["accuracy"], 4
        ),
        "comparison": {
            name: {
                "grouped_cv_accuracy": round(r["grouped"]["accuracy"], 4),
                "grouped_cv_macro_f1": round(r["grouped"]["macro_f1"], 4),
                "naive_cv_accuracy": round(r["naive"]["accuracy"], 4),
            }
            for name, r in results.items()
        },
        "cv_classification_report": classification_report(
            labels,
            results[best_name]["grouped"]["oof_predictions"],
            output_dict=True,
            zero_division=0,
        ),
        "repeated_texts_with_conflicting_sentiment": round(inconsistent, 4),
        "external_qa_accuracy": None,
        "external_qa_note": "QA pairs have no sentiment labels.",
        "urgency_mapping": SENTIMENT_TO_URGENCY,
        "urgency_keywords_high": URGENCY_KEYWORDS,
        "urgency_keywords_medium": MEDIUM_URGENCY_KEYWORDS,
        "sentiment_urgency_min_confidence": SENTIMENT_URGENCY_MIN_CONFIDENCE,
        "limitation": (
            "Sentiment labels are assigned independently of the templated "
            "query text (the same sentence appears with different "
            "sentiments), so text-only models cannot learn them reliably. "
            "Treat predicted sentiment as indicative only; urgency also uses "
            "explicit keyword cues."
        ),
    }
    bundle = {
        "pipeline": best_model,
        "classes": list(best_model.classes_),
        "model_name": best_name,
    }
    return {"bundle": bundle, "metrics": metrics}


def train_models(
    reports_dir: Path = config.REPORTS_DIR,
    intent_path: Path = config.INTENT_MODEL_PATH,
    sentiment_path: Path = config.SENTIMENT_MODEL_PATH,
) -> dict:
    """Train, evaluate and save the intent and sentiment models.

    Writes the two joblib artifacts plus intent_metrics.json,
    sentiment_metrics.json, intent_baseline.csv and
    intent_confusion_matrix.png.

    Returns:
        Dict with the intent and sentiment metric dictionaries.
    """
    tickets = load_tickets()
    qa_pairs = load_qa_pairs()

    intent = _train_intent(tickets, qa_pairs)
    sentiment = _train_sentiment(tickets)

    reports_dir = Path(reports_dir)
    try:
        Path(intent_path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(intent["bundle"], intent_path)
        joblib.dump(sentiment["bundle"], sentiment_path)
        intent["comparison"].to_csv(
            reports_dir / "intent_baseline.csv", index=False
        )
        _write_json(intent["metrics"], reports_dir / "intent_metrics.json")
        _write_json(
            sentiment["metrics"], reports_dir / "sentiment_metrics.json"
        )
        save_confusion_matrix(
            intent["labels"],
            intent["oof"],
            intent["metrics"]["classes"],
            "Intent - grouped 5-fold CV (out-of-fold)",
            reports_dir / "intent_confusion_matrix.png",
        )
    except OSError as error:
        raise OSError(f"Could not write model outputs: {error}") from error

    return {"intent": intent["metrics"], "sentiment": sentiment["metrics"]}


# ==========================================
# Inference
# ==========================================


class QueryClassifier:
    """Predict intent, sentiment and urgency for a customer query.

    Args:
        intent_model_path: Path to the intent joblib bundle.
        sentiment_model_path: Path to the sentiment joblib bundle.
        general_threshold: Top-class probability below which the intent is
            reported as "General".

    Raises:
        FileNotFoundError: If either artifact is missing (run
            ``python -m src.baseline`` first).
    """

    def __init__(
        self,
        intent_model_path: Path = config.INTENT_MODEL_PATH,
        sentiment_model_path: Path = config.SENTIMENT_MODEL_PATH,
        general_threshold: float = config.GENERAL_INTENT_THRESHOLD,
    ):
        self.intent_bundle = self._load(intent_model_path)
        self.sentiment_bundle = self._load(sentiment_model_path)
        self.general_threshold = general_threshold

    @staticmethod
    def _load(path: Path) -> dict:
        """Load a joblib bundle, raising a helpful error if it is absent."""
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(
                f"Model artifact not found: {path}. "
                "Train it with: python -m src.baseline"
            )
        try:
            bundle = joblib.load(path)
        except Exception as error:  # corrupted or incompatible pickle
            raise RuntimeError(
                f"Could not load model artifact {path}: {error}"
            ) from error
        if not isinstance(bundle, dict) or "pipeline" not in bundle:
            raise RuntimeError(f"Unexpected artifact format in {path}.")
        return bundle

    def predict(self, text: str) -> dict:
        """Classify one query.

        Args:
            text: Customer query.

        Returns:
            Dict with intent, intent_confidence, intent_probabilities
            (one entry per trained intent label), sentiment,
            sentiment_confidence and urgency.

        Raises:
            ValueError: If ``text`` is empty.
        """
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Query text must be a non-empty string.")
        clean_text = re.sub(r"\s+", " ", text).strip()

        intent_model = self.intent_bundle["pipeline"]
        intent_proba = intent_model.predict_proba([clean_text])[0]
        intent_classes = list(intent_model.classes_)
        best = int(np.argmax(intent_proba))
        confidence = float(intent_proba[best])
        intent = (
            intent_classes[best]
            if confidence >= self.general_threshold
            else GENERAL_LABEL
        )

        sentiment_model = self.sentiment_bundle["pipeline"]
        sentiment_proba = sentiment_model.predict_proba([clean_text])[0]
        sentiment_best = int(np.argmax(sentiment_proba))
        sentiment = str(sentiment_model.classes_[sentiment_best])
        sentiment_confidence = float(sentiment_proba[sentiment_best])

        return {
            "intent": intent,
            "intent_confidence": round(confidence, 4),
            "intent_probabilities": {
                label: round(float(prob), 4)
                for label, prob in zip(intent_classes, intent_proba)
            },
            "sentiment": sentiment,
            "sentiment_confidence": round(sentiment_confidence, 4),
            "urgency": urgency_from_sentiment(
                sentiment, clean_text, sentiment_confidence
            ),
        }


def main() -> None:
    """Command-line entry point: train models and print headline metrics."""
    try:
        results = train_models()
    except (FileNotFoundError, ValueError, OSError) as error:
        raise SystemExit(f"Training failed: {error}") from error
    intent, sentiment = results["intent"], results["sentiment"]
    print(f"Intent model: {intent['selected_model']}")
    print(
        f"  grouped CV accuracy {intent['cv_accuracy']:.3f}, "
        f"macro-F1 {intent['cv_macro_f1']:.3f}"
    )
    print(
        f"  external QA accuracy {intent['external_qa_accuracy']:.3f} "
        f"(with General fallback "
        f"{intent['external_qa_accuracy_with_general_fallback']:.3f})"
    )
    print(f"Sentiment model: {sentiment['selected_model']}")
    print(
        f"  grouped CV accuracy {sentiment['cv_accuracy']:.3f}, "
        f"macro-F1 {sentiment['cv_macro_f1']:.3f} "
        f"(majority baseline "
        f"{sentiment['chance_accuracy_majority_class']:.3f})"
    )
    print(f"Artifacts saved to {config.ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()

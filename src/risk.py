"""Risk classification: rule-based query risk and an ML fraud model.

Two independent components live here:

1. ``assess_query_risk`` - transparent rules that turn (intent, urgency,
   text) into a High / Medium / Low risk level with plain-English reasons.
2. ``TransactionRiskModel`` - a scikit-learn pipeline trained on
   ``data/raw/02_transactions.csv`` that returns a fraud probability, a risk
   band and human-readable risk factors.

Leakage decision (notebook 01, section 3.3): ``fraud_reason`` reveals the
label and is never used. City, merchant name/category, transaction type,
``is_international``, ``geo_anomaly_flag``, ``velocity_flag`` and
``high_amount_flag`` separate the classes perfectly in this synthetic data
(shortcut features). The deployed model therefore uses amount and time
features only; the shortcut features are evaluated in controlled experiments
(reported, not deployed) and a few of them are kept as transparent rule
overlays that can raise - never lower - the risk level.

Usage:
    python -m src.risk    # train, evaluate and save the fraud model
"""

import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    StandardScaler,
)

from src import config
from src.data import load_transactions

# ==========================================
# Part 1 - Rule-based query risk
# ==========================================

# Starting risk for each intent, calibrated on the labelled data: most Loan
# and Account Access tickets (and QA pairs) are labelled Low, most KYC
# tickets Medium. Keyword escalation and the urgency bump still raise them.
INTENT_BASE_RISK = {
    "Fraud": "High",
    "KYC": "Medium",
    "Loan": "Low",
    "Account Access": "Low",
    "General": "Low",
}

# The original design ("every sensitive intent is Medium"), kept so the
# agreement of both options can be reported side by side.
SENSITIVE_MEDIUM_BASE_RISK = {
    **INTENT_BASE_RISK,
    "Loan": "Medium",
    "Account Access": "Medium",
}

# Phrases that describe an active security incident or hardship -> High.
HIGH_RISK_KEYWORDS = {
    "unauthorized": "mentions an unauthorized transaction",
    "unauthorised": "mentions an unauthorised transaction",
    "didn't make": "reports a transaction the customer did not make",
    "did not make": "reports a transaction the customer did not make",
    "not made by me": "reports a transaction the customer did not make",
    "don't recognize": "reports transactions the customer does not recognise",
    "don't recognise": "reports transactions the customer does not recognise",
    "without my knowledge": (
        "reports account use without the customer's knowledge"
    ),
    "without my consent": "reports account use without the customer's consent",
    "without my permission": "reports account use without permission",
    "someone used": "reports that someone else used the account or card",
    "otp": "involves a one-time password (OTP)",
    "cvv": "involves card CVV details",
    "hacked": "says the account was hacked",
    "stolen": "mentions a stolen card or credentials",
    "lost card": "mentions a lost card",
    "lost my card": "mentions a lost card",
    "phishing": "mentions phishing",
    "scam": "mentions a scam",
    "claiming to be from the bank": "describes a possible impersonation call",
    "lost my job": "describes financial hardship (job loss)",
    "job loss": "describes financial hardship (job loss)",
}

# A query that opens like this is usually a request for information rather
# than a report of a problem.
INFORMATIONAL_PATTERN = re.compile(
    r"^\s*(what|how|when|which|where|who|can i|could i|do i|does|is there|"
    r"are there|is it|tell me)\b",
    re.IGNORECASE,
)

_RISK_ORDER = {"Low": 0, "Medium": 1, "High": 2}
_RISK_NAMES = {value: key for key, value in _RISK_ORDER.items()}


def _raise_to(level: str, minimum: str) -> str:
    """Return the higher of two risk levels."""
    return _RISK_NAMES[max(_RISK_ORDER[level], _RISK_ORDER[minimum])]


def _lower_one(level: str) -> str:
    """Return the risk level one step below ``level`` (floor at Low)."""
    return _RISK_NAMES[max(_RISK_ORDER[level] - 1, 0)]


def assess_query_risk(
    intent: str, urgency: str, text: str, base_risk: dict = None
) -> dict:
    """Assign a risk level to a customer query using transparent rules.

    Rules, applied in order:
      1. Start from the intent's base level (INTENT_BASE_RISK).
      2. If the text has no incident keyword and reads like an information
         request ("How long...", "What documents..."), lower the level by
         one step. A Fraud intent without an incident keyword (e.g. a
         general question about the fraud process) is also lowered to Medium.
      3. Any incident keyword (OTP, unauthorized, stolen, ...) -> High.
      4. High urgency raises Low to Medium.

    Args:
        intent: One of config.INTENT_LABELS (unknown values are treated as
            "General").
        urgency: "High", "Medium" or "Low".
        text: The customer's query.
        base_risk: Optional intent -> starting level map (defaults to
            INTENT_BASE_RISK).

    Returns:
        {"risk_level": "High"|"Medium"|"Low", "reasons": [str, ...]}
    """
    text = text if isinstance(text, str) else ""
    lowered = text.lower()
    base_risk = base_risk or INTENT_BASE_RISK
    if intent not in base_risk:
        intent = "General"

    level = base_risk[intent]
    reasons = [f"{intent} queries start at {level} risk."]

    matched = [
        reason
        for keyword, reason in HIGH_RISK_KEYWORDS.items()
        if re.search(r"\b" + re.escape(keyword) + r"\b", lowered)
    ]
    matched = list(dict.fromkeys(matched))  # de-duplicate, keep order

    if not matched:
        if intent == "Fraud":
            level = "Medium"
            reasons.append(
                "No specific incident (e.g. unauthorized debit, OTP misuse) "
                "is described, so risk is lowered to Medium."
            )
        elif level != "Low" and INFORMATIONAL_PATTERN.match(text):
            level = _lower_one(level)
            reasons.append(
                f"The query is an information request, so risk is lowered "
                f"to {level}."
            )

    if matched:
        level = "High"
        reasons.append(
            "Escalated to High: the query " + "; ".join(matched) + "."
        )

    if urgency == "High" and level == "Low":
        level = "Medium"
        reasons.append(
            "The customer's urgency is High, so risk is raised " "to Medium."
        )

    return {"risk_level": level, "reasons": reasons}


# ==========================================
# Part 2 - Transaction fraud model
# ==========================================

DAYS_OF_WEEK = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]

NIGHT_HOURS = range(0, 6)

# Raw columns the deployed model reads.
MODEL_INPUT_COLUMNS = ["amount_inr", "hour_of_day", "day_of_week"]

# Columns created by engineer_features.
NUMERIC_FEATURES = ["log_amount", "hour_of_day", "is_night", "is_weekend"]
CATEGORICAL_FEATURES = ["day_of_week"]

# Shortcut features used only in the controlled leakage experiments.
SHORTCUT_CATEGORICALS = [
    "transaction_type",
    "merchant_category",
    "merchant_name",
    "city",
    "is_international",
    "velocity_flag",
    "geo_anomaly_flag",
    "high_amount_flag",
]

# Optional form fields used only by the transparent rule overlay.
OVERLAY_TRANSACTION_TYPES = {"ATM", "Card-Not-Present", "NEFT"}

# Risk bands: High at/above the decision threshold, Medium at/above this
# fraction of it, otherwise Low.
MEDIUM_BAND_FRACTION = 0.5

# Threshold chosen to maximise F2 (recall weighted twice as much as
# precision) on out-of-fold training predictions.
THRESHOLD_BETA = 2.0

DEFAULT_FIELD_CHOICES = {
    "day_of_week": DAYS_OF_WEEK,
    "transaction_type": [
        "ATM",
        "Card-Not-Present",
        "Credit Card",
        "Debit Card",
        "NEFT",
        "Net Banking",
        "UPI",
    ],
    "is_international": ["No", "Yes"],
    "velocity_flag": ["No", "Yes"],
}


def _field_choices() -> dict:
    """Read dropdown choices from the transactions file (or defaults)."""
    try:
        frame = load_transactions()
    except (FileNotFoundError, ValueError):
        return DEFAULT_FIELD_CHOICES
    choices = {}
    for field, default in DEFAULT_FIELD_CHOICES.items():
        values = sorted(frame[field].dropna().astype(str).unique())
        if field == "day_of_week":
            values = [day for day in DAYS_OF_WEEK if day in values]
        choices[field] = values or default
    return choices


_CHOICES = _field_choices()

# (field, type, choices-or-None) for a UI form. The first three feed the model;
# the last three are optional and only drive the rule overlay.
TRANSACTION_INPUT_FIELDS = [
    ("amount_inr", "float", None),
    ("hour_of_day", "int", list(range(24))),
    ("day_of_week", "str", _CHOICES["day_of_week"]),
    ("transaction_type", "str", _CHOICES["transaction_type"]),
    ("is_international", "str", _CHOICES["is_international"]),
    ("velocity_flag", "str", _CHOICES["velocity_flag"]),
]


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add model features derived from amount and time.

    Adds ``log_amount`` (log1p of amount), ``is_night`` (hour 0-5) and
    ``is_weekend``. Other columns are passed through unchanged.
    """
    frame = frame.copy()
    frame["log_amount"] = np.log1p(frame["amount_inr"].astype(float))
    frame["is_night"] = (
        frame["hour_of_day"].astype(int).isin(NIGHT_HOURS).astype(int)
    )
    frame["is_weekend"] = (
        frame["day_of_week"].isin(["Saturday", "Sunday"]).astype(int)
    )
    return frame


def build_fraud_pipeline(estimator, categorical=None, scale=True) -> Pipeline:
    """Build feature engineering + one-hot/scaling + ``estimator`` pipeline.

    Args:
        estimator: Unfitted sklearn classifier.
        categorical: Categorical columns to one-hot encode (defaults to the
            deployed set).
        scale: Standardise numeric features (needed for LogisticRegression).
    """
    categorical = list(categorical or CATEGORICAL_FEATURES)
    numeric_step = StandardScaler() if scale else "passthrough"
    preprocess = ColumnTransformer(
        [
            ("numeric", numeric_step, NUMERIC_FEATURES),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical,
            ),
        ]
    )
    return Pipeline(
        [
            ("features", FunctionTransformer(engineer_features)),
            ("preprocess", preprocess),
            ("model", estimator),
        ]
    )


def fraud_candidates() -> dict:
    """Return the candidate estimators (name -> (estimator, needs_scaling))."""
    random_state = config.RANDOM_STATE
    return {
        "logistic_regression_balanced": (
            LogisticRegression(
                class_weight="balanced",
                max_iter=2000,
                random_state=random_state,
            ),
            True,
        ),
        "random_forest_balanced": (
            RandomForestClassifier(
                n_estimators=300,
                min_samples_leaf=5,
                class_weight="balanced",
                n_jobs=-1,
                random_state=random_state,
            ),
            False,
        ),
        "gradient_boosting": (
            GradientBoostingClassifier(random_state=random_state),
            False,
        ),
    }


def choose_threshold(
    y_true, probabilities, beta: float = THRESHOLD_BETA
) -> float:
    """Return the probability cut-off that maximises the F-beta score."""
    best_threshold, best_score = 0.5, -1.0
    for threshold in np.arange(0.05, 0.951, 0.01):
        predicted = (probabilities >= threshold).astype(int)
        score = fbeta_score(y_true, predicted, beta=beta, zero_division=0)
        if score > best_score:
            best_threshold, best_score = float(threshold), score
    return round(best_threshold, 2)


def _classification_scores(y_true, probabilities, threshold) -> dict:
    """ROC-AUC, PR-AUC and thresholded precision / recall / F1."""
    predicted = (probabilities >= threshold).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, probabilities)), 4),
        "pr_auc": round(
            float(average_precision_score(y_true, probabilities)), 4
        ),
        "precision": round(
            float(precision_score(y_true, predicted, zero_division=0)), 4
        ),
        "recall": round(
            float(recall_score(y_true, predicted, zero_division=0)), 4
        ),
        "f1": round(float(f1_score(y_true, predicted, zero_division=0)), 4),
    }


def _risk_profile(transactions: pd.DataFrame) -> dict:
    """Statistics used to write human-readable risk factors."""
    legit = transactions[transactions["fraud_label"] == 0]
    night = transactions["hour_of_day"].isin(NIGHT_HOURS)
    return {
        "overall_fraud_rate": float(transactions["fraud_label"].mean()),
        "night_fraud_rate": float(
            transactions.loc[night, "fraud_label"].mean()
        ),
        "legit_amount_p95": float(legit["amount_inr"].quantile(0.95)),
        "legit_amount_max": float(legit["amount_inr"].max()),
        "legit_amount_median": float(legit["amount_inr"].median()),
    }


def train_fraud_model(
    model_path: Path = config.FRAUD_MODEL_PATH,
    reports_dir: Path = config.REPORTS_DIR,
) -> dict:
    """Train, compare and save the transaction fraud model.

    Steps: stratified 75/25 split; 5-fold CV on the training part for every
    candidate (deployed amount+time features); controlled experiments that
    add shortcut features; threshold chosen by F2 on out-of-fold
    predictions; final hold-out evaluation; artifacts and reports written.

    Returns:
        The metrics dictionary that is also saved to fraud_metrics.json.
    """
    transactions = load_transactions()
    features = transactions.drop(
        columns=["fraud_label", "fraud_reason"], errors="ignore"
    )
    labels = transactions["fraud_label"]
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=0.25,
        stratify=labels,
        random_state=config.RANDOM_STATE,
    )
    folds = StratifiedKFold(
        n_splits=5, shuffle=True, random_state=config.RANDOM_STATE
    )

    rows, oof_by_model = [], {}
    experiments = {
        "amount_time (deployed)": CATEGORICAL_FEATURES,
        "amount_time + shortcut features (experiment)": CATEGORICAL_FEATURES
        + SHORTCUT_CATEGORICALS,
    }
    for feature_set, categorical in experiments.items():
        for name, (estimator, scale) in fraud_candidates().items():
            pipeline = build_fraud_pipeline(
                clone(estimator), categorical, scale
            )
            oof = cross_val_predict(
                pipeline, x_train, y_train, cv=folds, method="predict_proba"
            )[:, 1]
            threshold = choose_threshold(y_train, oof)
            scores = _classification_scores(y_train, oof, threshold)
            rows.append(
                {
                    "feature_set": feature_set,
                    "model": name,
                    "cv_threshold_f2": threshold,
                    **{f"cv_{key}": value for key, value in scores.items()},
                }
            )
            if feature_set.endswith("(deployed)"):
                oof_by_model[name] = (oof, threshold)

    comparison = pd.DataFrame(rows)
    deployed = comparison[comparison["feature_set"].str.endswith("(deployed)")]
    best_row = deployed.sort_values(
        ["cv_pr_auc", "cv_recall"], ascending=False
    ).iloc[0]
    best_name = best_row["model"]
    threshold = float(best_row["cv_threshold_f2"])

    estimator, scale = fraud_candidates()[best_name]
    final_pipeline = build_fraud_pipeline(
        estimator, CATEGORICAL_FEATURES, scale
    )
    final_pipeline.fit(x_train, y_train)
    test_proba = final_pipeline.predict_proba(x_test)[:, 1]
    test_scores = _classification_scores(y_test, test_proba, threshold)
    test_pred = (test_proba >= threshold).astype(int)

    # Simple amount rule from the notebook, for comparison.
    rule_pred = (x_test["amount_inr"] >= 15000).astype(int)
    rule_scores = {
        "precision": round(float(precision_score(y_test, rule_pred)), 4),
        "recall": round(float(recall_score(y_test, rule_pred)), 4),
        "f1": round(float(f1_score(y_test, rule_pred)), 4),
    }

    # Refit on all data for deployment (threshold stays as chosen on CV).
    deploy_pipeline = build_fraud_pipeline(
        estimator, CATEGORICAL_FEATURES, scale
    )
    deploy_pipeline.fit(features, labels)

    profile = _risk_profile(transactions)
    bundle = {
        "pipeline": deploy_pipeline,
        "model_name": best_name,
        "threshold": threshold,
        "medium_threshold": round(threshold * MEDIUM_BAND_FRACTION, 4),
        "profile": profile,
        "input_columns": MODEL_INPUT_COLUMNS,
    }

    matrix = confusion_matrix(y_test, test_pred, labels=[0, 1])
    metrics = {
        "selected_model": best_name,
        "selection_rule": "highest 5-fold CV PR-AUC on deployed features",
        "deployed_features": MODEL_INPUT_COLUMNS
        + ["derived: log_amount, " "is_night, is_weekend"],
        "excluded_features": {
            "fraud_reason": "target leakage (describes the recorded outcome)",
            "shortcut_features": SHORTCUT_CATEGORICALS,
            "shortcut_reason": "perfect class separation in synthetic data "
            "(notebook 01 section 3.3); evaluated in a "
            "controlled experiment only",
            "identifiers": ["transaction_id", "account_id", "timestamp"],
        },
        "decision_threshold": threshold,
        "threshold_rule": f"maximise F{THRESHOLD_BETA:g} (recall-weighted) "
        "on out-of-fold training predictions",
        "risk_bands": {
            "High": f"probability >= {threshold}",
            "Medium": f"{bundle['medium_threshold']} <= probability < "
            f"{threshold}",
            "Low": f"probability < {bundle['medium_threshold']}",
            "overlay": "international, velocity flag or ATM/Card-Not-Present/"
            "NEFT type raises Low to Medium",
        },
        "cv": {
            key.replace("cv_", ""): value
            for key, value in best_row.items()
            if key.startswith("cv_")
        },
        "test": test_scores,
        "test_size": int(len(y_test)),
        "test_confusion_matrix": {
            "tn": int(matrix[0, 0]),
            "fp": int(matrix[0, 1]),
            "fn": int(matrix[1, 0]),
            "tp": int(matrix[1, 1]),
        },
        "amount_rule_15000_test": rule_scores,
        "shortcut_experiment_best_cv_roc_auc": float(
            comparison[~comparison["feature_set"].str.endswith("(deployed)")][
                "cv_roc_auc"
            ].max()
        ),
        "profile": {key: round(value, 4) for key, value in profile.items()},
        "limitation": "Synthetic data with artificial thresholds (all amounts "
        ">= 15,000 are fraud); results will not transfer "
        "directly to real transactions.",
    }

    try:
        Path(model_path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, model_path)
        reports_dir = Path(reports_dir)
        reports_dir.mkdir(parents=True, exist_ok=True)
        comparison.to_csv(
            reports_dir / "fraud_model_comparison.csv", index=False
        )
        with open(
            reports_dir / "fraud_metrics.json", "w", encoding="utf-8"
        ) as handle:
            json.dump(metrics, handle, indent=2)
        _save_fraud_confusion_matrix(
            matrix, threshold, reports_dir / "fraud_confusion_matrix.png"
        )
    except OSError as error:
        raise OSError(
            f"Could not write fraud model outputs: {error}"
        ) from error
    return metrics


def _save_fraud_confusion_matrix(matrix, threshold, path: Path) -> None:
    """Save the hold-out confusion matrix as a PNG (Agg backend)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = ["Legitimate", "Fraud"]
    figure, axis = plt.subplots(figsize=(5, 4))
    axis.imshow(matrix, cmap="YlOrBr")
    axis.set_xticks([0, 1], labels=names)
    axis.set_yticks([0, 1], labels=names)
    axis.set_xlabel("Predicted")
    axis.set_ylabel("Actual")
    axis.set_title(f"Fraud model - hold-out (threshold {threshold})")
    for row in range(2):
        for col in range(2):
            colour = (
                "white" if matrix[row, col] > matrix.max() / 2 else "black"
            )
            axis.text(
                col,
                row,
                int(matrix[row, col]),
                ha="center",
                va="center",
                color=colour,
            )
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


class TransactionRiskModel:
    """Score a single transaction for fraud risk.

    Args:
        model_path: Path to the joblib bundle written by ``train_fraud_model``.

    Raises:
        FileNotFoundError: If the artifact is missing (run
            ``python -m src.risk`` first).
    """

    def __init__(self, model_path: Path = config.FRAUD_MODEL_PATH):
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Fraud model artifact not found: {model_path}. "
                "Train it with: python -m src.risk"
            )
        try:
            self.bundle = joblib.load(model_path)
        except Exception as error:  # corrupted or incompatible pickle
            raise RuntimeError(
                f"Could not load fraud model {model_path}: {error}"
            ) from error
        self.pipeline = self.bundle["pipeline"]
        self.threshold = self.bundle["threshold"]
        self.medium_threshold = self.bundle["medium_threshold"]
        self.profile = self.bundle["profile"]

    @staticmethod
    def _validate(transaction: dict) -> dict:
        """Check and normalise input fields; raise ValueError if invalid."""
        if not isinstance(transaction, dict):
            raise ValueError("Transaction must be a dictionary.")
        missing = [
            field
            for field in MODEL_INPUT_COLUMNS
            if transaction.get(field) in (None, "")
        ]
        if missing:
            raise ValueError(f"Transaction is missing fields: {missing}")
        try:
            amount = float(transaction["amount_inr"])
            hour = int(transaction["hour_of_day"])
        except (TypeError, ValueError) as error:
            raise ValueError(
                "amount_inr must be a number and hour_of_day an integer."
            ) from error
        if amount < 0:
            raise ValueError("amount_inr cannot be negative.")
        if not 0 <= hour <= 23:
            raise ValueError("hour_of_day must be between 0 and 23.")
        day = str(transaction["day_of_week"]).strip().title()
        if day not in DAYS_OF_WEEK:
            raise ValueError(f"day_of_week must be one of {DAYS_OF_WEEK}.")
        clean = dict(transaction)
        clean.update(
            {"amount_inr": amount, "hour_of_day": hour, "day_of_week": day}
        )
        return clean

    def _band(self, probability: float) -> str:
        """Map a probability to High / Medium / Low."""
        if probability >= self.threshold:
            return "High"
        if probability >= self.medium_threshold:
            return "Medium"
        return "Low"

    def _factors(self, transaction: dict) -> tuple:
        """Return (model-feature factors, overlay factors) as plain English."""
        profile = self.profile
        amount = transaction["amount_inr"]
        hour = transaction["hour_of_day"]
        model_factors, overlay = [], []

        if amount > profile["legit_amount_max"]:
            model_factors.append(
                f"Amount ₹{amount:,.0f} is above every legitimate amount in "
                f"the training data (max ₹{profile['legit_amount_max']:,.0f})."
            )
        elif amount > profile["legit_amount_p95"]:
            model_factors.append(
                f"Amount ₹{amount:,.0f} is higher than 95% of legitimate "
                f"transactions (₹{profile['legit_amount_p95']:,.0f})."
            )
        if hour in NIGHT_HOURS:
            model_factors.append(
                f"Late-night transaction ({hour:02d}:00); night-time fraud "
                f"rate is {profile['night_fraud_rate']:.0%} vs "
                f"{profile['overall_fraud_rate']:.0%} overall."
            )

        if str(transaction.get("is_international", "No")).title() == "Yes":
            overlay.append(
                "International transaction (bank rule: verify "
                "with the customer)."
            )
        if str(transaction.get("velocity_flag", "No")).title() == "Yes":
            overlay.append(
                "Several transactions in a short time (velocity " "flag)."
            )
        if transaction.get("transaction_type") in OVERLAY_TRANSACTION_TYPES:
            overlay.append(
                f"{transaction['transaction_type']} transactions "
                "carry higher fraud exposure (bank rule)."
            )
        return model_factors, overlay

    def predict(self, transaction: dict) -> dict:
        """Score one transaction.

        Args:
            transaction: Dict with amount_inr, hour_of_day, day_of_week and
                optionally transaction_type, is_international, velocity_flag.

        Returns:
            {"fraud_probability": float, "risk_level": "High"|"Medium"|"Low",
             "top_factors": [str, ...]}

        Raises:
            ValueError: If required fields are missing or invalid.
        """
        clean = self._validate(transaction)
        frame = pd.DataFrame(
            [{column: clean[column] for column in MODEL_INPUT_COLUMNS}]
        )
        probability = float(self.pipeline.predict_proba(frame)[0, 1])
        risk_level = self._band(probability)
        model_factors, overlay = self._factors(clean)
        if overlay:
            risk_level = _raise_to(risk_level, "Medium")
        factors = model_factors + overlay
        if not factors:
            factors = [
                "Amount and time of day are typical of legitimate "
                "transactions."
            ]
        return {
            "fraud_probability": round(probability, 4),
            "risk_level": risk_level,
            "top_factors": factors[:4],
        }


# ==========================================
# Rule agreement report
# ==========================================


def evaluate_query_rules() -> dict:
    """Agreement of assess_query_risk with labelled risk levels.

    Uses the true category as intent and keyword-only urgency (the sentiment
    model is near chance), on both the QA pairs and the ticket file.
    """
    from src.baseline import QA_CATEGORY_MAP, urgency_from_sentiment
    from src.data import load_qa_pairs, load_tickets

    def agreement(rows, base_risk):
        hits = [
            assess_query_risk(
                intent, urgency_from_sentiment("", text, 0.0), text, base_risk
            )["risk_level"]
            == expected
            for intent, text, expected in rows
        ]
        return round(float(np.mean(hits)), 4)

    qa_rows = [
        (
            QA_CATEGORY_MAP.get(pair["category"], "General"),
            pair["question"],
            pair["risk_level"],
        )
        for pair in load_qa_pairs()
    ]
    tickets = load_tickets()
    ticket_rows = list(
        zip(
            tickets["category"].map(config.INTENT_LABEL_MAP),
            tickets["query_text"],
            tickets["risk_level"],
        )
    )
    return {
        "qa_agreement": agreement(qa_rows, INTENT_BASE_RISK),
        "qa_n": len(qa_rows),
        "ticket_agreement": agreement(ticket_rows, INTENT_BASE_RISK),
        "ticket_n": len(ticket_rows),
        "base_risk_used": INTENT_BASE_RISK,
        "alternative_all_sensitive_medium": {
            "qa_agreement": agreement(qa_rows, SENSITIVE_MEDIUM_BASE_RISK),
            "ticket_agreement": agreement(
                ticket_rows, SENSITIVE_MEDIUM_BASE_RISK
            ),
        },
        "note": "Intent = true category, urgency = keyword cues only.",
    }


def main() -> None:
    """Command-line entry point: train the fraud model and report metrics."""
    try:
        metrics = train_fraud_model()
        rules = evaluate_query_rules()
    except (FileNotFoundError, ValueError, OSError) as error:
        raise SystemExit(f"Training failed: {error}") from error
    metrics["query_rule_agreement"] = rules
    with open(
        config.REPORTS_DIR / "fraud_metrics.json", "w", encoding="utf-8"
    ) as handle:
        json.dump(metrics, handle, indent=2)

    test = metrics["test"]
    print(
        f"Fraud model: {metrics['selected_model']} "
        f"(threshold {metrics['decision_threshold']})"
    )
    print(
        f"  hold-out ROC-AUC {test['roc_auc']:.3f}, "
        f"PR-AUC {test['pr_auc']:.3f}, "
        f"recall {test['recall']:.3f}, precision {test['precision']:.3f}, "
        f"F1 {test['f1']:.3f}"
    )
    print(
        f"Query risk rules agreement: QA {rules['qa_agreement']:.0%}, "
        f"tickets {rules['ticket_agreement']:.0%}"
    )


if __name__ == "__main__":
    # Re-import through the package so the pickled pipeline refers to
    # src.risk.engineer_features rather than __main__.engineer_features.
    from src.risk import main as package_main

    package_main()

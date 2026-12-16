"""
Rule-based action layer.

Maps (intent, risk level, evidence coverage) to recommended next
steps for the support agent, following the project guideline:
block card, raise dispute, escalate to the fraud team, request KYC
documents, share loan status / next steps, reset credentials /
unlock account, and refer to a human agent when evidence is missing.

Rules are deliberately transparent so each action has a reason the
agent (and an examiner) can check.
"""


# Canonical action names (also used by src.evaluate_pipeline).
BLOCK_CARD = "Block card"
RAISE_DISPUTE = "Raise dispute"
ESCALATE_FRAUD = "Escalate to fraud team"
REQUEST_KYC_DOCUMENTS = "Request documents (KYC)"
SHARE_LOAN_NEXT_STEPS = "Share loan status/next steps"
RESET_CREDENTIALS = "Reset credentials/unlock account"
REFER_HUMAN = "Refer to human agent"

ALL_ACTIONS = [
    BLOCK_CARD,
    RAISE_DISPUTE,
    ESCALATE_FRAUD,
    REQUEST_KYC_DOCUMENTS,
    SHARE_LOAN_NEXT_STEPS,
    RESET_CREDENTIALS,
    REFER_HUMAN,
]

PRIORITY_ORDER = {"High": 0, "Medium": 1, "Low": 2}


def _action(name, reason, priority):
    """Build one action record."""

    return {"action": name, "reason": reason, "priority": priority}


def _normalize_risk(risk_level):
    """Return High/Medium/Low; unknown values are treated as Medium."""

    if isinstance(risk_level, str) and risk_level.title() in PRIORITY_ORDER:
        return risk_level.title()

    return "Medium"


def _fraud_actions(risk):
    """Fraud: protect funds first, then investigate."""

    if risk == "High":
        return [
            _action(BLOCK_CARD,
                    "Suspected unauthorized activity: stop further losses "
                    "immediately.", "High"),
            _action(ESCALATE_FRAUD,
                    "High-risk fraud report needs investigation by the "
                    "fraud team.", "High"),
            _action(RAISE_DISPUTE,
                    "Start the dispute so the liability and provisional "
                    "credit timelines begin.", "High"),
        ]

    if risk == "Medium":
        return [
            _action(ESCALATE_FRAUD,
                    "Possible fraud: fraud team should review and update "
                    "the customer.", "Medium"),
            _action(RAISE_DISPUTE,
                    "Register a dispute/complaint reference for tracking.",
                    "Medium"),
        ]

    return [
        _action(ESCALATE_FRAUD,
                "Low-risk fraud query: log for fraud monitoring.", "Low"),
    ]


def _kyc_actions(risk):
    """KYC: ask for the right documents; restrictions get priority."""

    return [
        _action(REQUEST_KYC_DOCUMENTS,
                "KYC query: confirm or collect the required documents.",
                risk),
    ]


def _loan_actions(risk):
    """Loan: share status/next steps; hardship cases go to a person."""

    actions = [
        _action(SHARE_LOAN_NEXT_STEPS,
                "Loan query: share eligibility, status or next steps from "
                "the loan policy.", "Medium" if risk == "High" else "Low"),
    ]

    if risk == "High":
        actions.append(
            _action(REFER_HUMAN,
                    "High-risk loan situation (e.g. repayment difficulty) "
                    "needs a relationship manager.", "High")
        )

    return actions


def _account_access_actions(risk):
    """Account access: restore access; possible compromise -> fraud team."""

    actions = [
        _action(RESET_CREDENTIALS,
                "Access problem: guide the customer through a secure "
                "credential reset / unlock.",
                "High" if risk == "High" else "Medium"),
    ]

    if risk == "High":
        actions.append(
            _action(ESCALATE_FRAUD,
                    "High-risk access issue may indicate account "
                    "compromise.", "High")
        )

    return actions


INTENT_RULES = {
    "Fraud": _fraud_actions,
    "KYC": _kyc_actions,
    "Loan": _loan_actions,
    "Account Access": _account_access_actions,
}


def suggest_actions(intent, risk_level, coverage_status):
    """
    Recommend next actions for a customer query.

    Parameters
    ----------
    intent : str
        One of config.INTENT_LABELS (unknown values act as "General").
    risk_level : str
        "High" | "Medium" | "Low".
    coverage_status : str
        SUPPORTED | PARTIALLY_SUPPORTED | INSUFFICIENT_EVIDENCE.

    Returns
    -------
    list[dict]
        [{"action", "reason", "priority"}], de-duplicated and sorted
        High -> Low priority.
    """

    risk = _normalize_risk(risk_level)

    rule = INTENT_RULES.get(intent)

    actions = rule(risk) if rule else []

    if coverage_status == "INSUFFICIENT_EVIDENCE":
        actions.append(
            _action(REFER_HUMAN,
                    "Policy evidence does not answer this query; an "
                    "authorized agent must respond.",
                    "High" if risk == "High" else "Medium")
        )

    elif coverage_status == "PARTIALLY_SUPPORTED":
        actions.append(
            _action(REFER_HUMAN,
                    "Answer is only partly covered by policy; an agent "
                    "should confirm the remaining details.", "Low")
        )

    if not actions:
        actions.append(
            _action(REFER_HUMAN,
                    "General query with no specific workflow.", "Low")
        )

    # Keep the highest-priority entry per action name.
    unique = {}
    for action in actions:
        name = action["action"]
        if (name not in unique
                or PRIORITY_ORDER[action["priority"]]
                < PRIORITY_ORDER[unique[name]["priority"]]):
            unique[name] = action

    return sorted(
        unique.values(), key=lambda item: PRIORITY_ORDER[item["priority"]]
    )

"""
End-to-end banking support pipeline (NLP + RAG + guardrails + actions).

    query
      -> validation
      -> NLP layer      intent / sentiment / urgency / risk
      -> retrieval      hybrid WRRF top-k  (+ semantic score per chunk)
      -> Stage 1        semantic relevance guardrail (threshold 0.35)
      -> Stage 2        LLM extraction (answer + verbatim quote + chunk_id)
                        + Python verification of the quote  (NB04 §7)
      -> response       LLM answer grounded in verified evidence, with
                        citation and number checks
      -> actions        rule-based next steps

Fallbacks (never raise for an Ollama problem):
    * Stage 1 fails            -> INSUFFICIENT_EVIDENCE + referral message
    * LLM off / down / invalid -> extractive answer from retrieved passages
    * LLM says "not found"     -> PARTIALLY_SUPPORTED: related passages,
                                  labelled as not a direct answer + referral
"""

import re
import time

import numpy as np

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from src import config
from src.actions import suggest_actions
from src.guardrails import RetrievalGuardrails
from src.llm import OllamaClient
from src.prompts import (
    EXTRACTION_SYSTEM_PROMPT,
    RESPONSE_SYSTEM_PROMPT,
    build_extraction_prompt,
    build_response_prompt,
    prepare_llm_evidence,
)
from src.schemas import EvidenceExtraction, GroundedResponse


MAX_QUERY_CHARS = 1000

# Extractive fallback: how many passages / lines to quote.
FALLBACK_PASSAGES = 2
FALLBACK_LINES = 3

# Verification thresholds (see answer_supported / verify_extraction).
ANSWER_WORD_OVERLAP = 0.6
MIN_QUOTE_CHARS = 3

# NB04 extracted a short "information requirement"; the pipeline wraps
# the customer's question in the same role.
# Broader wording than a bare question: "what should I do" questions
# otherwise make the model report found=false (QA017, QA011 improved).
REQUIREMENT_TEMPLATE = (
    "The policy rules, steps, timelines or limits that apply to this "
    'customer situation: "{query}"'
)

# Statements with no question ("I see a transaction of ₹10,000 I didn't
# make") gave found=false with the template above; asking explicitly for
# next steps let the model locate the reporting process.
STATEMENT_REQUIREMENT_TEMPLATE = (
    "The policy rules, steps, timelines or limits that apply to this "
    "customer situation, including what the customer should do next: "
    '"{query}"'
)

QUESTION_WORDS = (
    "what", "how", "why", "when", "where", "which", "who", "can", "could",
    "is", "are", "do", "does", "did", "will", "would", "should", "may",
)


def is_question(query):
    """Return True when the customer text is phrased as a question."""
    text = query.strip().lower()
    if text.endswith("?"):
        return True
    first_word = text.split(maxsplit=1)[0] if text else ""
    return first_word in QUESTION_WORDS


def build_requirement(query):
    """Phrase the customer text as the information requirement for Stage 2."""
    template = (
        REQUIREMENT_TEMPLATE if is_question(query)
        else STATEMENT_REQUIREMENT_TEMPLATE
    )
    return template.format(query=query)

SUPPORTED = "SUPPORTED"
PARTIALLY_SUPPORTED = "PARTIALLY_SUPPORTED"
INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"

REFERRAL_MESSAGE = (
    "I'm sorry, I could not find this information in our published "
    "banking policies, so I can't give you a reliable answer. I have "
    "flagged your query for an authorized support agent who will get back "
    "to you. If you suspect fraud or unauthorized activity, please contact "
    "the bank's official helpline immediately and never share your OTP, "
    "PIN or CVV."
)

FALLBACK_INTRO = (
    "Here is the most relevant information from our policies"
)

NO_DIRECT_ANSWER_INTRO = (
    "I could not find a direct answer to your question in our policies. "
    "The most closely related policy information is below, and an "
    "authorized agent will confirm what applies to you"
)

FALLBACK_OUTRO = (
    "Please contact customer support to confirm how this applies to "
    "your case."
)


# ======================================================================
# Text helpers
# ======================================================================

_CHAR_MAP = str.maketrans({
    "‘": "'", "’": "'", "“": '"', "”": '"',
    "–": "-", "—": "-", " ": " ",
})

_NUMBER_PATTERN = re.compile(r"\d+(?:[.,]\d+)*")


def normalize_text(text):
    """
    Canonical form used for quote matching.

    Casefolds, unifies quotes/dashes, turns punctuation, bullets and
    arrows into spaces (decimal points such as 10.5 are kept) and
    collapses whitespace.
    """

    text = (text or "").translate(_CHAR_MAP).casefold()

    text = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", text)

    text = re.sub(r"[^\w\s₹%.]", " ", text)

    return re.sub(r"\s+", " ", text).strip()


def strip_section_number(text):
    """Remove a leading section number such as '3.' or '2.2 '."""

    return re.sub(r"^\s*\d+(?:\.\d+)*\.?\s+", "", text or "")


def content_words(text):
    """Meaningful lowercase words (stopwords and 1-2 letter tokens removed)."""

    return {
        word for word in normalize_text(text).split()
        if len(word) > 2 and word not in ENGLISH_STOP_WORDS
    }


def extract_numbers(text):
    """Return the set of numbers in text, commas removed (15,000 -> 15000)."""

    return {
        match.replace(",", "").rstrip(".")
        for match in _NUMBER_PATTERN.findall(text or "")
    }


def split_policy_units(chunk_text):
    """
    Split a section chunk into self-contained policy statements.

    A non-indented line starts a new unit; indented bullet lines
    ("  - Personal Loan: 720") are attached to the line above, so a
    heading such as "2.2 Minimum CIBIL Score:" keeps its values. The
    first line (the section heading) is skipped.
    """

    units = []

    for line in chunk_text.splitlines()[1:]:
        if not line.strip():
            continue

        is_bullet = line[:1].isspace() or line.lstrip().startswith("-")

        if is_bullet and units:
            units[-1] = f"{units[-1]} {line.strip(' -')};".replace(":;", ":")
        else:
            units.append(line.strip(" -"))

    return [unit.rstrip(";") for unit in units]


# ======================================================================
# Stage 2 verification (NB04 §7, with whitespace/quote normalization)
# ======================================================================

def answer_supported(answer, quote, source):
    """
    Decide whether an extracted answer is backed by the evidence.

    strict  : normalized answer is a substring of the quote (NB04 rule).
    lenient : every number in the answer appears in the cited chunk AND
              at least ANSWER_WORD_OVERLAP of its content words do.
              Needed because full customer questions produce sentence
              answers ("The maximum ... is ₹40L.") rather than values.

    Returns "strict", "lenient" or None.
    """

    answer_norm = normalize_text(answer)

    if answer_norm and answer_norm in normalize_text(quote):
        return "strict"

    if not extract_numbers(answer) <= extract_numbers(source):
        return None

    words = content_words(answer)

    if not words:
        return None

    overlap = len(words & content_words(source)) / len(words)

    return "lenient" if overlap >= ANSWER_WORD_OVERLAP else None


def verify_extraction(extraction, evidence):
    """
    Verify an EvidenceExtraction against the retrieved evidence.

    Same three checks as NB04 `verify_extraction`: the chunk ID was
    retrieved, the quote occurs in that chunk, and the answer is backed
    by the quote. Matching uses normalize_text so formatting differences
    (line breaks, bullets, arrows, a leading section number) are not
    treated as hallucinations; `exact_match` keeps the strict NB04
    result for reporting.
    """

    documents = {doc["Chunk_ID"]: doc["Content"] for doc in evidence}

    if extraction is None:
        return {"verified": False, "reason": "Invalid structured output"}

    if not extraction.found:
        return {"verified": False, "reason": "Model reported missing evidence"}

    if extraction.chunk_id not in documents:
        return {"verified": False, "reason": "Invalid chunk ID"}

    source = documents[extraction.chunk_id]

    quote_norm = normalize_text(strip_section_number(extraction.supporting_quote))

    if len(quote_norm) < MIN_QUOTE_CHARS or quote_norm not in normalize_text(source):
        return {"verified": False, "reason": "Quotation absent from source"}

    mode = answer_supported(
        extraction.extracted_answer, extraction.supporting_quote, source
    )

    if mode is None:
        # The quote itself is genuine policy text; keep it for the
        # fallback answer even though the paraphrased answer is rejected.
        return {
            "verified": False,
            "reason": "Answer absent from quotation",
            "quote": extraction.supporting_quote,
            "chunk_id": extraction.chunk_id,
        }

    return {
        "verified": True,
        "reason": "Source and quotation matched",
        "answer": extraction.extracted_answer,
        "quote": extraction.supporting_quote,
        "chunk_id": extraction.chunk_id,
        "answer_match": mode,
        "exact_match": (
            extraction.supporting_quote in source
            and extraction.extracted_answer in extraction.supporting_quote
        ),
    }


# ======================================================================
# NLP layer: trained models (src.baseline / src.risk) with a keyword fallback
# ======================================================================

INTENT_KEYWORDS = {
    "Fraud": [
        "fraud", "unauthori", "didn't make", "did not make", "scam",
        "phishing", "vishing", "cvv", "otp", "stolen", "hacked",
        "suspicious", "skimm", "dispute", "chargeback", "someone used",
        "claiming to be from the bank",
    ],
    "Loan": [
        "loan", "emi", "cibil", "credit score", "foreclos", "interest rate",
        "moratorium", "borrow", "co-applicant",
    ],
    "KYC": [
        "kyc", "aadhaar", "pan card", "document", "v-cip", "video kyc",
        "address proof", "passport", "name mismatch", "don't match",
    ],
    "Account Access": [
        "locked", "lock out", "login", "log in", "password", "net banking",
        "netbanking", "ipin", "access", "unlock", "credited", "joint account",
        "open an account", "open a", "mobile banking",
    ],
}

HIGH_URGENCY_KEYWORDS = [
    "immediately", "urgent", "asap", "unauthori", "didn't make",
    "did not make", "someone used", "stolen", "hacked", "cvv", "otp",
    "lost my job", "scam",
]

MEDIUM_URGENCY_KEYWORDS = [
    "restricted", "failing", "rejected", "locked", "hasn't been",
    "not credited", "delay", "blocked", "frozen", "don't match",
]

NEGATIVE_KEYWORDS = [
    "unauthori", "didn't make", "lost", "locked", "rejected", "failing",
    "hasn't", "restricted", "stolen", "scam", "worried", "angry",
]


def keyword_query_analysis(text):
    """
    Keyword-based stand-in for src.baseline.QueryClassifier.

    Returns the same keys as the contract so the pipeline works before
    the trained models exist.
    """

    lowered = text.casefold()

    hits = {
        intent: sum(keyword in lowered for keyword in keywords)
        for intent, keywords in INTENT_KEYWORDS.items()
    }

    total_hits = sum(hits.values())

    if total_hits == 0:
        intent, confidence = "General", 0.0
    else:
        intent = max(hits, key=hits.get)
        confidence = hits[intent] / total_hits

    probabilities = {
        label: (hits.get(label, 0) / total_hits if total_hits else 0.0)
        for label in config.INTENT_LABELS
    }

    if any(keyword in lowered for keyword in HIGH_URGENCY_KEYWORDS):
        urgency = "High"
    elif any(keyword in lowered for keyword in MEDIUM_URGENCY_KEYWORDS):
        urgency = "Medium"
    else:
        urgency = "Low"

    negative = any(keyword in lowered for keyword in NEGATIVE_KEYWORDS)

    return {
        "intent": intent,
        "intent_confidence": round(confidence, 4),
        "intent_probabilities": probabilities,
        "sentiment": "Anxious" if negative else "Neutral",
        "sentiment_confidence": 0.0,
        "urgency": urgency,
    }


def keyword_query_risk(intent, urgency, text):
    """Keyword-based stand-in for src.risk.assess_query_risk."""

    lowered = text.casefold()

    if intent == "Fraud":
        level = "High" if urgency == "High" else "Medium"
        reason = f"Fraud intent with {urgency.lower()} urgency"

    elif intent == "Loan" and any(
        word in lowered for word in ["lost my job", "unable to pay",
                                     "can't pay", "default", "pause"]
    ):
        level, reason = "High", "Loan repayment hardship"

    elif intent in ("KYC", "Account Access") and urgency in ("High", "Medium"):
        level = "Medium"
        reason = f"{intent} issue blocking account use"

    else:
        level, reason = "Low", "Informational query"

    return {"risk_level": level, "reasons": [f"Keyword rule: {reason}"]}


class NLPLayer:
    """
    Lazily loads the trained NLP models; falls back to keyword rules.

    `source` fields in the output say which path was used.
    """

    def __init__(self):
        self._classifier = None
        self._classifier_error = None
        self._risk_function = None
        self._risk_error = None
        self._loaded = False

    def _load(self):
        """Import trained components once; remember failures."""

        if self._loaded:
            return

        self._loaded = True

        try:
            from src.baseline import QueryClassifier

            self._classifier = QueryClassifier()
        except (ImportError, FileNotFoundError, AttributeError,
                OSError, ValueError) as error:
            self._classifier_error = f"{error.__class__.__name__}: {error}"

        try:
            from src.risk import assess_query_risk

            self._risk_function = assess_query_risk
        except (ImportError, AttributeError) as error:
            self._risk_error = f"{error.__class__.__name__}: {error}"

    def analyze(self, text):
        """Return intent, sentiment, urgency, risk and their sources."""

        self._load()

        analysis, intent_source = None, "keyword_fallback"

        if self._classifier is not None:
            try:
                analysis = self._classifier.predict(text)
                intent_source = "model"
            except Exception as error:  # model bug must not kill the answer
                self._classifier_error = f"predict failed: {error}"

        if analysis is None:
            analysis = keyword_query_analysis(text)

        risk, risk_source = None, "keyword_fallback"

        if self._risk_function is not None:
            try:
                risk = self._risk_function(
                    analysis["intent"], analysis["urgency"], text
                )
                risk_source = "model"
            except Exception as error:  # same reason as above
                self._risk_error = f"assess_query_risk failed: {error}"

        if risk is None:
            risk = keyword_query_risk(
                analysis["intent"], analysis["urgency"], text
            )

        sources = {intent_source, risk_source}

        return {
            **analysis,
            "risk_level": risk["risk_level"],
            "risk_reasons": list(risk.get("reasons", [])),
            "intent_source": intent_source,
            "risk_source": risk_source,
            "nlp_source": sources.pop() if len(sources) == 1 else "mixed",
        }


# ======================================================================
# Shared heavy objects (loaded once per process)
# ======================================================================

_SHARED = {"retriever": None, "nlp": None}


def get_retriever():
    """Return a process-wide BankingRetriever (embedding model + FAISS)."""

    if _SHARED["retriever"] is None:
        from src.retrieval import BankingRetriever

        _SHARED["retriever"] = BankingRetriever()

    return _SHARED["retriever"]


def get_nlp_layer():
    """Return a process-wide NLPLayer."""

    if _SHARED["nlp"] is None:
        _SHARED["nlp"] = NLPLayer()

    return _SHARED["nlp"]


# ======================================================================
# Assistant
# ======================================================================

class BankingAssistant:
    """
    Customer-support assistant used by the dashboard and the evaluation.

    Parameters
    ----------
    use_llm : bool
        If False, never call Ollama (extractive answers only).
    retriever, llm_client, nlp_layer, guardrails : optional
        Injected dependencies (used by tests); defaults are shared
        process-wide instances.
    """

    def __init__(
        self,
        use_llm=True,
        retriever=None,
        llm_client=None,
        nlp_layer=None,
        guardrails=None,
        top_k=None,
    ):
        self.use_llm = use_llm
        self.retriever = retriever or get_retriever()
        self.nlp = nlp_layer or get_nlp_layer()
        self.guardrails = guardrails or RetrievalGuardrails()
        self.llm = llm_client or (OllamaClient() if use_llm else None)
        self.top_k = top_k or config.TOP_K

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def _retrieve(self, query):
        """
        Hybrid top-k passages plus semantic results for Stage 1.

        Semantic search runs over all chunks so every hybrid passage
        gets its cosine similarity, even keyword-only matches.
        """

        hybrid = self.retriever.retrieve(query, top_k=self.top_k)

        semantic = self.retriever.semantic_search(
            query, top_k=int(self.retriever.index.ntotal)
        )

        semantic_scores = {
            item["Chunk_ID"]: item["Similarity_Score"] for item in semantic
        }

        retrieved = []

        for document in hybrid:
            retrieved.append({
                "rank": document["Rank"],
                "chunk_id": document["Chunk_ID"],
                "policy_name": document["Policy_Name"],
                "section_number": str(document["Section_Number"]),
                "section_heading": document["Section_Heading"],
                "text": document["Content"],
                "score": float(document["RRF_Score"]),
                "semantic_score": round(
                    float(semantic_scores.get(document["Chunk_ID"], 0.0)), 4
                ),
                "semantic_rank": document.get("Semantic_Rank"),
                "keyword_rank": document.get("Keyword_Rank"),
            })

        return hybrid, semantic, retrieved

    # ------------------------------------------------------------------
    # Response builders
    # ------------------------------------------------------------------

    def _extractive_answer(self, query, hybrid, intro=FALLBACK_INTRO):
        """
        Quote the policy lines most similar to the query (no LLM).

        Lines come from the top FALLBACK_PASSAGES hybrid passages and are
        ranked with the retriever's own embedding model.
        """

        candidates = []

        for document in hybrid[:FALLBACK_PASSAGES]:
            units = split_policy_units(document["Content"])
            for position, unit in enumerate(units):
                if len(unit.split()) >= 4:
                    candidates.append(
                        (document["Chunk_ID"], position, unit)
                    )

        if not candidates:
            if not hybrid:
                return REFERRAL_MESSAGE, []
            top = hybrid[0]
            return (
                f"{intro} ({top['Section_Heading'].title()}): "
                f"{top['Content'][:400]} [{top['Chunk_ID']}]\n"
                f"{FALLBACK_OUTRO}",
                [top["Chunk_ID"]],
            )

        model = self.retriever.embedding_model

        vectors = model.encode(
            [query] + [line for _, _, line in candidates],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        scores = vectors[1:] @ vectors[0]

        best = sorted(
            np.argsort(-scores)[:FALLBACK_LINES],
            key=lambda i: (candidates[i][0] != hybrid[0]["Chunk_ID"],
                           candidates[i][1]),
        )

        bullet_lines = [
            f"- {candidates[i][2]} [{candidates[i][0]}]" for i in best
        ]

        citations = list(dict.fromkeys(candidates[i][0] for i in best))

        response = (
            f"{intro}:\n" + "\n".join(bullet_lines)
            + f"\n{FALLBACK_OUTRO}"
        )

        return response, citations

    @staticmethod
    def _templated_answer(verification, evidence):
        """Answer built directly from the verified quote (no free text)."""

        source = next(
            doc for doc in evidence
            if doc["Chunk_ID"] == verification["chunk_id"]
        )

        heading = source["Section_Heading"].title()

        answer = verification["answer"].rstrip(".")

        return (
            f"{answer}. As per our policy (Section {source['Section_Number']}"
            f" – {heading}): \"{verification['quote']}\" "
            f"[{verification['chunk_id']}]"
        )

    def _generate_response(self, query, verification, evidence):
        """
        Ask the LLM for a grounded answer and check it.

        Returns (response, citations, error or None, meta).
        """

        prompt = build_response_prompt(query, verification, evidence)

        parsed, meta = self.llm.generate_json(
            prompt, GroundedResponse, system=RESPONSE_SYSTEM_PROMPT
        )

        if parsed is None:
            return None, None, f"response_generation_failed: {meta['error']}", meta

        allowed_ids = [doc["Chunk_ID"] for doc in evidence]

        citations = [c for c in parsed.citations if c in allowed_ids]

        if verification["chunk_id"] not in citations:
            citations.insert(0, verification["chunk_id"])

        meta["invalid_citations"] = [
            c for c in parsed.citations if c not in allowed_ids
        ]

        evidence_numbers = extract_numbers(
            " ".join(doc["Content"] for doc in evidence) + " " + query
        )

        ungrounded = extract_numbers(parsed.response) - evidence_numbers

        if ungrounded:
            return (
                None, None,
                f"ungrounded_numbers: {sorted(ungrounded)}", meta,
            )

        return parsed.response, list(dict.fromkeys(citations)), None, meta

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def _empty_result(self, query):
        """Result skeleton containing every contract key."""

        return {
            "query": query,
            "intent": "General",
            "intent_confidence": 0.0,
            "sentiment": None,
            "urgency": None,
            "risk_level": "Low",
            "risk_reasons": [],
            "retrieved": [],
            "guardrail": {},
            "coverage_status": INSUFFICIENT_EVIDENCE,
            "response": "",
            "citations": [],
            "actions": [],
            "llm_used": False,
            "llm_model": None,
            "fallback_reason": None,
            "latency_ms": {},
            # extra (non-contract) diagnostics
            "nlp_source": None,
            "verification": None,
            "llm_meta": {},
            "error": None,
        }

    def answer(self, query):
        """
        Answer one customer query; returns the result dict.

        Never raises for Ollama problems. An invalid query (not a
        non-empty string) returns a result with `error` set.
        """

        total_start = time.perf_counter()

        result = self._empty_result(query)

        latency = result["latency_ms"]

        def mark(stage, start):
            latency[stage] = round((time.perf_counter() - start) * 1000, 2)

        # ---- 1. validation ------------------------------------------
        if not isinstance(query, str) or not query.strip():
            result["error"] = "Query must be a non-empty string"
            result["response"] = "Please type your question."
            result["fallback_reason"] = "invalid_query"
            mark("total", total_start)
            return result

        query = query.strip()[:MAX_QUERY_CHARS]
        result["query"] = query

        # ---- 2. NLP layer -------------------------------------------
        start = time.perf_counter()
        nlp = self.nlp.analyze(query)
        mark("nlp", start)

        for key in ("intent", "intent_confidence", "sentiment", "urgency",
                    "risk_level", "risk_reasons", "nlp_source"):
            result[key] = nlp.get(key)
        result["intent_source"] = nlp.get("intent_source")
        result["risk_source"] = nlp.get("risk_source")

        # ---- 3. retrieval -------------------------------------------
        start = time.perf_counter()
        hybrid, semantic, retrieved = self._retrieve(query)
        mark("retrieval", start)
        result["retrieved"] = retrieved

        # ---- 4. Stage 1 guardrail -----------------------------------
        start = time.perf_counter()
        guardrail = self.guardrails.evaluate(semantic)
        mark("guardrail", start)
        result["guardrail"] = guardrail

        if not guardrail["is_relevant"]:
            result["coverage_status"] = INSUFFICIENT_EVIDENCE
            result["response"] = REFERRAL_MESSAGE
            result["fallback_reason"] = "stage1_insufficient_relevance"

        else:
            self._answer_with_evidence(query, hybrid, result, mark)

        # ---- 6. actions ---------------------------------------------
        start = time.perf_counter()
        result["actions"] = suggest_actions(
            result["intent"], result["risk_level"], result["coverage_status"]
        )
        mark("actions", start)

        mark("total", total_start)

        return result

    def _answer_with_evidence(self, query, hybrid, result, mark):
        """Stage 2 + response generation, with every fallback path."""

        evidence = prepare_llm_evidence(hybrid)

        def fallback(reason, intro=FALLBACK_INTRO):
            start = time.perf_counter()
            response, citations = self._extractive_answer(
                query, hybrid, intro
            )
            mark("extractive_fallback", start)
            result.update({
                "coverage_status": PARTIALLY_SUPPORTED,
                "response": response,
                "citations": citations,
                "llm_used": False,
                "llm_model": None,
                "fallback_reason": reason,
            })

        if not self.use_llm or self.llm is None:
            fallback("llm_disabled")
            return

        start = time.perf_counter()
        available = self.llm.is_available()
        mark("llm_availability", start)

        if not available:
            reason = getattr(self.llm, "last_availability_error", None)
            fallback(f"llm_unavailable: {reason or 'Ollama not reachable'}")
            return

        # ---- 5a. Stage 2 extraction ---------------------------------
        start = time.perf_counter()
        extraction, meta = self.llm.generate_json(
            build_extraction_prompt(build_requirement(query), evidence),
            EvidenceExtraction,
            system=EXTRACTION_SYSTEM_PROMPT,
        )
        mark("llm_extraction", start)
        result["llm_meta"]["extraction"] = meta

        if extraction is None:
            fallback(f"llm_invalid_output: {meta['error']}")
            return

        # ---- 5b. Python verification --------------------------------
        start = time.perf_counter()
        verification = verify_extraction(extraction, evidence)
        mark("verification", start)
        result["verification"] = {
            **verification,
            "raw_extraction": extraction.model_dump(),
        }

        if not extraction.found:
            # Stage 1 judged the passages relevant but the model found no
            # direct answer: show related policy text (clearly labelled)
            # instead of a flat refusal, which NB04 found too strict.
            fallback("llm_reported_missing_evidence", NO_DIRECT_ANSWER_INTRO)
            return

        if not verification["verified"] and "quote" in verification:
            # Quote verified verbatim, answer paraphrase rejected:
            # show the verified policy text itself.
            result.update({
                "coverage_status": PARTIALLY_SUPPORTED,
                "response": (
                    f"{FALLBACK_INTRO}:\n\"{verification['quote'].strip()}\" "
                    f"[{verification['chunk_id']}]\n{FALLBACK_OUTRO}"
                ),
                "citations": [verification["chunk_id"]],
                "llm_used": True,
                "llm_model": self.llm.model,
                "fallback_reason": (
                    f"verification_failed: {verification['reason']} "
                    "(verified quote shown)"
                ),
            })
            return

        if not verification["verified"]:
            fallback(f"verification_failed: {verification['reason']}")
            return

        # ---- 5c. grounded customer response -------------------------
        start = time.perf_counter()
        response, citations, error, meta = self._generate_response(
            query, verification, evidence
        )
        mark("llm_response", start)
        result["llm_meta"]["response"] = meta

        if response is None:
            response = self._templated_answer(verification, evidence)
            citations = [verification["chunk_id"]]

        result.update({
            "coverage_status": SUPPORTED,
            "response": response,
            "citations": citations,
            "llm_used": True,
            "llm_model": self.llm.model,
            "fallback_reason": error,
        })

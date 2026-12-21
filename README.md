# AI-Powered Banking Support & Fraud Intelligence System (NLP + RAG)

An assistant for bank support agents. It reads a customer query, detects the **intent** and **urgency**, retrieves the relevant **bank policy** with a FAISS hybrid search and writes a **grounded answer** with a local LLM (Qwen2.5 7B via Ollama). It also assigns a **risk level** and suggests the **next action** (block card, escalate, request documents…).

> Educational prototype built for the GUVI × HCL capstone. Not a real banking system: never enter real account numbers, card details or OTPs.

## Objectives
- Automate first-response drafting for support tickets (fraud, loan, KYC, account access).
- Flag potential fraud quickly (High / Medium / Low risk).
- Assist human agents: show the evidence, the citations and the suggested actions, and refuse when the policies don't cover the question.

## Architecture

```
Customer query
  → NLP layer: intent (TF-IDF + Logistic Regression) + sentiment/urgency      src/baseline.py
  → Retriever: MiniLM embeddings + FAISS  ⨉  TF-IDF  → weighted RRF (90/10)   src/retrieval.py, src/fusion.py
  → Guardrail stage 1: semantic relevance ≥ 0.35, else refer to an agent      src/guardrails.py
  → Guardrail stage 2: LLM extracts answer + verbatim quote, Python verifies   src/rag.py, src/llm.py
  → Grounded response with citations (qwen2.5:7b, temperature 0)               src/prompts.py, src/schemas.py
  → Risk level (rules on intent + keywords) + suggested actions               src/risk.py, src/actions.py
  → Streamlit dashboard + SQLite query log                                    app.py, src/database.py
```

If Ollama is not running, the app still answers, quoting the best-matching policy lines (extractive fallback), and shows a banner saying so.

## Data
| Source | File | Use |
|---|---|---|
| 200 support tickets (4 categories × 50) | `data/raw/01_support_tickets.csv` | intent, sentiment, risk rules |
| 2,000 transactions (12.2% fraud) | `data/raw/02_transactions.csv` | fraud-risk model |
| 4 policy documents → 31 section chunks | `data/policies/*.txt` | RAG knowledge base |
| 20 QA pairs (15 answerable, 5 out of scope) | `data/evaluation/04_qa_pairs.json` | end-to-end evaluation |

## Results (from `reports/`)
| Component | Metric | Value |
|---|---|---|
| Retrieval (WRRF 90/10, top-4) | Hit rate / MRR / recall | 1.00 / 0.955 / 1.00 (11 answerable questions) |
| Retrieval | Mean latency | ~5 ms |
| Intent | Accuracy on the 20 QA pairs | 95% |
| Intent | Grouped 5-fold CV accuracy (each distinct sentence kept on one side) | 62.5% (a naive split gives a fake 100%) |
| Sentiment | Grouped CV accuracy | 19%, the same as the majority baseline (labels conflict for identical texts) |
| Fraud model (Random Forest, threshold 0.31) | Test recall / precision / ROC-AUC | 85.2% / 45.2% / 0.938 |
| Query risk rules | Agreement with QA / ticket labels | 95% / 72.5% |
| **End-to-end pipeline (qwen2.5:7b)** | **Response accuracy** | **65%** (in-scope 53%) |
| Pipeline | Out-of-scope refusals / false refusals | 100% / 0% |
| Pipeline | Citation validity | 100% |
| Pipeline | Mean latency per question | ~4.3 s |

## Setup (macOS, VS Code)
1. Install [Anaconda](https://www.anaconda.com) and [Ollama](https://ollama.com).
2. Create the environment:
   ```bash
   conda create -n guvi-bank python=3.12 -y
   conda activate guvi-bank
   pip install -r requirements-dev.txt
   ```
3. In VS Code, press **Cmd+Shift+P** → **Python: Select Interpreter** → choose **guvi-bank**.
4. Pull the LLM: `ollama pull qwen2.5:7b`.
5. Build the index and train the models (run from the project root):
   ```bash
   python -m src.build_index      # chunks → embeddings → FAISS → TF-IDF
   python -m src.baseline         # intent + sentiment models
   python -m src.risk             # fraud model
   python -m src.database         # SQLite database
   ```
6. Run the app: `streamlit run app.py`, then open http://localhost:8501.

Other commands:
- Tests: `python -m pytest -q` (130 tests; Ollama is mocked).
- End-to-end evaluation: `python -m src.evaluate_pipeline`, or add `--no-llm` to run without the LLM.
- Presentation: `python scripts/make_presentation.py` rebuilds `reports/Banking_AI_Presentation.pptx` (15 slides with speaker notes) from the numbers in `reports/`.
- Walkthrough PDF: `reports/Project_Walkthrough.pdf` (32 pages: goal, data, every phase, findings, fixes, glossary). Its source is `reports/walkthrough/Project_Walkthrough.html`; to rebuild it, print that file to PDF with Chrome.
- Docker: `docker build -t banking-ai . && docker run -p 8501:8501 banking-ai`. Ollama must be running on the host.

## Demo walkthrough
1. **Project Overview** shows the datasets, the category and fraud charts, and the architecture.
2. **Design & Findings** explains the system design, why each component was chosen, the key results, and the problems found and how they were fixed.
3. **Ask the Assistant**: click the sample *"I see a transaction of ₹10,000 I didn't make"* and press Ask. Expect intent **Fraud**, risk **High**, an answer citing *Fraud Handling Policy §3* (report within 72 hours) and actions **Block card / Escalate to fraud team / Raise dispute**.
4. Click the sample *"I lost my job. Can I pause my loan EMIs?"*. The policies don't cover it, so the assistant **refuses** and refers the customer to an agent, instead of inventing an answer.
5. **Transaction Risk Check**: enter an amount and an hour to get the fraud probability and its reasons. Browse transactions page by page.
6. **Model Performance** shows the intent, sentiment, fraud, retrieval, guardrail and pipeline metrics.
7. **Query History** shows every question asked, logged to SQLite.

## Project structure
```
app.py                  Streamlit dashboard
src/                    config, data, baseline (NLP), risk, retrieval, fusion, guardrails,
                        schemas, prompts, llm, rag, actions, build_index, evaluate_pipeline, database
notebooks/01–04         EDA → embeddings & retrieval → guardrails → LLM & RAG experiments
reports/                metrics, CSVs and charts used by the app
tests/                  pytest suite
```

## Limitations
- The data is small and template-generated: 66 distinct ticket texts, 20 QA pairs.
- The policies have no account-access document, so those questions are referred to an agent.
- Some in-scope answers are correct but leave out a key fact, or quote a neighbouring section.
- Response accuracy uses an automatic key-fact and similarity check, not human grading.
- The fraud data contains shortcut columns that identify fraud perfectly. They are excluded, so the deployed model uses only amount and time features.

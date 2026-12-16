# Banking AI Support & Fraud Intelligence — Streamlit app image.
# The local LLM (Ollama) runs on the host; without it the app uses its
# extractive fallback answers.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OLLAMA_BASE_URL=http://host.docker.internal:11434

WORKDIR /app

COPY requirements.txt requirements-rag.txt ./
RUN pip install --no-cache-dir -r requirements-rag.txt

COPY . .

# Rebuild the vector index and train the NLP / fraud models inside the image
RUN python -m src.build_index \
    && python -m src.baseline \
    && python -m src.risk \
    && python -m src.database

EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]

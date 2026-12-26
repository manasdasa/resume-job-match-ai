# Simple CPU image for the resume matcher.
# GEMINI_API_KEY is not baked in. Pass it only when the container starts.

FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PORT=8080
ENV HF_HOME=/app/.cache/huggingface
ENV SENTENCE_TRANSFORMERS_HOME=/app/.cache/sentence-transformers

COPY requirements.txt .

# requirements.txt already points pip at the CPU PyTorch wheel index.
RUN pip install --no-cache-dir -r requirements.txt

# Download MiniLM at build time so the container can start without fetching it.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

COPY app ./app
COPY services ./services
COPY templates ./templates
COPY data/jobs_small.csv ./data/jobs_small.csv
COPY data/job_embeddings.npy ./data/job_embeddings.npy

EXPOSE 8080

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8080}"]

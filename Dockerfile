FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .

# The CPU build of PyTorch is several GB smaller than the default one
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt && \
    python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# The model is now in the image, so nothing is downloaded when the program runs
ENV HF_HUB_OFFLINE=1

COPY src src
COPY collections collections

CMD ["python", "src/retrieval_pipeline.py"]

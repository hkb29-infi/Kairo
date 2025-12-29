FROM python:3.13-slim

WORKDIR /app
COPY requirements.txt requirements-gemini.txt ./
RUN pip install --no-cache-dir -r requirements-gemini.txt

RUN useradd --create-home kairo && install -d -o kairo /state
USER kairo
# Store the embedding model in the image, so new replicas start quickly.
RUN python -c "from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2 as M; M()(['warm up'])"

COPY *.py experiment.json ./
EXPOSE 8000
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]

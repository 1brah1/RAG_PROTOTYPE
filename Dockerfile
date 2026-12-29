FROM python:3.12-slim

WORKDIR /app

# Embeddings run on the CPU, so install the much smaller CPU-only torch build.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir .

# Ollama runs on the host. On Linux, also pass
# --add-host=host.docker.internal:host-gateway to docker run.
ENV OLLAMA_BASE_URL=http://host.docker.internal:11434

ENTRYPOINT ["edge-rag"]
CMD ["--help"]

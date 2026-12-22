# Agentic Telecom web app in one container.
#   docker compose up --build      then open http://localhost:8001
# The API key is NOT in the image: compose passes it in from .env at run time.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app

# Dependencies first, so code changes don't reinstall everything (Docker caches this layer).
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install -e .

# Recorded eval runs: replay mode works without any API key.
COPY evals ./evals

# Run as a normal user, not root. data/ holds generated worlds, the search index and the decision log.
RUN useradd --create-home app && mkdir -p /app/data && chown app /app/data
USER app
ENV AGENTIC_TELECOM_DATA_DIR=/app/data HOST=0.0.0.0 PORT=8000

# The real FCC complaint windows (public data, ~76 KB), downloaded once at build time.
RUN python -m agentic_telecom.domains.telecom.real_fcc

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/info', timeout=4)"
CMD ["python", "-m", "agentic_telecom.web"]

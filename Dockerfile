FROM python:3.12-slim

# Run as a non-root user; no compilers or caches left in the image.
RUN useradd --create-home --uid 1000 app
WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir . && rm -rf /root/.cache

# What the web app reads at run time: the mart CSVs (DuckDB backend), the RAG knowledge base
# with its cached embeddings, and the eval sets (for `ipl-agent eval` inside the container).
# Secrets (.env, API keys, Snowflake key) are never baked in: pass them as environment variables.
COPY data/marts ./data/marts
COPY knowledge ./knowledge
COPY eval/questions.yaml eval/hard_questions.yaml ./eval/

USER app

ENV IPL_BACKEND=duckdb \
    IPL_AGENT_MODEL=claude-sonnet-5-6 \
    IPL_ROUTER_MODEL=claude-haiku-5-5 \
    IPL_ANSWER_MODEL=claude-haiku-5-5 \
    IPL_PROMPT_VERSION=v7 \
    IPL_RETRIEVAL=embeddings \
    DAILY_BUDGET_USD=0.25 \
    RATE_LIMIT_PER_HOUR=20 \
    PORT=8080

EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://localhost:{os.environ[\"PORT\"]}/api/health')"

# One worker on purpose: the rate limiter and daily budget are kept in memory, and DuckDB
# is not shared across processes.
CMD ["sh", "-c", "uvicorn ipl_agent.web:app --host 0.0.0.0 --port ${PORT}"]

# Examples:
#   docker build -t ipl-agent .
#   docker run --rm -p 8080:8080 -e ANTHROPIC_API_KEY -e OPENAI_API_KEY ipl-agent        # website
#   docker run --rm -e ANTHROPIC_API_KEY ipl-agent ipl-agent ask "Who took the most wickets in 2024?"

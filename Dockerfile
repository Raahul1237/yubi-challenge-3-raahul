# Base image pinned by tag and digest. No third-party dependencies, so the build needs no network after the pull.
FROM python:3.12.8-slim-bookworm@sha256:2199a62885a12290dc9c5be3ca0681d367576ab7bf037da120e564723292a2f0

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app
COPY src ./src
COPY tests ./tests
COPY Makefile README.md SUBMISSION.md ./

EXPOSE 8000

# Default: the one-command end-to-end run (simulate -> trade -> score -> report).
# Results are written to /app/out (mount a volume there to keep them).
CMD ["python", "-m", "mmagent", "demo", "--out", "out"]

FROM python:3.12-slim

RUN pip install --no-cache-dir pytest==8.3.5 && \
    useradd --create-home --uid 1000 --shell /bin/sh sandboxuser

USER sandboxuser
WORKDIR /tmp

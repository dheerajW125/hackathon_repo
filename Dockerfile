# Base image
FROM python:3.12-slim

# Image metadata
LABEL maintainer="Your Team"
LABEL description="Debt Collection Voice Agent"
LABEL version="1.0"

# Environment setup
ENV PYTHONUNBUFFERED=1

# System dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    libsndfile1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir --upgrade pip uv

WORKDIR /app

COPY . .

RUN uv sync --no-install-project

# Pre-download sentiment model so runtime doesn't need internet access
RUN uv run python -c "from transformers import pipeline; pipeline('sentiment-analysis', model='distilbert-base-uncased-finetuned-sst-2-english')"

# Expose both bot ports
# 8100 = bot.py  (browser WebSocket)
# 8101 = bot1.py (Twilio telephony)
EXPOSE 8100 8101

# Default — overridden per deployment in K8s yaml via command:
#   deployment-bot.yaml:  command: ["uv", "run", "python", "bot.py"]
#   deployment-bot1.yaml: command: ["uv", "run", "python", "bot1.py"]
CMD ["uv", "run", "python", "bot.py"]
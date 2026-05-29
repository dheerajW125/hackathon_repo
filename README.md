# EXL Internal Hackathon - Debt Collection Voice Agent

This application was developed as an internal EXL hackathon prototype for demonstrating a real-time speech-to-speech assistant workflow for insurance premium collection conversations. It is intended for EXL internal evaluation, demo, and innovation-review use, not for production customer outreach without additional legal, compliance, security, and data-governance review.

The app uses Pipecat with NVIDIA NIM services for streaming ASR and LLM responses, ElevenLabs or Nemotron for TTS, a browser WebSocket client, live transcript/metrics events, and supporting modules for policy-document retrieval, sentiment, session state, and guardrail experiments.

## Internal Project Scope

- Developed for an EXL internal hackathon use case.
- Built as a working prototype to demonstrate voice-agent orchestration, latency tracking, policy-document retrieval, sentiment indicators, and guardrail concepts.
- Uses third-party SDKs, services, models, and static assets only as dependencies or demo integrations; ownership and licensing remain with their respective providers.
- Requires environment-provided credentials at runtime. Secrets should not be committed to source control.
- The included policy documents and demo scenarios should be treated as hackathon/demo data unless separately approved for production use.

## What This Repo Contains

- `bot.py` - FastAPI application and Pipecat pipeline entrypoint.
- `static/` - Browser client served at `/static/index.html`.
- `utils/` - Prompt, session state, sentiment analysis, event broadcasting, semantic turn detection, and context-reset processors.
- `log_metrics/` - Runtime metric collection and sample metrics output.
- `vector_db/` - Chroma ingestion, retrieval, and reranking helpers for policy PDFs.
- `rag/` - RAG processor that can inject retrieved knowledge into LLM context.
- `nemo_guardrails/` - NeMo Guardrails config and processors for compliance/safety flows.
- `policy_dataset/` - Financial hardship and policy PDF source documents.
- `Dockerfile` - Container build for the Python service.
- `docker-compose.yml` - Kubernetes Deployment, PVC, and NodePort Service manifest. Despite the filename, this is not a Docker Compose file.

## Runtime Flow

The default `bot.py` pipeline is:

1. Browser microphone audio enters through a FastAPI WebSocket transport.
2. Nemotron ASR transcribes speech and emits live ASR metrics.
3. `UserMessageResetProcessor` prevents interrupted user turns from accumulating stale text.
4. `SemanticTurnDetector` waits for a complete user utterance before passing it downstream.
5. `PlaybackGuardProcessor` drops microphone transcripts while TTS playback is active.
6. NVIDIA LLM generates a short, single-sentence collection-agent response.
7. `TextEventBroadcaster` publishes transcript events to the frontend event WebSocket.
8. ElevenLabs TTS is used by default; Nemotron TTS can be enabled with an environment flag.
9. Metrics are collected and exposed through the events stream and `/metrics`.

The RAG and NeMo Guardrails modules are present, but they are not inserted into the default processor list in `bot.py` at the moment.

## Requirements

- Python `3.12.13`
- `uv`
- NVIDIA API key for hosted NIM services, unless pointing the app at local NIM endpoints
- ElevenLabs API key if `USE_ELEVENLABS_TTS=true`
- Optional: Docker or Kubernetes for container deployment

## Environment Setup

Create a local environment file:

```bash
cp env.example .env
```

At minimum, configure:

```bash
NVIDIA_API_KEY=your_nvidia_key
NVIDIA_LLM_URL=https://integrate.api.nvidia.com/v1
NVIDIA_LLM_MODEL=meta/llama-3.1-8b-instruct
```

The code uses ElevenLabs by default. Add these if you keep that default:

```bash
USE_ELEVENLABS_TTS=true
ELVEN_LABS_API_KEY=your_elevenlabs_key
ELVEN_LABS_VOICE_ID=21m00Tcm4TlvDq8ikWAM
ELEVEN_MODEL=eleven_turbo_v2_5
```

To use Nemotron TTS instead:

```bash
USE_ELEVENLABS_TTS=false
TTS_SERVER_URL=grpc.nvcf.nvidia.com:443
TTS_MODEL_NAME=magpie_tts_ensemble-Magpie-Multilingual
TTS_VOICE_ID=Magpie-Multilingual.EN-US.Aria
TTS_LANGUAGE=en-US
```

Common ASR and behavior settings:

```bash
ASR_SERVER_URL=grpc.nvcf.nvidia.com:443
ASR_MODEL_NAME=parakeet-1.1b-en-US-asr-streaming-silero-vad-sortformer
ASR_LANGUAGE=en-US
ENABLE_SPECULATIVE_SPEECH=true
CHAT_HISTORY_LIMIT=20
LLM_MAX_TOKENS=80
VAD_PROFILE=ASR
VAD_CONFIDENCE=0.80
VAD_START_SECS=0.3
VAD_STOP_SECS=0.8
SEMANTIC_TIMEOUT=3.5
SEMANTIC_MIN_WORDS=6
ACCUMULATION_SECS=0.8
STATIC_DIR=./static
```

Note: the code currently uses the variable name `ELVEN_LABS_API_KEY`, not `ELEVEN_LABS_API_KEY`.

Do not commit real API keys, service tokens, customer records, call recordings, or production secrets. Keep `.env` local or provide credentials through an approved EXL secret-management process.

## Local Run

Install dependencies:

```bash
uv venv
uv sync
```

Activate the virtual environment if desired, then run:

```bash
uv run python bot.py
```

Open the browser client:

```text
http://localhost:8100/static/index.html
```

Useful service endpoints:

- `GET /health` - current model, TTS, and runtime settings.
- `GET /metrics` - in-memory Pipecat and ASR latency metrics.
- `GET /sessions` - active session summary.
- `GET /session/{stream_id}` - transcript and sentiment for one session.
- `WS /ws/{stream_id}` - audio WebSocket.
- `WS /ws/events/{stream_id}` - transcript, sentiment, and metrics events.

## Policy RAG

PDF source documents live in:

- `policy_dataset/financial_hardship/`
- `policy_dataset/policy_docs/`

The ingestion script builds a Chroma collection named `policy_knowledge_base` using `all-MiniLM-L6-v2` embeddings:

```bash
uv run python vector_db/ingestion.py
```

Important: `vector_db/ingestion.py` currently contains absolute paths under `/home/ubuntu/debt-collections-v1`. Update `DOCS_DIRECTORY`, `DOCS_DIRECTORY_2`, and the relative-path base in `ingest_pdf()` if you run ingestion from a different path, including this Windows workspace.

Retrieval can be tested with:

```bash
uv run python vector_db/retriever.py
uv run python vector_db/reranker.py
```

The RAG processor in `rag/rag_processor.py` retrieves and reranks policy chunks, then injects them into LLM messages with the prefix `Use the following retrieved knowledge to answer.` To make it active, add the processor into the `Pipeline` in `bot.py` before the LLM context reaches the LLM.

## Guardrails

`nemo_guardrails/config.yml` and `nemo_guardrails/flows.co` define rules for identity consistency, third-party requests, harassment, PII leakage, and polite tone. `nemo_guardrails/guardrails.py` includes processors for input/output checks.

These processors are currently not wired into the default `bot.py` pipeline. Treat this folder as an available integration point rather than active runtime enforcement.

## Metrics and Sentiment

`log_metrics/metrics.py` collects:

- ASR latency
- LLM time to first byte and processing latency
- LLM token usage and estimated cost
- TTS usage, time to first byte, and processing latency

Metrics are kept in memory and sent to the frontend through `/ws/events/{stream_id}`. `utils/sentiment.py` also labels recent user turns with generic Hugging Face sentiment plus domain-specific labels such as `distressed`, `cooperative`, and `frustrated`.

## Container Build

Build the container:

```bash
docker build -t exl-hackathon-debt-collection-bot .
```

Run it locally with your `.env` file:

```bash
docker run --env-file .env -p 8100:8100 exl-hackathon-debt-collection-bot
```

The checked-in `docker-compose.yml` is a Kubernetes manifest for the `ai-services` namespace. Apply it with Kubernetes tooling only after updating the image, namespace, secrets, service type, and public endpoint values for your cluster.

## Notes for Development

- The static UI is already built into `static/assets/`; this repo does not include a frontend source project.
- `vector_db/chroma_db/`, virtual environments, Python caches, generated metrics, `.env`, and `.git` are ignored.
- `.dockerignore` excludes local environment files so Docker builds do not package runtime secrets.
- The system prompt in `utils/sys_prompt.py` forces one short sentence per assistant turn and one question at a time.
- This application handles debt/insurance collection interactions, so production use should include legal, compliance, consent, recording, data-retention, security, and model-risk review before deployment.

## Review Readiness

For cyber, IP, and compliance review, treat this repository as an EXL internal hackathon prototype with external dependencies. The source code should be reviewed together with dependency licenses from `pyproject.toml`, runtime service terms for NVIDIA, ElevenLabs, and any deployed infrastructure, and approval status for all included PDFs, logos, and generated static assets.

Before sharing outside EXL or promoting beyond hackathon/demo use, confirm:

- No real API keys or secrets are present in `.env`, logs, notebooks, binaries, screenshots, or generated assets.
- Demo data is approved for the intended audience.
- Third-party dependency and model licenses are compatible with the intended use.
- Any customer-facing or regulated-debt-collection workflow has passed EXL legal, compliance, and security review.
